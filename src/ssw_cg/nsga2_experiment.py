"""Read-only saved-instance NSGA-II diagnostics and separate experiment exports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import ROOT, load_config
from .evaluation import evaluate_solution
from .export import _verify_saved_files
from .models import ConstructionSolution, SyntheticCase
from .nsga2 import (ALGORITHM_VERSION, NSGA2Config, Individual, fast_non_dominated_sort,
                    run_nsga2)
from .pareto import solution_sha256
from .preexperiment import _runtime_environment
from .validator import validate_case

SOURCE_FILES = ("config.py", "evaluation.py", "export.py", "models.py", "nsga2.py",
                "nsga2_batch.py", "nsga2_experiment.py", "pareto.py", "preexperiment.py",
                "validator.py")
IMPLEMENTATION_VERSION = "nsga2_impl_v1.0"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict] | tuple[dict, ...], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _individual_row(item: Individual, rank: int | None = None) -> dict:
    row = {"solution": asdict(item.solution), "solution_sha256": solution_sha256(item.solution),
           "feasible": item.feasible, "violation_degree": item.violation,
           "f1": item.evaluation.strike_benefit, "f2": item.evaluation.resource_cost,
           "f3": item.evaluation.damage_threat, "minimization_vector": item.vector}
    if rank is not None:
        row["rank"] = rank
    return row


def static_environment_diagnostics(case: SyntheticCase,
                                   certificate: ConstructionSolution) -> dict:
    """Inspect the saved instance; replacement and swap counts are diagnostics only."""
    witness = evaluate_solution(case, certificate)
    if not witness.feasible:
        raise ValueError("saved L3 certificate is not feasible")
    groups = {kind: [node for node in case.resources if node.resource_type == kind]
              for kind in "SDA"}
    resources = {kind: [{"resource_id": node.resource_id, "capacity": node.capacity,
                         "certificate_load": witness.loads[kind][i]}
                        for i, node in enumerate(groups[kind])] for kind in "SDA"}
    d_capacity = sum(node.capacity for node in groups["D"])
    alternatives = []
    replacement_failure_counts = Counter()
    replacement_combinations = Counter()
    feasible_replacements = 0
    for target in range(len(case.targets)):
        valid = 0
        target_failures = Counter()
        target_combinations = Counter()
        target_feasible = 0
        candidates = []
        for d in range(len(groups["D"])):
            if d == certificate.command_by_target[target]:
                continue
            commands = list(certificate.command_by_target)
            commands[target] = d
            evaluation = evaluate_solution(case, ConstructionSolution(
                certificate.sensor_by_target, tuple(commands), certificate.attackers_by_target))
            reasons = tuple(sorted({item["code"] for item in evaluation.violations}))
            structural = not any(code in ("SOLUTION_R_LINK", "SOLUTION_C_LINK",
                                          "SOLUTION_CAPACITY") for code in reasons)
            if structural:
                valid += 1
            if evaluation.feasible:
                target_feasible += 1
                feasible_replacements += 1
            for code in reasons:
                target_failures[code] += 1
                replacement_failure_counts[code] += 1
            combination = "+".join(reasons) if reasons else "FEASIBLE"
            target_combinations[combination] += 1
            replacement_combinations[combination] += 1
            candidates.append({"replacement_d_id": groups["D"][d].resource_id,
                               "violation_codes": list(reasons), "feasible": evaluation.feasible})
        alternatives.append({"target_id": case.targets[target].target_id,
                             "structural_d_replacements": valid,
                             "fully_feasible_replacements": target_feasible,
                             "failure_counts_by_code": dict(sorted(target_failures.items())),
                             "failure_combinations": dict(sorted(target_combinations.items())),
                             "candidates": candidates})
    feasible_swaps = 0
    for first in range(len(case.targets)):
        for second in range(first + 1, len(case.targets)):
            if certificate.command_by_target[first] == certificate.command_by_target[second]:
                continue
            commands = list(certificate.command_by_target)
            commands[first], commands[second] = commands[second], commands[first]
            if evaluate_solution(case, ConstructionSolution(
                    certificate.sensor_by_target, tuple(commands),
                    certificate.attackers_by_target)).feasible:
                feasible_swaps += 1
    return {"counts": {kind: len(groups[kind]) for kind in "SDA"} | {"T": len(case.targets)},
            "matrix_dimensions": {"R": [len(case.R), len(case.R[0])],
                                  "C": [len(case.C), len(case.C[0])]},
            "relation_degrees": {"R_per_sensor": [sum(row) for row in case.R],
                                 "R_per_command": [sum(case.R[s][d] for s in range(len(case.R)))
                                                   for d in range(len(groups["D"]))],
                                 "C_per_command": [sum(row) for row in case.C],
                                 "C_per_attacker": [sum(case.C[d][a] for d in range(len(case.C)))
                                                    for a in range(len(groups["A"]))]},
            "resources": resources,
            "capacity_totals": {kind: sum(node.capacity for node in groups[kind]) for kind in "SDA"},
            "d_total_capacity": d_capacity, "d_capacity_margin": d_capacity - len(case.targets),
            "d_saturated_in_certificate": sum(load == node.capacity for load, node in
                                              zip(witness.loads["D"], groups["D"])),
            "single_d_replacements": alternatives,
            "single_d_replacements_total": sum(item["structural_d_replacements"]
                                               for item in alternatives),
            "single_d_replacement_candidates_total": sum(len(item["candidates"])
                                                         for item in alternatives),
            "single_d_replacements_fully_feasible_total": feasible_replacements,
            "single_d_replacement_failure_counts_by_code": dict(sorted(replacement_failure_counts.items())),
            "single_d_replacement_failure_combinations": dict(sorted(replacement_combinations.items())),
            "feasible_two_target_d_swaps": feasible_swaps,
            "certificate_target_probabilities": [
                {"target_id": target.target_id, "probability": witness.target_probabilities[j],
                 "threshold": target.damage_threshold,
                 "margin": witness.target_probabilities[j] - target.damage_threshold}
                for j, target in enumerate(case.targets)]}


def run_saved_instance(instance_dir: Path, config: NSGA2Config, search_seed: int,
                       output_root: Path = ROOT / "outputs/nsga2_diagnostics") -> Path:
    instance_dir, output_root = instance_dir.resolve(), output_root.resolve()
    if output_root.is_relative_to(instance_dir):
        raise ValueError("output directory must be outside the instance directory")
    output_root.mkdir(parents=True, exist_ok=True)
    out = output_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{instance_dir.name}_seed{search_seed}"
    out.mkdir()
    paths = {name: instance_dir / f"{name}.json" for name in ("instance", "check", "manifest")}
    try:
        before = {name: _sha(path) for name, path in paths.items()}
        _verify_saved_files(instance_dir, before["instance"])
        case = SyntheticCase.from_dict(json.loads(paths["instance"].read_text(encoding="utf-8")))
        check = json.loads(paths["check"].read_text(encoding="utf-8"))
        if check.get("feasibility_status") != "已验证可行" or not all(check["layers"].values()):
            raise ValueError("saved check has no L1/L2/L3 certificate")
        initial = ConstructionSolution.from_certificate(check["certificate"])
        recheck = validate_case(case, load_config())
        if not all(recheck.layers.values()) or not evaluate_solution(case, initial).feasible:
            raise ValueError("saved instance or certificate failed independent validation")
        environment = static_environment_diagnostics(case, initial)
        result = run_nsga2(case, config, search_seed, initial)
        after = {name: _sha(path) for name, path in paths.items()}
        if before != after:
            raise ValueError("input files changed during NSGA-II run")
        source = Path(__file__).resolve().parent
        source_hashes = {name: _sha(source / name) for name in sorted(SOURCE_FILES)}
        bundle = hashlib.sha256(json.dumps(source_hashes, sort_keys=True,
                                          separators=(",", ":")).encode("utf-8")).hexdigest()
        ranks = [0] * len(result.population)
        for rank, front in enumerate(fast_non_dominated_sort(list(result.population))):
            for index in front:
                ranks[index] = rank
        _write_json(out / "final_population.json", [_individual_row(item, ranks[i])
                                                    for i, item in enumerate(result.population)])
        _write_json(out / "final_front.json", [_individual_row(item) for item in result.front])
        _write_csv(out / "trace.csv", result.trace, list(result.trace[0]))
        _write_csv(out / "front_progress.csv", result.front_progress,
                   ["evaluations", "generation", "member_index", "solution_sha256", "f1", "f2", "f3"])
        _write_json(out / "verification.json", result.verification)
        if not result.verification["valid"]:
            raise RuntimeError("final front independent verification failed")
        summary = {"instance_id": case.instance_id, "environment_seed": case.seed,
                   "search_seed": search_seed, "algorithm": "nsga2_baseline",
                   "algorithm_version": ALGORITHM_VERSION,
                   "implementation_version": IMPLEMENTATION_VERSION,
                   "model_version": case.model_version,
                   "instance_sha256": before["instance"], "check_sha256": before["check"],
                   "manifest_sha256": before["manifest"],
                   "initial_solution_sha256": solution_sha256(initial),
                   "source_files_sha256": source_hashes, "source_bundle_sha256": bundle,
                   "runtime_environment": _runtime_environment(),
                   "input_integrity": {"before": before, "after": after, "unchanged": True},
                   "status": "budget_exhausted", "evaluations": result.evaluations,
                   "verification_evaluations": result.verification_evaluations,
                   "search_elapsed_seconds": result.search_elapsed_seconds,
                   "verification_elapsed_seconds": result.verification_elapsed_seconds,
                   "config": asdict(config), "effective_mutation_probability":
                   config.validate(len(case.targets)), "counts": result.counts,
                   "diagnostics": result.diagnostics, "environment": environment}
        _write_json(out / "run_summary.json", summary)
        (out / "summary.txt").write_text(
            f"NSGA-II 环境诊断\n实例：{case.instance_id}\n"
            f"评价次数：{result.evaluations}；初始可行：{result.counts['initial_feasible']}/"
            f"{config.population_size}；最终可行：{result.counts['final_feasible_population']}/"
            f"{config.population_size}；最终可行第一层：{len(result.front)}\n"
            "本结果用于环境诊断，不作为正式算法性能比较。\n", encoding="utf-8")
    except Exception as error:
        _write_json(out / "failure.json", {"status": "failed", "reason": str(error)})
        raise
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="NSGA-II 合成环境诊断")
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--evaluations", type=int, default=500)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/nsga2_diagnostics")
    args = parser.parse_args()
    print(run_saved_instance(args.instance,
                             NSGA2Config(population_size=args.population,
                                         max_evaluations=args.evaluations),
                             args.seed, args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
