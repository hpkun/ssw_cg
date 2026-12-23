"""Repeatable runs, resumable by run key, with verified final exports."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import importlib.metadata
from pathlib import Path
from time import process_time, perf_counter
from datetime import datetime, timezone

from .candidates import generate_candidates
from .environment import configure_case, load_environment
from .events import apply_event
from .metrics import bounds, hv3, igd, igd_plus, nondominated, normalize
from .nsga2 import run as run_nsga2
from .proposed import run as run_proposed
from .problem import Problem
from .statistics import select_representative, summarize
from .verification import verify


def _write_csv(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader(); writer.writerows(rows)


def run_experiment(config: dict, output: str | Path):
    role = config.get("run_role", "pilot")
    if role not in ("pilot", "reference", "comparison", "ablation", "sensitivity"):
        raise ValueError("invalid run_role")
    if role in ("comparison", "ablation", "sensitivity") and not config.get("reference_front"):
        raise ValueError("formal runs require an external reference front")
    out = Path(output)
    if (out / "manifest.json").exists():
        previous = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if previous.get("algorithm_version") != "environment_model_revision_2":
            raise ValueError("output directory contains a different algorithm version")
    out.mkdir(parents=True, exist_ok=True)
    environment_path = Path(config.get("environment", "data/air_defense_32.json"))
    case = configure_case(load_environment(environment_path), config)
    event_path = config.get("event")
    state = apply_event(case, event_path)
    catalogue, candidate_stats = generate_candidates(case, state, return_stats=True)
    problem = Problem(case, state, catalogue)
    digest = lambda data: hashlib.sha256(data).hexdigest()
    archive_text = json.dumps({k: [c.path.resources for c in rows]
                               for k, rows in catalogue.items()}, sort_keys=True)
    root = Path(__file__).resolve().parents[2]
    code_files = sorted([*root.glob("src/ssw_cg/*.py"), *root.glob("scripts/*.py"),
                         *root.glob("scripts/*.ps1"), *root.glob("configs/**/*.json"),
                         root / "pyproject.toml", root / "environment.yml"])
    identity = {"environment_hash": digest(environment_path.read_bytes()),
                "event_hash": digest(Path(event_path).read_bytes()) if event_path else digest(b"{}"),
                "config_hash": digest(json.dumps(config, sort_keys=True).encode()),
                "catalogue_hash": digest(archive_text.encode()),
                "code_hash": digest(b"".join(p.read_bytes() for p in code_files)),
                "algorithm_version": "environment_model_revision_2",
                "python_version": sys.version.split()[0],
                "dependency_versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")}}
    if config.get("reference_front"):
        identity["reference_front_hash"] = digest(Path(config["reference_front"]).read_bytes())
    old = {}
    cache = out / "runs"
    cache.mkdir(exist_ok=True)
    algorithms = config.get("algorithms", ["nsga2", "proposed"])
    ablations = {"A0": (False, False, False), "A1": (True, False, False),
                 "A2": (False, True, False), "A3": (False, False, True),
                 "A4": (True, True, True)}
    seeds = config.get("seeds", [42])
    for name in algorithms:
        if name not in ("nsga2", "proposed", *ablations):
            raise ValueError(f"unknown algorithm: {name}")
        for seed in seeds:
            key = f"{name}_{int(seed)}_{identity['config_hash'][:8]}_{identity['code_hash'][:8]}"
            target = cache / f"{key}.json"
            if target.exists():
                payload = json.loads(target.read_text(encoding="utf-8"))
                if payload["config"] != config or payload.get("identity") != identity:
                    raise ValueError(f"run {key} uses different configuration")
                fes_history = [row.get("fes") for row in payload.get("history", [])]
                if (not fes_history or fes_history[0] != int(config["population_size"]) or
                    fes_history[-1] != int(config["max_fes"]) or
                    any(a >= b for a, b in zip(fes_history, fes_history[1:])) or
                    not all("front_objectives" in row for row in payload["history"])):
                    payload = None
            else:
                payload = None
            if payload is None:
                start = process_time()
                start_wall = perf_counter()
                parameters = {"mutation_rate": float(config.get("mutation_rate", .1)),
                              "crossover_rate": float(config.get("crossover_rate", .9))}
                if name in ("nsga2", "A0"):
                    front, history = run_nsga2(problem, int(seed), int(config["population_size"]),
                                               int(config["max_fes"]), **parameters)
                else:
                    if name in ablations:
                        parameters.update(dict(zip(("hybrid", "guided", "repair"), ablations[name])))
                    front, history = run_proposed(problem, int(seed), int(config["population_size"]),
                                                  int(config["max_fes"]), **parameters)
                payload = {"config": config, "identity": identity, "algorithm": name, "seed": seed,
                           "cpu_s": process_time() - start, "wall_s": perf_counter() - start_wall,
                           "history": history,
                           "solutions": [{"chromosome": p.chromosome, "objectives": p.objectives,
                                          "cv": p.cv} for p in front]}
                target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            old[key] = payload
    solutions, convergence, summary, reports = [], [], [], {}
    for key, payload in old.items():
        name, seed = payload["algorithm"], payload["seed"]
        valid = []
        for record in payload["solutions"]:
            chrom = tuple(record["chromosome"])
            result = verify(case, state, catalogue, chrom, tuple(record["objectives"]))
            reports[f"{key}:{','.join(map(str, chrom))}"] = result
            if not result["valid"] or abs(record["cv"] - result.get("cv", float("inf"))) > 1e-8 or record["cv"] != 0:
                continue
            decoded = problem.decode(chrom)
            valid.append(tuple(record["objectives"]))
            solutions.append({"algorithm": name, "seed": seed,
                              "chromosome": json.dumps(chrom),
                              "paths": json.dumps({k: (p.resources if p else None) for k, p in decoded.paths.items()}),
                              "assignments": json.dumps(sorted(decoded.assignments)),
                              "active_links": json.dumps(sorted(decoded.active_links)),
                              "completion": json.dumps(decoded.completion),
                              "detection_probabilities": json.dumps(decoded.detection_probabilities),
                              "loads": json.dumps(decoded.loads),
                              "new_resources": json.dumps(sorted(decoded.new_resources)),
                              "new_assignments": json.dumps(sorted(decoded.new_assignments)),
                              "new_links": json.dumps(sorted(decoded.new_links)),
                              "change_counts": json.dumps(decoded.change_counts),
                              "cost_breakdown": json.dumps(decoded.cost_breakdown),
                              "F1": -record["objectives"][0], "F2": record["objectives"][1],
                              "F3": record["objectives"][2], "CV": 0, "verified": True})
        for row in payload["history"]:
            convergence.append({"algorithm": name, "seed": seed, **row})
        summary.append({"algorithm": name, "seed": seed, "fes": payload["history"][-1]["fes"],
                        "runtime_cpu_s": payload["cpu_s"], "runtime_wall_s": payload.get("wall_s"),
                        "first_feasible_fes": payload["history"][-1].get("first_feasible_fes"),
                        "first_feasible_wall_s": payload["history"][-1].get("first_feasible_wall_s"),
                        "first_recovery_fes": payload["history"][-1].get("first_recovery_fes"),
                        "first_recovery_wall_s": payload["history"][-1].get("first_recovery_wall_s"),
                        "initial_unique_count": payload["history"][0].get("initial_unique_count"),
                        "initial_duplicate_count": payload["history"][0].get("initial_duplicate_count"),
                        "initial_unique_ratio": payload["history"][0].get("initial_unique_ratio"),
                        "pareto_solution_count": len(nondominated(valid)),
                        "unique_chromosome_count": len({tuple(r["chromosome"]) for r in payload["solutions"]}),
                        "unique_objective_count": len({tuple(r["objectives"]) for r in payload["solutions"]}),
                        "final_population_feasible_ratio": payload["history"][-1]["feasible_rate"],
                        "has_feasible_solution": bool(valid),
                        "recovery_success": bool(payload["history"][-1].get("first_recovery_fes")) if state.affected_tasks else None})
    points = [(-r["F1"], r["F2"], r["F3"]) for r in solutions]
    external_reference = config.get("reference_front")
    if external_reference:
        with Path(external_reference).open(encoding="utf-8") as file:
            reference_points = [tuple(float(row[k]) for k in ("f0", "f1", "f2"))
                                for row in csv.DictReader(file)]
        if not reference_points:
            raise ValueError("reference front is empty")
        reference_source = "independent empirical archive"
        metadata_path = Path(config.get("reference_metadata", Path(external_reference).with_name("reference_metadata.json")))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("environment_hash") != identity["environment_hash"] or metadata.get("event_hash") != identity["event_hash"]:
            raise ValueError("reference metadata does not match environment or event")
        if metadata.get("reference_front_hash") != digest(Path(external_reference).read_bytes()):
            raise ValueError("reference front hash mismatch")
        if set(metadata.get("seeds", [])) & set(seeds):
            raise ValueError("reference and formal seeds overlap")
        for setting in ("weight_mode", "link_cost_log_coefficient", "activation_duration_s",
                        "task_bind_duration_s", "link_adjustment_duration_s"):
            if metadata.get("case_settings", {}).get(setting) != config.get(setting):
                raise ValueError(f"reference metadata does not match {setting}")
    else:
        reference_points = nondominated(points)
        reference_source = "pooled evaluated solutions (pilot only)"
    if not reference_points:
        raise ValueError("reference front is empty")
    if reference_points:
        limits = tuple(tuple(pair) for pair in metadata["normalization_bounds"]) if external_reference else bounds(reference_points)
        reference = normalize(reference_points, limits)
        for row in summary:
            subset = [(-r["F1"], r["F2"], r["F3"]) for r in solutions
                      if r["algorithm"] == row["algorithm"] and r["seed"] == row["seed"]]
            norm = normalize(subset, limits)
            row["hv_outside_reference_count"] = sum(any(x >= 1.1 for x in p) for p in norm)
            row["HV"] = hv3(norm)
            row["IGD"] = igd(norm, reference)
            row["IGD_plus"] = igd_plus(norm, reference)
        for row in convergence:
            subset = normalize(row.pop("front_objectives", []), limits)
            row["hv_outside_reference_count"] = sum(any(x >= 1.1 for x in p) for p in subset)
            row["HV"] = hv3(subset)
            row["IGD"] = igd(subset, reference)
            row["IGD_plus"] = igd_plus(subset, reference)
    else:
        for row in convergence:
            row.pop("front_objectives", None)
            row["HV"] = 0.0
            row["IGD"] = float("inf")
            row["IGD_plus"] = float("inf")
    representatives = []
    if reference_points:
        for row in summary:
            matching = [r for r in solutions if r["algorithm"] == row["algorithm"] and r["seed"] == row["seed"]]
            if not matching:
                continue
            selected = select_representative(matching, problem)
            decoded = problem.decode(tuple(json.loads(selected["chromosome"])))
            changed = decoded.change_counts
            operations = (changed["new_resources"] * case.assumptions["activation_duration_s"] +
                          changed["new_assignments"] * case.assumptions["task_bind_duration_s"] +
                          changed["new_links"] * case.assumptions["link_adjustment_duration_s"])
            restored = sum(t.weight for t in case.tasks if t.task_id in state.affected_tasks and
                           decoded.completion[t.task_id])
            denominator = len(state.baseline_assignments) + len(state.baseline_active_links)
            representatives.append({"algorithm": row["algorithm"], "seed": row["seed"],
                 "representative_status": "selected",
                 "chromosome": selected["chromosome"], "F1": selected["F1"], "F2": selected["F2"],
                 "F3": selected["F3"], "task_completion_rate": sum(decoded.completion.values()) / len(case.tasks),
                 "mean_detection_probability": (sum(p for p in decoded.detection_probabilities.values() if p is not None) /
                      sum(p is not None for p in decoded.detection_probabilities.values())
                      if any(p is not None for p in decoded.detection_probabilities.values()) else ""),
                 "min_detection_probability": min((p for p in decoded.detection_probabilities.values() if p is not None), default=""),
                 "affected_recovery_rate": (sum(decoded.completion[k] for k in state.affected_tasks) /
                                            len(state.affected_tasks) if state.affected_tasks else ""),
                 "affected_weighted_recovery_rate": (
                     sum(t.weight * decoded.completion[t.task_id] for t in case.tasks
                         if t.task_id in state.affected_tasks) /
                     sum(t.weight for t in case.tasks if t.task_id in state.affected_tasks)
                     if state.affected_tasks else ""),
                 "change_rate": (changed["new_assignments"] + changed["removed_assignments"] +
                                 changed["new_links"]) / denominator if denominator else 0.0,
                 "configuration_addition_time_s": operations,
                 "weighted_recovery_per_config_second": restored / operations if operations and state.affected_tasks else "",
                 "max_utilization": max((load / case.nodes[v].capacity for v, load in decoded.loads.items()),
                                         default=0), **decoded.cost_breakdown})
        for row in summary:
            if not any(r["algorithm"] == row["algorithm"] and r["seed"] == row["seed"] for r in representatives):
                representatives.append({"algorithm": row["algorithm"], "seed": row["seed"], "chromosome": "", "representative_status": "none"})
    descriptive, statistical_tests = summarize(summary)
    _write_csv(out / "run_summary.csv", summary)
    _write_csv(out / "reference_front.csv", [{"f0": p[0], "f1": p[1], "f2": p[2]}
                                              for p in reference_points])
    if role == "reference":
        ref_path = out / "reference_front.csv"
        (out / "reference_metadata.json").write_text(json.dumps({**identity,
            "reference_front_hash": digest(ref_path.read_bytes()), "seeds": seeds,
            "case_settings": {k: config.get(k) for k in ("weight_mode", "link_cost_log_coefficient",
                "activation_duration_s", "task_bind_duration_s", "link_adjustment_duration_s")},
            "max_fes": config["max_fes"], "objective_definition": "min(-B,C,T)",
            "normalization_bounds": limits, "hv_reference_point": [1.1, 1.1, 1.1],
            "reference_front_count": len(reference_points),
            "generated_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    _write_csv(out / "pareto_solutions.csv.gz", solutions)
    _write_csv(out / "convergence.csv.gz", convergence)
    _write_csv(out / "solution_metrics.csv", representatives)
    _write_csv(out / "statistics_summary.csv", descriptive)
    _write_csv(out / "statistical_tests.csv", statistical_tests)
    _write_csv(out / "candidate_path_stats.csv", [{"task": k, **v} for k, v in candidate_stats.items()])
    (out / "candidate_catalogue.json").write_text(archive_text, encoding="utf-8")
    (out / "verification_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"environment": case.environment_id,
        "event": event_path, **identity, "runs": list(old),
        "reference_front": reference_source,
        "normalization_bounds": limits if reference_points else None,
        "reference_front_hash": digest(Path(external_reference).read_bytes()) if external_reference else None,
        "run_role": role}, indent=2), encoding="utf-8")
    return summary


def run_suite(config: dict, output: str | Path):
    if "variants" in config:
        return {name: run_experiment({**config, **settings, "variants": None,
                                     "reference_front": (config.get("reference_fronts", {}).get(name)
                                         if config.get("run_role") != "reference" else None)},
                                     Path(output) / name)
                for name, settings in config["variants"].items()}
    if "scenarios" not in config:
        return run_experiment(config, output)
    return {scenario: run_experiment({**config, "event": event, "scenarios": None,
                                     "reference_front": config.get("reference_fronts", {}).get(scenario)},
                                     Path(output) / scenario)
            for scenario, event in config["scenarios"].items()}
