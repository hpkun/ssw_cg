"""Reproducible neutral benchmark smoke, pilot, and formal runs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys

from .benchmark_models import (BenchmarkCandidate, BenchmarkMember, evaluate_benchmark,
                               make_benchmark_instance)
from .config import ROOT
from .mosa_benchmark import run_mosa
from .nsga2_benchmark import run_nsga2
from .pareto_benchmark import verify_front

DEFAULT_EXPERIMENT_CONFIG = ROOT / "configs/benchmark_experiment_iteration_v1.json"
OUTPUT_ROOT = ROOT / "outputs/benchmark_iteration_experiments"
RUN_FIELDS = ("instance_id", "algorithm", "search_seed", "iteration", "front_size", "feasible_rate",
              "verification_passed", "objective_min", "objective_max",
              "initial_feasible", "final_population_feasible", "front_source",
              "parameters_json", "status")
SOURCE_NAMES = ("benchmark_models.py", "pareto_benchmark.py", "mosa_benchmark.py",
                "nsga2_benchmark.py", "experiment_benchmark.py", "analyze_benchmark.py")


def load_experiment_config(path: Path = DEFAULT_EXPERIMENT_CONFIG) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"schema_version", "instances", "pilot_instance_seeds", "pilot_iterations",
                "pilot_search_seeds", "formal_search_seeds", "formal_iterations",
                "checkpoint_count", "mosa", "nsga2"}
    if set(config) != required or config["schema_version"] != "neutral_benchmark_iteration_v1":
        raise ValueError("Neutral experiment config schema mismatch")
    specs = config["instances"]
    if (not isinstance(specs, list) or not specs or
            any(set(spec) != {"seed", "resources", "jobs"} or
                any(type(spec[key]) is not int for key in spec) or
                spec["seed"] < 0 or spec["resources"] < 2 or
                spec["jobs"] < spec["resources"] for spec in specs) or
            len({spec["seed"] for spec in specs}) != len(specs)):
        raise ValueError("Invalid neutral instance list")
    seeds = {spec["seed"] for spec in specs}
    if not set(config["pilot_instance_seeds"]).issubset(seeds):
        raise ValueError("Pilot instance seed not in frozen instance list")
    for key in ("pilot_search_seeds", "formal_search_seeds"):
        values = config[key]
        if (not isinstance(values, list) or not values or
                any(type(v) is not int or v < 1 for v in values) or
                len(set(values)) != len(values)):
            raise ValueError(f"Invalid {key}")
    if len(config["pilot_instance_seeds"]) != len(set(config["pilot_instance_seeds"])):
        raise ValueError("Duplicate pilot instance seeds")
    scale_groups = {(spec["resources"], spec["jobs"]) for spec in specs}
    if scale_groups == {(9, 18), (10, 20), (12, 24), (14, 28)}:
        if any(sum((spec["resources"], spec["jobs"]) == group for spec in specs) != 10
               for group in scale_groups):
            raise ValueError("Extended benchmark requires ten instances per scale")
    for key in ("pilot_iterations", "formal_iterations"):
        value = config[key]
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"Invalid {key}")
    if config["pilot_iterations"] is None:
        raise ValueError("Pilot iterations required")
    if (type(config["checkpoint_count"]) is not int or config["checkpoint_count"] < 1 or
            config["checkpoint_count"] > config["pilot_iterations"]):
        raise ValueError("Invalid checkpoint count")
    if set(config["mosa"]) != {"initial_temperature", "min_temperature",
                               "proposals_per_temperature", "proposals_per_iteration",
                               "archive_capacity"}:
        raise ValueError("Invalid MOSA configuration")
    if set(config["nsga2"]) != {"population_size", "crossover_probability",
                                "mutation_probability"}:
        raise ValueError("Invalid NSGA-II configuration")
    return config


def _code_sha() -> str:
    base = Path(__file__).parent
    return hashlib.sha256(b"".join((base / name).read_bytes() for name in SOURCE_NAMES)).hexdigest()


def _checkpoints(iterations: int, count: int) -> tuple[int, ...]:
    return tuple(sorted({0, *(max(1, round(iterations * index / count))
                              for index in range(1, count + 1))}))


def _plans(config: dict, mode: str) -> tuple[list[dict], list[int], list[int]]:
    if mode == "smoke":
        return config["instances"][:1], [2], [config["pilot_search_seeds"][0]]
    if mode == "pilot":
        return ([spec for spec in config["instances"]
                 if spec["seed"] in config["pilot_instance_seeds"]],
                [config["pilot_iterations"]], config["pilot_search_seeds"])
    if mode == "formal":
        if config["formal_iterations"] is None:
            raise ValueError("Formal iterations must be frozen after reviewing pilot results")
        return config["instances"], [config["formal_iterations"]], config["formal_search_seeds"]
    raise ValueError(f"Unknown experiment mode {mode}")


def _run_key(row: dict) -> tuple[str, str, int, int]:
    return (row["instance_id"], row["algorithm"], int(row["search_seed"]),
            int(row["iteration_limit"] if "iteration_limit" in row else row["iteration"]))


def _read_jsonl_for_resume(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            _run_key(record)
        except (ValueError, KeyError, TypeError):
            continue  # A torn final line cannot be part of a complete run.
        records.append(record)
    return records


def _replace_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    temporary.replace(path)


def _reconcile_resume(folder: Path, specs: list[dict], limits: list[int],
                      seeds: list[int], checkpoint_count: int) -> set[tuple[str, str, int, int]]:
    """Keep only complete, independently rechecked runs across all three data files."""
    instances = {make_benchmark_instance(s["seed"], s["resources"], s["jobs"]).instance_id:
                 make_benchmark_instance(s["seed"], s["resources"], s["jobs"]) for s in specs}
    expected = {(instance_id, algorithm, seed, limit) for instance_id in instances
                for algorithm in ("MOSA", "NSGA-II") for seed in seeds for limit in limits}
    summary_path = folder / "run_summary.csv"
    summaries = []
    if summary_path.exists():
        with summary_path.open(encoding="utf-8-sig", newline="") as stream:
            summaries = list(csv.DictReader(stream))
    final_path = folder / "final_fronts.jsonl"
    progress_path = folder / "progress_fronts.jsonl"
    fronts = _read_jsonl_for_resume(final_path)
    progress = _read_jsonl_for_resume(progress_path)
    grouped = [{}, {}, {}]
    for source, target in zip((summaries, fronts, progress), grouped):
        for row in source:
            try:
                key = _run_key(row)
            except (ValueError, KeyError, TypeError):
                continue
            target.setdefault(key, []).append(row)
    complete = set()
    for key in expected:
        summary_rows = grouped[0].get(key, [])
        front_rows = grouped[1].get(key, [])
        points = grouped[2].get(key, [])
        if len(summary_rows) != 1 or summary_rows[0].get("status") != "passed":
            continue
        try:
            summary = summary_rows[0]
            if (len(front_rows) != int(summary["front_size"]) or not front_rows or
                    len(front_rows) != int(summary["verification_passed"])):
                continue
            instance = instances[key[0]]
            members = []
            for row in front_rows:
                candidate = BenchmarkCandidate(tuple(row["canonical_decision"]))
                evaluation = evaluate_benchmark(instance, candidate)
                if (row["candidate_id"] != candidate.candidate_id or
                        tuple(row["objective_vector"]) != evaluation.objective_vector or
                        row["feasible"] is not True):
                    raise ValueError("Saved final member differs from independent evaluation")
                members.append(BenchmarkMember(candidate, evaluation))
            if verify_front(instance, members) != len(members):
                continue
            marks = _checkpoints(key[3], min(key[3], checkpoint_count))
            if len(points) != len(marks) or {int(row["iteration"]) for row in points} != set(marks):
                continue
            last = next(row["front"] for row in points if int(row["iteration"]) == key[3])
            if sorted(map(tuple, last)) != sorted(member.evaluation.objective_vector
                                                  for member in members):
                continue
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        complete.add(key)
    temporary = summary_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(row for row in summaries if _safe_completed_key(row, complete))
    temporary.replace(summary_path)
    _replace_jsonl(final_path, [row for row in fronts if _safe_completed_key(row, complete)])
    _replace_jsonl(progress_path, [row for row in progress if _safe_completed_key(row, complete)])
    print(f"resume: verified={len(complete)} rerun={len(expected) - len(complete)}", flush=True)
    return complete


def _safe_completed_key(row: dict, complete: set) -> bool:
    try:
        return _run_key(row) in complete
    except (ValueError, KeyError, TypeError):
        return False


def run_experiment(mode: str, config: dict, *, root: Path = OUTPUT_ROOT,
                   resume: Path | None = None) -> Path:
    specs, budgets, seeds = _plans(config, mode)
    if resume is None:
        folder = root / mode / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=False)
    else:
        folder = Path(resume)
        if not folder.is_dir():
            raise ValueError("Resume directory does not exist")
    snapshot = {"mode": mode, "config": config, "python": sys.version.split()[0],
                "platform": platform.platform(), "source_sha256": _code_sha(),
                "dependencies": {name: importlib.metadata.version(name)
                                 for name in ("numpy", "scipy", "matplotlib")},
                "instance_specs": specs, "iteration_limits": budgets, "search_seeds": seeds}
    snapshot_path = folder / "run_config.json"
    if snapshot_path.exists():
        old = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if old != snapshot:
            raise ValueError("Resume config or source version differs from original run")
    else:
        snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    summary_path = folder / "run_summary.csv"
    existing = (_reconcile_resume(folder, specs, budgets, seeds, config["checkpoint_count"])
                if resume is not None else set())
    failures = []
    with (summary_path.open("a", encoding="utf-8", newline="") as summaries,
          (folder / "final_fronts.jsonl").open("a", encoding="utf-8") as fronts,
          (folder / "progress_fronts.jsonl").open("a", encoding="utf-8") as progress):
        writer = csv.DictWriter(summaries, fieldnames=RUN_FIELDS)
        if summary_path.stat().st_size == 0:
            writer.writeheader()
        for spec in specs:
            instance = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
            for iterations in budgets:
                for seed in seeds:
                    for name, algorithm, parameters in (
                        ("MOSA", run_mosa, config["mosa"]),
                        ("NSGA-II", run_nsga2, config["nsga2"])):
                        key = (instance.instance_id, name, seed, iterations)
                        if key in existing:
                            continue
                        try:
                            result = algorithm(instance, iterations, seed, **parameters,
                                               checkpoints=_checkpoints(iterations, min(
                                                   iterations, config["checkpoint_count"])))
                            if result.verification_passed != len(result.final_front):
                                raise ValueError("Final front verification count differs")
                            writer.writerow({
                                "instance_id": instance.instance_id, "algorithm": name,
                                "search_seed": seed, "iteration": result.iterations,
                                "front_size": len(result.final_front),
                                "feasible_rate": result.feasible_candidates / result.search_candidates,
                                "verification_passed": result.verification_passed,
                                "objective_min": json.dumps(result.feasible_objective_min),
                                "objective_max": json.dumps(result.feasible_objective_max),
                                "initial_feasible": result.parameters.get("initial_feasible", ""),
                                "final_population_feasible": result.parameters.get(
                                    "final_population_feasible", ""),
                                "front_source": result.parameters.get(
                                    "final_front_source", "historical_pareto_archive"),
                                "parameters_json": json.dumps(result.parameters, sort_keys=True),
                                "status": "passed"})
                            for member in result.final_front:
                                fronts.write(json.dumps({
                                    "instance_id": instance.instance_id, "algorithm": name,
                                    "search_seed": seed, "iteration": iterations,
                                    "candidate_id": member.candidate.candidate_id,
                                    "objective_vector": member.evaluation.objective_vector,
                                    "canonical_decision": member.candidate.canonical_decision,
                                    "feasible": member.evaluation.feasible}) + "\n")
                            for point in result.trace:
                                progress.write(json.dumps({
                                    "instance_id": instance.instance_id, "algorithm": name,
                                    "search_seed": seed, "iteration_limit": iterations,
                                    "iteration": point["iteration"],
                                    "front": point["front"]}) + "\n")
                            print(f"{mode}: {instance.instance_id} {name} seed={seed} "
                                  f"iteration={iterations} front={len(result.final_front)}", flush=True)
                        except Exception as error:
                            failures.append({"instance_id": instance.instance_id,
                                             "algorithm": name, "search_seed": seed,
                                             "iteration": iterations,
                                             "error_type": type(error).__name__,
                                             "reason": str(error)})
                            print(f"FAILED {key}: {error}", flush=True)
                        summaries.flush()
                        fronts.flush()
                        progress.flush()
    if failures:
        with (folder / "failures.jsonl").open("a", encoding="utf-8") as stream:
            for failure in failures:
                stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
        raise RuntimeError(f"{len(failures)} benchmark runs failed; see {folder / 'failures.jsonl'}")
    print(f"Experiment output: {folder}", flush=True)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "formal"))
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run_experiment(args.mode, load_experiment_config(args.config), resume=args.resume)


if __name__ == "__main__":
    main()
