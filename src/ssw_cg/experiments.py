"""Repeatable runs, resumable by run key, with verified final exports."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time, perf_counter

from .candidates import generate_candidates
from .environment import configure_case, load_environment
from .events import apply_event
from .metrics import bounds, hv3, igd, igd_plus, nondominated, normalize
from .nsga2 import run as run_nsga2
from .proposed import run as run_proposed
from .problem import Problem
from .statistics import summarize
from .verification import verify


def _write_csv(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def run_experiment(config: dict, output: str | Path):
    out = Path(output)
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
    code_files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    identity = {"environment_hash": digest(environment_path.read_bytes()),
                "event_hash": digest(Path(event_path).read_bytes()) if event_path else digest(b"{}"),
                "config_hash": digest(json.dumps(config, sort_keys=True).encode()),
                "catalogue_hash": digest(archive_text.encode()),
                "code_hash": digest(b"".join(p.read_bytes() for p in code_files)),
                "algorithm_version": "second_revision_1"}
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
                if not all("front_objectives" in row for row in payload["history"]):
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
            if not result["valid"] or record["cv"] != 0:
                continue
            decoded = problem.decode(chrom)
            valid.append(tuple(record["objectives"]))
            solutions.append({"algorithm": name, "seed": seed,
                              "chromosome": json.dumps(chrom),
                              "paths": json.dumps({k: (p.resources if p else None) for k, p in decoded.paths.items()}),
                              "assignments": json.dumps(sorted(decoded.assignments)),
                              "active_links": json.dumps(sorted(decoded.active_links)),
                              "completion": json.dumps(decoded.completion),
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
                        "cpu_s": payload["cpu_s"], "ATD_s": payload.get("wall_s"),
                        "first_feasible_fes": payload["history"][-1].get("first_feasible_fes"),
                        "first_feasible_wall_s": payload["history"][-1].get("first_feasible_wall_s"),
                        "pareto_size": len(nondominated(valid)),
                        "feasible_rate": payload["history"][-1]["feasible_rate"]})
    points = [(-r["F1"], r["F2"], r["F3"]) for r in solutions]
    external_reference = config.get("reference_front")
    if external_reference:
        with Path(external_reference).open(encoding="utf-8") as file:
            reference_points = [tuple(float(row[k]) for k in ("f0", "f1", "f2"))
                                for row in csv.DictReader(file)]
        if not reference_points:
            raise ValueError("reference front is empty")
        reference_source = "independent empirical archive"
    else:
        reference_points = nondominated(points)
        reference_source = "pooled evaluated solutions (pilot only)"
    if reference_points:
        limits = bounds(reference_points)
        reference = normalize(reference_points, limits)
        for row in summary:
            subset = [(-r["F1"], r["F2"], r["F3"]) for r in solutions
                      if r["algorithm"] == row["algorithm"] and r["seed"] == row["seed"]]
            norm = normalize(subset, limits)
            row["HV"] = hv3(norm)
            row["IGD"] = igd(norm, reference)
            row["IGD_plus"] = igd_plus(norm, reference)
        for row in convergence:
            subset = normalize(row.pop("front_objectives", []), limits)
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
            selected = min(matching, key=lambda r: sum(v * v for v in normalize(
                [(-r["F1"], r["F2"], r["F3"])], limits)[0]))
            decoded = problem.decode(tuple(json.loads(selected["chromosome"])))
            changed = decoded.change_counts
            operations = (changed["new_resources"] * case.assumptions["activation_duration_s"] +
                          changed["new_assignments"] * case.assumptions["task_bind_duration_s"] +
                          changed["new_links"] * case.assumptions["link_adjustment_duration_s"])
            restored = sum(t.weight for t in case.tasks if t.task_id in state.affected_tasks and
                           decoded.completion[t.task_id])
            denominator = len(state.baseline_assignments) + len(state.baseline_active_links)
            representatives.append({"algorithm": row["algorithm"], "seed": row["seed"],
                 "chromosome": selected["chromosome"], "F1": selected["F1"], "F2": selected["F2"],
                 "F3": selected["F3"], "task_completion_rate": sum(decoded.completion.values()) / len(case.tasks),
                 "affected_recovery_rate": (sum(decoded.completion[k] for k in state.affected_tasks) /
                                            len(state.affected_tasks) if state.affected_tasks else ""),
                 "change_rate": (changed["new_assignments"] + changed["removed_assignments"] +
                                 changed["new_links"]) / denominator if denominator else 0.0,
                 "operation_time_s": operations,
                 "recovery_speed": restored / operations if operations and state.affected_tasks else "",
                 "max_utilization": max((load / case.nodes[v].capacity for v, load in decoded.loads.items()),
                                         default=0), **decoded.cost_breakdown})
    descriptive, statistical_tests = summarize(summary)
    _write_csv(out / "run_summary.csv", summary)
    _write_csv(out / "reference_front.csv", [{"f0": p[0], "f1": p[1], "f2": p[2]}
                                              for p in reference_points])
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
        "normalization_bounds": limits if reference_points else None}, indent=2), encoding="utf-8")
    return summary


def run_suite(config: dict, output: str | Path):
    if "variants" in config:
        return {name: run_experiment({**config, **settings, "variants": None},
                                     Path(output) / name)
                for name, settings in config["variants"].items()}
    if "scenarios" not in config:
        return run_experiment(config, output)
    return {scenario: run_experiment({**config, "event": event, "scenarios": None,
                                     "reference_front": config.get("reference_fronts", {}).get(scenario)},
                                     Path(output) / scenario)
            for scenario, event in config["scenarios"].items()}
