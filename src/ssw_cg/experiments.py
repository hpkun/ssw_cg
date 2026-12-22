"""Repeatable runs, resumable by run key, with verified final exports."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from time import process_time

from .candidates import generate_candidates
from .environment import load_environment
from .events import apply_event
from .metrics import bounds, hv3, igd, nondominated, normalize
from .nsga2 import run as run_nsga2
from .problem import Problem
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
    case = load_environment()
    event_path = config.get("event")
    state = apply_event(case, event_path)
    catalogue = generate_candidates(case, state)
    problem = Problem(case, state, catalogue)
    old = {}
    cache = out / "runs"
    cache.mkdir(exist_ok=True)
    algorithms = config.get("algorithms", ["nsga2", "proposed"])
    seeds = config.get("seeds", [42])
    for name in algorithms:
        if name not in ("nsga2", "proposed"):
            raise ValueError(f"unknown algorithm: {name}")
        for seed in seeds:
            key = f"{name}_{int(seed)}"
            target = cache / f"{key}.json"
            if target.exists():
                payload = json.loads(target.read_text(encoding="utf-8"))
                if payload["config"] != config:
                    raise ValueError(f"run {key} uses different configuration")
                if not all("front_objectives" in row for row in payload["history"]):
                    payload = None
            else:
                payload = None
            if payload is None:
                start = process_time()
                front, history = run_nsga2(problem, int(seed), int(config["population_size"]),
                                           int(config["max_fes"]), guided=name == "proposed")
                payload = {"config": config, "algorithm": name, "seed": seed,
                           "cpu_s": process_time() - start, "history": history,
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
                              "F1": -record["objectives"][0], "F2": record["objectives"][1],
                              "F3": record["objectives"][2], "CV": 0, "verified": True})
        for row in payload["history"]:
            convergence.append({"algorithm": name, "seed": seed, **row})
        summary.append({"algorithm": name, "seed": seed, "fes": payload["history"][-1]["fes"],
                        "cpu_s": payload["cpu_s"], "pareto_size": len(nondominated(valid)),
                        "feasible_rate": payload["history"][-1]["feasible_rate"]})
    points = [(-r["F1"], r["F2"], r["F3"]) for r in solutions]
    if points:
        limits = bounds(points)
        reference = normalize(nondominated(points), limits)
        for row in summary:
            subset = [(-r["F1"], r["F2"], r["F3"]) for r in solutions
                      if r["algorithm"] == row["algorithm"] and r["seed"] == row["seed"]]
            norm = normalize(subset, limits)
            row["HV"] = hv3(norm)
            row["IGD"] = igd(norm, reference)
        for row in convergence:
            subset = normalize(row.pop("front_objectives", []), limits)
            row["HV"] = hv3(subset)
            row["IGD"] = igd(subset, reference)
    else:
        for row in convergence:
            row.pop("front_objectives", None)
            row["HV"] = 0.0
            row["IGD"] = float("inf")
    _write_csv(out / "run_summary.csv", summary)
    _write_csv(out / "pareto_solutions.csv.gz", solutions)
    _write_csv(out / "convergence.csv.gz", convergence)
    _write_csv(out / "candidate_path_stats.csv", [{"task": k, "count": len(v)} for k, v in catalogue.items()])
    (out / "verification_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"environment": case.environment_id,
        "event": event_path, "runs": list(old), "reference_front": "empirical pooled final verified solutions"}, indent=2), encoding="utf-8")
    return summary
