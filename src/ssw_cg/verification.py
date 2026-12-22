"""Independent checks from raw case, event and selected integer genes."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

from .environment import required_edges
from .models import EventState, NetworkCase, TaskPath


def verify(case: NetworkCase, state: EventState, catalogue: dict, chromosome: tuple[int, ...],
           objectives: tuple[float, float, float] | None = None, tolerance: float = 1e-8) -> dict:
    errors = []
    if len(chromosome) != len(case.tasks):
        return {"valid": False, "errors": ["chromosome length"]}
    baseline = state.baseline_assignments
    selected, links, load, times = set(), set(state.baseline_active_links), Counter(), []
    benefit = 0.0
    for task, gene in zip(case.tasks, chromosome):
        choices = catalogue[task.task_id]
        if type(gene) is not int or gene < 0 or gene > len(choices):
            errors.append(f"{task.task_id}: gene outside catalogue")
            continue
        if gene == 0:
            continue
        choice = choices[gene - 1]
        path = choice.path if hasattr(choice, "path") else choice
        req = required_edges(task, path.resources)
        if path.task_id != task.task_id or any(k not in case.edges for k in req):
            errors.append(f"{task.task_id}: broken directed path")
            continue
        if any(v not in state.available_nodes or case.nodes[v].node_type != kind or
               case.nodes[v].capability < minimum for v, kind, minimum in
               zip(path.resources, "SDI", task.min_capability)):
            errors.append(f"{task.task_id}: resource unavailable or insufficient")
        if any(k not in state.candidate_links for k in req[1:3]):
            errors.append(f"{task.task_id}: communication relation unavailable")
        fresh = [k for k in req[1:3] if k not in state.baseline_active_links]
        elapsed = (sum(case.nodes[v].processing_time_s for v in path.resources) +
                   case.edges[req[1]].delay_s + case.edges[req[2]].delay_s +
                   len(fresh) * case.assumptions["link_adjustment_duration_s"] +
                   sum(v not in state.baseline_enabled_resources for v in path.resources) *
                   case.assumptions["activation_duration_s"] +
                   sum((v, task.task_id) not in baseline for v in path.resources) *
                   case.assumptions["task_bind_duration_s"])
        if elapsed > task.deadline_s + tolerance:
            errors.append(f"{task.task_id}: deadline exceeded")
        benefit += task.weight * __import__("math").prod(case.nodes[v].capability for v in path.resources)
        times.append((task.weight, elapsed))
        links.update(req[1:3])
        for v in path.resources:
            selected.add((v, task.task_id)); load[v] += 1
    for v, count in load.items():
        if count > case.nodes[v].capacity:
            errors.append(f"{v}: capacity exceeded")
    a = case.assumptions
    costs = {
        "assignment": (len(selected - baseline) * a["task_bind_cost"] +
                       len(baseline - selected) * a["task_unbind_cost"]),
        "link": sum(case.edges[k].change_cost for k in links - state.baseline_active_links),
        "activation": sum(case.nodes[v].activation_cost for v in set(load) - state.baseline_enabled_resources),
        "use": sum(case.nodes[v].use_cost for v, _ in selected),
    }
    values = (-benefit, sum(costs.values()),
              sum(w * t for w, t in times) / sum(w for w, _ in times)
              if times else max(t.deadline_s for t in case.tasks) + 1)
    if objectives and any(abs(x - y) > tolerance for x, y in zip(values, objectives)):
        errors.append("objective mismatch")
    changes = {"new_assignments": len(selected - baseline),
               "removed_assignments": len(baseline - selected),
               "new_links": len(links - state.baseline_active_links),
               "new_resources": len(set(load) - state.baseline_enabled_resources)}
    return {"valid": not errors, "errors": errors, "objectives": values,
            "costs": costs, "loads": dict(load), "active_links": sorted(links),
            "new_resources": sorted(set(load) - state.baseline_enabled_resources),
            "new_assignments": sorted(selected - baseline),
            "new_links": sorted(links - state.baseline_active_links),
            "change_counts": changes,
            "paths": {t.task_id: (catalogue[t.task_id][g - 1].path.resources
                       if hasattr(catalogue[t.task_id][g - 1], "path") else
                       catalogue[t.task_id][g - 1].resources) if g else None
                      for t, g in zip(case.tasks, chromosome) if type(g) is int and
                      0 <= g <= len(catalogue[t.task_id])},
            "assignments": sorted(selected),
            "completion": {t.task_id: bool(g) for t, g in zip(case.tasks, chromosome)}}


def verify_export(output: str | Path) -> dict:
    """Recheck saved Pareto rows without running an optimizer."""
    from .environment import configure_case, load_environment
    from .events import apply_event

    out = Path(output)
    config = json.loads((out / "experiment_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    env_path = Path(config.get("environment", "data/air_defense_32.json"))
    digest = lambda data: hashlib.sha256(data).hexdigest()
    expected_hashes = {"environment_hash": digest(env_path.read_bytes()),
                       "event_hash": digest(Path(config["event"]).read_bytes()) if config.get("event") else digest(b"{}"),
                       "config_hash": digest(json.dumps(config, sort_keys=True).encode()),
                       "catalogue_hash": digest((out / "candidate_catalogue.json").read_bytes()),
                       "code_hash": digest(b"".join(p.read_bytes() for p in
                                           sorted(Path(__file__).resolve().parent.glob("*.py"))))}
    metadata_errors = [f"{key} mismatch" for key, value in expected_hashes.items()
                       if manifest.get(key) != value]
    case = configure_case(load_environment(env_path), config)
    state = apply_event(case, config.get("event"))
    archive = json.loads((out / "candidate_catalogue.json").read_text(encoding="utf-8"))
    catalogue = {task_id: tuple(TaskPath(task_id, *resources) for resources in rows)
                 for task_id, rows in archive.items()}
    checked = 0
    errors = metadata_errors
    with gzip.open(out / "pareto_solutions.csv.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            checked += 1
            result = verify(case, state, catalogue, tuple(json.loads(row["chromosome"])),
                            (-float(row["F1"]), float(row["F2"]), float(row["F3"])))
            for field, expected in (("paths", result.get("paths")),
                                    ("assignments", result.get("assignments")),
                                    ("active_links", result.get("active_links")),
                                    ("completion", result.get("completion")),
                                    ("loads", result.get("loads")),
                                    ("new_resources", result.get("new_resources")),
                                    ("new_assignments", result.get("new_assignments")),
                                    ("new_links", result.get("new_links")),
                                    ("change_counts", result.get("change_counts"))):
                if field in row and json.loads(row[field]) != json.loads(json.dumps(expected)):
                    result["errors"].append(f"{field} mismatch")
            if "cost_breakdown" in row:
                exported = json.loads(row["cost_breakdown"])
                if any(abs(exported.get(k, float("inf")) - value) > 1e-8
                       for k, value in (("assignment_cost", result["costs"]["assignment"]),
                                        ("link_cost", result["costs"]["link"]),
                                        ("resource_cost", result["costs"]["activation"]),
                                        ("use_cost", result["costs"]["use"]),
                                        ("total_cost", sum(result["costs"].values())))):
                    result["errors"].append("cost_breakdown mismatch")
            result["valid"] = not result["errors"]
            if not result["valid"]:
                errors.append({"row": checked, "errors": result["errors"]})
    report = {"checked": checked, "valid": not errors, "errors": errors}
    (out / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
