"""Recalculate fixed-case deadlines without editing the source by default."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from math import ceil
from pathlib import Path

from ssw_cg.candidates import generate_candidates
from ssw_cg.environment import load_environment, required_edges
from ssw_cg.events import apply_event

ROOT = Path(__file__).resolve().parents[1]


def calibrate(source: Path, config_path: Path) -> list[dict]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    case = load_environment(source)
    allowance = (3 * case.assumptions["activation_duration_s"] +
                 3 * case.assumptions["task_bind_duration_s"] +
                 2 * case.assumptions["link_adjustment_duration_s"])
    if "path_configuration_allowance_s" in config and allowance != config["path_configuration_allowance_s"]:
        raise ValueError("configured path configuration allowance differs from environment assumptions")
    unlimited = replace(case, tasks=tuple(replace(t, deadline_s=float("inf")) for t in case.tasks))
    catalogue = generate_candidates(unlimited, apply_event(unlimited),
                                    exclude_baseline_duplicates=False)
    rows = []
    for task in case.tasks:
        choices = catalogue[task.task_id]
        times = sorted(c.time_s for c in choices)
        if not times:
            raise ValueError(f"no candidate paths for {task.task_id}")
        p = config["deadline_quantile_by_threat"][str(task.threat)]
        threshold = times[ceil(p * len(times)) - 1]
        edges = required_edges(task, task.initial_path)
        initial = (sum(case.nodes[node].response_time_s for node in task.initial_path) +
                   sum(case.edges[edge].delay_s for edge in edges[1:3]))
        rows.append({"task_id": task.task_id, "threat": task.threat,
                     "candidate_count": len(choices), "initial_time_s": initial,
                     "quantile": p, "quantile_time_s": threshold,
                     "path_configuration_allowance_s": allowance,
                     "deadline_s": round(max(threshold, initial + allowance), 3)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/air_defense_32.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/time_model.json")
    parser.add_argument("--csv", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = calibrate(args.source, args.config)
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    raw = json.loads(args.source.read_text(encoding="utf-8"))
    calculated = {row["task_id"]: row["deadline_s"] for row in rows}
    if args.check:
        mismatches = [r["id"] for r in raw["tasks"] if r["deadline_s"] != calculated[r["id"]]]
        if mismatches:
            print("Deadline mismatch:", ", ".join(mismatches))
            return 1
    if args.write:
        for row in raw["tasks"]:
            row["deadline_s"] = calculated[row["id"]]
            row["parameter_sources"]["deadline_s"]["source_reference"] = (
                "环境模型v2：威胁分位数与初始路径时间加单任务路径最大配置时间裕量，configs/time_model.json")
        args.source.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
