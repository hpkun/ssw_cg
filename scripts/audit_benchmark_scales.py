"""Read-only audit of every configured neutral benchmark instance."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from random import Random

from ssw_cg.benchmark_models import (evaluate_benchmark, make_benchmark_instance,
                                     random_feasible_candidate)
from ssw_cg.experiment_benchmark import OUTPUT_ROOT, load_experiment_config


def audit(config_path: Path, root: Path = OUTPUT_ROOT) -> Path:
    config = load_experiment_config(config_path)
    folder = root / "scale_audits" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for spec in config["instances"]:
        instance = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        stable = instance == make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        dimensions = (len(instance.resource_capacities) == len(instance.resource_costs) == spec["resources"]
                      and len(instance.service_times) == spec["jobs"]
                      and all(len(row) == spec["resources"] for row in instance.service_times))
        candidate = random_feasible_candidate(instance, Random(spec["seed"]))
        evaluation = evaluate_benchmark(instance, candidate)
        passed = stable and dimensions and evaluation.feasible and len(evaluation.objective_vector) == 3
        payload = json.dumps(instance.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        rows.append({"scale_id": f"R{spec['resources']}_J{spec['jobs']}",
                     "instance_id": instance.instance_id, "seed": spec["seed"],
                     "resources": spec["resources"], "jobs": spec["jobs"],
                     "capacity_total": sum(instance.resource_capacities),
                     "deterministic": stable, "dimensions_valid": dimensions,
                     "feasible_assignment_checked": evaluation.feasible,
                     "instance_sha256": hashlib.sha256(payload).hexdigest(),
                     "status": "passed" if passed else "failed"})
        print(f"{instance.instance_id}: {'passed' if passed else 'failed'}", flush=True)
    with (folder / "scale_audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["scale_id"], []).append(row)
    report = ["# 中性基准扩展规模实例审计", "",
              f"配置：`{config_path}`。共 {len(rows)} 个实例，"
              f"通过 {sum(row['status'] == 'passed' for row in rows)} 个。", "",
              "| 规模 | 实例数 | 通过数 | 容量总和范围 |", "| --- | ---: | ---: | ---: |"]
    for scale, entries in sorted(grouped.items()):
        capacities = [row["capacity_total"] for row in entries]
        report.append(f"| {scale} | {len(entries)} | "
                      f"{sum(row['status'] == 'passed' for row in entries)} | "
                      f"{min(capacities)}—{max(capacities)} |")
    report += ["", "每份实例检查确定性、矩阵维度、容量总量与一份独立评价的可行分配。"
               "逐实例 ID、种子和 SHA-256 见 `scale_audit.csv`。"]
    (folder / "scale_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Scale audit output: {folder}", flush=True)
    if any(row["status"] != "passed" for row in rows):
        raise RuntimeError("Scale audit failed; see report")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    audit(args.config)


if __name__ == "__main__":
    main()
