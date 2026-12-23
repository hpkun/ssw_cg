"""Report fixed-case interceptor-to-target coverage without changing the environment."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from math import dist
from pathlib import Path

from ssw_cg.environment import edge_id, load_environment

ROOT = Path(__file__).resolve().parents[1]


def analyze(source: Path) -> dict[str, list[dict]]:
    case = load_environment(source)
    raw = json.loads(source.read_text(encoding="utf-8"))
    sources = {node["id"]: node.get("parameter_sources", {}).get("range_km", {})
               for node in raw["nodes"]}
    interceptors = sorted((node for node in case.nodes.values() if node.node_type == "I"),
                          key=lambda node: node.node_id)
    targets = sorted((node for node in case.nodes.values() if node.node_type == "T"),
                     key=lambda node: node.node_id)
    by_equipment: dict[str, list[int]] = defaultdict(list)
    resource_rows = []
    for interceptor in interceptors:
        reachable = [target for target in targets
                     if edge_id("IT", interceptor.node_id, target.node_id) in case.edges]
        by_equipment[interceptor.equipment].append(len(reachable))
        resource_rows.append({
            "interceptor_id": interceptor.node_id, "equipment": interceptor.equipment,
            "range_km": interceptor.range_km, "reachable_targets": len(reachable),
            "coverage_fraction": len(reachable) / len(targets),
            "max_target_distance_km": max(
                dist(interceptor.position_km, target.position_km) for target in targets),
            "max_reachable_target_distance_km": max(
                (dist(interceptor.position_km, target.position_km) for target in reachable),
                default=""),
            "range_source_reference": sources[interceptor.node_id].get("source_reference", ""),
        })
    target_rows = [{"target_id": target.node_id,
                    "reachable_interceptors": sum(edge_id("IT", interceptor.node_id, target.node_id)
                                                  in case.edges for interceptor in interceptors)}
                   for target in targets]
    equipment_rows = [{"equipment": equipment, "interceptor_count": len(counts),
                       "mean_reachable_targets": sum(counts) / len(counts),
                       "mean_coverage_fraction": sum(counts) / (len(counts) * len(targets))}
                      for equipment, counts in sorted(by_equipment.items())]
    total = sum(row["reachable_targets"] for row in resource_rows)
    summary_rows = [{"interceptor_count": len(interceptors), "target_count": len(targets),
                     "possible_it_relations": len(interceptors) * len(targets),
                     "it_relations": total,
                     "coverage_fraction": total / (len(interceptors) * len(targets))}]
    return {"interceptors": resource_rows, "targets": target_rows,
            "equipment": equipment_rows, "summary": summary_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/air_defense_32.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/environment_revision_2/it_coverage")
    args = parser.parse_args()
    reports = analyze(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        with (args.output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(reports["summary"][0], ensure_ascii=False))


if __name__ == "__main__":
    main()
