"""Recheck that MOSA instrumentation preserved the saved 100-FE trajectory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "outputs/preexperiments"
OLD = BASE / "20261227_100712_048882_base_seed_1001_81c77139_seed7"
NEW = BASE / "20261227_130819_747840_base_seed_1001_81c77139_seed7"
HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    old = json.loads((OLD / "run_summary.json").read_text(encoding="utf-8"))
    new = json.loads((NEW / "run_summary.json").read_text(encoding="utf-8"))
    files = ("archive.json", "trace.csv", "archive_progress.csv", "verification.json")
    comparisons = {name: {"original_sha256": sha(OLD / name),
                          "instrumented_sha256": sha(NEW / name),
                          "byte_identical": (OLD / name).read_bytes() == (NEW / name).read_bytes()}
                   for name in files}
    count_keys = ("proposals", "structural_invalid", "model_infeasible", "same_proposals",
                  "feasible_proposals", "accepted", "archive_inserted", "archive_truncations",
                  "violations", "acceptance")
    matching_counts = {key: old["counts"][key] == new["counts"][key] for key in count_keys}
    matching_inputs = {key: old[key] == new[key] for key in
                       ("instance_sha256", "manifest_sha256", "check_sha256",
                        "initial_solution_sha256", "environment_seed", "search_seed",
                        "evaluations", "archive_size")}
    new_files = {name: {"bytes": (NEW / name).stat().st_size, "sha256": sha(NEW / name)}
                 for name in ("proposal_trace.csv", "violation_details.csv",
                              "archive_rejections.csv")}
    passed = (all(item["byte_identical"] for item in comparisons.values()) and
              all(matching_counts.values()) and all(matching_inputs.values()))
    result = {"passed": passed, "original_run": str(OLD), "instrumented_run": str(NEW),
              "files": comparisons, "matching_original_counts": matching_counts,
              "matching_inputs_and_results": matching_inputs,
              "new_diagnostic_files": new_files,
              "new_archive_outcomes": new["counts"]["archive_outcomes"]}
    (HERE / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"passed": passed, "files": {name: value["byte_identical"]
                                                    for name, value in comparisons.items()},
                      "new_archive_outcomes": result["new_archive_outcomes"]}, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
