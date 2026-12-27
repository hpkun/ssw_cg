"""One small, file-backed MOSA pre-experiment; never edits saved instances."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import ROOT
from .export import _verify_saved_files
from .models import ConstructionSolution, SyntheticCase
from .mosa import ALGORITHM_VERSION, MOSAConfig, run_mosa
from .pareto import solution_sha256

SOURCE_FILES = ("config.py", "evaluation.py", "export.py", "models.py", "mosa.py",
                "pareto.py", "preexperiment.py")
IMPLEMENTATION_VERSION = "baseline_impl_v1.2"


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_fingerprints(source_dir: Path) -> tuple[dict[str, str], str]:
    files = {name: _sha((source_dir / name).read_bytes()) for name in sorted(SOURCE_FILES)}
    bundle = _sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return files, bundle


def _runtime_environment() -> dict:
    return {"python_version": platform.python_version(), "os_name": platform.system(),
            "os_version": platform.version(), "architecture": platform.machine(),
            "runtime_dependencies": {}}  # the search and evaluator use only the standard library


def _input_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: _sha(path.read_bytes()) for name, path in paths.items()}


def _write_csv(path: Path, rows: tuple[dict, ...], fieldnames: tuple[str, ...] | None = None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_preexperiment(instance_dir: Path, config: MOSAConfig, search_seed: int,
                      output_root: Path = ROOT / "outputs/preexperiments") -> Path:
    instance_dir = instance_dir.resolve()
    output_root = output_root.resolve()
    if output_root.is_relative_to(instance_dir):
        raise ValueError("output directory must be outside the input instance directory")
    output_root.mkdir(parents=True, exist_ok=True)
    out = output_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{instance_dir.name}_seed{search_seed}"
    out.mkdir()
    paths = {"instance": instance_dir / "instance.json", "manifest": instance_dir / "manifest.json",
             "check": instance_dir / "check.json"}
    phase = "input_validation"
    known = {"instance_directory": str(instance_dir), "search_seed": search_seed}
    try:
        before = _input_hashes(paths)
        raw = paths["instance"].read_bytes()
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        if manifest.get("instance_sha256") != before["instance"]:
            raise ValueError("saved instance hash mismatch")
        _verify_saved_files(instance_dir, before["instance"])
        case = SyntheticCase.from_dict(json.loads(raw))
        check = json.loads(paths["check"].read_text(encoding="utf-8"))
        if check.get("feasibility_status") != "已验证可行" or not check.get("certificate"):
            raise ValueError("saved instance has no verified L3 certificate")
        initial = ConstructionSolution.from_certificate(check["certificate"])
        source_hashes, source_bundle = _source_fingerprints(Path(__file__).resolve().parent)
        known.update({"instance_id": case.instance_id, "instance_sha256": before["instance"],
                      "manifest_sha256": before["manifest"], "check_sha256": before["check"],
                      "initial_solution_sha256": solution_sha256(initial),
                      "source_bundle_sha256": source_bundle})
        phase = "search_and_verification"
        result = run_mosa(case, config, search_seed, initial)
        phase = "input_integrity"
        after = _input_hashes(paths)
        if after != before:
            known["input_integrity"] = {"before": before, "after": after, "unchanged": False}
            raise ValueError("input files changed during the run")
        phase = "output"
        run_summary = {
            "instance_id": case.instance_id, "instance_sha256": before["instance"],
            "manifest_sha256": before["manifest"], "check_sha256": before["check"],
            "initial_solution_sha256": known["initial_solution_sha256"],
            "source_files_sha256": source_hashes, "source_bundle_sha256": source_bundle,
            "input_integrity": {"before": before, "after": after, "unchanged": True},
            "environment_seed": case.seed,
            "model_version": case.model_version, "algorithm": "mosa_baseline",
            "algorithm_version": ALGORITHM_VERSION,
            "implementation_version": IMPLEMENTATION_VERSION,
            "runtime_environment": _runtime_environment(), "search_seed": search_seed,
            "status": result.status, "evaluations": result.evaluations,
            "verification_evaluations": result.verification_evaluations,
            "elapsed_seconds": result.elapsed_seconds, "archive_size": len(result.archive),
            "search_elapsed_seconds": result.search_elapsed_seconds,
            "verification_elapsed_seconds": result.verification_elapsed_seconds,
            "total_elapsed_seconds": result.total_elapsed_seconds,
            "counts": result.counts, "config": asdict(config)}
        _write_json(out / "archive.json", [{"solution": asdict(member.solution),
                                              "f1": member.evaluation.strike_benefit,
                                              "f2": member.evaluation.resource_cost,
                                              "f3": member.evaluation.damage_threat,
                                              "minimization_vector": member.vector}
                                             for member in result.archive])
        _write_csv(out / "trace.csv", result.trace)
        _write_csv(out / "archive_progress.csv", result.archive_progress)
        proposal_fields = ("evaluations", "target_index", "target_id", "resource_type",
                           "operation", "before_resource_id", "after_resource_id", "feasible",
                           "candidate_category", "violation_codes", "archive_outcome")
        proposal_rows = tuple({**row,
                               "before_resource_id": json.dumps(row["before_resource_id"], ensure_ascii=False)
                               if isinstance(row["before_resource_id"], list) else row["before_resource_id"],
                               "after_resource_id": json.dumps(row["after_resource_id"], ensure_ascii=False)
                               if isinstance(row["after_resource_id"], list) else row["after_resource_id"],
                               "violation_codes": json.dumps(row["violation_codes"], ensure_ascii=False)}
                              for row in result.proposal_trace)
        _write_csv(out / "proposal_trace.csv", proposal_rows, proposal_fields)
        violation_fields = ("evaluations", "code", "target_id", "sensor_id", "command_id",
                            "attacker_id", "resource_id", "load", "capacity", "probability",
                            "threshold", "raw_details")
        violation_rows = tuple({**row, "raw_details": json.dumps(row["raw_details"],
                                                              ensure_ascii=False, sort_keys=True)}
                               for row in result.violation_details)
        _write_csv(out / "violation_details.csv", violation_rows, violation_fields)
        rejection_fields = ("evaluations", "solution_sha256", "outcome",
                            "archive_size_before", "archive_size_after")
        _write_csv(out / "archive_rejections.csv", result.archive_rejections, rejection_fields)
        _write_json(out / "verification.json", result.verification)
        if result.status == "verification_failed":
            phase = "archive_verification"
            raise RuntimeError("final archive verification failed")
        (out / "summary.txt").write_text(
            f"基础档案式 MOSA 预实验\n实例：{case.instance_id}\n"
            f"环境种子：{case.seed}；搜索种子：{search_seed}\n"
            f"评价次数：{result.evaluations}/{config.max_evaluations}\n"
            f"最终档案：{len(result.archive)}；独立复核：通过\n"
            "本结果仅用于算法连通性诊断，不是正式性能结论。\n", encoding="utf-8")
        _write_json(out / "run_summary.json", run_summary)
    except Exception as error:
        _write_json(out / "failure.json", {"status": "integrity_failed" if phase ==
                     "input_integrity" else "failed", "phase": phase,
                     "reason": str(error), **known})
        raise
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="基础档案式 MOSA 小预算预实验")
    parser.add_argument("--instance", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--evaluations", type=int, default=200)
    args = parser.parse_args()
    instance = args.instance
    if instance is None:
        choices = sorted((ROOT / "outputs/instances").glob("*/instance.json"))
        if not choices:
            parser.error("no saved instances; generate one with the menu first")
        if len(choices) > 1:
            parser.error("multiple saved instances; specify one with --instance")
        instance = choices[0].parent
    print(run_preexperiment(instance, MOSAConfig(max_evaluations=args.evaluations), args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
