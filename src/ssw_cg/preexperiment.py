"""One small, file-backed MOSA pre-experiment; never edits saved instances."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import ROOT
from .export import _verify_saved_files
from .models import ConstructionSolution, SyntheticCase
from .mosa import ALGORITHM_VERSION, MOSAConfig, run_mosa


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_preexperiment(instance_dir: Path, config: MOSAConfig, search_seed: int,
                      output_root: Path = ROOT / "outputs/preexperiments") -> Path:
    instance_path = instance_dir / "instance.json"
    check_path = instance_dir / "check.json"
    manifest_path = instance_dir / "manifest.json"
    raw = instance_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    if manifest.get("instance_sha256") != digest:
        raise ValueError("saved instance hash mismatch")
    _verify_saved_files(instance_dir, digest)
    case = SyntheticCase.from_dict(json.loads(raw))
    check = json.loads(check_path.read_text(encoding="utf-8"))
    if check.get("feasibility_status") != "已验证可行" or not check.get("certificate"):
        raise ValueError("saved instance has no verified L3 certificate")
    initial = ConstructionSolution.from_certificate(check["certificate"])
    output_root.mkdir(parents=True, exist_ok=True)
    out = output_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{case.instance_id}_seed{search_seed}"
    out.mkdir()
    try:
        result = run_mosa(case, config, search_seed, initial)
        _write_json(out / "run_summary.json", {
            "instance_id": case.instance_id, "instance_sha256": digest, "environment_seed": case.seed,
            "model_version": case.model_version, "algorithm": "mosa_baseline",
            "algorithm_version": ALGORITHM_VERSION, "search_seed": search_seed,
            "status": result.status, "evaluations": result.evaluations,
            "verification_evaluations": result.verification_evaluations,
            "elapsed_seconds": result.elapsed_seconds, "archive_size": len(result.archive),
            "counts": result.counts, "config": asdict(config)})
        _write_json(out / "archive.json", [{"solution": asdict(member.solution),
                                              "f1": member.evaluation.strike_benefit,
                                              "f2": member.evaluation.resource_cost,
                                              "f3": member.evaluation.damage_threat,
                                              "minimization_vector": member.vector}
                                             for member in result.archive])
        with (out / "trace.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(result.trace[0]))
            writer.writeheader()
            writer.writerows(result.trace)
        _write_json(out / "verification.json", result.verification)
        if result.status == "verification_failed":
            raise RuntimeError("final archive verification failed")
        (out / "summary.txt").write_text(
            f"基础档案式 MOSA 预实验\n实例：{case.instance_id}\n"
            f"环境种子：{case.seed}；搜索种子：{search_seed}\n"
            f"评价次数：{result.evaluations}/{config.max_evaluations}\n"
            f"最终档案：{len(result.archive)}；独立复核：通过\n"
            "本结果仅用于算法连通性诊断，不是正式性能结论。\n", encoding="utf-8")
    except Exception as error:
        _write_json(out / "failure.json", {"status": "FAILED", "reason": str(error)})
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
        instance = choices[0].parent
    print(run_preexperiment(instance, MOSAConfig(max_evaluations=args.evaluations), args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
