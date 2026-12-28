"""Audit a predeclared seed range using the existing V2 checks; never replace data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from ssw_cg.config import canonical_json
from ssw_cg.config_v2 import load_config_v2, model_config_hash, run_config_hash
from ssw_cg.export_v2 import OUTPUT_ROOT, save_case_v2
from ssw_cg.generator_v2 import GeneratedCaseV2, _draw_v2
from ssw_cg.validator_v2 import validate_case_v2, validate_witness_v2


def audit(start: int = 1001, stop: int = 1031, wanted: int = 10,
          *, save_passing: bool = False, root: Path = OUTPUT_ROOT) -> Path:
    if start < 0 or stop <= start or wanted < 1:
        raise ValueError("Invalid predeclared seed range or selection count")
    config = load_config_v2()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = root / "benchmark_experiments_v2" / "environment_audits" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    selected: list[int] = []
    legacy = sum(1 for _ in (root / "instances_v2").glob("base_v2_seed_*/instance.json"))
    for seed in range(start, stop):
        case = _draw_v2(config, seed)
        report = validate_case_v2(case, config)
        passing = report.layers["L3"] and report.certificate is not None
        recheck = False
        destination = ""
        if passing:
            errors, loads = validate_witness_v2(case, report.certificate, report.witness_loads)
            recheck = not errors and loads == report.witness_loads
            if not recheck:
                raise RuntimeError(f"Seed {seed} produced a certificate that failed independent recheck")
            if save_passing:
                path, _ = save_case_v2(GeneratedCaseV2(case, report), config, root)
                destination = str(path.relative_to(root)).replace("\\", "/")
            selected.append(seed)
        rows.append({
            "instance_id": case.instance_id, "environment_seed": seed,
            "model_config_hash": case.model_config_hash,
            "run_config_hash": run_config_hash(config),
            "instance_sha256": hashlib.sha256(canonical_json(case.to_dict())).hexdigest(),
            "L1_status": report.layers["L1"], "L2_status": report.layers["L2"],
            "L3_status": report.layers["L3"],
            "feasibility_status": report.feasibility_status,
            "certificate_recheck": recheck, "witness_recheck": recheck,
            "candidate_truncated": report.candidate_truncated,
            "search_nodes": report.search_nodes,
            "failure_code": report.errors[0]["code"] if report.errors else "",
            "failure_reason": report.errors[0]["message"] if report.errors else "",
            "final_selection": passing and len(selected) <= wanted,
            "saved_path": destination,
        })
        print(f"seed={seed} L1={report.layers['L1']} L2={report.layers['L2']} "
              f"L3={report.layers['L3']} nodes={report.search_nodes} "
              f"selected={min(len(selected), wanted)}/{wanted}", flush=True)
        if len(selected) >= wanted:
            break
    with (folder / "candidate_audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    frozen = selected[:wanted]
    (folder / "frozen_candidates.json").write_text(json.dumps({
        "predeclared_seed_range": [start, stop], "wanted": wanted,
        "selected_seeds": frozen, "complete": len(frozen) == wanted,
        "model_config_hash": model_config_hash(config),
        "run_config_hash": run_config_hash(config),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# V2 环境候选盘点", "", f"预先声明的种子顺序：{start} 至 {stop - 1}。",
             f"旧 schema 实例数：{legacy}，仅保留原状，不纳入本次候选。",
             f"检查候选：{len(rows)}；L3 通过：{sum(r['L3_status'] for r in rows)}；"
             f"L2 失败：{sum(not r['L2_status'] for r in rows)}；"
             f"L3 未验证：{sum(r['L2_status'] and not r['L3_status'] for r in rows)}。",
             f"预选种子：{frozen}。",
             "" if len(frozen) == wanted else "未凑足十份，不能冻结实验环境。",
             "CSV 逐项记录实例哈希、分层检查、搜索节点与失败原因。"
             "所选实例只按环境检查结果确定，与后续算法表现无关。"]
    (folder / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audit output: {folder}", flush=True)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1001)
    parser.add_argument("--stop", type=int, default=1031)
    parser.add_argument("--wanted", type=int, default=10)
    parser.add_argument("--save-passing", action="store_true")
    args = parser.parse_args()
    audit(args.start, args.stop, args.wanted, save_passing=args.save_passing)


if __name__ == "__main__":
    main()
