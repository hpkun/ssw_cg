"""由已保存实例及其检查报告生成中文概要。"""
from __future__ import annotations

from .models import SyntheticCase
from .validator import CheckReport


def summarize_case(case: SyntheticCase, check: CheckReport) -> str:
    counts = {kind: sum(node.resource_type == kind for node in case.resources) for kind in "SDA"}
    r_ones = sum(map(sum, case.R))
    c_ones = sum(map(sum, case.C))
    return (f"实例：{case.instance_id}\n"
            f"规模：侦察 {counts['S']} | 指控 {counts['D']} | 打击 {counts['A']} | 目标 {len(case.targets)}\n"
            f"关系：R={len(case.R)}×{len(case.R[0])}（{r_ones} 个 1）；"
            f"C={len(case.C)}×{len(case.C[0])}（{c_ones} 个 1）\n"
            f"检查：L1 {'通过' if check.layers['L1'] else '失败'}；"
            f"L2 {'通过' if check.layers['L2'] else '失败'}；"
            f"L3 {check.feasibility_status}\n"
            "说明：本文件为合成科研实例，不代表真实装备数据。\n"
            "明细：resources.csv、targets.csv、relation_R.csv、relation_C.csv\n")


def summarize_batch(rows: list[dict]) -> str:
    passed = sum(row["feasibility_status"] == "已验证可行" for row in rows)
    return (f"第一阶段实例批次\n生成完成：{len(rows)}/{len(rows)}\n"
            f"检查通过：{passed}/{len(rows)}\n失败：{len(rows) - passed}\n"
            "每行实例数据见 index.csv；见证证书位于各实例 check.json。\n")
