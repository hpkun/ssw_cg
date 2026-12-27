"""Readable V2 instance and batch summaries derived from saved data."""
from __future__ import annotations

from .models_v2 import SyntheticCaseV2
from .validator_v2 import CheckReportV2


def summarize_case_v2(case: SyntheticCaseV2, check: CheckReportV2) -> str:
    counts = {kind: sum(node.resource_type == kind for node in case.resources) for kind in "SDA"}
    matrices = (("B_TS", case.B_TS), ("A_SD", case.A_SD),
                ("A_DA", case.A_DA), ("B_AT", case.B_AT))
    relations = "；".join(f"{name}={len(matrix)}×{len(matrix[0])}（{sum(map(sum, matrix))} 个 1）"
                         for name, matrix in matrices)
    capacities = "；".join(f"{kind}={sum(node.capacity for node in case.resources if node.resource_type == kind)}"
                          for kind in "SDA")
    return (f"V2 实例：{case.instance_id}\n"
            f"规模：{counts['S']}S / {counts['D']}D / {counts['A']}A / {len(case.targets)}T\n"
            f"四层关系：{relations}\n总容量：{capacities}\n"
            f"检查：L1={check.layers['L1']}；L2={check.layers['L2']}；"
            f"L3={check.layers['L3']}（{check.feasibility_status}）\n"
            f"局部候选：{check.local_candidate_counts}；截断={check.candidate_truncated}\n"
            f"L3 搜索节点：{check.search_nodes}；重启次数：{check.search_restarts}\n"
            "说明：本文件为合成科研实例，不代表真实装备数据。\n")


def summarize_batch_v2(rows: list[dict]) -> str:
    table = "\n".join(
        f"{row['seed']}：重试 {row['retry_count']}，Q最小 {row['min_potential_paths']}，"
        f"总容量 S/D/A={row['capacity_S']}/{row['capacity_D']}/{row['capacity_A']}，"
        f"局部候选 {row['local_candidates_total']}（截断={row['candidate_truncated']}），"
        f"L3 节点 {row['search_nodes']}，"
        f"证书={row['feasibility_status']}" for row in rows)
    return (f"V2 环境批次：{len(rows)} 份实例\n{table}\n"
            "详细数据见 index.csv；每份实例的证书见其 check.json。\n")
