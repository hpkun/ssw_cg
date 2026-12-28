"""One deterministic V2 synthetic instance per environment seed."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .config_v2 import model_config_hash, validate_config_v2
from .models_v2 import ResourceV2, SyntheticCaseV2, TargetV2
from .validator_v2 import CheckReportV2, validate_case_v2


@dataclass(frozen=True)
class GeneratedCaseV2:
    case: SyntheticCaseV2
    check: CheckReportV2


def _draw_v2(config: dict, seed: int) -> SyntheticCaseV2:
    digest = model_config_hash(config)
    generation_version = config["generation_version"]
    rng = Random(f"v2:{generation_version}:{seed}:{digest}")
    counts, ranges = config["counts"], config["ranges"]

    def sample(name: str) -> float:
        return rng.uniform(*ranges[name])

    resources = tuple(ResourceV2(f"{kind}{number:02d}", kind,
                                 rng.randint(*ranges["capacity"]), sample("call_cost"))
                      for kind in "SDA" for number in range(1, counts[kind] + 1))
    targets = tuple(TargetV2(f"T{number:02d}", sample("target_value"),
                             sample("success_threshold"))
                    for number in range(1, counts["T"] + 1))
    capabilities = {kind: tuple(tuple(sample("capability") for _ in range(counts["T"]))
                                for _ in range(counts[kind])) for kind in "SDA"}

    def binary_matrix(rows: int, columns: int) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(rng.randrange(2) for _ in range(columns)) for _ in range(rows))

    return SyntheticCaseV2(config["schema_version"], config["model_version"],
                           generation_version,
                           f"{config['preset']}_{generation_version}_seed_{seed:04d}_{digest[:8]}",
                           seed, config["preset"], digest, resources, targets,
                           capabilities["S"], capabilities["D"], capabilities["A"],
                           binary_matrix(counts["T"], counts["S"]),
                           binary_matrix(counts["S"], counts["D"]),
                           binary_matrix(counts["D"], counts["A"]),
                           binary_matrix(counts["A"], counts["T"]))


def generate_verified_case_v2(config: dict, seed: int) -> GeneratedCaseV2:
    validate_config_v2(config)
    if type(seed) is not int or seed < 0:
        raise ValueError("V2 环境种子必须是非负整数")
    case = _draw_v2(config, seed)
    check = validate_case_v2(case, config)
    if check.layers["L3"]:
        return GeneratedCaseV2(case, check)
    details = (f"{check.errors[0]['code']}: {check.errors[0]['message']}；"
               f"候选截断={check.candidate_truncated}；搜索节点={check.search_nodes}"
               if check.errors else "无失败详情")
    raise RuntimeError(f"V2 种子 {seed} 的固定实例未获证书：{details}")
