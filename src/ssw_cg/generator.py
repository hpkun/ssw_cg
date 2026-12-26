"""按配置和环境种子抽样；不写磁盘，也不运行优化算法。"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .config import config_hash, validate_config
from .models import Resource, SyntheticCase, Target
from .validator import CheckReport, validate_case


@dataclass(frozen=True)
class GeneratedCase:
    case: SyntheticCase
    check: CheckReport
    retry_count: int


def _draw(config: dict, seed: int, attempt: int) -> SyntheticCase:
    digest = config_hash(config)
    rng = Random(f"{seed}:{attempt}:{digest}")
    counts, ranges = config["counts"], config["ranges"]

    def sample(name: str) -> float:
        return rng.uniform(*ranges[name])

    resources = []
    for kind in "SDA":
        for number in range(1, counts[kind] + 1):
            resources.append(Resource(f"{kind}{number:02d}", kind,
                                      rng.randint(*ranges["capacity"]),
                                      sample("call_cost"), sample("exposure_risk")))
    targets = tuple(Target(f"T{number:02d}", sample("target_value"),
                           sample("damage_threshold")) for number in range(1, counts["T"] + 1))
    probabilities = {kind: tuple(tuple(sample("probability") for _ in range(counts["T"]))
                                 for _ in range(counts[kind])) for kind in "SDA"}
    r = [[0] * counts["D"] for _ in range(counts["S"])]
    for sensor in range(counts["S"]):
        for command in rng.sample(range(counts["D"]), config["relation"]["sensor_command_degree"]):
            r[sensor][command] = 1
    c = [[0] * counts["A"] for _ in range(counts["D"])]
    for attacker in range(counts["A"]):
        for command in rng.sample(range(counts["D"]), config["relation"]["attacker_command_degree"]):
            c[command][attacker] = 1
    return SyntheticCase(config["schema_version"], config["model_version"],
                         f"{config['preset']}_seed_{seed:04d}_{digest[:8]}", seed,
                         config["preset"], digest, tuple(resources), targets,
                         probabilities["S"], probabilities["D"], probabilities["A"],
                         tuple(tuple(row) for row in r), tuple(tuple(row) for row in c), config["mu"])


def generate_verified_case(config: dict, seed: int) -> GeneratedCase:
    validate_config(config)
    if type(seed) is not int or seed < 0:
        raise ValueError("环境种子必须是非负整数")
    last: CheckReport | None = None
    for attempt in range(config["max_attempts_per_seed"]):
        case = _draw(config, seed, attempt)
        check = validate_case(case, config)
        if check.feasibility_status == "已验证可行":
            return GeneratedCase(case, check, attempt)
        last = check
    reason = last.errors[0]["message"] if last and last.errors else "未知原因"
    raise RuntimeError(f"种子 {seed} 在 {config['max_attempts_per_seed']} 次采样后仍未验证可行：{reason}")


def generate_case(config: dict, seed: int) -> SyntheticCase:
    return generate_verified_case(config, seed).case
