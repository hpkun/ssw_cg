"""Independent V2 generation configuration and its strict validation."""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

from .config import ROOT, canonical_json, config_hash

DEFAULT_CONFIG_V2 = ROOT / "configs/default_v2.json"


def validate_config_v2(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("V2 配置必须是 JSON 对象")
    required = {"schema_version", "model_version", "preset", "counts", "seeds",
                "max_attempts_per_seed", "feasibility_restarts", "feasibility_node_limit",
                "max_local_candidates_per_target", "relation_generation", "ranges"}
    if set(config) != required:
        raise ValueError(f"V2 配置顶层字段不匹配：{sorted(set(config) ^ required)}")
    if (config["schema_version"] != "synthetic_case_v2" or
            config["model_version"] != "construction_v2" or config["preset"] != "base"):
        raise ValueError("V2 版本或预设不受支持")
    if config["counts"] != {"S": 10, "D": 4, "A": 12, "T": 20}:
        raise ValueError("V2 基础规模必须为 10S/4D/12A/20T")
    seeds = config["seeds"]
    if (not isinstance(seeds, list) or len(seeds) != 10 or
            any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != 10):
        raise ValueError("V2 seeds 必须是十个互不相同的非负整数")
    for key in ("max_attempts_per_seed", "feasibility_restarts", "feasibility_node_limit",
                "max_local_candidates_per_target"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if config["relation_generation"] != {"method": "uniform_binary"}:
        raise ValueError("V2 关系生成方法仅支持 uniform_binary")
    ranges = config["ranges"]
    allowed = {"capability": (0.7, 0.9), "target_value": (600, 900),
               "success_threshold": (0.4, 0.6), "call_cost": (100, 800),
               "capacity": (2, 10)}
    if not isinstance(ranges, dict) or set(ranges) != set(allowed):
        raise ValueError("V2 ranges 字段不匹配")
    for name, bounds in allowed.items():
        pair = ranges[name]
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(value) not in (int, float) or not isfinite(value) for value in pair) or
                not bounds[0] <= pair[0] <= pair[1] <= bounds[1] or
                (name == "capacity" and any(type(value) is not int for value in pair))):
            raise ValueError(f"V2 ranges.{name} 超出模型范围或格式错误")
    canonical_json(config)  # reject non-JSON values as well as NaN/Infinity


def load_config_v2(path: str | Path = DEFAULT_CONFIG_V2) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config_v2(config)
    return config


__all__ = ["DEFAULT_CONFIG_V2", "config_hash", "load_config_v2", "validate_config_v2"]
