"""唯一默认配置及其输入检查。"""
from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/default.json"


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def config_hash(config: dict) -> str:
    return hashlib.sha256(canonical_json(config)).hexdigest()


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("配置必须是 JSON 对象")
    try:
        required = {"schema_version", "model_version", "preset", "counts", "seeds",
                    "max_attempts_per_seed", "feasibility_restarts", "relation", "ranges", "mu"}
        if set(config) != required:
            raise ValueError(f"配置顶层字段错误：缺少 {sorted(required - set(config))}；"
                             f"未知 {sorted(set(config) - required)}")
        if config["schema_version"] != "synthetic_case_v1" or config["model_version"] != "construction_v1":
            raise ValueError("schema_version 或 model_version 不受支持")
        if config["preset"] != "base":
            raise ValueError("当前仅支持 base 预设")
        if config["counts"] != {"S": 10, "D": 4, "A": 12, "T": 20}:
            raise ValueError("counts 必须为 S=10、D=4、A=12、T=20")
        seeds = config["seeds"]
        if (not isinstance(seeds, list) or len(seeds) != 10 or
                any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != 10):
            raise ValueError("seeds 必须是十个互不相同的非负整数")
        for key in ("max_attempts_per_seed", "feasibility_restarts"):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(f"{key} 必须是正整数")
        relation = config["relation"]
        if set(relation) != {"sensor_command_degree", "attacker_command_degree"}:
            raise ValueError("relation 字段不完整或包含未知参数")
        if (type(relation["sensor_command_degree"]) is not int or
                not 1 <= relation["sensor_command_degree"] <= 4):
            raise ValueError("relation.sensor_command_degree 必须在 1..4")
        if (type(relation["attacker_command_degree"]) is not int or
                not 1 <= relation["attacker_command_degree"] <= 4):
            raise ValueError("relation.attacker_command_degree 必须在 1..4")
        expected = {"probability": (0.8, 0.9), "target_value": (600, 800),
                    "damage_threshold": (0.4, 0.6), "call_cost": (100, 800),
                    "capacity": (2, 10), "exposure_risk": (0, 1)}
        if set(config["ranges"]) != set(expected):
            raise ValueError("ranges 字段不完整或包含未知参数")
        for key, allowed in expected.items():
            pair = config["ranges"][key]
            if (not isinstance(pair, list) or len(pair) != 2 or
                    any(type(x) not in (int, float) or not isfinite(x) for x in pair) or
                    not allowed[0] <= pair[0] <= pair[1] <= allowed[1]):
                raise ValueError(f"ranges.{key} 超出模型允许范围或格式错误")
            if key == "capacity" and any(type(x) is not int for x in pair):
                raise ValueError("ranges.capacity 必须为整数端点")
        if type(config["mu"]) not in (int, float) or config["mu"] != 1:
            raise ValueError("mu 当前必须为 1")
    except (KeyError, TypeError) as error:
        raise ValueError(f"配置缺少或误写字段：{error}") from error


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config
