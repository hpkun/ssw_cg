"""新模型的唯一实例结构；不包含旧事件、路径或时间字段。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class Resource:
    resource_id: str
    resource_type: str
    capacity: int
    call_cost: float
    exposure_risk: float


@dataclass(frozen=True)
class Target:
    target_id: str
    value: float
    damage_threshold: float


@dataclass(frozen=True)
class SyntheticCase:
    schema_version: str
    model_version: str
    instance_id: str
    seed: int
    preset: str
    config_hash: str
    resources: tuple[Resource, ...]
    targets: tuple[Target, ...]
    p_S: tuple[tuple[float, ...], ...]
    p_D: tuple[tuple[float, ...], ...]
    p_A: tuple[tuple[float, ...], ...]
    R: tuple[tuple[int, ...], ...]
    C: tuple[tuple[int, ...], ...]
    mu: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "SyntheticCase":
        expected = {field.name for field in fields(cls)}
        if not isinstance(raw, dict) or set(raw) != expected:
            raise ValueError("实例 JSON 的字段或 schema 不兼容；旧环境不可作为新实例读取")
        values = dict(raw)
        try:
            values["resources"] = tuple(Resource(**row) for row in raw["resources"])
            values["targets"] = tuple(Target(**row) for row in raw["targets"])
            for key in ("p_S", "p_D", "p_A", "R", "C"):
                values[key] = tuple(tuple(row) for row in raw[key])
        except (TypeError, KeyError) as error:
            raise ValueError(f"实例 JSON 内部字段格式错误：{error}") from error
        return cls(**values)


@dataclass(frozen=True)
class ConstructionSolution:
    sensor_by_target: tuple[int, ...]
    command_by_target: tuple[int, ...]
    attackers_by_target: tuple[tuple[int, ...], ...]

    @classmethod
    def from_certificate(cls, certificate: list[dict]) -> "ConstructionSolution":
        try:
            return cls(tuple(row["sensor"] for row in certificate),
                       tuple(row["command"] for row in certificate),
                       tuple(tuple(row["attackers"]) for row in certificate))
        except (TypeError, KeyError) as error:
            raise ValueError("可行性证书格式错误") from error


@dataclass(frozen=True)
class SolutionEvaluation:
    structure_valid: bool
    feasible: bool
    violations: tuple[dict, ...]
    target_probabilities: tuple[float, ...] | None
    strike_benefit: float | None
    resource_cost: float | None
    damage_threat: float | None
    exposure_risk: float | None
    concentration: float | None
    minimization_vector: tuple[float, float, float] | None
    loads: dict[str, tuple[int, ...]] | None
