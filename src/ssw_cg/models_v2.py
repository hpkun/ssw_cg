"""V2 four-relation, multi-node construction data; V1 types remain untouched."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ResourceV2:
    resource_id: str
    resource_type: str
    capacity: int
    call_cost: float


@dataclass(frozen=True)
class TargetV2:
    target_id: str
    value: float
    success_threshold: float


@dataclass(frozen=True)
class SyntheticCaseV2:
    schema_version: str
    model_version: str
    generation_version: str
    instance_id: str
    seed: int
    preset: str
    model_config_hash: str
    resources: tuple[ResourceV2, ...]
    targets: tuple[TargetV2, ...]
    capability_S: tuple[tuple[float, ...], ...]
    capability_D: tuple[tuple[float, ...], ...]
    capability_A: tuple[tuple[float, ...], ...]
    B_TS: tuple[tuple[int, ...], ...]
    A_SD: tuple[tuple[int, ...], ...]
    A_DA: tuple[tuple[int, ...], ...]
    B_AT: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "SyntheticCaseV2":
        if not isinstance(raw, dict) or set(raw) != {field.name for field in fields(cls)}:
            raise ValueError("V2 实例字段或版本不匹配；V1 实例不能作为 V2 读取")
        values = dict(raw)
        try:
            for name, item_type in (("resources", ResourceV2), ("targets", TargetV2)):
                expected = {field.name for field in fields(item_type)}
                if any(not isinstance(item, dict) or set(item) != expected for item in raw[name]):
                    raise ValueError(f"V2 {name} 字段不匹配")
                values[name] = tuple(item_type(**item) for item in raw[name])
            for name in ("capability_S", "capability_D", "capability_A", "B_TS", "A_SD",
                         "A_DA", "B_AT"):
                values[name] = tuple(tuple(row) for row in raw[name])
        except (TypeError, KeyError) as error:
            raise ValueError(f"V2 实例内部字段格式错误：{error}") from error
        return cls(**values)


@dataclass(frozen=True)
class ConstructionSolutionV2:
    sensors_by_target: tuple[tuple[int, ...], ...]
    commands_by_target: tuple[tuple[int, ...], ...]
    attackers_by_target: tuple[tuple[int, ...], ...]

    @classmethod
    def from_certificate(cls, certificate: list[dict]) -> "ConstructionSolutionV2":
        if not isinstance(certificate, list):
            raise ValueError("V2 证书必须是目标行列表")
        groups = {name: [] for name in ("sensors", "commands", "attackers")}
        for index, row in enumerate(certificate):
            if (not isinstance(row, dict) or set(row) != {"target_id", *groups} or
                    row["target_id"] != f"T{index + 1:02d}"):
                raise ValueError(f"V2 证书第 {index + 1} 行的目标或字段错误")
            for name in groups:
                values = row[name]
                if (not isinstance(values, (tuple, list)) or not values or
                        any(type(value) is not int or value < 0 for value in values) or
                        len(set(values)) != len(values)):
                    raise ValueError(f"V2 证书第 {index + 1} 行的 {name} 集合无效")
                groups[name].append(tuple(sorted(values)))
        return cls(tuple(groups["sensors"]), tuple(groups["commands"]),
                   tuple(groups["attackers"]))


@dataclass(frozen=True)
class SolutionEvaluationV2:
    structure_valid: bool
    feasible: bool
    violations: tuple[dict, ...]
    target_probabilities: tuple[float, ...] | None
    target_path_counts: tuple[int, ...] | None
    strike_benefit: float | None
    resource_cost: float | None
    strike_concentration: float | None
    minimization_vector: tuple[float, float, float] | None
    loads: dict[str, tuple[int, ...]] | None
