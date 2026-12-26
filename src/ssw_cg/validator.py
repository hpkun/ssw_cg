"""分层检查实例，并用完整配置证书证明联合可行性。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from random import Random

from .config import config_hash, validate_config
from .evaluation import joint_probability, evaluate_solution
from .models import ConstructionSolution, SyntheticCase


@dataclass
class CheckReport:
    schema_valid: bool
    matrix_valid: bool
    capacity_valid: bool
    feasibility_status: str
    layers: dict[str, bool]
    errors: list[dict]
    local_candidate_counts: list[int]
    certificate: list[dict] | None
    witness_loads: dict[str, list[int]] | None

    def to_dict(self) -> dict:
        return asdict(self)


def _issue(code: str, message: str, **details: object) -> dict:
    return {"code": code, "message": message, **details}


def _number(value: object, low: float, high: float, integer: bool = False) -> bool:
    return ((type(value) is int if integer else type(value) in (int, float) and isfinite(value))
            and low <= value <= high)


def _local_choices(case: SyntheticCase, target: int) -> list[tuple[int, int, tuple[int, ...]]]:
    """One or two attackers suffice to certify feasibility under configured model ranges."""
    choices = []
    for sensor, row in enumerate(case.R):
        for command, linked in enumerate(row):
            if not linked:
                continue
            attackers = [a for a, value in enumerate(case.C[command]) if value]
            for first, attacker in enumerate(attackers):
                for selected in ((attacker,), *[(attacker, other) for other in attackers[first + 1:]]):
                    if joint_probability(case, target, sensor, command, selected) + 1e-12 >= case.targets[target].damage_threshold:
                        choices.append((sensor, command, selected))
    return choices


def validate_witness(case: SyntheticCase, certificate: list[dict]) -> tuple[list[dict], dict[str, list[int]]]:
    """L3 uses the same constraints and probabilities as every future solution evaluation."""
    try:
        solution = ConstructionSolution.from_certificate(certificate)
    except ValueError:
        return [_issue("SOLUTION_INDEX", "证书格式错误")], {}
    result = evaluate_solution(case, solution)
    return list(result.violations), ({kind: list(values) for kind, values in result.loads.items()}
                                     if result.loads is not None else {})


def _find_witness(case: SyntheticCase, choices: list[list[tuple[int, int, tuple[int, ...]]]],
                  restarts: int) -> tuple[list[dict], dict[str, list[int]]] | None:
    resources = {kind: [node for node in case.resources if node.resource_type == kind] for kind in "SDA"}
    rng = Random(f"witness:{case.seed}:{case.config_hash}")
    for _ in range(restarts):
        loads = {kind: [0] * len(resources[kind]) for kind in "SDA"}
        certificate = [None] * len(case.targets)
        order = list(range(len(case.targets)))
        rng.shuffle(order)
        order.sort(key=lambda target: len(choices[target]))
        for target in order:
            available = [(s, d, attackers) for s, d, attackers in choices[target]
                         if loads["S"][s] < resources["S"][s].capacity and
                         loads["D"][d] < resources["D"][d].capacity and
                         all(loads["A"][a] < resources["A"][a].capacity for a in attackers)]
            if not available:
                break

            def score(choice: tuple[int, int, tuple[int, ...]]) -> float:
                s, d, attackers = choice
                return (100 * len(attackers) + loads["S"][s] / resources["S"][s].capacity +
                        loads["D"][d] / resources["D"][d].capacity +
                        sum(loads["A"][a] / resources["A"][a].capacity for a in attackers) +
                        rng.random() * 2)

            sensor, command, attackers = min(available, key=score)
            certificate[target] = {"sensor": sensor, "command": command, "attackers": list(attackers)}
            loads["S"][sensor] += 1
            loads["D"][command] += 1
            for attacker in attackers:
                loads["A"][attacker] += 1
        else:
            errors, checked_loads = validate_witness(case, certificate)
            if not errors:
                return certificate, checked_loads
    return None


def validate_case(case: SyntheticCase, config: dict) -> CheckReport:
    validate_config(config)
    errors: list[dict] = []
    counts = config["counts"]
    if (case.schema_version != config["schema_version"] or
            case.model_version != config["model_version"] or
            case.config_hash != config_hash(config) or case.preset != config["preset"] or
            type(case.seed) is not int):
        errors.append(_issue("L1_SCHEMA", "实例版本、种子或配置摘要不匹配"))
    if (type(case.seed) is int and
            case.instance_id != f"{config['preset']}_seed_{case.seed:04d}_{config_hash(config)[:8]}"):
        errors.append(_issue("L1_INSTANCE_ID", "实例 ID 与种子和配置摘要不一致"))
    expected_ids = [f"{kind}{index + 1:02d}" for kind in "SDA" for index in range(counts[kind])]
    if ([node.resource_id for node in case.resources] != expected_ids or
            [node.resource_type for node in case.resources] !=
            [kind for kind in "SDA" for _ in range(counts[kind])]):
        errors.append(_issue("L1_RESOURCE_IDS", "资源标识、类别或数量错误"))
    if [target.target_id for target in case.targets] != [f"T{j + 1:02d}" for j in range(counts["T"])]:
        errors.append(_issue("L1_TARGET_IDS", "目标标识或数量错误"))
    ranges = config["ranges"]
    for node in case.resources:
        if (not _number(node.capacity, *ranges["capacity"], integer=True) or
                not _number(node.call_cost, *ranges["call_cost"]) or
                not _number(node.exposure_risk, *ranges["exposure_risk"])):
            errors.append(_issue("L1_RESOURCE_VALUE", "资源参数不在范围内或非有限数", resource=node.resource_id))
    for target in case.targets:
        if (not _number(target.value, *ranges["target_value"]) or
                not _number(target.damage_threshold, *ranges["damage_threshold"])):
            errors.append(_issue("L1_TARGET_VALUE", "目标参数不在范围内或非有限数", target=target.target_id))
    matrix_valid = True
    for name, matrix, rows, columns, bounds, binary in (
        ("p_S", case.p_S, counts["S"], counts["T"], ranges["probability"], False),
        ("p_D", case.p_D, counts["D"], counts["T"], ranges["probability"], False),
        ("p_A", case.p_A, counts["A"], counts["T"], ranges["probability"], False),
        ("R", case.R, counts["S"], counts["D"], (0, 1), True),
        ("C", case.C, counts["D"], counts["A"], (0, 1), True),
    ):
        if (len(matrix) != rows or any(len(row) != columns for row in matrix) or
                any(not _number(value, *bounds, integer=binary) for row in matrix for value in row)):
            matrix_valid = False
            errors.append(_issue("L1_MATRIX", f"{name} 的尺寸、类型或数值错误", matrix=name))
    if not _number(case.mu, 1, 1):
        errors.append(_issue("L1_MU", "mu 必须为 1"))
    if sum(node.exposure_risk for node in case.resources
           if type(node.exposure_risk) in (int, float) and isfinite(node.exposure_risk)) <= 0:
        errors.append(_issue("L1_RISK_DENOMINATOR", "所有资源的暴露风险系数之和必须大于 0"))
    if errors:
        return CheckReport(False, matrix_valid, False, "未验证", {"L1": False, "L2": False, "L3": False},
                           errors, [], None, None)

    resources = {kind: [node for node in case.resources if node.resource_type == kind] for kind in "SDA"}
    capacity_valid = all(sum(node.capacity for node in resources[kind]) >= counts["T"] for kind in "SDA")
    if not capacity_valid:
        errors.append(_issue("L2_CAPACITY_TOTAL", "资源容量总量不足以覆盖全部目标"))
    if any(not any(case.R[s][d] for s in range(counts["S"])) for d in range(counts["D"])):
        errors.append(_issue("L2_R_CONNECTIVITY", "存在没有侦察来源的指控节点"))
    if any(not any(case.C[d][a] for d in range(counts["D"])) for a in range(counts["A"])):
        errors.append(_issue("L2_C_CONNECTIVITY", "存在没有指控来源的打击节点"))
    choices = [_local_choices(case, target) for target in range(counts["T"])]
    local_counts = [len(options) for options in choices]
    if any(count == 0 for count in local_counts):
        errors.append(_issue("L2_LOCAL_CHOICE", "至少一个目标没有满足关系与门限的局部组合"))
    if errors:
        return CheckReport(True, True, capacity_valid, "未验证", {"L1": True, "L2": False, "L3": False},
                           errors, local_counts, None, None)
    witness = _find_witness(case, choices, config["feasibility_restarts"])
    if witness is None:
        errors.append(_issue("L3_WITNESS_NOT_FOUND", "限定搜索内未找到全局可行证书；不能声称实例不可行"))
        return CheckReport(True, True, True, "未验证", {"L1": True, "L2": True, "L3": False},
                           errors, local_counts, None, None)
    certificate, loads = witness
    return CheckReport(True, True, True, "已验证可行", {"L1": True, "L2": True, "L3": True},
                       [], local_counts, certificate, loads)
