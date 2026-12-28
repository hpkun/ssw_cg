"""V2 L1/L2/L3 validation and independently rechecked full certificates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import isfinite
from random import Random

from .config_v2 import model_config_hash, validate_config_v2
from .evaluation_v2 import EPS, evaluate_solution_v2, target_probability_for_sets, valid_paths_for_sets
from .models_v2 import ConstructionSolutionV2, SyntheticCaseV2


@dataclass
class CheckReportV2:
    schema_valid: bool
    matrix_valid: bool
    capacity_valid: bool
    feasibility_status: str
    layers: dict[str, bool]
    errors: list[dict]
    potential_path_counts: list[int]
    local_candidate_counts: list[int]
    candidate_truncated: bool
    target_candidate_truncated: list[bool]
    search_nodes: int
    search_restarts: int
    certificate: list[dict] | None
    witness_loads: dict[str, list[int]] | None
    search_budget: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _issue(code: str, message: str, **details: object) -> dict:
    return {"code": code, "message": message, **details}


def _number(value: object, low: float, high: float, *, integer: bool = False) -> bool:
    return ((type(value) is int if integer else type(value) in (int, float) and isfinite(value))
            and low <= value <= high)


def _matrix_issue(name: str, matrix: object, rows: int, columns: int,
                  bounds: tuple[float, float], binary: bool) -> dict | None:
    if not isinstance(matrix, (tuple, list)) or len(matrix) != rows:
        actual = len(matrix) if isinstance(matrix, (tuple, list)) else type(matrix).__name__
        return _issue("L1_RELATION_MATRIX" if binary else "L1_CAPABILITY_MATRIX",
                      f"{name} 期望 {rows}×{columns}，实际行数 {actual}", matrix=name)
    for index, row in enumerate(matrix):
        if not isinstance(row, (tuple, list)) or len(row) != columns:
            actual = len(row) if isinstance(row, (tuple, list)) else type(row).__name__
            return _issue("L1_RELATION_MATRIX" if binary else "L1_CAPABILITY_MATRIX",
                          f"{name} 第 {index} 行期望 {columns} 列，实际 {actual}", matrix=name)
        if any(not _number(value, *bounds, integer=binary) for value in row):
            return _issue("L1_RELATION_MATRIX" if binary else "L1_CAPABILITY_MATRIX",
                          f"{name} 第 {index} 行存在非法元素", matrix=name)
    return None


def _potential_paths(case: SyntheticCaseV2, target: int) -> tuple[tuple[int, int, int], ...]:
    groups = {kind: tuple(i for i, node in enumerate(case.resources) if node.resource_type == kind)
              for kind in "SDA"}
    return valid_paths_for_sets(case, target, tuple(range(len(groups["S"]))),
                                tuple(range(len(groups["D"]))),
                                tuple(range(len(groups["A"]))))


@dataclass(frozen=True)
class _LocalCandidate:
    sensors: tuple[int, ...]
    commands: tuple[int, ...]
    attackers: tuple[int, ...]
    probability: float
    path_count: int


def _local_candidates(case: SyntheticCaseV2, target: int,
                      paths: tuple[tuple[int, int, int], ...], limit: int) -> tuple[list[_LocalCandidate], bool]:
    seen = set()
    candidates = []
    failing_pairs = []
    truncated = False

    def consider(selected_paths: tuple[tuple[int, int, int], ...]) -> bool:
        key = (tuple(sorted({path[0] for path in selected_paths})),
               tuple(sorted({path[1] for path in selected_paths})),
               tuple(sorted({path[2] for path in selected_paths})))
        if key in seen:
            return True
        seen.add(key)
        probability, path_count = target_probability_for_sets(case, target, *key)
        if probability + EPS >= case.targets[target].success_threshold:
            if len(candidates) >= limit:
                return False
            candidates.append(_LocalCandidate(*key, probability, path_count))
        elif len(selected_paths) == 2:
            failing_pairs.append(selected_paths)
        return True

    for path in paths:
        if not consider((path,)):
            truncated = True
            break
    if not truncated:
        for first, second in combinations(paths, 2):
            if not consider((first, second)):
                truncated = True
                break
    if not truncated:
        for pair in failing_pairs:
            for third in paths:
                if third not in pair and not consider((*pair, third)):
                    truncated = True
                    break
            if truncated:
                break
    candidates.sort(key=lambda item: (len(item.sensors) + len(item.commands) +
                                      len(item.attackers), -item.probability,
                                      item.sensors, item.commands, item.attackers))
    return candidates, truncated


def validate_witness_v2(case: SyntheticCaseV2, certificate: list[dict],
                        expected_loads: dict[str, list[int]] | None = None
                        ) -> tuple[list[dict], dict[str, list[int]]]:
    try:
        solution = ConstructionSolutionV2.from_certificate(certificate)
    except ValueError as error:
        return [_issue("SOLUTION_INDEX", f"证书格式错误：{error}")], {}
    evaluation = evaluate_solution_v2(case, solution)
    loads = ({kind: list(values) for kind, values in evaluation.loads.items()}
             if evaluation.loads is not None else {})
    errors = list(evaluation.violations)
    if not evaluation.feasible and not errors:
        errors.append(_issue("L3_WITNESS_INVALID", "证书未通过统一评价函数"))
    if expected_loads is not None and loads != expected_loads:
        errors.append(_issue("L3_WITNESS_LOADS", "证书负载与独立评价不一致"))
    if (evaluation.target_path_counts is not None and
            any(count < 1 for count in evaluation.target_path_counts)):
        errors.append(_issue("L3_WITNESS_PATHS", "证书存在零路径目标"))
    return errors, loads


def _find_witness(case: SyntheticCaseV2, candidates: list[list[_LocalCandidate]],
                  config: dict) -> tuple[list[dict] | None, dict[str, list[int]] | None, int, int]:
    resources = {kind: [node for node in case.resources if node.resource_type == kind]
                 for kind in "SDA"}
    limit = config["feasibility_node_limit"]
    nodes = 0
    rng = Random(f"v2_witness:{case.seed}:{case.model_config_hash}")
    target_count = len(case.targets)
    for restart in range(config["feasibility_restarts"]):
        if nodes >= limit:
            return None, None, nodes, restart
        loads = {kind: [0] * len(resources[kind]) for kind in "SDA"}
        assigned: dict[int, _LocalCandidate] = {}

        def fits(candidate: _LocalCandidate) -> bool:
            return all(loads[kind][i] < resources[kind][i].capacity
                       for kind, indices in (("S", candidate.sensors), ("D", candidate.commands),
                                             ("A", candidate.attackers)) for i in indices)

        def apply(candidate: _LocalCandidate, change: int) -> None:
            for kind, indices in (("S", candidate.sensors), ("D", candidate.commands),
                                  ("A", candidate.attackers)):
                for i in indices:
                    loads[kind][i] += change

        def search() -> bool:
            nonlocal nodes
            if len(assigned) == target_count:
                return True
            if nodes >= limit:
                return False
            choices = []
            for target in range(target_count):
                if target not in assigned:
                    available = [candidate for candidate in candidates[target] if fits(candidate)]
                    if not available:
                        return False
                    choices.append((len(available), rng.random(), target, available))
            _, _, target, available = min(choices)
            available.sort(key=lambda item: (len(item.sensors) + len(item.commands) +
                                             len(item.attackers),
                                             sum(loads[kind][i] / resources[kind][i].capacity
                                                 for kind, indices in (("S", item.sensors),
                                                                       ("D", item.commands),
                                                                       ("A", item.attackers))
                                                 for i in indices),
                                             -item.probability, rng.random()))
            for candidate in available:
                if nodes >= limit:
                    return False
                nodes += 1
                assigned[target] = candidate
                apply(candidate, 1)
                if search():
                    return True
                apply(candidate, -1)
                del assigned[target]
            return False

        if search():
            certificate = [{"target_id": case.targets[j].target_id,
                            "sensors": list(assigned[j].sensors),
                            "commands": list(assigned[j].commands),
                            "attackers": list(assigned[j].attackers)} for j in range(target_count)]
            return certificate, loads, nodes, restart + 1
    return None, None, nodes, config["feasibility_restarts"]


def validate_case_layers_v2(case: SyntheticCaseV2, config: dict) -> CheckReportV2:
    validate_config_v2(config)
    counts = config["counts"]
    errors = []
    digest = model_config_hash(config)
    if (case.schema_version != config["schema_version"] or
            case.model_version != config["model_version"] or case.preset != config["preset"] or
            case.generation_version != config["generation_version"] or
            case.model_config_hash != digest or type(case.seed) is not int or case.seed < 0):
        errors.append(_issue("L1_SCHEMA", "V2 版本、种子或配置摘要不匹配"))
    if (type(case.seed) is int and case.instance_id !=
            f"{config['preset']}_{config['generation_version']}_seed_{case.seed:04d}_{digest[:8]}"):
        errors.append(_issue("L1_INSTANCE_ID", "V2 实例 ID 与种子/配置不匹配"))
    expected_resources = [(kind, f"{kind}{i:02d}") for kind in "SDA"
                          for i in range(1, counts[kind] + 1)]
    if (not isinstance(case.resources, (tuple, list)) or
            [(item.resource_type, item.resource_id) for item in case.resources] != expected_resources):
        errors.append(_issue("L1_RESOURCE_IDS", "V2 资源数量、类别或 ID 顺序错误"))
    if (not isinstance(case.targets, (tuple, list)) or
            [item.target_id for item in case.targets] !=
            [f"T{i:02d}" for i in range(1, counts["T"] + 1)]):
        errors.append(_issue("L1_TARGET_IDS", "V2 目标数量或 ID 顺序错误"))
    ranges = config["ranges"]
    for node in case.resources:
        if (not _number(node.capacity, *ranges["capacity"], integer=True) or
                not _number(node.call_cost, *ranges["call_cost"])):
            errors.append(_issue("L1_RESOURCE_VALUE", "V2 资源参数无效", resource=node.resource_id))
    for target in case.targets:
        if (not _number(target.value, *ranges["target_value"]) or
                not _number(target.success_threshold, *ranges["success_threshold"])):
            errors.append(_issue("L1_TARGET_VALUE", "V2 目标参数无效", target=target.target_id))
    matrices = (
        ("capability_S", case.capability_S, counts["S"], counts["T"], ranges["capability"], False),
        ("capability_D", case.capability_D, counts["D"], counts["T"], ranges["capability"], False),
        ("capability_A", case.capability_A, counts["A"], counts["T"], ranges["capability"], False),
        ("B_TS", case.B_TS, counts["T"], counts["S"], (0, 1), True),
        ("A_SD", case.A_SD, counts["S"], counts["D"], (0, 1), True),
        ("A_DA", case.A_DA, counts["D"], counts["A"], (0, 1), True),
        ("B_AT", case.B_AT, counts["A"], counts["T"], (0, 1), True),
    )
    for name, matrix, rows, columns, bounds, binary in matrices:
        issue = _matrix_issue(name, matrix, rows, columns, bounds, binary)
        if issue is not None:
            errors.append(issue)
    matrix_valid = not any(item["code"] in ("L1_RELATION_MATRIX", "L1_CAPABILITY_MATRIX")
                           for item in errors)
    if errors:
        return CheckReportV2(False, matrix_valid, False, "未验证",
                             {"L1": False, "L2": False, "L3": False}, errors,
                             [], [], False, [], 0, 0, None, None)

    groups = {kind: [node for node in case.resources if node.resource_type == kind]
              for kind in "SDA"}
    capacity_valid = all(sum(node.capacity for node in groups[kind]) >= counts["T"] for kind in "SDA")
    if not capacity_valid:
        errors.append(_issue("L2_CAPACITY_TOTAL", "三类节点中至少一类总容量不足"))
    paths_by_target = [_potential_paths(case, target) for target in range(counts["T"])]
    path_counts = [len(paths) for paths in paths_by_target]
    for target, paths in enumerate(paths_by_target):
        if not paths:
            errors.append(_issue("L2_PATH_CLOSURE", "目标不存在潜在完整路径",
                                 target_id=case.targets[target].target_id))
        else:
            maximal, _ = target_probability_for_sets(case, target,
                tuple(range(counts["S"])), tuple(range(counts["D"])),
                tuple(range(counts["A"])))
            if maximal + EPS < case.targets[target].success_threshold:
                errors.append(_issue("L2_PROBABILITY_UPPER_BOUND", "目标概率上界低于门限",
                                     target_id=case.targets[target].target_id,
                                     maximum_probability=maximal))
    if errors:
        return CheckReportV2(True, True, capacity_valid, "未验证",
                             {"L1": True, "L2": False, "L3": False}, errors,
                             path_counts, [], False, [], 0, 0, None, None)

    return CheckReportV2(True, True, True, "未验证",
                         {"L1": True, "L2": True, "L3": False}, [],
                         path_counts, [], False, [], 0, 0, None, None)


def search_feasibility_certificate_v2(case: SyntheticCaseV2, run_config: dict) -> CheckReportV2:
    config = run_config
    report = validate_case_layers_v2(case, config)
    report.search_budget = {key: config[key] for key in
                            ("feasibility_restarts", "feasibility_node_limit",
                             "max_local_candidates_per_target")}
    if not report.layers["L2"]:
        return report
    paths_by_target = [_potential_paths(case, target) for target in range(len(case.targets))]
    errors = report.errors
    path_counts = report.potential_path_counts
    local = [_local_candidates(case, target, paths, config["max_local_candidates_per_target"])
             for target, paths in enumerate(paths_by_target)]
    choices = [item[0] for item in local]
    truncated = [item[1] for item in local]
    candidate_counts = [len(item) for item in choices]
    if any(not item for item in choices):
        errors.append(_issue("L3_LOCAL_CANDIDATES", "限定候选搜索内未找到局部可行方案"))
        return CheckReportV2(True, True, True, "未验证",
                             {"L1": True, "L2": True, "L3": False}, errors,
                             path_counts, candidate_counts, any(truncated), truncated,
                             0, 0, None, None, report.search_budget)
    certificate, loads, nodes, restarts = _find_witness(case, choices, config)
    if certificate is None:
        errors.append(_issue("L3_WITNESS_NOT_FOUND", "限定候选与节点预算内未找到全局证书；不能断言数学无解",
                             search_nodes=nodes, candidate_truncated=any(truncated)))
        return CheckReportV2(True, True, True, "未验证",
                             {"L1": True, "L2": True, "L3": False}, errors,
                             path_counts, candidate_counts, any(truncated), truncated,
                             nodes, restarts, None, None, report.search_budget)
    witness_errors, checked_loads = validate_witness_v2(case, certificate, loads)
    if witness_errors:
        errors.extend(witness_errors)
        return CheckReportV2(True, True, True, "未验证",
                             {"L1": True, "L2": True, "L3": False}, errors,
                             path_counts, candidate_counts, any(truncated), truncated,
                             nodes, restarts, None, None, report.search_budget)
    return CheckReportV2(True, True, True, "已验证可行",
                         {"L1": True, "L2": True, "L3": True}, [],
                         path_counts, candidate_counts, any(truncated), truncated,
                         nodes, restarts, certificate, checked_loads, report.search_budget)


def validate_case_v2(case: SyntheticCaseV2, config: dict) -> CheckReportV2:
    """Full L1/L2/L3 check; use layers or witness APIs to avoid L3 search."""
    return search_feasibility_certificate_v2(case, config)
