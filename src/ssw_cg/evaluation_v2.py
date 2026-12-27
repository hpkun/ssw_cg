"""The sole V2 source for path probabilities, constraints, and three objectives."""
from __future__ import annotations

from .models_v2 import ConstructionSolutionV2, SolutionEvaluationV2, SyntheticCaseV2

EPS = 1e-12


def enumerate_valid_paths(case: SyntheticCaseV2, solution: ConstructionSolutionV2,
                          target_index: int) -> tuple[tuple[int, int, int], ...]:
    return valid_paths_for_sets(case, target_index, solution.sensors_by_target[target_index],
                                solution.commands_by_target[target_index],
                                solution.attackers_by_target[target_index])


def valid_paths_for_sets(case: SyntheticCaseV2, target_index: int,
                         sensors: tuple[int, ...], commands: tuple[int, ...],
                         attackers: tuple[int, ...]) -> tuple[tuple[int, int, int], ...]:
    paths = []
    for sensor in sensors:
        if case.B_TS[target_index][sensor] != 1:
            continue
        for command in commands:
            if case.A_SD[sensor][command] != 1:
                continue
            for attacker in attackers:
                if case.A_DA[command][attacker] == 1 and case.B_AT[attacker][target_index] == 1:
                    paths.append((sensor, command, attacker))
    return tuple(paths)


def path_success_probability(case: SyntheticCaseV2, target_index: int, sensor: int,
                             command: int, attacker: int) -> float:
    return (case.capability_S[sensor][target_index] * case.capability_D[command][target_index] *
            case.capability_A[attacker][target_index])


def target_success_probability(case: SyntheticCaseV2, solution: ConstructionSolutionV2,
                               target_index: int) -> tuple[float, int]:
    return target_probability_for_sets(case, target_index,
                                       solution.sensors_by_target[target_index],
                                       solution.commands_by_target[target_index],
                                       solution.attackers_by_target[target_index])


def target_probability_for_sets(case: SyntheticCaseV2, target_index: int,
                                sensors: tuple[int, ...], commands: tuple[int, ...],
                                attackers: tuple[int, ...]) -> tuple[float, int]:
    paths = valid_paths_for_sets(case, target_index, sensors, commands, attackers)
    complement = 1.0
    for sensor, command, attacker in paths:
        complement *= 1.0 - path_success_probability(case, target_index, sensor, command, attacker)
    return 1.0 - complement, len(paths)


def evaluate_solution_v2(case: SyntheticCaseV2,
                         solution: ConstructionSolutionV2) -> SolutionEvaluationV2:
    violations: list[dict] = []
    groups = {"S": solution.sensors_by_target, "D": solution.commands_by_target,
              "A": solution.attackers_by_target}
    resources = {kind: [node for node in case.resources if node.resource_type == kind]
                 for kind in "SDA"}
    target_count = len(case.targets)
    if target_count == 0 or any(not isinstance(rows, (tuple, list)) or len(rows) != target_count
                                for rows in groups.values()):
        violations.append({"code": "SOLUTION_LENGTH", "message": "目标分配长度错误"})
    else:
        for kind, rows in groups.items():
            for target, selected in enumerate(rows):
                if not isinstance(selected, (tuple, list)) or not selected:
                    violations.append({"code": "SOLUTION_SET", "target": target,
                                       "resource_type": kind, "message": "节点集合不能为空"})
                elif (any(type(index) is not int or not 0 <= index < len(resources[kind])
                          for index in selected)):
                    violations.append({"code": "SOLUTION_INDEX", "target": target,
                                       "resource_type": kind, "message": "节点索引无效"})
                elif len(set(selected)) != len(selected):
                    violations.append({"code": "SOLUTION_SET", "target": target,
                                       "resource_type": kind, "message": "节点集合含重复索引"})
    if violations:
        return SolutionEvaluationV2(False, False, tuple(violations), None, None, None,
                                    None, None, None, None)

    loads = {kind: [0] * len(resources[kind]) for kind in "SDA"}
    probabilities = []
    path_counts = []
    benefit = cost = 0.0
    for target_index, target in enumerate(case.targets):
        for kind, selected in (("S", groups["S"][target_index]),
                               ("D", groups["D"][target_index]),
                               ("A", groups["A"][target_index])):
            for index in selected:
                loads[kind][index] += 1
                cost += resources[kind][index].call_cost
        probability, path_count = target_success_probability(case, solution, target_index)
        probabilities.append(probability)
        path_counts.append(path_count)
        benefit += target.value * probability
        if path_count == 0:
            violations.append({"code": "PATH_CLOSURE", "target": target_index,
                               "target_id": target.target_id})
        if probability + EPS < target.success_threshold:
            violations.append({"code": "PROBABILITY_THRESHOLD", "target": target_index,
                               "target_id": target.target_id, "probability": probability,
                               "threshold": target.success_threshold})
    for kind in "SDA":
        for node, load in zip(resources[kind], loads[kind]):
            if load > node.capacity:
                violations.append({"code": "CAPACITY_EXCEEDED", "resource": node.resource_id,
                                   "load": load, "capacity": node.capacity})
    total_attacker_tasks = sum(loads["A"])
    if not total_attacker_tasks:
        violations.append({"code": "SOLUTION_ATTACK_TOTAL", "message": "无打击任务"})
        return SolutionEvaluationV2(True, False, tuple(violations), tuple(probabilities),
                                    tuple(path_counts), benefit, cost, None, None,
                                    {kind: tuple(values) for kind, values in loads.items()})
    concentration = sum((load / total_attacker_tasks) ** 2 for load in loads["A"])
    return SolutionEvaluationV2(True, not violations, tuple(violations), tuple(probabilities),
                                tuple(path_counts), benefit, cost, concentration,
                                (-benefit, cost, concentration),
                                {kind: tuple(values) for kind, values in loads.items()})
