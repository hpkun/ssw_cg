"""方案约束与三目标的统一纯计算口径。"""
from __future__ import annotations

from math import prod

from .models import ConstructionSolution, SolutionEvaluation, SyntheticCase

EPS = 1e-12


def joint_probability(case: SyntheticCase, target: int, sensor: int, command: int,
                      attackers: tuple[int, ...]) -> float:
    attack = 1 - prod(1 - case.p_A[a][target] for a in attackers)
    return case.p_S[sensor][target] * case.p_D[command][target] * attack


def evaluate_solution(case: SyntheticCase, solution: ConstructionSolution) -> SolutionEvaluation:
    """Return raw objectives and feasibility; malformed encodings have no objective values."""
    resources = {kind: tuple(node for node in case.resources if node.resource_type == kind)
                 for kind in "SDA"}
    n = len(case.targets)
    violations: list[dict] = []

    def add(code: str, **details: object) -> None:
        violations.append({"code": code, **details})

    fields = (solution.sensor_by_target, solution.command_by_target, solution.attackers_by_target)
    if any(not isinstance(field, (tuple, list)) or len(field) != n for field in fields):
        add("SOLUTION_LENGTH", expected=n)
    else:
        for j, (sensor, command, attackers) in enumerate(zip(*fields)):
            if type(sensor) is not int or not 0 <= sensor < len(resources["S"]):
                add("SOLUTION_INDEX", target=j, role="S", value=sensor)
            if type(command) is not int or not 0 <= command < len(resources["D"]):
                add("SOLUTION_INDEX", target=j, role="D", value=command)
            if not isinstance(attackers, (tuple, list)) or not attackers:
                add("SOLUTION_ATTACKER_SET", target=j)
            elif (any(type(a) is not int or not 0 <= a < len(resources["A"]) for a in attackers)
                  or len(set(attackers)) != len(attackers)):
                add("SOLUTION_ATTACKER_SET", target=j)
    if violations:
        return SolutionEvaluation(False, False, tuple(violations), None, None, None, None,
                                  None, None, None, None)

    loads = {kind: [0] * len(resources[kind]) for kind in "SDA"}
    probabilities = []
    cost = 0.0
    benefit = 0.0
    for j, (sensor, command, attackers) in enumerate(zip(*fields)):
        loads["S"][sensor] += 1
        loads["D"][command] += 1
        cost += resources["S"][sensor].call_cost + resources["D"][command].call_cost
        for attacker in attackers:
            loads["A"][attacker] += 1
            cost += resources["A"][attacker].call_cost
        if case.R[sensor][command] != 1:
            add("SOLUTION_R_LINK", target=j, sensor=sensor, command=command)
        for attacker in attackers:
            if case.C[command][attacker] != 1:
                add("SOLUTION_C_LINK", target=j, command=command, attacker=attacker)
        probability = joint_probability(case, j, sensor, command, tuple(attackers))
        probabilities.append(probability)
        benefit += case.targets[j].value * probability
        if probability + EPS < case.targets[j].damage_threshold:
            add("SOLUTION_THRESHOLD", target=j, probability=probability,
                threshold=case.targets[j].damage_threshold)
    for kind in "SDA":
        for index, (load, node) in enumerate(zip(loads[kind], resources[kind])):
            if load > node.capacity:
                add("SOLUTION_CAPACITY", resource=node.resource_id, load=load, capacity=node.capacity)
    total_risk = sum(node.exposure_risk for node in case.resources)
    if total_risk <= 0:
        add("CASE_RISK_DENOMINATOR")
        return SolutionEvaluation(True, False, tuple(violations), tuple(probabilities), benefit,
                                  cost, None, None, None, None,
                                  {kind: tuple(values) for kind, values in loads.items()})
    exposure = sum(node.exposure_risk for kind in "SDA"
                   for node, load in zip(resources[kind], loads[kind]) if load > 0) / total_risk
    attack_count = sum(loads["A"])
    concentration = sum((load / attack_count) ** 2 for load in loads["A"])
    threat = exposure + case.mu * concentration
    return SolutionEvaluation(True, not violations, tuple(violations), tuple(probabilities),
                              benefit, cost, threat, exposure, concentration,
                              (-benefit, cost, threat),
                              {kind: tuple(values) for kind, values in loads.items()})
