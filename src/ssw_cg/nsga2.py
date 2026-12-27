"""Constrained NSGA-II baseline for the existing discrete construction encoding."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import inf, isfinite
from random import Random
from time import perf_counter

from .evaluation import evaluate_solution
from .models import ConstructionSolution, SolutionEvaluation, SyntheticCase
from .pareto import canonical, dominates, solution_sha256

ALGORITHM_VERSION = "nsga2_baseline_v1"


@dataclass(frozen=True)
class NSGA2Config:
    population_size: int = 20
    max_evaluations: int = 500
    crossover_probability: float = 0.9
    mutation_probability: float | None = None  # defaults to 1/(3 * target count)

    def validate(self, target_count: int) -> float:
        if type(self.population_size) is not int or self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if type(self.max_evaluations) is not int or self.max_evaluations < self.population_size:
            raise ValueError("max_evaluations must cover the initial population")
        for name in ("crossover_probability", "mutation_probability"):
            value = getattr(self, name)
            if value is not None and (type(value) not in (int, float) or
                                      not isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0,1]")
        if target_count < 1:
            raise ValueError("case must have targets")
        return (self.mutation_probability if self.mutation_probability is not None
                else 1 / (3 * target_count))


@dataclass(frozen=True)
class Individual:
    solution: ConstructionSolution
    evaluation: SolutionEvaluation
    violation: float

    @property
    def feasible(self) -> bool:
        return self.evaluation.feasible

    @property
    def vector(self) -> tuple[float, float, float]:
        return self.evaluation.minimization_vector


@dataclass(frozen=True)
class NSGA2Result:
    population: tuple[Individual, ...]
    front: tuple[Individual, ...]
    evaluations: int
    verification_evaluations: int
    search_seed: int
    counts: dict
    trace: tuple[dict, ...]
    front_progress: tuple[dict, ...]
    diagnostics: dict
    verification: dict
    search_elapsed_seconds: float
    verification_elapsed_seconds: float
    config: NSGA2Config


def violation_degree(evaluation: SolutionEvaluation) -> float:
    """Parameter-free sum of normalized violations returned by the sole evaluator."""
    if not evaluation.structure_valid:
        raise ValueError("structurally invalid individual cannot enter NSGA-II")
    total = 0.0
    for item in evaluation.violations:
        code = item["code"]
        if code in ("SOLUTION_R_LINK", "SOLUTION_C_LINK"):
            total += 1
        elif code == "SOLUTION_CAPACITY":
            total += (item["load"] - item["capacity"]) / item["capacity"]
        elif code == "SOLUTION_THRESHOLD":
            total += (item["threshold"] - item["probability"]) / item["threshold"]
        else:
            raise ValueError(f"unsupported violation code for valid case: {code}")
    return total


def constrained_dominates(left: Individual, right: Individual) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return left.violation < right.violation
    return dominates(left.vector, right.vector)


def fast_non_dominated_sort(population: list[Individual]) -> list[list[int]]:
    dominated = [[] for _ in population]
    domination_count = [0] * len(population)
    fronts = [[]]
    for p in range(len(population)):
        for q in range(p + 1, len(population)):
            if constrained_dominates(population[p], population[q]):
                dominated[p].append(q)
                domination_count[q] += 1
            elif constrained_dominates(population[q], population[p]):
                dominated[q].append(p)
                domination_count[p] += 1
    fronts[0] = [i for i, count in enumerate(domination_count) if count == 0]
    while fronts[-1]:
        following = []
        for p in fronts[-1]:
            for q in dominated[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    following.append(q)
        if following:
            fronts.append(following)
        else:
            break
    return fronts


def crowding_distance(population: list[Individual], front: list[int]) -> dict[int, float]:
    distance = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: inf for i in front}
    for axis in range(3):
        order = sorted(front, key=lambda i: (population[i].vector[axis], i))
        low = population[order[0]].vector[axis]
        high = population[order[-1]].vector[axis]
        if high <= low:
            continue
        distance[order[0]] = distance[order[-1]] = inf
        for position in range(1, len(order) - 1):
            i = order[position]
            distance[i] += (population[order[position + 1]].vector[axis] -
                            population[order[position - 1]].vector[axis]) / (high - low)
    return distance


def _ranks_and_distances(population: list[Individual]) -> tuple[list[list[int]], list[int], list[float]]:
    fronts = fast_non_dominated_sort(population)
    ranks = [0] * len(population)
    distances = [0.0] * len(population)
    for rank, front in enumerate(fronts):
        crowding = crowding_distance(population, front)
        for index in front:
            ranks[index], distances[index] = rank, crowding[index]
    return fronts, ranks, distances


def binary_tournament(population: list[Individual], ranks: list[int],
                      distances: list[float], rng: Random) -> Individual:
    a, b = rng.sample(range(len(population)), 2)
    if ranks[a] < ranks[b] or (ranks[a] == ranks[b] and distances[a] > distances[b]):
        return population[a]
    if ranks[b] < ranks[a] or (ranks[a] == ranks[b] and distances[b] > distances[a]):
        return population[b]
    return population[rng.choice((a, b))]


def environmental_select(combined: list[Individual], size: int) -> list[Individual]:
    selected = []
    for front in fast_non_dominated_sort(combined):
        if len(selected) + len(front) <= size:
            selected.extend(combined[i] for i in front)
        else:
            distance = crowding_distance(combined, front)
            selected.extend(combined[i] for i in sorted(front, key=lambda i: (-distance[i], i))
                            [:size - len(selected)])
            break
    return selected


def _resource_counts(case: SyntheticCase) -> dict[str, int]:
    return {kind: sum(node.resource_type == kind for node in case.resources) for kind in "SDA"}


def random_solution(case: SyntheticCase, rng: Random) -> ConstructionSolution:
    counts = _resource_counts(case)
    n = len(case.targets)
    return ConstructionSolution(tuple(rng.randrange(counts["S"]) for _ in range(n)),
                                tuple(rng.randrange(counts["D"]) for _ in range(n)),
                                tuple(tuple(sorted(rng.sample(range(counts["A"]),
                                                        rng.randint(1, min(2, counts["A"])))))
                                      for _ in range(n)))


def uniform_crossover(left: ConstructionSolution, right: ConstructionSolution,
                      rng: Random, probability: float) -> tuple[ConstructionSolution, ConstructionSolution]:
    if rng.random() >= probability:
        return left, right
    choices = [rng.randrange(2) for _ in left.sensor_by_target]
    parents = (left, right)
    children = []
    for reverse in (0, 1):
        children.append(ConstructionSolution(
            tuple(parents[choice ^ reverse].sensor_by_target[j] for j, choice in enumerate(choices)),
            tuple(parents[choice ^ reverse].command_by_target[j] for j, choice in enumerate(choices)),
            tuple(parents[choice ^ reverse].attackers_by_target[j] for j, choice in enumerate(choices))))
    return children[0], children[1]


def mutate(solution: ConstructionSolution, counts: dict[str, int], rng: Random,
           probability: float) -> ConstructionSolution:
    sensors = list(solution.sensor_by_target)
    commands = list(solution.command_by_target)
    attacks = [list(group) for group in solution.attackers_by_target]
    for j in range(len(sensors)):
        if rng.random() < probability and counts["S"] > 1:
            sensors[j] = rng.choice([s for s in range(counts["S"]) if s != sensors[j]])
        if rng.random() < probability and counts["D"] > 1:
            commands[j] = rng.choice([d for d in range(counts["D"]) if d != commands[j]])
        if rng.random() < probability:
            available = [a for a in range(counts["A"]) if a not in attacks[j]]
            actions = (["add"] if available else []) + (["remove"] if len(attacks[j]) > 1 else [])
            if available and attacks[j]:
                actions.append("replace")
            if actions:
                action = rng.choice(actions)
                if action == "add":
                    attacks[j].append(rng.choice(available))
                elif action == "remove":
                    attacks[j].remove(rng.choice(attacks[j]))
                else:
                    attacks[j][rng.randrange(len(attacks[j]))] = rng.choice(available)
    return ConstructionSolution(tuple(sensors), tuple(commands),
                                tuple(tuple(sorted(group)) for group in attacks))


def verify_front(case: SyntheticCase, front: tuple[Individual, ...]) -> dict:
    errors = []
    for index, individual in enumerate(front):
        fresh = evaluate_solution(case, individual.solution)
        if (not fresh.feasible or not individual.feasible or
                fresh.minimization_vector != individual.vector or
                (fresh.strike_benefit, fresh.resource_cost, fresh.damage_threat) !=
                (individual.evaluation.strike_benefit, individual.evaluation.resource_cost,
                 individual.evaluation.damage_threat)):
            errors.append({"index": index, "reason": "feasibility/objective mismatch"})
        if any(constrained_dominates(other, individual) for j, other in enumerate(front) if j != index):
            errors.append({"index": index, "reason": "dominated front member"})
    return {"checked": len(front), "passed": len(front) - len({item["index"] for item in errors}),
            "valid": not errors, "errors": errors}


def run_nsga2(case: SyntheticCase, config: NSGA2Config, search_seed: int,
              initial_solution: ConstructionSolution) -> NSGA2Result:
    mutation_probability = config.validate(len(case.targets))
    if type(search_seed) is not int:
        raise ValueError("search_seed must be an integer")
    start = perf_counter()
    rng = Random(search_seed)
    initial = canonical(initial_solution)
    resource_counts = _resource_counts(case)
    resources = {node.resource_id: {"capacity": node.capacity, "max_load": 0, "load_sum": 0,
                                    "overload_evaluations": 0} for node in case.resources}
    target_probabilities = {target.target_id: {"min": inf, "max": 0.0, "sum": 0.0, "count": 0}
                            for target in case.targets}
    objective_ranges = {name: {"min": inf, "max": -inf} for name in ("f1", "f2", "f3")}
    violations = {"candidate_count_by_code": Counter(), "occurrence_count_by_code": Counter(),
                  "degree_sum_by_code": Counter()}
    evaluated = 0
    feasible_evaluated = 0

    def assess(solution: ConstructionSolution) -> Individual:
        nonlocal evaluated, feasible_evaluated
        result = evaluate_solution(case, solution)
        if not result.structure_valid:
            raise ValueError("NSGA-II operator generated a structurally invalid solution")
        evaluated += 1
        feasible_evaluated += int(result.feasible)
        for name, value in zip(("f1", "f2", "f3"), (result.strike_benefit,
                                                  result.resource_cost, result.damage_threat)):
            objective_ranges[name]["min"] = min(objective_ranges[name]["min"], value)
            objective_ranges[name]["max"] = max(objective_ranges[name]["max"], value)
        seen = set()
        for item in result.violations:
            code = item["code"]
            seen.add(code)
            violations["occurrence_count_by_code"][code] += 1
            if code in ("SOLUTION_R_LINK", "SOLUTION_C_LINK"):
                amount = 1.0
            elif code == "SOLUTION_CAPACITY":
                amount = (item["load"] - item["capacity"]) / item["capacity"]
                resources[item["resource"]]["overload_evaluations"] += 1
            elif code == "SOLUTION_THRESHOLD":
                amount = (item["threshold"] - item["probability"]) / item["threshold"]
            else:
                raise ValueError(f"unexpected violation code: {code}")
            violations["degree_sum_by_code"][code] += amount
        for code in seen:
            violations["candidate_count_by_code"][code] += 1
        for kind in "SDA":
            nodes = [node for node in case.resources if node.resource_type == kind]
            for node, load in zip(nodes, result.loads[kind]):
                resources[node.resource_id]["max_load"] = max(resources[node.resource_id]["max_load"], load)
                resources[node.resource_id]["load_sum"] += load
        for target, probability in zip(case.targets, result.target_probabilities):
            item = target_probabilities[target.target_id]
            item["min"] = min(item["min"], probability)
            item["max"] = max(item["max"], probability)
            item["sum"] += probability
            item["count"] += 1
        return Individual(canonical(solution), result, violation_degree(result))

    population = [assess(initial)]
    if not population[0].feasible:
        raise ValueError("initial certificate is not feasible")
    for _ in range(config.population_size - 1):
        population.append(assess(random_solution(case, rng)))
    initial_feasible = feasible_evaluated
    initial_loads = population[0].evaluation.loads
    trace = []
    progress = []

    def checkpoint() -> None:
        fronts = fast_non_dominated_sort(population)
        feasible_front = [population[i] for i in fronts[0] if population[i].feasible]
        trace.append({"evaluations": evaluated, "generation": len(trace),
                      "feasible_evaluated": feasible_evaluated,
                      "feasible_population": sum(item.feasible for item in population),
                      "feasible_front_size": len(feasible_front),
                      "feasible_front_unique_solutions": len({solution_sha256(item.solution)
                                                              for item in feasible_front})})
        for index, member in enumerate(feasible_front):
            progress.append({"evaluations": evaluated, "generation": len(trace) - 1,
                             "member_index": index, "solution_sha256": solution_sha256(member.solution),
                             "f1": member.evaluation.strike_benefit,
                             "f2": member.evaluation.resource_cost,
                             "f3": member.evaluation.damage_threat})

    checkpoint()
    while evaluated < config.max_evaluations:
        _, ranks, distances = _ranks_and_distances(population)
        offspring = []
        quota = min(config.population_size, config.max_evaluations - evaluated)
        while len(offspring) < quota:
            parent_a = binary_tournament(population, ranks, distances, rng)
            parent_b = binary_tournament(population, ranks, distances, rng)
            children = uniform_crossover(parent_a.solution, parent_b.solution, rng,
                                         config.crossover_probability)
            for child in children:
                if len(offspring) == quota:
                    break
                offspring.append(assess(mutate(child, resource_counts, rng, mutation_probability)))
        population = environmental_select(population + offspring, config.population_size)
        checkpoint()
    search_end = perf_counter()
    final_front_indices = fast_non_dominated_sort(population)[0]
    front = tuple(population[i] for i in final_front_indices if population[i].feasible)
    verification = verify_front(case, front)
    verify_end = perf_counter()
    for kind in "SDA":
        nodes = [node for node in case.resources if node.resource_type == kind]
        for i, node in enumerate(nodes):
            entry = resources[node.resource_id]
            entry["mean_load_evaluated"] = entry.pop("load_sum") / evaluated
            entry["initial_load"] = initial_loads[kind][i]
            entry["final_population_mean_load"] = sum(
                member.evaluation.loads[kind][i] for member in population) / len(population)
    diagnostics = {"violations": {name: dict(sorted(values.items())) for name, values in violations.items()},
                   "resources": resources,
                   "objective_ranges": {
                       "evaluated": objective_ranges,
                       "final_feasible_front": {
                           name: {"min": min(getattr(item.evaluation, attribute) for item in front),
                                  "max": max(getattr(item.evaluation, attribute) for item in front)}
                           for name, attribute in (("f1", "strike_benefit"),
                                                   ("f2", "resource_cost"),
                                                   ("f3", "damage_threat"))}},
                   "target_probabilities": {key: {"min": value["min"], "max": value["max"],
                                                  "mean": value["sum"] / value["count"]}
                                            for key, value in target_probabilities.items()}}
    counts = {"initial_feasible": initial_feasible, "initial_population": config.population_size,
              "feasible_evaluated": feasible_evaluated,
              "offspring_evaluations": evaluated - config.population_size,
              "final_feasible_population": sum(item.feasible for item in population),
              "final_front_size": len(front),
              "final_front_unique_solutions": len({solution_sha256(item.solution) for item in front}),
              "final_front_unique_vectors": len({item.vector for item in front})}
    return NSGA2Result(tuple(population), front, evaluated, len(front), search_seed,
                       counts, tuple(trace), tuple(progress), diagnostics, verification,
                       search_end - start, verify_end - search_end, config)
