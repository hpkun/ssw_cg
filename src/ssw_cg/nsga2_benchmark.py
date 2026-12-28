"""Standard constrained NSGA-II with neutral discrete allocation operators."""
from __future__ import annotations

from math import isfinite
from random import Random
from time import perf_counter

from .benchmark_models import (BenchmarkCandidate, BenchmarkEvaluation, BenchmarkInstance,
                               BenchmarkMember, BenchmarkRunResult, evaluate_benchmark,
                               random_candidate, random_feasible_candidate)
from .pareto_benchmark import ParetoArchive, crowding_distances, dominates, verify_front


def constrained_dominates(left: BenchmarkEvaluation, right: BenchmarkEvaluation) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return left.violation_degree < right.violation_degree
    return dominates(left.objective_vector, right.objective_vector)


def fast_nondominated_sort(population: list[BenchmarkMember]) -> list[list[int]]:
    dominated = [[] for _ in population]
    counts = [0] * len(population)
    fronts = [[]]
    for index, left in enumerate(population):
        for other, right in enumerate(population):
            if index == other:
                continue
            if constrained_dominates(left.evaluation, right.evaluation):
                dominated[index].append(other)
            elif constrained_dominates(right.evaluation, left.evaluation):
                counts[index] += 1
        if counts[index] == 0:
            fronts[0].append(index)
    level = 0
    while fronts[level]:
        next_front = []
        for index in fronts[level]:
            for other in dominated[index]:
                counts[other] -= 1
                if counts[other] == 0:
                    next_front.append(other)
        level += 1
        fronts.append(next_front)
    return fronts[:-1]


def _rank_crowding(population: list[BenchmarkMember]) -> tuple[list[int], list[float]]:
    rank = [0] * len(population)
    crowding = [0.0] * len(population)
    for level, front in enumerate(fast_nondominated_sort(population)):
        distances = crowding_distances([population[index].evaluation.objective_vector
                                        for index in front])
        for index, distance in zip(front, distances):
            rank[index] = level
            crowding[index] = distance
    return rank, crowding


def environmental_select(population: list[BenchmarkMember], size: int) -> list[BenchmarkMember]:
    if size < 1 or size > len(population):
        raise ValueError("Invalid environmental selection size")
    selected = []
    for front in fast_nondominated_sort(population):
        if len(selected) + len(front) <= size:
            selected.extend(population[index] for index in front)
        else:
            distances = crowding_distances([population[index].evaluation.objective_vector
                                            for index in front])
            ranked = sorted(zip(front, distances),
                            key=lambda pair: (-pair[1],
                                              population[pair[0]].candidate.candidate_id))
            selected.extend(population[index] for index, _ in ranked[:size - len(selected)])
            break
    return selected


def run_nsga2(instance: BenchmarkInstance, fe_budget: int, search_seed: int,
              *, population_size: int = 20, crossover_probability: float = 0.9,
              mutation_probability: float | None = None, archive_capacity: int = 50,
              checkpoints: tuple[int, ...] = ()) -> BenchmarkRunResult:
    if mutation_probability is None:
        mutation_probability = 1 / instance.decision_dimension
    if (type(fe_budget) is not int or fe_budget < 1 or type(search_seed) is not int or
            type(population_size) is not int or population_size < 2 or
            not isfinite(crossover_probability) or not 0 <= crossover_probability <= 1 or
            not isfinite(mutation_probability) or not 0 <= mutation_probability <= 1):
        raise ValueError("Invalid NSGA-II parameters")
    marks = set(checkpoints) | {fe_budget}
    if any(type(mark) is not int or not 1 <= mark <= fe_budget for mark in marks):
        raise ValueError("Invalid FE checkpoint")
    rng = Random(f"neutral_nsga2:{instance.instance_id}:{search_seed}")
    archive = ParetoArchive(archive_capacity)
    population: list[BenchmarkMember] = []
    trace = []
    fe = feasible = 0
    objective_min = [float("inf")] * 3
    objective_max = [float("-inf")] * 3
    start = perf_counter()

    def evaluate(candidate: BenchmarkCandidate) -> BenchmarkMember:
        nonlocal fe, feasible
        result = evaluate_benchmark(instance, candidate)
        fe += 1
        feasible += int(result.feasible)
        archive.add(candidate, result)
        if result.feasible:
            for dimension, value in enumerate(result.objective_vector):
                objective_min[dimension] = min(objective_min[dimension], value)
                objective_max[dimension] = max(objective_max[dimension], value)
        if fe in marks:
            trace.append({"FE": fe, "front": [
                {"candidate_id": item.candidate.candidate_id,
                 "objective_vector": item.evaluation.objective_vector,
                 "canonical_decision": item.candidate.canonical_decision}
                for item in archive.members]})
        return BenchmarkMember(candidate, result)

    population.append(evaluate(random_feasible_candidate(instance, rng)))
    while len(population) < min(population_size, fe_budget):
        population.append(evaluate(random_candidate(instance, rng)))
    while fe < fe_budget:
        rank, crowding = _rank_crowding(population)

        def tournament() -> BenchmarkCandidate:
            first = rng.randrange(len(population))
            second = rng.randrange(len(population))
            winner = min((first, second),
                         key=lambda index: (rank[index], -crowding[index],
                                            population[index].candidate.candidate_id))
            return population[winner].candidate

        offspring: list[BenchmarkMember] = []
        for _ in range(min(population_size, fe_budget - fe)):
            left, right = tournament(), tournament()
            decision = list(left.canonical_decision)
            if rng.random() < crossover_probability:
                decision = [rng.choice((a, b)) for a, b in
                            zip(left.canonical_decision, right.canonical_decision)]
            for job in range(instance.decision_dimension):
                if rng.random() < mutation_probability:
                    decision[job] = rng.randrange(instance.resource_count)
            offspring.append(evaluate(BenchmarkCandidate(tuple(decision))))
        population = environmental_select(population + offspring,
                                          min(population_size, len(population) + len(offspring)))
    elapsed = perf_counter() - start
    verify_start = perf_counter()
    front = archive.members
    passed = verify_front(instance, front)
    verification_seconds = perf_counter() - verify_start
    return BenchmarkRunResult(instance.instance_id, "NSGA-II", search_seed, fe,
                              elapsed, verification_seconds, feasible, passed,
                              front, tuple(trace),
                              {"population_size": population_size,
                               "crossover_probability": crossover_probability,
                               "mutation_probability": mutation_probability,
                               "archive_capacity": archive_capacity},
                              tuple(objective_min), tuple(objective_max))
