"""Standard constrained NSGA-II with neutral discrete allocation operators."""
from __future__ import annotations

from math import isfinite
from random import Random
from time import perf_counter
import numpy as np

from .benchmark_models import (BenchmarkCandidate, BenchmarkEvaluation, BenchmarkInstance,
                               BenchmarkMember, BenchmarkRunResult, evaluate_benchmark,
                               random_candidate)
from .pareto_benchmark import ParetoArchive, crowding_distances, dominates, verify_front


def constrained_dominates(left: BenchmarkEvaluation, right: BenchmarkEvaluation) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return left.violation_degree < right.violation_degree
    return dominates(left.objective_vector, right.objective_vector)


def fast_nondominated_sort(population: list[BenchmarkMember]) -> list[list[int]]:
    if not population:
        return []
    evaluations = [member.evaluation for member in population]
    feasible = np.asarray([item.feasible for item in evaluations], dtype=bool)
    violation = np.asarray([item.violation_degree for item in evaluations], dtype=float)
    objectives = np.asarray([item.objective_vector for item in evaluations], dtype=float)
    both_feasible = feasible[:, None] & feasible[None, :]
    both_infeasible = ~feasible[:, None] & ~feasible[None, :]
    pareto = (np.all(objectives[:, None, :] <= objectives[None, :, :], axis=2) &
              np.any(objectives[:, None, :] < objectives[None, :, :], axis=2))
    dominates_matrix = ((feasible[:, None] & ~feasible[None, :]) |
                        (both_infeasible & (violation[:, None] < violation[None, :])) |
                        (both_feasible & pareto))
    np.fill_diagonal(dominates_matrix, False)
    remaining = dominates_matrix.sum(axis=0).astype(int)
    assigned = np.zeros(len(population), dtype=bool)
    fronts = []
    while not assigned.all():
        front = np.flatnonzero((remaining == 0) & ~assigned).tolist()
        if not front:
            raise RuntimeError("Non-dominated sorting failed to form a front")
        fronts.append(front)
        assigned[front] = True
        remaining -= dominates_matrix[front].sum(axis=0)
    return fronts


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


def _tournament_index(rank: list[int], crowding: list[float], rng: Random) -> int:
    first, second = rng.randrange(len(rank)), rng.randrange(len(rank))
    if rank[first] != rank[second]:
        return first if rank[first] < rank[second] else second
    if crowding[first] != crowding[second]:
        return first if crowding[first] > crowding[second] else second
    return rng.choice((first, second))


def _breed_pair(instance: BenchmarkInstance, left: BenchmarkCandidate,
                right: BenchmarkCandidate, rng: Random, crossover_probability: float,
                mutation_probability: float) -> tuple[BenchmarkCandidate, BenchmarkCandidate]:
    first = list(left.canonical_decision)
    second = list(right.canonical_decision)
    if rng.random() < crossover_probability:
        for job in range(instance.decision_dimension):
            if rng.random() < .5:
                first[job], second[job] = second[job], first[job]
    for decision in (first, second):
        for job, previous in enumerate(decision):
            if rng.random() < mutation_probability:
                replacement = rng.randrange(instance.resource_count - 1)
                decision[job] = replacement + (replacement >= previous)
    return BenchmarkCandidate(tuple(first)), BenchmarkCandidate(tuple(second))


def _final_population_front(population: list[BenchmarkMember]) -> tuple[BenchmarkMember, ...]:
    first = (fast_nondominated_sort(population) or [[]])[0]
    representatives: dict[tuple[float, float, float], BenchmarkMember] = {}
    for index in first:
        member = population[index]
        if not member.evaluation.feasible:
            continue
        vector = member.evaluation.objective_vector
        previous = representatives.get(vector)
        if previous is None or member.candidate.candidate_id < previous.candidate.candidate_id:
            representatives[vector] = member
    return tuple(representatives[key] for key in sorted(representatives))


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
    initial_feasible = 0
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

    while len(population) < min(population_size, fe_budget):
        population.append(evaluate(random_candidate(instance, rng)))
    initial_feasible = sum(member.evaluation.feasible for member in population)
    while fe < fe_budget:
        rank, crowding = _rank_crowding(population)
        offspring: list[BenchmarkMember] = []
        target_size = min(population_size, fe_budget - fe)
        while len(offspring) < target_size:
            left = population[_tournament_index(rank, crowding, rng)].candidate
            right = population[_tournament_index(rank, crowding, rng)].candidate
            children = _breed_pair(instance, left, right, rng,
                                   crossover_probability, mutation_probability)
            for child in children[:target_size - len(offspring)]:
                offspring.append(evaluate(child))
        population = environmental_select(population + offspring,
                                          min(population_size, len(population) + len(offspring)))
    elapsed = perf_counter() - start
    verify_start = perf_counter()
    final_population_feasible = sum(member.evaluation.feasible for member in population)
    front = _final_population_front(population)
    if not front:
        raise ValueError("NSGA-II final population has no feasible member")
    passed = verify_front(instance, front)
    verification_seconds = perf_counter() - verify_start
    return BenchmarkRunResult(instance.instance_id, "NSGA-II", search_seed, fe,
                              elapsed, verification_seconds, feasible, passed,
                              front, tuple(trace),
                              {"population_size": population_size,
                               "crossover_probability": crossover_probability,
                               "mutation_probability": mutation_probability,
                               "archive_capacity": archive_capacity,
                               "initial_feasible": initial_feasible,
                               "final_population_feasible": final_population_feasible,
                               "final_front_source": "last_population_first_front"},
                              tuple(objective_min), tuple(objective_max))
