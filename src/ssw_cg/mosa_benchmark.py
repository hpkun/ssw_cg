"""Basic archive MOSA on the neutral allocation benchmark only."""
from __future__ import annotations

from math import exp, isfinite
from random import Random

from .benchmark_models import (BenchmarkInstance, BenchmarkRunResult, evaluate_benchmark,
                               neighbor_candidate, random_feasible_candidate)
from .pareto_benchmark import ParetoArchive, dominates, verify_front


def run_mosa(instance: BenchmarkInstance, max_iterations: int, search_seed: int,
             *, initial_temperature: float = 1.0,
             min_temperature: float = 0.001, proposals_per_temperature: int = 10,
             proposals_per_iteration: int = 200, archive_capacity: int = 50,
             checkpoints: tuple[int, ...] = ()) -> BenchmarkRunResult:
    if (type(max_iterations) is not int or max_iterations < 1 or type(search_seed) is not int or
            not isfinite(initial_temperature) or initial_temperature <= 0 or
            not isfinite(min_temperature) or not 0 < min_temperature < initial_temperature or
            type(proposals_per_temperature) is not int or proposals_per_temperature < 1 or
            type(proposals_per_iteration) is not int or proposals_per_iteration < 1 or
            proposals_per_iteration % proposals_per_temperature):
        raise ValueError("Invalid MOSA parameters")
    rng = Random(f"neutral_mosa:{instance.instance_id}:{search_seed}")
    marks = set(checkpoints) | {0, max_iterations}
    if any(type(mark) is not int or not 0 <= mark <= max_iterations for mark in marks):
        raise ValueError("Invalid iteration checkpoint")
    archive = ParetoArchive(archive_capacity)
    trace = []
    current = random_feasible_candidate(instance, rng)
    current_eval = evaluate_benchmark(instance, current)
    archive.add(current, current_eval)
    feasible = 0
    temperature = initial_temperature
    cooling_steps = max_iterations * proposals_per_iteration // proposals_per_temperature
    cooling = (min_temperature / initial_temperature) ** (1 / cooling_steps)
    objective_min = list(current_eval.objective_vector)
    objective_max = list(current_eval.objective_vector)

    def snapshot(iteration: int) -> None:
        trace.append({"iteration": iteration,
                      "front": [item.evaluation.objective_vector for item in archive.members]})

    snapshot(0)
    for iteration in range(1, max_iterations + 1):
        for step in range(proposals_per_iteration):
            candidate = neighbor_candidate(instance, current, rng)
            result = evaluate_benchmark(instance, candidate)
            feasible += int(result.feasible)
            archive.add(candidate, result)
            if result.feasible:
                for dimension, value in enumerate(result.objective_vector):
                    objective_min[dimension] = min(objective_min[dimension], value)
                    objective_max[dimension] = max(objective_max[dimension], value)
            if dominates(result.objective_vector, current_eval.objective_vector) and result.feasible:
                accept = True
            else:
                deterioration = sum(max(0.0, (new - old) / max(1.0, abs(old)))
                                    for new, old in zip(result.objective_vector,
                                                        current_eval.objective_vector))
                deterioration += 5.0 * max(0.0, result.violation_degree -
                                            current_eval.violation_degree)
                accept = rng.random() < exp(-deterioration / max(temperature, min_temperature))
            if accept:
                current, current_eval = candidate, result
            if (step + 1) % proposals_per_temperature == 0:
                temperature = max(min_temperature, temperature * cooling)
        if iteration == max_iterations:
            temperature = min_temperature
        if iteration in marks:
            snapshot(iteration)
    front = archive.members
    passed = verify_front(instance, front)
    return BenchmarkRunResult(instance.instance_id, "MOSA", search_seed, max_iterations,
                              feasible, max_iterations * proposals_per_iteration,
                              passed, front, tuple(trace),
                              {"initial_temperature": initial_temperature, "cooling": cooling,
                               "min_temperature": min_temperature,
                               "proposals_per_temperature": proposals_per_temperature,
                               "proposals_per_iteration": proposals_per_iteration,
                               "final_temperature": temperature,
                               "archive_capacity": archive_capacity},
                              tuple(objective_min), tuple(objective_max))
