"""Hybrid initialization and capacity-aware full-network variation."""
from __future__ import annotations

import random

from .nsga2 import run as evolve
from .operators import mutate, repair_capacity
from .problem import Problem


def hybrid_initialization(problem: Problem, rng: random.Random, index: int,
                          size: int) -> tuple[int, ...]:
    if index >= int(size * .5):
        return tuple(rng.randrange(len(problem.candidates[t.task_id]) + 1)
                     for t in problem.tasks)
    genes = [0] * len(problem.tasks)
    loads = {}
    order = sorted(range(len(genes)), key=lambda j: (len(problem.candidates[problem.tasks[j].task_id]),
                                                    -problem.tasks[j].weight))
    inherited = index < max(1, int(size * .2))
    for j in order:
        task = problem.tasks[j]
        options = list(problem.candidates[task.task_id])
        if inherited and task.task_id not in problem.state.affected_tasks:
            options = [c for c in options if c.path.resources == task.initial_path] + options
        else:
            rng.shuffle(options)
            options.sort(key=lambda c: (-c.benefit, c.time_s))
        for candidate in options:
            if all(loads.get(v, 0) < problem.case.nodes[v].capacity for v in candidate.path.resources):
                genes[j] = candidate.number
                for v in candidate.path.resources:
                    loads[v] = loads.get(v, 0) + 1
                break
    return tuple(genes)


def capacity_mutation(genes: tuple[int, ...], problem: Problem, rng: random.Random,
                      rate: float) -> tuple[int, ...]:
    return mutate(genes, problem, rng, rate, guided=True)


def run(problem: Problem, seed: int, population_size: int, max_fes: int,
        mutation_rate: float = .1, crossover_rate: float = .9,
        hybrid: bool = True, guided: bool = True, repair: bool = False):
    return evolve(problem, seed, population_size, max_fes, mutation_rate, crossover_rate,
                  initializer=hybrid_initialization if hybrid else None,
                  mutator=capacity_mutation if guided else None,
                  repair=repair_capacity if repair else None)
