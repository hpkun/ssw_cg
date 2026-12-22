"""Hybrid initialization and capacity-aware full-network variation."""
from __future__ import annotations

import random

from .nsga2 import run as evolve
from .operators import mutate, repair_capacity
from .problem import Problem


def hybrid_initialization(problem: Problem, rng: random.Random, index: int,
                          size: int) -> tuple[int, ...]:
    remaining = size - 1
    inherited_count = int(remaining * .2)
    greedy_count = int(remaining * .3)
    position = index - 1
    if position >= inherited_count + greedy_count:
        return tuple(rng.randrange(len(problem.candidates[t.task_id]) + 1)
                     for t in problem.tasks)
    genes = [0] * len(problem.tasks)
    if position < inherited_count:
        affected = [j for j, t in enumerate(problem.tasks) if t.task_id in problem.state.affected_tasks]
        rng.shuffle(affected)
        for j in affected:
            choices = problem.candidates[problem.tasks[j].task_id]
            if choices and rng.random() < .8:
                genes[j] = rng.randrange(1, len(choices) + 1)
        if rng.random() < .5:
            j = rng.randrange(len(genes))
            genes[j] = rng.randrange(len(problem.candidates[problem.tasks[j].task_id]) + 1)
        return tuple(genes)
    loads = {v: sum(node == v for node, _ in problem.state.baseline_assignments)
             for v in problem.state.baseline_enabled_resources}
    order = sorted(range(len(genes)), key=lambda j: (len(problem.candidates[problem.tasks[j].task_id]),
                                                    -problem.tasks[j].weight))
    for j in order:
        task = problem.tasks[j]
        for v in task.initial_path:
            if (v, task.task_id) in problem.state.baseline_assignments:
                loads[v] -= 1
        options = list(problem.candidates[task.task_id])
        rng.shuffle(options)
        options.sort(key=lambda c: (-c.benefit, c.time_s))
        for candidate in options:
            if all(loads.get(v, 0) < problem.case.nodes[v].capacity for v in candidate.path.resources):
                genes[j] = candidate.number
                for v in candidate.path.resources:
                    loads[v] = loads.get(v, 0) + 1
                break
        if genes[j] == 0:
            for v in task.initial_path:
                if (v, task.task_id) in problem.state.baseline_assignments:
                    loads[v] = loads.get(v, 0) + 1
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
