"""Discrete variation and a task-coupling-aware optional mutation."""
from __future__ import annotations

import random

from .problem import Problem


def crossover(a: tuple[int, ...], b: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    return tuple(x if rng.random() < .5 else y for x, y in zip(a, b))


def mutate(chromosome: tuple[int, ...], problem: Problem, rng: random.Random,
           rate: float = .1, guided: bool = False) -> tuple[int, ...]:
    genes = list(chromosome)
    for j, task in enumerate(problem.tasks):
        if rng.random() >= rate:
            continue
        options = list(range(len(problem.candidates[task.task_id]) + 1))
        options.remove(genes[j])
        if not options:
            continue
        if guided:
            loads = problem.decode(tuple(genes)).loads
            current = tuple(v for v, task_id in problem.decode(tuple(genes)).assignments
                            if task_id == task.task_id)
            weights = [1.0 if k == 0 else 1.0 / (1.0 + sum((loads.get(v, 0) - (v in current) + 1) /
                                      max(problem.case.nodes[v].capacity, 1)
                                      for v in problem.candidates[task.task_id][k - 1].path.resources))
                       for k in options]
            genes[j] = rng.choices(options, weights=weights)[0]
        else:
            genes[j] = rng.choice(options)
    return tuple(genes)


def repair_capacity(chromosome: tuple[int, ...], problem: Problem,
                    rng: random.Random) -> tuple[int, ...]:
    """One bounded full-catalogue pass; only accept lower constraint violation."""
    def violation(genes):
        return sum(max(0, count - problem.case.nodes[v].capacity) /
                   max(problem.case.nodes[v].capacity, 1e-12)
                   for v, count in problem.decode(tuple(genes)).loads.items())

    genes = list(chromosome)
    for j in rng.sample(range(len(genes)), len(genes)):
        current_cv = violation(genes)
        if current_cv <= 1e-12:
            break
        best = genes[j]
        best_cv = current_cv
        for option in range(len(problem.candidates[problem.tasks[j].task_id]) + 1):
            if option == genes[j]:
                continue
            trial = genes.copy(); trial[j] = option
            cv = violation(trial)
            if cv < best_cv - 1e-12:
                best, best_cv = option, cv
        genes[j] = best
    return tuple(genes)
