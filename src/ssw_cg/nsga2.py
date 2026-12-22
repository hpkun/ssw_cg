"""Constraint-dominated NSGA-II with an exact function-evaluation budget."""
from __future__ import annotations

import math
import random

from .models import Individual
from .operators import crossover, mutate
from .problem import Problem


def dominates(a: Individual, b: Individual) -> bool:
    if a.cv == 0 and b.cv > 0:
        return True
    if a.cv > 0 and b.cv == 0:
        return False
    if a.cv > 0 or b.cv > 0:
        return a.cv < b.cv
    return all(x <= y for x, y in zip(a.objectives, b.objectives)) and any(
        x < y for x, y in zip(a.objectives, b.objectives))


def fronts(population: list[Individual]) -> list[list[Individual]]:
    wins = [[] for _ in population]
    losses = [0] * len(population)
    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            if dominates(population[i], population[j]):
                wins[i].append(j); losses[j] += 1
            elif dominates(population[j], population[i]):
                wins[j].append(i); losses[i] += 1
    layers, current, rank = [], [i for i, n in enumerate(losses) if n == 0], 0
    while current:
        layer = [population[i] for i in current]
        for member in layer:
            member.rank = rank
        layers.append(layer)
        following = []
        for i in current:
            for j in wins[i]:
                losses[j] -= 1
                if losses[j] == 0:
                    following.append(j)
        current, rank = following, rank + 1
    return layers


def crowding(front: list[Individual]) -> None:
    for p in front:
        p.crowding = 0.0
    if len(front) <= 2:
        for p in front:
            p.crowding = math.inf
        return
    for axis in range(3):
        order = sorted(front, key=lambda p: p.objectives[axis])
        order[0].crowding = order[-1].crowding = math.inf
        span = order[-1].objectives[axis] - order[0].objectives[axis]
        if span:
            for j in range(1, len(order) - 1):
                order[j].crowding += (order[j + 1].objectives[axis] - order[j - 1].objectives[axis]) / span


def select(population: list[Individual], size: int) -> list[Individual]:
    chosen = []
    for front in fronts(population):
        crowding(front)
        if len(chosen) + len(front) <= size:
            chosen.extend(front)
        else:
            chosen.extend(sorted(front, key=lambda p: p.crowding, reverse=True)[:size - len(chosen)])
            break
    return chosen


def run(problem: Problem, seed: int, population_size: int, max_fes: int,
        guided: bool = False, mutation_rate: float = .1) -> tuple[list[Individual], list[dict]]:
    if population_size < 2 or max_fes < population_size:
        raise ValueError("invalid population or evaluation budget")
    rng = random.Random(seed)
    initial = tuple(next((c.number for c in problem.candidates[t.task_id]
                          if c.path.resources == t.initial_path), 0) for t in problem.tasks)
    pop = [problem.evaluate(initial)]
    while len(pop) < population_size:
        genes = tuple(rng.randrange(len(problem.candidates[t.task_id]) + 1) for t in problem.tasks)
        pop.append(problem.evaluate(genes))
    fes = len(pop)
    history = []
    while True:
        pop = select(pop, population_size)
        feasible = [p for p in pop if p.cv == 0]
        front = fronts(feasible)[0] if feasible else []
        history.append({"fes": fes, "feasible_rate": len(feasible) / len(pop),
                        "front_size": len(front),
                        "front_objectives": [p.objectives for p in front]})
        if fes == max_fes:
            break
        children = []
        for _ in range(min(population_size, max_fes - fes)):
            def tournament() -> Individual:
                a, b = rng.sample(pop, 2)
                return min((a, b), key=lambda p: (p.rank, -p.crowding))
            genes = crossover(tournament().chromosome, tournament().chromosome, rng)
            genes = mutate(genes, problem, rng, mutation_rate, guided)
            children.append(problem.evaluate(genes))
        fes += len(children)
        pop += children
    feasible = [p for p in pop if p.cv == 0]
    return (fronts(feasible)[0] if feasible else []), history
