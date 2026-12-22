"""Constraint-dominated NSGA-II with an exact function-evaluation budget."""
from __future__ import annotations

import math
import random
from time import perf_counter

from .models import Individual
from .operators import crossover, mutate
from .problem import Problem


def dominates(a: Individual, b: Individual) -> bool:
    eps = 1e-12
    if a.cv <= eps and b.cv > eps:
        return True
    if a.cv > eps and b.cv <= eps:
        return False
    if abs(a.cv - b.cv) > eps:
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
        span = order[-1].objectives[axis] - order[0].objectives[axis]
        if span:
            order[0].crowding = order[-1].crowding = math.inf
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
        mutation_rate: float = .1, crossover_rate: float = .9,
        initializer=None, mutator=None, repair=None) -> tuple[list[Individual], list[dict]]:
    if population_size < 2 or max_fes < population_size:
        raise ValueError("invalid population or evaluation budget")
    start = perf_counter()
    rng = random.Random(seed)
    pop = []
    first_feasible_fes = None
    first_feasible_wall_s = None
    first_recovery_fes = None
    first_recovery_wall_s = None
    seen = set()
    def record(member, fe):
        nonlocal first_feasible_fes, first_feasible_wall_s, first_recovery_fes, first_recovery_wall_s
        if member.cv <= 1e-12:
            if first_feasible_fes is None:
                first_feasible_fes = fe
                first_feasible_wall_s = perf_counter() - start
            if first_recovery_fes is None and problem.state.affected_tasks:
                decoded = problem.decode(member.chromosome)
                if any(decoded.completion[t] for t in problem.state.affected_tasks):
                    first_recovery_fes = fe
                    first_recovery_wall_s = perf_counter() - start
    for index in range(population_size):
        genes = (problem.baseline_chromosome() if index == 0 else
                 initializer(problem, rng, index, population_size) if initializer else
                 tuple(rng.randrange(len(problem.candidates[t.task_id]) + 1) for t in problem.tasks))
        if index and genes in seen:
            for _ in range(5):
                alternative = (initializer(problem, rng, index, population_size) if initializer else
                               tuple(rng.randrange(len(problem.candidates[t.task_id]) + 1) for t in problem.tasks))
                if alternative not in seen:
                    genes = alternative
                    break
        seen.add(genes)
        member = problem.evaluate(genes)
        pop.append(member)
        record(member, index + 1)
    initial_unique_count = len(seen)
    archive: list[Individual] = []

    def archive_add(member: Individual) -> None:
        if member.cv > 1e-12 or any(q.chromosome == member.chromosome or dominates(q, member)
                                      for q in archive):
            return
        archive[:] = [q for q in archive if not dominates(member, q)]
        archive.append(member)

    for member in pop:
        archive_add(member)
    fes = len(pop)
    history = []
    while True:
        pop = select(pop, population_size)
        feasible = [p for p in pop if p.cv <= 1e-12]
        front = archive
        history.append({"fes": fes, "feasible_rate": len(feasible) / len(pop),
                        "front_size": len(front),
                        "front_objectives": [p.objectives for p in front],
                        "first_feasible_fes": first_feasible_fes,
                        "first_feasible_wall_s": first_feasible_wall_s,
                        "first_recovery_fes": first_recovery_fes,
                        "first_recovery_wall_s": first_recovery_wall_s,
                        "initial_unique_count": initial_unique_count,
                        "initial_duplicate_count": population_size - initial_unique_count,
                        "initial_unique_ratio": initial_unique_count / population_size})
        if fes == max_fes:
            break
        children = []
        while len(children) < min(population_size, max_fes - fes):
            def tournament() -> Individual:
                a, b = rng.sample(pop, 2)
                return min((a, b), key=lambda p: (p.rank, -p.crowding))
            first = tournament().chromosome
            second = tournament().chromosome
            genes = crossover(first, second, rng) if rng.random() < crossover_rate else first
            genes = (mutator(genes, problem, rng, mutation_rate) if mutator else
                     mutate(genes, problem, rng, mutation_rate))
            child = problem.evaluate(genes)
            children.append(child)
            archive_add(child)
            record(child, fes + len(children))
            if repair and child.cv > 0 and len(children) < min(population_size, max_fes - fes):
                repaired = repair(genes, problem, rng)
                if repaired != genes:
                    copy = problem.evaluate(repaired)
                    children.append(copy)
                    archive_add(copy)
                    record(copy, fes + len(children))
        fes += len(children)
        pop += children
    unique = {p.chromosome: p for p in archive}
    return list(unique.values()), history
