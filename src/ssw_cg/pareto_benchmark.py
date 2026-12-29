"""Domain-independent Pareto operations for finite minimization vectors."""
from __future__ import annotations

from math import isfinite, inf
from typing import Sequence

from .benchmark_models import (BenchmarkCandidate, BenchmarkEvaluation, BenchmarkInstance,
                               BenchmarkMember, evaluate_benchmark)


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(values)
    if not result or any(type(value) not in (float, int) or not isfinite(value)
                         for value in result):
        raise ValueError("Objective vectors must be nonempty and finite")
    return result


def dominates(left: Sequence[float], right: Sequence[float]) -> bool:
    a, b = _vector(left), _vector(right)
    if len(a) != len(b):
        raise ValueError("Objective vector dimensions differ")
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def nondominated_vectors(vectors: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    unique = sorted({_vector(vector) for vector in vectors})
    if unique and len({len(vector) for vector in unique}) != 1:
        raise ValueError("Objective vector dimensions differ")
    return tuple(vector for vector in unique
                 if not any(dominates(other, vector) for other in unique if other != vector))


def coverage_rate(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> float:
    """Percentage of right vectors strictly dominated by at least one left vector."""
    a, b = tuple(map(_vector, left)), tuple(map(_vector, right))
    if not b:
        raise ValueError("Coverage denominator must be nonempty")
    if any(len(point) != len(b[0]) for point in (*a, *b)):
        raise ValueError("Objective vector dimensions differ")
    return 100.0 * sum(any(dominates(x, y) for x in a) for y in b) / len(b)


def crowding_distances(vectors: Sequence[Sequence[float]]) -> tuple[float, ...]:
    points = tuple(_vector(vector) for vector in vectors)
    if not points:
        return ()
    if len({len(point) for point in points}) != 1:
        raise ValueError("Objective vector dimensions differ")
    distances = [0.0] * len(points)
    for dimension in range(len(points[0])):
        order = sorted(range(len(points)), key=lambda index: (points[index][dimension], index))
        low, high = points[order[0]][dimension], points[order[-1]][dimension]
        if high == low:
            continue
        distances[order[0]] = distances[order[-1]] = inf
        for position in range(1, len(order) - 1):
            index = order[position]
            if distances[index] != inf:
                distances[index] += (points[order[position + 1]][dimension] -
                                     points[order[position - 1]][dimension]) / (high - low)
    return tuple(distances)


class ParetoArchive:
    def __init__(self, capacity: int = 50):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Archive capacity must be positive")
        self.capacity = capacity
        self._members: list[BenchmarkMember] = []

    @property
    def members(self) -> tuple[BenchmarkMember, ...]:
        return tuple(sorted(self._members,
                            key=lambda member: (member.evaluation.objective_vector,
                                                member.candidate.candidate_id)))

    def add(self, candidate: BenchmarkCandidate, evaluation: BenchmarkEvaluation) -> bool:
        if not evaluation.feasible:
            return False
        vector = _vector(evaluation.objective_vector)
        if len(vector) != 3:
            raise ValueError("Neutral benchmark requires three objectives")
        new = BenchmarkMember(candidate, evaluation)
        for old in self._members:
            if old.candidate == candidate:
                return False
            if old.evaluation.objective_vector == vector:
                if old.candidate.candidate_id <= candidate.candidate_id:
                    return False
                self._members.remove(old)
                break
            if dominates(old.evaluation.objective_vector, vector):
                return False
        self._members = [old for old in self._members
                         if not dominates(vector, old.evaluation.objective_vector)]
        self._members.append(new)
        if len(self._members) > self.capacity:
            distances = crowding_distances([item.evaluation.objective_vector
                                            for item in self._members])
            remove = min(range(len(self._members)),
                         key=lambda index: (distances[index],
                                            self._members[index].candidate.candidate_id))
            del self._members[remove]
        return new in self._members


def verify_front(instance: BenchmarkInstance,
                 members: Sequence[BenchmarkMember]) -> int:
    decisions = set()
    vectors = set()
    for member in members:
        candidate = member.candidate
        vector = member.evaluation.objective_vector
        if candidate.canonical_decision in decisions or vector in vectors:
            raise ValueError("Duplicate candidate or objective vector in front")
        decisions.add(candidate.canonical_decision)
        vectors.add(vector)
        actual = evaluate_benchmark(instance, candidate)
        if not actual.feasible or actual != member.evaluation:
            raise ValueError("Front member failed independent benchmark re-evaluation")
    if len(nondominated_vectors(tuple(vectors))) != len(vectors):
        raise ValueError("Front contains a dominated member")
    return len(members)
