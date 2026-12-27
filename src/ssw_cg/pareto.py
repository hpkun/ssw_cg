"""Small deterministic Pareto archive for feasible construction solutions."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .models import ConstructionSolution, SolutionEvaluation


def canonical(solution: ConstructionSolution) -> ConstructionSolution:
    return ConstructionSolution(tuple(solution.sensor_by_target), tuple(solution.command_by_target),
                                tuple(tuple(sorted(group)) for group in solution.attackers_by_target))


def dominates(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    if len(left) != len(right) or not left or not all(isfinite(x) for x in (*left, *right)):
        raise ValueError("Pareto vectors must have equal nonzero dimension and finite values")
    return all(a <= b for a, b in zip(left, right)) and any(a < b for a, b in zip(left, right))


@dataclass(frozen=True)
class ArchiveMember:
    solution: ConstructionSolution
    evaluation: SolutionEvaluation

    @property
    def vector(self) -> tuple[float, float, float]:
        return self.evaluation.minimization_vector


class ParetoArchive:
    def __init__(self, hard_limit: int, soft_limit: int):
        if type(hard_limit) is not int or type(soft_limit) is not int or not 0 < hard_limit <= soft_limit:
            raise ValueError("require 0 < hard_limit <= soft_limit")
        self.hard_limit, self.soft_limit = hard_limit, soft_limit
        self.members: list[ArchiveMember] = []
        self.truncations = 0

    def insert(self, member: ArchiveMember) -> bool:
        if (not member.evaluation.structure_valid or not member.evaluation.feasible or
                member.vector is None or len(member.vector) != 3 or
                not all(isfinite(value) for value in member.vector)):
            return False
        item = ArchiveMember(canonical(member.solution), member.evaluation)
        if any(old.solution == item.solution or old.vector == item.vector or
               dominates(old.vector, item.vector) for old in self.members):
            return False
        self.members = [old for old in self.members if not dominates(item.vector, old.vector)]
        self.members.append(item)
        if len(self.members) > self.soft_limit:
            self._truncate()
        return item in self.members

    def _truncate(self) -> None:
        """Crowding-distance truncation to HL; this is not AMOSA clustering."""
        while len(self.members) > self.hard_limit:
            distance = [0.0] * len(self.members)
            for axis in range(3):
                order = sorted(range(len(self.members)), key=lambda i: self.members[i].vector[axis])
                low = self.members[order[0]].vector[axis]
                high = self.members[order[-1]].vector[axis]
                distance[order[0]] = distance[order[-1]] = float("inf")
                if high > low:
                    for position in range(1, len(order) - 1):
                        index = order[position]
                        distance[index] += (self.members[order[position + 1]].vector[axis] -
                                            self.members[order[position - 1]].vector[axis]) / (high - low)
            drop = min(range(len(self.members)), key=lambda i: (distance[i], i))
            del self.members[drop]
            self.truncations += 1
