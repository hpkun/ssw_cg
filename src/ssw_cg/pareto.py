"""Small deterministic Pareto archive for feasible construction solutions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite

from .models import ConstructionSolution, SolutionEvaluation


def canonical(solution: ConstructionSolution) -> ConstructionSolution:
    return ConstructionSolution(tuple(solution.sensor_by_target), tuple(solution.command_by_target),
                                tuple(tuple(sorted(group)) for group in solution.attackers_by_target))


def canonical_solution_bytes(solution: ConstructionSolution) -> bytes:
    """Stable UTF-8 representation for snapshot ordering and reproducibility hashes."""
    payload = asdict(canonical(solution))
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def solution_sha256(solution: ConstructionSolution) -> str:
    return sha256(canonical_solution_bytes(solution)).hexdigest()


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
        return self.insert_with_reason(member) == "inserted"

    def insert_with_reason(self, member: ArchiveMember) -> str:
        if (not member.evaluation.structure_valid or not member.evaluation.feasible or
                member.vector is None or len(member.vector) != 3 or
                not all(isfinite(value) for value in member.vector)):
            return "not_eligible_infeasible"
        item = ArchiveMember(canonical(member.solution), member.evaluation)
        for old in self.members:
            if old.solution == item.solution:
                return "duplicate_solution"
            if old.vector == item.vector:
                return "duplicate_objective_vector"
            if dominates(old.vector, item.vector):
                return "dominated_by_existing"
        self.members = [old for old in self.members if not dominates(item.vector, old.vector)]
        self.members.append(item)
        if len(self.members) > self.soft_limit:
            self._truncate()
        return "inserted" if item in self.members else "inserted_then_truncated"

    def _truncate(self) -> None:
        """Crowding-distance truncation to HL; this is not AMOSA clustering."""
        while len(self.members) > self.hard_limit:
            distance = [0.0] * len(self.members)
            for axis in range(3):
                order = sorted(range(len(self.members)),
                               key=lambda i: (self.members[i].vector[axis], i))
                low = self.members[order[0]].vector[axis]
                high = self.members[order[-1]].vector[axis]
                if high <= low:
                    continue
                distance[order[0]] = distance[order[-1]] = float("inf")
                for position in range(1, len(order) - 1):
                    index = order[position]
                    distance[index] += (self.members[order[position + 1]].vector[axis] -
                                        self.members[order[position - 1]].vector[axis]) / (high - low)
            drop = min(range(len(self.members)), key=lambda i: (distance[i], i))
            del self.members[drop]
            self.truncations += 1
