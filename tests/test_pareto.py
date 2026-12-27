from dataclasses import replace

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.models import ConstructionSolution
from ssw_cg.pareto import (ArchiveMember, ParetoArchive, canonical, dominates,
                           solution_sha256)


def test_pareto_relation_and_nonfinite_rejection():
    assert dominates((1, 2, 3), (1, 3, 3))
    assert not dominates((1, 2, 3), (1, 2, 3))
    assert not dominates((1, 3, 1), (2, 2, 1))
    with pytest.raises(ValueError):
        dominates((1, float("nan"), 3), (2, 3, 4))


def test_canonical_attack_order_does_not_change_input():
    original = ConstructionSolution((0,), (0,), ((3, 1),))
    assert canonical(original).attackers_by_target == ((1, 3),)
    assert original.attackers_by_target == ((3, 1),)
    assert solution_sha256(original) == solution_sha256(canonical(original))


def test_archive_filters_dominance_duplicates_and_truncates(sample):
    basis = evaluate_solution(sample.case, ConstructionSolution.from_certificate(sample.check.certificate))
    archive = ParetoArchive(2, 3)

    def item(i, vector):
        solution = ConstructionSolution((i,), (0,), ((0,),))
        return ArchiveMember(solution, replace(basis, minimization_vector=vector))

    assert archive.insert(item(0, (1, 4, 0)))
    assert not archive.insert(item(0, (1, 4, 0)))
    assert not archive.insert(item(1, (2, 5, 0)))
    assert not archive.insert(item(1, (float("nan"), 3, 0)))
    assert archive.insert(item(1, (2, 3, 0)))
    assert archive.insert(item(2, (3, 2, 0)))
    archive.insert(item(3, (4, 1, 0)))
    assert len(archive.members) == 2 and archive.truncations > 0
    assert all(not dominates(a.vector, b.vector) for a in archive.members
               for b in archive.members if a is not b)
    with pytest.raises(ValueError):
        ParetoArchive(3, 2)


def test_constant_axis_does_not_protect_arbitrary_crowding_boundaries(sample):
    basis = evaluate_solution(sample.case, ConstructionSolution.from_certificate(sample.check.certificate))

    def build():
        archive = ParetoArchive(2, 3)
        for i, vector in enumerate(((1, 2, 0), (0, 3, 0), (3, 0, 0), (2, 1, 0))):
            member = ArchiveMember(ConstructionSolution((i,), (0,), ((0,),)),
                                   replace(basis, minimization_vector=vector))
            archive.insert(member)
        return archive

    first, again = build(), build()
    assert [member.vector for member in first.members] == [(0, 3, 0), (3, 0, 0)]
    assert [member.vector for member in first.members] == [member.vector for member in again.members]
    assert first.truncations == 2
    assert all(not dominates(a.vector, b.vector) for a in first.members
               for b in first.members if a is not b)


def test_tied_nonconstant_axes_truncate_deterministically(sample):
    basis = evaluate_solution(sample.case, ConstructionSolution.from_certificate(sample.check.certificate))
    vectors = ((0, 4, 0), (0, 3, 1), (1, 2, 2), (2, 1, 3), (3, 0, 4))

    def build():
        archive = ParetoArchive(3, 4)
        for i, vector in enumerate(vectors):
            archive.insert(ArchiveMember(ConstructionSolution((i,), (0,), ((0,),)),
                                         replace(basis, minimization_vector=vector)))
        return archive

    first, again = build(), build()
    assert len(first.members) == 3
    assert first.members == again.members
    assert vectors[0] in {member.vector for member in first.members}
    assert vectors[-1] in {member.vector for member in first.members}
    assert len({member.vector for member in first.members}) == 3
    assert len({member.solution for member in first.members}) == 3


def test_archive_insertion_reason_preserves_boolean_behavior(sample):
    basis = evaluate_solution(sample.case, ConstructionSolution.from_certificate(sample.check.certificate))
    archive = ParetoArchive(2, 3)

    def item(index, vector, feasible=True):
        return ArchiveMember(ConstructionSolution((index,), (0,), ((0,),)),
                             replace(basis, feasible=feasible, minimization_vector=vector))

    assert archive.insert_with_reason(item(0, (1, 4, 0))) == "inserted"
    assert archive.insert_with_reason(item(0, (2, 3, 0))) == "duplicate_solution"
    assert archive.insert_with_reason(item(1, (1, 4, 0))) == "duplicate_objective_vector"
    assert archive.insert_with_reason(item(1, (2, 5, 0))) == "dominated_by_existing"
    assert archive.insert_with_reason(item(1, (2, 3, 0), False)) == "not_eligible_infeasible"
    assert archive.insert(item(1, (2, 3, 0)))
    assert not archive.insert(item(1, (2, 3, 0)))


def test_archive_reports_inserted_then_truncated(sample):
    basis = evaluate_solution(sample.case, ConstructionSolution.from_certificate(sample.check.certificate))
    archive = ParetoArchive(2, 3)
    for index, vector in enumerate(((0, 3, 0), (3, 0, 0), (1, 2, 0))):
        member = ArchiveMember(ConstructionSolution((index,), (0,), ((0,),)),
                               replace(basis, minimization_vector=vector))
        assert archive.insert_with_reason(member) == "inserted"
    candidate = ArchiveMember(ConstructionSolution((3,), (0,), ((0,),)),
                              replace(basis, minimization_vector=(2, 1, 0)))
    assert archive.insert_with_reason(candidate) == "inserted_then_truncated"
    assert archive.truncations == 2 and len(archive.members) == 2
