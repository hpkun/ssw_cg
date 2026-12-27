from dataclasses import replace

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.models import ConstructionSolution
from ssw_cg.pareto import ArchiveMember, ParetoArchive, canonical, dominates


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
