import math
from random import Random

import pytest

from ssw_cg.benchmark_models import (BenchmarkCandidate, BenchmarkEvaluation,
                                     evaluate_benchmark, make_benchmark_instance,
                                     random_feasible_candidate)
from ssw_cg.pareto_benchmark import (ParetoArchive, coverage_rate, crowding_distances, dominates,
                                    nondominated_vectors, verify_front)


def test_strict_pareto_and_identical_crowding():
    assert dominates((1, 2, 3), (2, 2, 4))
    assert not dominates((1, 2, 3), (1, 2, 3))
    assert coverage_rate(((1, 1), (3, 0)), ((2, 2), (1, 1), (4, 1))) == pytest.approx(200 / 3)
    assert coverage_rate(((2, 2),), ((1, 1),)) == 0
    assert not dominates((1, 3, 2), (2, 2, 3))
    assert nondominated_vectors(((1, 2, 3), (1, 2, 3), (2, 3, 4), (2, 1, 3))) == (
        (1, 2, 3), (2, 1, 3))
    assert crowding_distances(((1, 1, 1),) * 5) == (0.0,) * 5
    assert all(math.isfinite(value) for value in crowding_distances(((1, 1, 1),) * 5))
    with pytest.raises(ValueError):
        dominates((1, float("nan"), 2), (1, 2, 3))
    with pytest.raises(ValueError):
        dominates((1, 2), (1, 2, 3))


def test_archive_dedup_capacity_and_independent_verification():
    instance = make_benchmark_instance(7)
    archive = ParetoArchive(2)
    rng = Random(7)
    candidates = [random_feasible_candidate(instance, rng) for _ in range(20)]
    for candidate in candidates:
        archive.add(candidate, evaluate_benchmark(instance, candidate))
    assert 1 <= len(archive.members) <= 2
    feasible = archive.members[0].candidate
    assert not archive.add(feasible, evaluate_benchmark(instance, feasible))
    assert verify_front(instance, archive.members) == len(archive.members)


def test_archive_keeps_one_representative_for_equal_vectors():
    archive = ParetoArchive()
    evaluation = BenchmarkEvaluation(True, (1.0, 2.0, 3.0), 0.0, (1, 1))
    archive.add(BenchmarkCandidate((0, 1)), evaluation)
    archive.add(BenchmarkCandidate((1, 0)), evaluation)
    assert len(archive.members) == 1
