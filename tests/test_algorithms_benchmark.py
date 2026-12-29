import pytest

from ssw_cg.benchmark_models import make_benchmark_instance
from ssw_cg.mosa_benchmark import run_mosa
from ssw_cg.nsga2_benchmark import (constrained_dominates, environmental_select,
                                    fast_nondominated_sort, run_nsga2)
from ssw_cg.benchmark_models import BenchmarkCandidate, BenchmarkEvaluation, BenchmarkMember
from ssw_cg.pareto_benchmark import verify_front


def test_mosa_iterations_temperature_and_front_verification():
    instance = make_benchmark_instance(11)
    first = run_mosa(instance, 3, 3, proposals_per_iteration=20,
                     checkpoints=(1, 2, 3))
    second = run_mosa(instance, 3, 3, proposals_per_iteration=20,
                      checkpoints=(1, 2, 3))
    assert first.iterations == 3 and first.search_candidates == 60
    assert [point["iteration"] for point in first.trace] == [0, 1, 2, 3]
    assert first.parameters["final_temperature"] == first.parameters["min_temperature"]
    expected = (0.001 / 1.0) ** (1 / (3 * 20 // 10))
    assert first.parameters["cooling"] == pytest.approx(expected)
    assert first.parameters["cooling"] ** 2 > first.parameters["min_temperature"]
    assert first.final_front == second.final_front and first.trace == second.trace
    assert first.verification_passed == verify_front(instance, first.final_front)


def test_nsga2_complete_generations_and_front_verification():
    instance = make_benchmark_instance(11)
    first = run_nsga2(instance, 3, 3, population_size=12, checkpoints=(1, 2, 3))
    second = run_nsga2(instance, 3, 3, population_size=12, checkpoints=(1, 2, 3))
    assert first.iterations == 3 and first.search_candidates == 36
    assert [point["iteration"] for point in first.trace] == [0, 1, 2, 3]
    assert set(map(tuple, first.trace[-1]["front"])) == {
        item.evaluation.objective_vector for item in first.final_front}
    assert first.final_front == second.final_front and first.trace == second.trace
    assert first.verification_passed == verify_front(instance, first.final_front)


def test_mixed_feasibility_sorting_and_environmental_selection():
    population = [
        BenchmarkMember(BenchmarkCandidate((i,)), BenchmarkEvaluation(feasible, vector,
                                                                         violation, (1,)))
        for i, feasible, vector, violation in (
            (0, True, (2, 2, 2), 0), (1, True, (1, 3, 2), 0),
            (2, False, (0, 0, 0), 0.1), (3, False, (0, 0, 0), 0.3))]
    assert constrained_dominates(population[0].evaluation, population[2].evaluation)
    assert fast_nondominated_sort(population) == [[0, 1], [2], [3]]
    assert {member.candidate.canonical_decision for member in environmental_select(population, 2)} == {
        (0,), (1,)}
