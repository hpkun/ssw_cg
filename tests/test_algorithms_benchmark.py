from ssw_cg.benchmark_models import make_benchmark_instance
from ssw_cg.mosa_benchmark import run_mosa
from ssw_cg.nsga2_benchmark import (constrained_dominates, environmental_select,
                                    fast_nondominated_sort, run_nsga2)
from ssw_cg.benchmark_models import BenchmarkCandidate, BenchmarkEvaluation, BenchmarkMember
from ssw_cg.pareto_benchmark import verify_front


def test_mosa_exact_fe_seed_repeatability_and_front_verification():
    instance = make_benchmark_instance(11)
    first = run_mosa(instance, 37, 3, checkpoints=(1, 10, 37))
    second = run_mosa(instance, 37, 3, checkpoints=(1, 10, 37))
    assert first.fe == 37
    assert [point["FE"] for point in first.trace] == [1, 10, 37]
    assert first.final_front == second.final_front and first.trace == second.trace
    assert first.verification_passed == verify_front(instance, first.final_front)


def test_nsga2_exact_fe_partial_generation_and_front_verification():
    instance = make_benchmark_instance(11)
    first = run_nsga2(instance, 37, 3, population_size=12, checkpoints=(1, 12, 20, 37))
    second = run_nsga2(instance, 37, 3, population_size=12, checkpoints=(1, 12, 20, 37))
    assert first.fe == 37
    assert [point["FE"] for point in first.trace] == [1, 12, 20, 37]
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
