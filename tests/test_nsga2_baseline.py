from copy import deepcopy
from random import Random

from ssw_cg.benchmark_models import (BenchmarkCandidate, BenchmarkEvaluation,
                                     BenchmarkMember, evaluate_benchmark,
                                     make_benchmark_instance, random_feasible_candidate)
from ssw_cg.experiment_benchmark import load_experiment_config
from ssw_cg.nsga2_benchmark import (_breed_pair, _final_population_front,
                                    _tournament_index, constrained_dominates,
                                    fast_nondominated_sort, run_nsga2)
from ssw_cg.pareto_benchmark import ParetoArchive, crowding_distances, verify_front


def _reference_sort(population):
    remaining = list(range(len(population)))
    fronts = []
    while remaining:
        front = [index for index in remaining if not any(
            constrained_dominates(population[other].evaluation,
                                  population[index].evaluation)
            for other in remaining if other != index)]
        fronts.append(front)
        remaining = [index for index in remaining if index not in front]
    return fronts


def test_vectorized_sort_matches_independent_reference():
    rng = Random(23)
    for size in (1, 2, 7, 20, 50):
        population = []
        for index in range(size):
            feasible = rng.random() < .5
            violation = 0.0 if feasible else float(rng.randrange(1, 5)) / 5
            vector = tuple(float(rng.randrange(4)) for _ in range(3))
            population.append(BenchmarkMember(
                BenchmarkCandidate((index,)),
                BenchmarkEvaluation(feasible, vector, violation, (index,))))
        assert fast_nondominated_sort(population) == _reference_sort(population)


def test_crowding_identical_and_tournament_ties_use_seeded_randomness():
    assert crowding_distances([(1.0, 1.0, 1.0)] * 4) == (0.0,) * 4
    assert [_tournament_index([0, 0], [0.0, 0.0], Random(seed))
            for seed in range(20)] == [
                _tournament_index([0, 0], [0.0, 0.0], Random(seed))
                for seed in range(20)]
    assert {_tournament_index([0, 0], [0.0, 0.0], Random(seed))
            for seed in range(20)} == {0, 1}


def test_pair_crossover_and_triggered_mutation_always_changes_gene():
    instance = make_benchmark_instance(4001, 9, 18)
    zero = BenchmarkCandidate((0,) * 18)
    one = BenchmarkCandidate((1,) * 18)
    unchanged = _breed_pair(instance, zero, one, Random(1), 0.0, 0.0)
    assert unchanged == (zero, one)
    crossed = _breed_pair(instance, zero, one, Random(2), 1.0, 0.0)
    assert all({a, b} == {0, 1} for a, b in zip(*[c.canonical_decision for c in crossed]))
    mutated = _breed_pair(instance, zero, zero, Random(3), 0.0, 1.0)
    assert all(value != 0 for child in mutated for value in child.canonical_decision)


def test_final_front_uses_last_population_and_deduplicates_equal_vectors():
    instance = make_benchmark_instance(11)
    rng = Random(2)
    candidates = [random_feasible_candidate(instance, rng) for _ in range(15)]
    members = [BenchmarkMember(candidate, evaluate_benchmark(instance, candidate))
               for candidate in candidates]
    archive = ParetoArchive()
    for member in members:
        archive.add(member.candidate, member.evaluation)
    last_population = members[:5] + [members[0]]
    front = _final_population_front(last_population)
    assert verify_front(instance, front) == len(front)
    assert all(member in last_population for member in front)
    assert len({member.evaluation.objective_vector for member in front}) == len(front)
    assert set(front) != set(archive.members)


def test_nsga2_iteration_diagnostics_and_seed_repeatability():
    instance = make_benchmark_instance(4001, 9, 18)
    first = run_nsga2(instance, 3, 7, population_size=20, checkpoints=(1, 3))
    second = run_nsga2(instance, 3, 7, population_size=20, checkpoints=(1, 3))
    assert first.iterations == second.iterations == 3
    assert first.search_candidates == 60
    assert first.final_front == second.final_front and first.trace == second.trace
    assert first.parameters["initial_feasible"] >= 0
    assert first.parameters["final_population_feasible"] >= len(first.final_front)
    assert first.parameters["final_front_source"] == "last_population_first_front"


def test_all_extended_scales_generate_valid_deterministic_instances():
    config = load_experiment_config("configs/benchmark_experiment_iteration_v1.json")
    assert len(config["instances"]) == 40
    assert config["pilot_iterations"] == 1200
    for spec in config["instances"]:
        instance = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        assert instance == make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        assert len(instance.resource_capacities) == len(instance.resource_costs) == spec["resources"]
        assert len(instance.service_times) == spec["jobs"]
        assert all(len(row) == spec["resources"] for row in instance.service_times)
        assert sum(instance.resource_capacities) >= spec["jobs"]
        candidate = random_feasible_candidate(instance, Random(spec["seed"]))
        result = evaluate_benchmark(instance, candidate)
        assert result.feasible and len(result.objective_vector) == 3


def test_extended_config_rejects_duplicate_search_seed_or_missing_scale_instance(tmp_path):
    import json
    import pytest
    source = load_experiment_config("configs/benchmark_experiment_iteration_v1.json")
    for changed in (lambda c: c["formal_search_seeds"].append(101),
                    lambda c: c["instances"].pop()):
        config = deepcopy(source)
        changed(config)
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError):
            load_experiment_config(path)
