import json
from dataclasses import replace
from math import inf, isfinite
from random import Random

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.export import save_case
from ssw_cg.models import ConstructionSolution
from ssw_cg.nsga2 import (Individual, NSGA2Config, binary_tournament, constrained_dominates,
                          crowding_distance, environmental_select, fast_non_dominated_sort,
                          mutate, random_solution, run_nsga2, uniform_crossover,
                          verify_front, violation_degree)
from ssw_cg.nsga2_experiment import run_saved_instance, static_environment_diagnostics


def _initial(sample):
    return ConstructionSolution.from_certificate(sample.check.certificate)


def _individual(sample, vector, feasible=True, violation=0):
    basis = evaluate_solution(sample.case, _initial(sample))
    evaluation = replace(basis, feasible=feasible, minimization_vector=vector)
    return Individual(_initial(sample), evaluation, violation)


def test_constraint_domination_and_normalized_violation(sample):
    good = _individual(sample, (5, 5, 5))
    bad_low = _individual(sample, (0, 0, 0), False, 0.5)
    bad_high = _individual(sample, (0, 0, 0), False, 1.0)
    assert constrained_dominates(good, bad_low)
    assert constrained_dominates(bad_low, bad_high)
    assert not constrained_dominates(bad_high, bad_low)
    evaluation = replace(good.evaluation, feasible=False, violations=(
        {"code": "SOLUTION_R_LINK"}, {"code": "SOLUTION_C_LINK"},
        {"code": "SOLUTION_CAPACITY", "load": 3, "capacity": 2},
        {"code": "SOLUTION_THRESHOLD", "probability": 0.4, "threshold": 0.5}))
    assert violation_degree(evaluation) == pytest.approx(2.7)
    with pytest.raises(ValueError):
        violation_degree(replace(evaluation, structure_valid=False))


def test_fast_sort_crowding_and_elite_selection(sample):
    population = [_individual(sample, vector) for vector in
                  ((0, 4, 0), (1, 3, 0), (2, 2, 0), (3, 1, 0), (4, 0, 0), (5, 5, 0))]
    fronts = fast_non_dominated_sort(population)
    assert set(fronts[0]) == set(range(5)) and fronts[1] == [5]
    distances = crowding_distance(population, fronts[0])
    assert distances[0] == distances[4] == inf
    assert all(isfinite(distances[i]) and distances[i] > 0 for i in (1, 2, 3))
    selected = environmental_select(population, 2)
    assert selected == [population[0], population[4]]
    rng = Random(7)
    assert binary_tournament(population, [0, 1, 1, 1, 1, 2], [0] * 6, rng) in population


def test_uniform_crossover_preserves_target_blocks_and_mutation_structure(sample):
    first = _initial(sample)
    second = random_solution(sample.case, Random(5))
    child_a, child_b = uniform_crossover(first, second, Random(7), 1.0)
    for j in range(len(sample.case.targets)):
        first_block = (first.sensor_by_target[j], first.command_by_target[j], first.attackers_by_target[j])
        second_block = (second.sensor_by_target[j], second.command_by_target[j], second.attackers_by_target[j])
        blocks = ((child_a.sensor_by_target[j], child_a.command_by_target[j], child_a.attackers_by_target[j]),
                  (child_b.sensor_by_target[j], child_b.command_by_target[j], child_b.attackers_by_target[j]))
        assert set(blocks) == {first_block, second_block}
    counts = {kind: sum(node.resource_type == kind for node in sample.case.resources) for kind in "SDA"}
    changed = mutate(child_a, counts, Random(4), 1.0)
    assert evaluate_solution(sample.case, changed).structure_valid
    assert all(group and len(group) == len(set(group)) for group in changed.attackers_by_target)


def test_budget_seed_reproducibility_and_final_verification(sample):
    config = NSGA2Config(population_size=8, max_evaluations=25)
    first = run_nsga2(sample.case, config, 7, _initial(sample))
    again = run_nsga2(sample.case, config, 7, _initial(sample))
    assert first.evaluations == again.evaluations == 25
    assert first.counts["offspring_evaluations"] == 17
    assert first.counts["initial_population"] == 8
    assert first.counts == again.counts
    assert [(i.solution, i.vector) for i in first.population] == [
        (i.solution, i.vector) for i in again.population]
    assert first.trace == again.trace and first.front_progress == again.front_progress
    assert first.verification["valid"] and first.verification_evaluations == len(first.front)
    assert first.counts["final_front_size"] == len(first.front)
    assert first.trace[-1]["evaluations"] == 25
    for name in ("f1", "f2", "f3"):
        bounds = first.diagnostics["objective_ranges"]["final_feasible_front"][name]
        assert bounds["min"] <= bounds["max"]
    tampered = replace(first.front[0], violation=1.0,
                       evaluation=replace(first.front[0].evaluation, minimization_vector=(0, 0, 0)))
    assert not verify_front(sample.case, (tampered,))["valid"]
    with pytest.raises(ValueError):
        run_nsga2(sample.case, NSGA2Config(population_size=8, max_evaluations=7), 7,
                  _initial(sample))


def test_saved_nsga2_output_and_static_environment_diagnostics(tmp_path, sample, config):
    directory, _ = save_case(sample, config, tmp_path / "inputs")
    before = {name: (directory / name).read_bytes() for name in
              ("instance.json", "check.json", "manifest.json")}
    output = run_saved_instance(directory, NSGA2Config(population_size=6, max_evaluations=12),
                                7, tmp_path / "results")
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["evaluations"] == 12 and summary["input_integrity"]["unchanged"]
    assert summary["counts"]["initial_feasible"] >= 1
    assert summary["environment"]["counts"] == {"S": 10, "D": 4, "A": 12, "T": 20}
    assert summary["environment"]["d_capacity_margin"] == (
        summary["environment"]["d_total_capacity"] - 20)
    assert len(summary["environment"]["single_d_replacements"]) == 20
    assert summary["source_files_sha256"]["nsga2.py"]
    assert summary["source_files_sha256"]["nsga2_batch.py"]
    assert summary["implementation_version"] == "nsga2_impl_v1.0"
    assert summary["runtime_environment"]["python_version"]
    for name in ("final_population.json", "final_front.json", "trace.csv",
                 "front_progress.csv", "verification.json", "summary.txt"):
        assert (output / name).is_file()
    assert (output / "front_progress.csv").stat().st_size < 100000
    assert json.loads((output / "verification.json").read_text(encoding="utf-8"))["valid"]
    assert before == {name: (directory / name).read_bytes() for name in before}
    static = static_environment_diagnostics(sample.case, _initial(sample))
    assert static["matrix_dimensions"] == {"R": [10, 4], "C": [4, 12]}
