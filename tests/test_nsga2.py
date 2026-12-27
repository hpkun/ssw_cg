import csv
import json
from dataclasses import replace
from math import inf, isfinite
from random import Random

import pytest

import ssw_cg.nsga2_batch as batch
from ssw_cg.evaluation import evaluate_solution
from ssw_cg.export import save_case
from ssw_cg.models import ConstructionSolution
from ssw_cg.nsga2 import (Individual, NSGA2Config, binary_tournament, constrained_dominates,
                          crowding_distance, environmental_select, fast_non_dominated_sort,
                          mutate, random_solution, run_nsga2, uniform_crossover,
                          verify_front, violation_degree)
from ssw_cg.nsga2_batch import _front_statistics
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


def test_fast_sort_mixed_feasibility_and_identical_objectives(sample):
    population = [_individual(sample, (0, 2, 0)),
                  _individual(sample, (-100, -100, -100), False, 0.5),
                  _individual(sample, (3, 3, 0)),
                  _individual(sample, (2, 0, 0)),
                  _individual(sample, (-200, -200, -200), False, 1.0),
                  _individual(sample, (100, 100, 100), False, 0.5)]
    assert fast_non_dominated_sort(population) == [[0, 3], [2], [1, 5], [4]]
    tied = [_individual(sample, (1, 1, 1)) for _ in range(4)]
    assert crowding_distance(tied, list(range(4))) == {i: 0.0 for i in range(4)}


def test_front_statistics_reads_verification_and_full_assignments(tmp_path):
    solutions = [
        {"sensor_by_target": [0, 1], "command_by_target": [0, 1],
         "attackers_by_target": [[0], [1]]},
        {"sensor_by_target": [1, 0], "command_by_target": [1, 0],
         "attackers_by_target": [[1], [0]]},
        {"sensor_by_target": [0, 1], "command_by_target": [1, 0],
         "attackers_by_target": [[1], [0]]},
    ]
    (tmp_path / "final_front.json").write_text(
        json.dumps([{"solution": item} for item in solutions]), encoding="utf-8")
    verification = {"valid": True, "checked": 3, "passed": 3}
    verification_path = tmp_path / "verification.json"
    verification_path.write_text(json.dumps(verification), encoding="utf-8")
    result = _front_statistics(tmp_path, 3)
    assert result == {"verification_passed": 3, "verification_valid": True,
                      "final_front_unique_s_assignments": 2,
                      "final_front_unique_d_assignments": 2,
                      "final_front_unique_a_assignments": 2}
    for invalid in ({"valid": False, "checked": 3, "passed": 3},
                    {"valid": True, "checked": 3, "passed": 2},
                    {"valid": True, "checked": 2, "passed": 2}):
        verification_path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="独立复核失败"):
            _front_statistics(tmp_path, 3)


def test_batch_summary_exports_verified_diversity_without_running_search(tmp_path, monkeypatch):
    instances = tmp_path / "outputs" / "instances"
    for seed in range(1001, 1011):
        folder = instances / f"base_seed_{seed}_test"
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text("{}", encoding="utf-8")

    def fake_run(instance_dir, settings, search_seed, output_root):
        path = output_root / instance_dir.name
        path.mkdir(parents=True)
        seed = int(instance_dir.name.split("_seed_")[1][:4])
        summary = {"instance_id": instance_dir.name, "environment_seed": seed,
                   "counts": {"initial_feasible": 1, "feasible_evaluated": 15,
                              "final_feasible_population": 20, "final_front_size": 2,
                              "final_front_unique_solutions": 2},
                   "environment": {"d_capacity_margin": 2, "d_saturated_in_certificate": 3,
                                   "single_d_replacements_total": 0,
                                   "feasible_two_target_d_swaps": 2}}
        solution = {"sensor_by_target": [0, 1], "command_by_target": [0, 1],
                    "attackers_by_target": [[0], [1]]}
        alternate = {"sensor_by_target": [1, 0], "command_by_target": [1, 0],
                     "attackers_by_target": [[1], [0]]}
        for name, payload in (("run_summary.json", summary),
                              ("verification.json", {"valid": True, "checked": 2, "passed": 2}),
                              ("final_front.json", [{"solution": solution}, {"solution": alternate}]),
                              ("final_population.json", [])):
            (path / name).write_text(json.dumps(payload), encoding="utf-8")
        for name in ("trace.csv", "front_progress.csv"):
            (path / name).write_text("same\n", encoding="utf-8")
        return path

    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "run_saved_instance", fake_run)
    monkeypatch.setattr(batch, "_figures", lambda folder, runs: None)
    result = batch.run_batch(tmp_path / "batches")
    with (result / "analysis_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 10
    assert all(row["verification_passed"] == "2" and row["verification_valid"] == "True"
               and row["final_front_unique_s_assignments"] == "2"
               and row["final_front_unique_d_assignments"] == "2"
               and row["final_front_unique_a_assignments"] == "2" for row in rows)
    report = (result / "analysis_report.md").read_text(encoding="utf-8")
    assert "唯一S分配" in report and "唯一D分配" in report and "唯一A分配" in report
    progress = (result / "progress.log").read_text(encoding="utf-8")
    assert "[1/10] 开始" in progress and "[10/10] 完成" in progress
    assert "批次完成；报告：" in progress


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
    assert summary["environment"]["single_d_replacement_candidates_total"] == 60
    assert sum(summary["environment"]["single_d_replacement_failure_combinations"].values()) == 60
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


def test_single_d_replacement_failure_reasons_preserve_structural_count(sample):
    certificate = _initial(sample)
    diagnostics = static_environment_diagnostics(sample.case, certificate)
    entries = diagnostics["single_d_replacements"]
    assert len(entries) == 20
    assert all(len(entry["candidates"]) == 3 for entry in entries)
    assert diagnostics["single_d_replacement_candidates_total"] == 60
    assert (sum(entry["structural_d_replacements"] for entry in entries) ==
            diagnostics["single_d_replacements_total"])
    assert (sum(entry["fully_feasible_replacements"] for entry in entries) ==
            diagnostics["single_d_replacements_fully_feasible_total"])
    assert (sum(diagnostics["single_d_replacement_failure_combinations"].values()) == 60)
    assert (diagnostics["single_d_replacement_failure_combinations"].get("FEASIBLE", 0) ==
            diagnostics["single_d_replacements_fully_feasible_total"])
    first = entries[0]
    d_ids = [node.resource_id for node in sample.case.resources if node.resource_type == "D"]
    candidate = first["candidates"][0]
    command = list(certificate.command_by_target)
    command[0] = d_ids.index(candidate["replacement_d_id"])
    checked = evaluate_solution(sample.case, ConstructionSolution(
        certificate.sensor_by_target, tuple(command), certificate.attackers_by_target))
    assert candidate["violation_codes"] == sorted({item["code"] for item in checked.violations})
    assert candidate["feasible"] == checked.feasible
