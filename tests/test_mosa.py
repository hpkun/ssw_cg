import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import replace
from math import isfinite
from pathlib import Path
from random import Random
from time import sleep

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.export import save_case
from ssw_cg.models import ConstructionSolution
from ssw_cg.mosa import MOSAConfig, run_mosa, verify_archive
from ssw_cg.pareto import ArchiveMember
from ssw_cg.preexperiment import run_preexperiment
from ssw_cg.pareto import solution_sha256
from ssw_cg import mosa
from ssw_cg import preexperiment


def _initial(sample):
    return ConstructionSolution.from_certificate(sample.check.certificate)


def _feasible_alternative(sample, initial):
    for target in range(len(sample.case.targets)):
        for sensor in range(10):
            sensors = initial.sensor_by_target[:target] + (sensor,) + initial.sensor_by_target[target + 1:]
            candidate = replace(initial, sensor_by_target=sensors)
            if candidate != initial and evaluate_solution(sample.case, candidate).feasible:
                return candidate
    raise AssertionError("the fixed sample has no single-sensor feasible alternative")


def test_budget_and_reproducibility(sample):
    config = MOSAConfig(max_evaluations=41, proposals_per_temperature=7, trace_interval=10)
    first = run_mosa(sample.case, config, 7, _initial(sample))
    again = run_mosa(sample.case, config, 7, _initial(sample))
    assert first.status == again.status == "budget_exhausted"
    assert first.evaluations == again.evaluations == 41
    assert first.counts["proposals"] == 40
    assert first.counts == again.counts
    assert [(m.solution, m.vector) for m in first.archive] == [(m.solution, m.vector) for m in again.archive]
    assert first.verification["valid"] and first.verification_evaluations == len(first.archive)
    assert first.trace[-1]["evaluations"] == 41
    assert first.counts["proposals"] == sum(first.counts[key] for key in
        ("structural_invalid", "model_infeasible", "same_proposals", "feasible_proposals"))
    assert first.archive_progress == again.archive_progress
    assert sorted({row["evaluations"] for row in first.archive_progress}) == [1, 10, 20, 30, 40, 41]
    for fe in (1, 10, 20, 30, 40, 41):
        rows = [row for row in first.archive_progress if row["evaluations"] == fe]
        assert len(rows) == rows[0]["archive_size"]
        assert [row["archive_member_index"] for row in rows] == list(range(len(rows)))
        assert all(row["g1"] == -row["f1"] and row["g2"] == row["f2"] and
                   row["g3"] == row["f3"] for row in rows)
    assert all(isfinite(value) and value >= 0 for value in
               (first.search_elapsed_seconds, first.verification_elapsed_seconds,
                first.total_elapsed_seconds))
    assert first.elapsed_seconds == first.total_elapsed_seconds
    assert first.total_elapsed_seconds >= first.search_elapsed_seconds
    assert len(first.proposal_trace) == first.counts["proposals"]
    assert len(first.violation_details) == sum(first.counts["violations"]["occurrence_count_by_code"].values())
    assert sum(first.counts["archive_outcomes"].values()) == first.counts["feasible_proposals"]


def test_default_proposal_detail_preserves_rng_sequence(sample):
    initial = _initial(sample)
    for seed in range(10):
        plain, detailed = Random(seed), Random(seed)
        expected = mosa.propose_neighbor(sample.case, initial, plain)
        actual, operation = mosa._propose_neighbor_detail(sample.case, initial, detailed)
        assert actual == expected and plain.random() == detailed.random()
        assert operation["target_id"] in {target.target_id for target in sample.case.targets}
        assert operation["resource_type"] in "SDA"


def test_invalid_budget_and_missing_or_bad_initial_solution(sample):
    initial = _initial(sample)
    with pytest.raises(ValueError, match="max_evaluations"):
        run_mosa(sample.case, MOSAConfig(max_evaluations=0), 7, initial)
    with pytest.raises(ValueError, match="initial solution"):
        run_mosa(sample.case, MOSAConfig(), 7, None)
    with pytest.raises(ValueError, match="initial solution"):
        run_mosa(sample.case, MOSAConfig(), 7, ConstructionSolution((), (), ()))


def test_initial_snapshot_is_not_duplicated_at_one_fe(sample):
    result = run_mosa(sample.case, MOSAConfig(max_evaluations=1, trace_interval=1),
                      7, _initial(sample))
    assert len(result.archive_progress) == 1
    assert result.archive_progress[0]["evaluations"] == 1
    assert result.archive_progress[0]["checkpoint_index"] == 0
    assert len(result.trace) == 1 and result.trace[0]["evaluations"] == 1


def test_invalid_and_same_proposals_consume_budget_without_polluting_archive(sample):
    initial = _initial(sample)
    config = MOSAConfig(max_evaluations=5)
    bad_structure = lambda case, current, rng: ConstructionSolution((), (), ())
    invalid = run_mosa(sample.case, config, 7, initial, proposer=bad_structure)
    assert invalid.evaluations == 5 and invalid.counts["structural_invalid"] == 4
    assert len(invalid.archive) == 1
    same = run_mosa(sample.case, config, 7, initial, proposer=lambda case, current, rng: current)
    assert same.counts["same_proposals"] == 4 and len(same.archive) == 1
    unrelated = next(d for d in range(4) if sample.case.R[initial.sensor_by_target[0]][d] == 0)
    infeasible = replace(initial, command_by_target=(unrelated,) + initial.command_by_target[1:])
    model_bad = run_mosa(sample.case, config, 7, initial,
                         proposer=lambda case, current, rng: infeasible)
    assert model_bad.counts["model_infeasible"] == 4 and len(model_bad.archive) == 1


def test_mixed_candidate_categories_and_violation_counts(sample):
    initial = _initial(sample)
    unrelated = next(d for d in range(4) if sample.case.R[initial.sensor_by_target[0]][d] == 0)
    invalid = replace(initial, sensor_by_target=())
    model_bad = replace(initial, command_by_target=(unrelated,) + initial.command_by_target[1:])
    other = _feasible_alternative(sample, initial)
    proposals = iter((invalid, model_bad, initial, other))
    result = run_mosa(sample.case, MOSAConfig(max_evaluations=5), 7, initial,
                      proposer=lambda case, current, rng: next(proposals))
    assert result.evaluations == 1 + result.counts["proposals"] == 5
    assert [result.counts[key] for key in ("structural_invalid", "model_infeasible",
                                           "same_proposals", "feasible_proposals")] == [1, 1, 1, 1]
    expected_occurrences = Counter(v["code"] for candidate in (invalid, model_bad)
                                   for v in evaluate_solution(sample.case, candidate).violations)
    expected_candidates = Counter(code for candidate in (invalid, model_bad)
                                  for code in {v["code"] for v in
                                               evaluate_solution(sample.case, candidate).violations})
    assert result.counts["violations"]["occurrence_count_by_code"] == dict(expected_occurrences)
    assert result.counts["violations"]["candidate_count_by_code"] == dict(expected_candidates)


def test_violation_codes_are_taken_from_evaluator(sample):
    initial = _initial(sample)
    j = 0
    sensor = initial.sensor_by_target[j]
    command = initial.command_by_target[j]
    bad_command = next(d for d in range(4) if sample.case.R[sensor][d] == 0)
    bad_attacker = next(a for a in range(12) if sample.case.C[command][a] == 0)
    alternate_sensor = (sensor + 1) % 10
    p_s = tuple(tuple(0.01 if s == alternate_sensor and t == j else value
                      for t, value in enumerate(row)) for s, row in enumerate(sample.case.p_S))
    case = replace(sample.case, p_S=p_s)
    candidates = (
        replace(initial, command_by_target=(bad_command,) + initial.command_by_target[1:]),
        replace(initial, attackers_by_target=((bad_attacker,),) + initial.attackers_by_target[1:]),
        replace(initial, sensor_by_target=(0,) * len(case.targets)),
        replace(initial, sensor_by_target=(alternate_sensor,) + initial.sensor_by_target[1:]),
    )
    index = iter(range(4))
    result = run_mosa(case, MOSAConfig(max_evaluations=5), 3, initial,
                      proposer=lambda case, current, rng: candidates[next(index)])
    expected = [evaluate_solution(case, candidate).violations for candidate in candidates]
    occurrence = Counter(v["code"] for violations in expected for v in violations)
    candidate = Counter(code for violations in expected for code in {v["code"] for v in violations})
    assert {"SOLUTION_R_LINK", "SOLUTION_C_LINK", "SOLUTION_CAPACITY",
            "SOLUTION_THRESHOLD"} <= set(occurrence)
    assert result.counts["model_infeasible"] == 4
    assert result.counts["violations"]["occurrence_count_by_code"] == dict(occurrence)
    assert result.counts["violations"]["candidate_count_by_code"] == dict(candidate)


def test_acceptance_relation_counts_do_not_change_transition_rule(sample, monkeypatch):
    initial = _initial(sample)
    base = initial.sensor_by_target
    solutions = [replace(initial, sensor_by_target=(i,) + base[1:]) for i in range(5)]
    vectors = ((10, 10, 10), (9, 9, 9), (10, 10, 10), (8, 10, 9), (8, 10, 9))
    basis = evaluate_solution(sample.case, initial)
    by_solution = dict(zip(solutions, vectors))

    def fake_evaluate(case, solution):
        vector = by_solution[solution]
        return replace(basis, minimization_vector=vector, strike_benefit=-vector[0],
                       resource_cost=vector[1], damage_threat=vector[2])

    class FixedRandom:
        def __init__(self, seed):
            pass

        def random(self):
            return 0.999

    monkeypatch.setattr(mosa, "evaluate_solution", fake_evaluate)
    monkeypatch.setattr(mosa, "verify_archive", lambda case, members: {
        "checked": len(members), "passed": len(members), "valid": True, "errors": []})
    monkeypatch.setattr(mosa, "Random", FixedRandom)
    proposed = iter(solutions[1:])
    result = run_mosa(sample.case, MOSAConfig(max_evaluations=5), 7, solutions[0],
                      proposer=lambda case, current, rng: next(proposed))
    acceptance = result.counts["acceptance"]
    assert acceptance["candidate_count_by_relation"] == {
        "candidate_dominates_current": 1, "current_dominates_candidate": 1,
        "mutually_nondominated": 1, "equal_objective_vector": 1}
    assert acceptance["accepted_count_by_relation"] == {
        "candidate_dominates_current": 1, "mutually_nondominated": 1,
        "equal_objective_vector": 1}
    assert acceptance["rejected_count_by_relation"] == {"current_dominates_candidate": 1}
    assert result.counts["accepted"] == 3


def test_verification_time_is_separate_from_search_time(sample, monkeypatch):
    original = mosa.verify_archive

    def slow_verification(case, members):
        sleep(0.02)
        return original(case, members)

    monkeypatch.setattr(mosa, "verify_archive", slow_verification)
    result = run_mosa(sample.case, MOSAConfig(max_evaluations=2), 7, _initial(sample))
    assert result.verification_elapsed_seconds > result.search_elapsed_seconds
    assert result.total_elapsed_seconds >= result.verification_elapsed_seconds


def test_archive_reverification_finds_tampered_objectives(sample):
    initial = _initial(sample)
    evaluation = evaluate_solution(sample.case, initial)
    altered = replace(evaluation, minimization_vector=(0, 0, 0))
    result = verify_archive(sample.case, (ArchiveMember(initial, altered),))
    assert not result["valid"] and result["errors"]


def test_archive_reverification_finds_duplicate_objective_vectors(sample):
    initial = _initial(sample)
    evaluation = evaluate_solution(sample.case, initial)
    result = verify_archive(sample.case, (ArchiveMember(initial, evaluation),
                                          ArchiveMember(initial, evaluation)))
    assert not result["valid"]
    assert any(error["reason"] == "duplicate objective vector" for error in result["errors"])


def test_small_file_backed_preexperiment(tmp_path, sample, config):
    directory, _ = save_case(sample, config, tmp_path / "inputs")
    input_paths = [directory / name for name in ("instance.json", "manifest.json", "check.json")]
    original_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths]
    output = run_preexperiment(directory, MOSAConfig(max_evaluations=30), 9,
                               tmp_path / "preexperiments")
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    verification = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert summary["evaluations"] == 30 and summary["algorithm"] == "mosa_baseline"
    assert verification["valid"]
    assert (output / "trace.csv").stat().st_size < 10000
    assert (output / "archive.json").exists()
    assert (output / "archive_progress.csv").stat().st_size < 100000
    for filename in ("proposal_trace.csv", "violation_details.csv", "archive_rejections.csv"):
        assert (output / filename).is_file() and (output / filename).stat().st_size < 100000
        assert (output / filename).read_bytes().startswith(b"\xef\xbb\xbf")
    with (output / "proposal_trace.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert {"evaluations", "target_index", "target_id", "resource_type", "operation",
                "before_resource_id", "after_resource_id", "feasible", "archive_outcome"} <= set(reader.fieldnames)
        proposal_rows = list(reader)
    with (output / "violation_details.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert {"evaluations", "code", "target_id", "sensor_id", "command_id", "attacker_id",
                "resource_id", "load", "capacity", "probability", "threshold"} <= set(reader.fieldnames)
        detail_rows = list(reader)
    with (output / "archive_rejections.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert {"evaluations", "solution_sha256", "outcome", "archive_size_before",
                "archive_size_after"} <= set(reader.fieldnames)
        rejection_rows = list(reader)
    assert len(proposal_rows) == summary["counts"]["proposals"]
    assert len(detail_rows) == sum(summary["counts"]["violations"]["occurrence_count_by_code"].values())
    assert len(rejection_rows) == summary["counts"]["feasible_proposals"]
    assert all(row["target_id"].startswith("T") and row["resource_type"] in "SDA"
               for row in proposal_rows)
    assert all(row["code"].startswith("SOLUTION_") for row in detail_rows)
    assert not (output / "failure.json").exists()
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths] == original_hashes
    assert summary["input_integrity"]["unchanged"]
    assert summary["input_integrity"]["before"] == summary["input_integrity"]["after"]
    assert summary["initial_solution_sha256"] == solution_sha256(_initial(sample))
    assert set(summary["source_files_sha256"]) == set(preexperiment.SOURCE_FILES)
    assert {"config.py", "export.py"} <= set(summary["source_files_sha256"])
    assert all(len(value) == 64 for value in summary["source_files_sha256"].values())
    assert len(summary["source_bundle_sha256"]) == 64
    assert summary["algorithm_version"] == "mosa_baseline_v1"
    assert summary["implementation_version"] == "baseline_impl_v1.2"
    environment = summary["runtime_environment"]
    assert all(environment[key] for key in
               ("python_version", "os_name", "os_version", "architecture"))
    assert environment["runtime_dependencies"] == {}
    assert {"instance_id", "instance_sha256", "model_version", "algorithm", "search_seed",
            "status", "evaluations", "verification_evaluations", "elapsed_seconds",
            "archive_size", "counts", "config"} <= set(summary)
    with (output / "archive_progress.csv").open(encoding="utf-8-sig", newline="") as file:
        progress = list(csv.DictReader(file))
    assert {int(row["evaluations"]) for row in progress} == {1, 20, 30}
    assert all(len(row["solution_sha256"]) == 64 for row in progress)
    second = run_preexperiment(directory, MOSAConfig(max_evaluations=30), 9,
                               tmp_path / "preexperiments")
    assert second != output
    for filename in ("archive.json", "trace.csv", "archive_progress.csv", "verification.json",
                     "proposal_trace.csv", "violation_details.csv", "archive_rejections.csv"):
        assert (output / filename).read_bytes() == (second / filename).read_bytes()
    second_summary = json.loads((second / "run_summary.json").read_text(encoding="utf-8"))
    for key in ("instance_sha256", "manifest_sha256", "check_sha256", "initial_solution_sha256",
                "source_files_sha256", "source_bundle_sha256", "counts"):
        assert summary[key] == second_summary[key]


def test_source_bundle_is_stable_and_sensitive_to_a_source_change(tmp_path):
    source = Path(preexperiment.__file__).resolve().parent
    for name in preexperiment.SOURCE_FILES:
        shutil.copyfile(source / name, tmp_path / name)
    first = preexperiment._source_fingerprints(tmp_path)
    assert first == preexperiment._source_fingerprints(tmp_path)
    assert list(first[0]) == sorted(preexperiment.SOURCE_FILES)
    changed = tmp_path / "config.py"
    changed.write_bytes(changed.read_bytes() + b"\n# fingerprint test\n")
    second = preexperiment._source_fingerprints(tmp_path)
    assert first[0]["config.py"] != second[0]["config.py"]
    assert first[1] != second[1]


def test_preexperiment_rejects_tampered_saved_input_and_records_failure(tmp_path, sample, config):
    directory, _ = save_case(sample, config, tmp_path / "inputs")
    (directory / "check.json").write_text("{}", encoding="utf-8")
    root = tmp_path / "results"
    with pytest.raises(ValueError):
        run_preexperiment(directory, MOSAConfig(max_evaluations=5), 7, root)
    out = next(root.iterdir())
    failure = json.loads((out / "failure.json").read_text(encoding="utf-8"))
    assert failure["phase"] == "input_validation"
    assert not (out / "run_summary.json").exists()


def test_preexperiment_detects_input_change_during_run(tmp_path, sample, config, monkeypatch):
    directory, _ = save_case(sample, config, tmp_path / "inputs")
    original = preexperiment.run_mosa

    def changed_run(case, settings, seed, initial):
        result = original(case, settings, seed, initial)
        (directory / "check.json").write_text("{}", encoding="utf-8")
        return result

    monkeypatch.setattr(preexperiment, "run_mosa", changed_run)
    root = tmp_path / "results"
    with pytest.raises(ValueError, match="input files changed"):
        run_preexperiment(directory, MOSAConfig(max_evaluations=5), 7, root)
    failure = json.loads((next(root.iterdir()) / "failure.json").read_text(encoding="utf-8"))
    assert failure["status"] == "integrity_failed"
    assert not (next(root.iterdir()) / "run_summary.json").exists()


def test_preexperiment_rejects_output_inside_instance(tmp_path, sample, config):
    directory, _ = save_case(sample, config, tmp_path / "inputs")
    with pytest.raises(ValueError, match="outside"):
        run_preexperiment(directory, MOSAConfig(max_evaluations=5), 7,
                          directory / "preexperiments")


def test_cli_requires_explicit_instance_when_many_are_saved(tmp_path, monkeypatch):
    for name in ("one", "two"):
        folder = tmp_path / "outputs" / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(preexperiment, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["preexperiment"])
    with pytest.raises(SystemExit) as caught:
        preexperiment.main()
    assert caught.value.code == 2


def test_cli_auto_selects_only_instance_and_rejects_none(tmp_path, monkeypatch):
    monkeypatch.setattr(preexperiment, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["preexperiment"])
    with pytest.raises(SystemExit) as caught:
        preexperiment.main()
    assert caught.value.code == 2

    folder = tmp_path / "outputs" / "instances" / "only"
    folder.mkdir(parents=True)
    (folder / "instance.json").write_text("{}", encoding="utf-8")
    selected = []

    def fake_run(instance, settings, seed):
        selected.append(instance)
        return tmp_path / "result"

    monkeypatch.setattr(preexperiment, "run_preexperiment", fake_run)
    assert preexperiment.main() == 0
    assert selected == [folder]
