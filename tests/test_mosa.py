import json
from dataclasses import replace

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.export import save_case
from ssw_cg.models import ConstructionSolution
from ssw_cg.mosa import MOSAConfig, run_mosa, verify_archive
from ssw_cg.pareto import ArchiveMember
from ssw_cg.preexperiment import run_preexperiment


def _initial(sample):
    return ConstructionSolution.from_certificate(sample.check.certificate)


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


def test_invalid_budget_and_missing_or_bad_initial_solution(sample):
    initial = _initial(sample)
    with pytest.raises(ValueError, match="max_evaluations"):
        run_mosa(sample.case, MOSAConfig(max_evaluations=0), 7, initial)
    with pytest.raises(ValueError, match="initial solution"):
        run_mosa(sample.case, MOSAConfig(), 7, None)
    with pytest.raises(ValueError, match="initial solution"):
        run_mosa(sample.case, MOSAConfig(), 7, ConstructionSolution((), (), ()))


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
    output = run_preexperiment(directory, MOSAConfig(max_evaluations=30), 9,
                               tmp_path / "preexperiments")
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    verification = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert summary["evaluations"] == 30 and summary["algorithm"] == "mosa_baseline"
    assert verification["valid"]
    assert (output / "trace.csv").stat().st_size < 10000
    assert (output / "archive.json").exists()
