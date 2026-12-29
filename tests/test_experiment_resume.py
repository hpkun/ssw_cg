import csv
import json

import pytest

from ssw_cg.analyze_benchmark import analyze
from ssw_cg.experiment_benchmark import _checkpoints, load_experiment_config, run_experiment
import ssw_cg.experiment_benchmark as experiment


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize("damage", ("missing_front", "bad_front", "missing_checkpoint",
                                    "bad_last_checkpoint", "summary_only"))
def test_resume_repairs_only_incomplete_run(tmp_path, monkeypatch, damage):
    config = load_experiment_config()
    folder = run_experiment("smoke", config, root=tmp_path)
    final_path = folder / "final_fronts.jsonl"
    progress_path = folder / "progress_fronts.jsonl"
    final = _read_jsonl(final_path)
    progress = _read_jsonl(progress_path)
    if damage == "missing_front":
        final.remove(next(row for row in final if row["algorithm"] == "MOSA"))
    elif damage == "bad_front":
        next(row for row in final if row["algorithm"] == "MOSA")["objective_vector"][0] += 1
    elif damage == "missing_checkpoint":
        progress.remove(next(row for row in progress if row["algorithm"] == "MOSA"
                             and row["iteration"] == 1))
    elif damage == "bad_last_checkpoint":
        next(row for row in progress if row["algorithm"] == "MOSA"
             and row["iteration"] == 2)["front"][0][0] += 1
    elif damage == "summary_only":
        final = [row for row in final if row["algorithm"] != "MOSA"]
        progress = [row for row in progress if row["algorithm"] != "MOSA"]
    _write_jsonl(final_path, final)
    _write_jsonl(progress_path, progress)
    calls = {"MOSA": 0, "NSGA-II": 0}
    original_mosa, original_nsga = experiment.run_mosa, experiment.run_nsga2

    def mosa(*args, **kwargs):
        calls["MOSA"] += 1
        return original_mosa(*args, **kwargs)

    def nsga(*args, **kwargs):
        calls["NSGA-II"] += 1
        return original_nsga(*args, **kwargs)

    monkeypatch.setattr(experiment, "run_mosa", mosa)
    monkeypatch.setattr(experiment, "run_nsga2", nsga)
    run_experiment("smoke", config, root=tmp_path, resume=folder)
    assert calls == {"MOSA": 1, "NSGA-II": 0}
    with (folder / "run_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 2
    assert len([row for row in _read_jsonl(progress_path) if row["algorithm"] == "MOSA"]) == 3
    analyze(folder)


def test_resume_skips_verified_complete_runs(tmp_path, monkeypatch):
    config = load_experiment_config()
    folder = run_experiment("smoke", config, root=tmp_path)

    def unexpected(*args, **kwargs):
        raise AssertionError("Completed run was repeated")

    monkeypatch.setattr(experiment, "run_mosa", unexpected)
    monkeypatch.setattr(experiment, "run_nsga2", unexpected)
    run_experiment("smoke", config, root=tmp_path, resume=folder)
    assert len(_checkpoints(1200, 50)) == 51
