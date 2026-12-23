import hashlib
import json
from pathlib import Path

import pytest

from ssw_cg import apply_event, generate_candidates, load_environment
from ssw_cg.verification import verify_export


def test_e0_filters_only_intact_baseline_duplicates():
    case = load_environment()
    state = apply_event(case)
    filtered, statistics = generate_candidates(case, state, return_stats=True)
    complete = generate_candidates(case, state, exclude_baseline_duplicates=False)
    for task in case.tasks:
        task_id = task.task_id
        assert sum(c.path.resources == task.initial_path for c in complete[task_id]) == 1
        assert all(c.path.resources != task.initial_path for c in filtered[task_id])
        assert len(complete[task_id]) == len(filtered[task_id]) + 1
        assert statistics[task_id]["baseline_duplicate_filtered"] == 1
        assert [c.number for c in filtered[task_id]] == list(range(1, len(filtered[task_id]) + 1))
        row = statistics[task_id]
        assert row["enumerated_triplets"] == sum(row[key] for key in (
            "functional_reachability_filtered", "communication_filtered", "deadline_filtered",
            "baseline_duplicate_filtered", "final_candidates"))


def test_e5_recoverable_initial_path_is_a_candidate():
    case = load_environment()
    recoverable = apply_event(case, {"failed_links": ["DI:D03:I07"]})
    blocked = apply_event(case, {"failed_links": ["DI:D03:I07"],
                                 "blocked_links": ["DI:D03:I07"]})
    task = next(task for task in case.tasks if task.task_id == "T12")
    choices, statistics = generate_candidates(case, recoverable, return_stats=True)
    assert task.task_id in recoverable.affected_tasks
    assert any(choice.path.resources == task.initial_path for choice in choices[task.task_id])
    assert statistics[task.task_id]["baseline_duplicate_filtered"] == 0
    assert all(choice.path.resources != task.initial_path for choice in generate_candidates(case, blocked)[task.task_id])


@pytest.mark.parametrize("event", [f"E{number}" for number in range(7)])
def test_event_catalogue_statistics_and_baseline_encoding(event):
    case = load_environment()
    state = apply_event(case, Path("data/events") / f"{event}.json")
    catalogue, statistics = generate_candidates(case, state, return_stats=True)
    for task in case.tasks:
        choices = catalogue[task.task_id]
        row = statistics[task.task_id]
        assert [choice.number for choice in choices] == list(range(1, len(choices) + 1))
        assert row["enumerated_triplets"] == sum(row[key] for key in (
            "functional_reachability_filtered", "communication_filtered", "deadline_filtered",
            "baseline_duplicate_filtered", "final_candidates"))
        if task.task_id not in state.affected_tasks:
            assert all(choice.path.resources != task.initial_path for choice in choices)


def test_export_rejects_intact_baseline_duplicate_even_with_updated_hash(tmp_path):
    from ssw_cg.experiments import run_experiment

    output = tmp_path / "result"
    run_experiment({"event": "data/events/E0.json", "algorithms": ["proposed"],
                    "seeds": [7], "population_size": 20, "max_fes": 40}, output)
    assert verify_export(output)["valid"]
    path = output / "candidate_catalogue.json"
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    case = load_environment()
    catalogue["T01"].append(list(case.tasks[0].initial_path))
    path.write_text(json.dumps(catalogue), encoding="utf-8")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["catalogue_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_export(output)
    assert not report["valid"]
    assert any("T01: intact baseline path duplicated" in error
               for error in report["catalogue_errors"])
