from collections import Counter
from math import isclose
from pathlib import Path
import pytest

from ssw_cg import Problem, apply_event, generate_candidates, load_environment


def test_e0_zero_represents_original_network():
    case = load_environment()
    state = apply_event(case)
    problem = Problem(case, state, generate_candidates(case, state))
    decoded = problem.decode(problem.baseline_chromosome())
    assert all(decoded.completion.values())
    assert decoded.assignments == state.baseline_assignments
    assert decoded.active_links == state.baseline_active_links
    assert decoded.cost_breakdown["total_cost"] == 0
    assert all(decoded.paths[t.task_id].resources == t.initial_path for t in case.tasks)
    assert problem.evaluate(problem.baseline_chromosome()).objectives[0] < 0


def test_failed_sensor_preserves_healthy_bindings_and_replacement():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"]})
    problem = Problem(case, state, generate_candidates(case, state))
    baseline = problem.decode(problem.baseline_chromosome())
    assert baseline.assignments == state.baseline_assignments
    assert baseline.paths["T12"] is None
    assert baseline.times["T12"] is None
    assert baseline.loads == dict(Counter(v for v, _ in baseline.assignments))
    j = next(j for j, task in enumerate(case.tasks) if task.task_id == "T12")
    genes = list(problem.baseline_chromosome())
    genes[j] = problem.candidates["T12"][0].number
    decoded = problem.decode(tuple(genes))
    assert decoded.completion["T12"]
    assert {(v, "T12") for v in problem.candidates["T12"][0].path.resources} <= decoded.assignments
    assert decoded.loads == dict(Counter(v for v, _ in decoded.assignments))


@pytest.mark.parametrize("event_name", [f"E{i}" for i in range(7)])
def test_event_zero_chromosome_preserves_exact_healthy_bindings(event_name):
    case = load_environment()
    state = apply_event(case, Path("data/events") / f"{event_name}.json")
    problem = Problem(case, state, generate_candidates(case, state))
    decoded = problem.decode(problem.baseline_chromosome())
    assert decoded.assignments == state.baseline_assignments
    assert decoded.active_links == state.baseline_active_links
    assert decoded.loads == dict(Counter(v for v, _ in state.baseline_assignments))
    assert decoded.cost_breakdown["total_cost"] == 0
    assert {t for t, completed in decoded.completion.items() if not completed} == state.affected_tasks
