from ssw_cg import Problem, apply_event, generate_candidates, load_environment
from ssw_cg.nsga2 import run
from ssw_cg.verification import verify


def test_fixed_case_and_baseline():
    case = load_environment()
    state = apply_event(case)
    assert len(case.nodes) == 32 and len(case.tasks) == 12
    assert all(case.edges[k].relation in ("SD", "DI") for k in case.initial_active_links)
    assert len(case.initial_active_links) < len(case.allowed_links)
    problem = Problem(case, state, generate_candidates(case, state))
    genes = problem.baseline_chromosome()
    result = problem.evaluate(genes)
    assert result.cv == 0 and result.objectives[1] == 0
    assert verify(case, state, problem.candidates, genes, result.objectives)["valid"]


def test_failure_and_null_solution():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"], "failed_links": []})
    assert "S01" not in state.available_nodes
    problem = Problem(case, state, generate_candidates(case, state))
    assert all("S01" not in c.path.resources for choices in problem.candidates.values() for c in choices)
    null = problem.evaluate((0,) * 12)
    assert null.objectives[0] < 0 and null.objectives[2] < problem.null_time
    assert verify(case, state, problem.candidates, null.chromosome, null.objectives)["valid"]


def test_link_failure_keeps_resource_enabled():
    case = load_environment()
    state = apply_event(case, {"failed_links": ["SD:S01:D03"]})
    assert "SD:S01:D03" in state.failed_links
    assert "SD:S01:D03" in state.candidate_links
    assert "SD:S01:D03" not in state.baseline_active_links
    assert "S01" in state.baseline_enabled_resources


def test_invalid_failure_rejected():
    import pytest
    case = load_environment()
    with pytest.raises(ValueError):
        apply_event(case, {"failed_links": ["TS:T01:S01"]})


def test_budget_reproducible():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"]})
    problem = Problem(case, state, generate_candidates(case, state))
    a, ah = run(problem, 7, 12, 24)
    b, bh = run(problem, 7, 12, 24)
    assert ah[-1]["fes"] == bh[-1]["fes"] == 24
    assert [(p.chromosome, p.objectives) for p in a] == [(p.chromosome, p.objectives) for p in b]
    assert all(verify(case, state, problem.candidates, p.chromosome, p.objectives)["valid"] for p in a)


def test_nonfinite_parameters_rejected(tmp_path):
    import json
    import pytest
    from ssw_cg.environment import configure_case

    case = load_environment()
    for value in (float("nan"), float("inf"), float("-inf"), -1):
        with pytest.raises(ValueError):
            configure_case(case, {"link_cost_log_coefficient": value})
    source = json.loads(open("data/air_defense_32.json", encoding="utf-8").read())
    source["assumptions"]["task_bind_cost"] = float("nan")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        load_environment(path)
