from ssw_cg import Problem, apply_event, generate_candidates, load_environment
from ssw_cg.nsga2 import run as nsga2_run
from ssw_cg.proposed import run as proposed_run


def problem():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"]})
    return Problem(case, state, generate_candidates(case, state))


def test_common_initial_individual_and_ablation_zero():
    p = problem()
    base, history = nsga2_run(p, 3, 20, 20)
    a0, other = proposed_run(p, 3, 20, 20, hybrid=False, guided=False, repair=False)
    assert [(x.chromosome, x.objectives) for x in base] == [(x.chromosome, x.objectives) for x in a0]
    assert history[0]["first_feasible_fes"] == other[0]["first_feasible_fes"] == 1
    assert history[0]["initial_unique_count"] + history[0]["initial_duplicate_count"] == 20
    assert history[0]["first_recovery_fes"] is None or history[0]["first_recovery_fes"] >= 2


def test_hybrid_and_repair_exact_budget():
    p = problem()
    _, history = proposed_run(p, 5, 20, 47, repair=True)
    assert history[-1]["fes"] == 47
    assert 0 < history[0]["initial_unique_ratio"] <= 1
