import json

from ssw_cg.statistics import select_representative, summarize
from ssw_cg import Problem, apply_event, generate_candidates, load_environment


def test_nonfinite_run_is_accounted_for():
    rows = [{"algorithm": "a", "seed": 1, "HV": 1.0},
            {"algorithm": "a", "seed": 2, "HV": float("inf")},
            {"algorithm": "b", "seed": 1, "HV": 2.0},
            {"algorithm": "b", "seed": 2, "HV": 3.0}]
    descriptions, _ = summarize(rows)
    row = next(r for r in descriptions if r["metric"] == "HV" and r["algorithm"] == "a")
    assert row["n_total"] == 2 and row["n_valid"] == 1 and row["n_invalid"] == 1
    assert json.loads(row["invalid_seeds"]) == [2]


def test_representative_order_is_deterministic():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"]})
    problem = Problem(case, state, generate_candidates(case, state))
    baseline = {"chromosome": json.dumps(problem.baseline_chromosome()), "F2": 0, "F3": 1}
    j = next(j for j, t in enumerate(case.tasks) if t.task_id == "T12")
    genes = list(problem.baseline_chromosome())
    genes[j] = 1
    recovered = {"chromosome": json.dumps(genes), "F2": 100, "F3": 100}
    assert select_representative([baseline, recovered], problem) == recovered
