from math import isclose, log1p

from ssw_cg import Problem, apply_event, generate_candidates, load_environment
from ssw_cg.metrics import hv3, igd_plus
from ssw_cg.models import Individual
from ssw_cg.nsga2 import crowding, dominates
from ssw_cg.verification import verify


def _gene(problem, task_id, resources):
    return next(c.number for c in problem.candidates[task_id] if c.path.resources == resources)


def test_partial_bindings_survive_sensor_failure():
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S01"]})
    assert ("S01", "T12") not in state.baseline_assignments
    assert ("D03", "T12") in state.baseline_assignments
    assert ("I07", "T12") in state.baseline_assignments
    assert "T12" in state.affected_tasks
    assert state.baseline_paths["T12"].resources == ("S01", "D03", "I07")


def test_recoverable_and_blocked_communication():
    case = load_environment()
    recoverable = apply_event(case, {"failed_links": ["DI:D03:I07"]})
    blocked = apply_event(case, {"failed_links": ["DI:D03:I07"],
                                 "blocked_links": ["DI:D03:I07"]})
    assert "DI:D03:I07" in recoverable.recoverable_links
    assert "DI:D03:I07" in recoverable.candidate_links
    assert "DI:D03:I07" not in recoverable.baseline_active_links
    assert "DI:D03:I07" not in blocked.candidate_links
    assert ("I07", "T12") in recoverable.baseline_assignments
    assert ("D03", "T12") in recoverable.baseline_assignments


def test_distance_cost_and_rebuild_time():
    case = load_environment()
    edge = case.edges["DI:D03:I07"]
    assert isclose(edge.change_cost, 1 + .02 * log1p(edge.distance_km))
    state = apply_event(case, {"failed_links": ["DI:D03:I07"]})
    problem = Problem(case, state, generate_candidates(case, state))
    genes = [0] * 12
    genes[11] = _gene(problem, "T12", ("S01", "D03", "I07"))
    decoded = problem.decode(tuple(genes))
    assert decoded.new_links == {"DI:D03:I07"}
    assert decoded.new_resources == set()
    assert decoded.new_assignments == set()
    assert isclose(decoded.cost_breakdown["link_cost"], edge.change_cost)
    result = problem.evaluate(tuple(genes))
    assert verify(case, state, problem.candidates, tuple(genes), result.objectives)["valid"]


def test_deadline_filters_all_tasks():
    case = load_environment()
    _, stats = generate_candidates(case, apply_event(case), return_stats=True)
    assert any(row["deadline_filtered"] > 0 for row in stats.values())
    assert all(row["enumerated_triplets"] == sum(row[k] for k in
               ("functional_reachability_filtered", "communication_filtered", "deadline_filtered",
                "baseline_duplicate_filtered", "final_candidates"))
               for row in stats.values())


def test_constraint_tie_and_flat_crowding():
    a = Individual((0,), (1, 1, 1), 1)
    b = Individual((1,), (2, 2, 2), 1)
    assert dominates(a, b)
    group = [Individual((i,), (0, 0, 0), 0) for i in range(3)]
    crowding(group)
    assert all(p.crowding == 0 for p in group)


def test_igd_plus_and_hv_manual():
    assert isclose(igd_plus([(0.5, 0.5, 0.5)], [(0, 0, 0)]), 3 ** .5 / 2)
    assert isclose(hv3([(0.5, 0.5, 0.5)], (1, 1, 1)), .125)


def test_export_tamper_detection(tmp_path):
    import csv
    import gzip
    import json
    from ssw_cg.experiments import run_experiment
    from ssw_cg.verification import verify_export

    out = tmp_path / "result"
    run_experiment({"event": "data/events/node_failure.json", "algorithms": ["proposed"],
                    "seeds": [7], "population_size": 20, "max_fes": 40}, out)
    assert verify_export(out)["valid"]
    path = out / "pareto_solutions.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows
    rows[0]["loads"] = json.dumps({"S01": 99})
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    report = verify_export(out)
    assert not report["valid"]
    assert any("loads mismatch" in str(e) for e in report["errors"])


def test_repair_variant_keeps_exact_budget():
    from ssw_cg.proposed import run
    case = load_environment()
    state = apply_event(case, {"failed_nodes": ["S07"]})
    problem = Problem(case, state, generate_candidates(case, state))
    front, history = run(problem, 3, 20, 47, hybrid=False, guided=False, repair=True)
    assert history[-1]["fes"] == 47
    assert all(member.cv == 0 for member in front)


def test_paired_statistics_known_case():
    from ssw_cg.statistics import bootstrap_ci, rank_biserial, summarize
    rows = []
    for seed in range(4):
        rows.extend(({"algorithm": "a", "seed": seed, "HV": seed + 1.0},
                     {"algorithm": "b", "seed": seed, "HV": seed + 2.0}))
    descriptions, tests = summarize(rows)
    assert next(r for r in descriptions if r["algorithm"] == "a" and r["metric"] == "HV")["median"] == 2.5
    test = next(r for r in tests if r["metric"] == "HV")
    assert isclose(test["p"], .125)
    assert test["p_holm"] == test["p"]
    assert rank_biserial([-1, -1, -1, -1]) == -1
    assert bootstrap_ci([1, 1, 1]) == (1, 1)


def test_sensitivity_overrides_preserve_base():
    from ssw_cg.environment import configure_case
    case = load_environment()
    varied = configure_case(case, {"weight_mode": "threat",
                                   "link_cost_log_coefficient": .04})
    assert case.tasks[0].weight == 1
    assert varied.tasks[0].weight == .5
    assert varied.tasks[-1].weight == 1
    assert varied.edges["DI:D03:I07"].change_cost > case.edges["DI:D03:I07"].change_cost
