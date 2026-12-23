from collections import Counter
from dataclasses import replace
from math import exp, isclose
import json
from pathlib import Path

import pytest

from ssw_cg import Problem, apply_event, generate_candidates, load_environment
from ssw_cg.environment import detection_probability
from ssw_cg.verification import verify


def test_relation_schema_and_detection_probability():
    case = load_environment()
    assert case.environment_id == "air_defense_32_v2"
    assert (case.width_km, case.height_km, len(case.nodes), len(case.tasks)) == (350, 350, 32, 12)
    assert Counter(edge.relation for edge in case.edges.values()) == {"TS": 35, "SD": 21, "DI": 32, "IT": 91}
    assert all(not hasattr(node, "capability") and not hasattr(node, "use_cost")
               for node in case.nodes.values())
    assert detection_probability(0, 180) == 1
    assert isclose(detection_probability(180, 180), exp(-.69))
    assert detection_probability(0, 180) > detection_probability(90, 180) > detection_probability(180, 180)
    assert detection_probability(181, 180) == 0


def test_zero_task_weight_is_rejected(tmp_path):
    source = Path(__file__).resolve().parents[1] / "data/air_defense_32.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["tasks"][0]["weight"] = 0
    changed = tmp_path / "zero_weight.json"
    changed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="task weights must be positive"):
        load_environment(changed)


def test_zero_genes_preserve_intact_baseline_and_event_loss_is_free():
    case = load_environment()
    state = apply_event(case)
    problem = Problem(case, state, generate_candidates(case, state))
    zero = (0,) * 12
    result = problem.evaluate(zero)
    assert result.objectives[0] == -12 and result.objectives[1] == 0
    assert isclose(result.objectives[2], sum(problem.decode(zero).times.values()))
    assert verify(case, state, problem.candidates, zero, result.objectives)["valid"]
    failed = apply_event(case, {"failed_nodes": ["S01"]})
    after = Problem(case, failed, generate_candidates(case, failed))
    assert after.evaluate(zero).objectives[1] == 0
    assert sum(after.decode(zero).completion.values()) < 12


def test_weighted_completion_and_cumulative_delay():
    case = load_environment()
    ordinary = apply_event(case)
    affected = replace(ordinary, affected_tasks=frozenset(t.task_id for t in case.tasks),
                       baseline_assignments=frozenset(), baseline_active_links=frozenset(),
                       baseline_enabled_resources=frozenset())
    problem = Problem(case, affected, generate_candidates(case, affected))
    genes = (1,) * 5 + (0,) * 7
    decoded = problem.decode(genes)
    result = problem.evaluate(genes)
    assert result.objectives[0] == -5
    assert isclose(result.objectives[2], sum(decoded.times[t.task_id] for t in case.tasks[:5]))
    assert "use_cost" not in decoded.cost_breakdown
    assert isclose(result.objectives[1], sum(v for k, v in decoded.cost_breakdown.items() if k != "total_cost"))
    assert verify(case, affected, problem.candidates, genes, result.objectives)["valid"] == (result.cv == 0)
    null = problem.evaluate((0,) * 12)
    assert null.objectives[0] == 0
    assert null.objectives[2] == sum(t.deadline_s for t in case.tasks) + 1
