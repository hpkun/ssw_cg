from dataclasses import replace
from math import isclose, isfinite

import pytest

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.generator import generate_verified_case
from ssw_cg.models import ConstructionSolution, Resource, SyntheticCase, Target
from ssw_cg.validator import validate_case, validate_witness


def manual_case():
    return SyntheticCase("synthetic_case_v1", "construction_v1", "manual", 1, "base", "manual",
                         (Resource("S01", "S", 2, 100, .2), Resource("D01", "D", 2, 200, .3),
                          Resource("A01", "A", 2, 300, .4), Resource("A02", "A", 2, 400, .5)),
                         (Target("T01", 700, .5),), ((.8,),), ((.9,),), ((.5,), (.4,)),
                         ((1,),), ((1, 1),), 1.0)


def codes(result):
    return {violation["code"] for violation in result.violations}


def test_manual_two_attacker_case_matches_all_formulas():
    case = manual_case()
    solution = ConstructionSolution((0,), (0,), ((0, 1),))
    result = evaluate_solution(case, solution)
    assert result.structure_valid and result.feasible
    assert isclose(result.target_probabilities[0], .504)
    assert isclose(result.strike_benefit, 352.8)
    assert result.resource_cost == 1000
    assert result.exposure_risk == 1
    assert result.concentration == .5
    assert result.damage_threat == 1.5
    assert all(isclose(a, b) for a, b in zip(result.minimization_vector, (-352.8, 1000, 1.5)))
    assert result.loads == {"S": (1,), "D": (1,), "A": (1, 1)}


@pytest.mark.parametrize("solution,code", [
    (ConstructionSolution((), (0,), ((0,),)), "SOLUTION_LENGTH"),
    (ConstructionSolution((0,), ((0, 0),), ((0,),)), "SOLUTION_INDEX"),
    (ConstructionSolution((0,), (0,), ((),)), "SOLUTION_ATTACKER_SET"),
    (ConstructionSolution((0,), (0,), ((0, 0),)), "SOLUTION_ATTACKER_SET"),
    (ConstructionSolution((True,), (0,), ((0,),)), "SOLUTION_INDEX"),
    (ConstructionSolution((9,), (0,), ((0,),)), "SOLUTION_INDEX"),
])
def test_unparseable_solutions_have_no_objectives(solution, code):
    result = evaluate_solution(manual_case(), solution)
    assert not result.structure_valid and not result.feasible
    assert code in codes(result)
    assert result.minimization_vector is None and result.strike_benefit is None


def test_structural_validity_does_not_hide_constraint_errors():
    case = manual_case()
    solution = ConstructionSolution((0,), (0,), ((0, 1),))
    for changed, expected in (
        (replace(case, R=((0,),)), "SOLUTION_R_LINK"),
        (replace(case, C=((1, 0),)), "SOLUTION_C_LINK"),
        (replace(case, resources=(replace(case.resources[0], capacity=0),) + case.resources[1:]),
         "SOLUTION_CAPACITY"),
        (replace(case, targets=(replace(case.targets[0], damage_threshold=.51),)),
         "SOLUTION_THRESHOLD"),
    ):
        result = evaluate_solution(changed, solution)
        assert result.structure_valid and not result.feasible
        assert expected in codes(result)
        assert result.minimization_vector is not None


def test_cost_is_per_task_but_risk_is_per_enabled_node():
    case = manual_case()
    two_targets = replace(case, targets=(case.targets[0], case.targets[0]),
                          p_S=((.8, .8),), p_D=((.9, .9),),
                          p_A=((.5, .5), (.4, .4)))
    solution = ConstructionSolution((0, 0), (0, 0), ((0,), (0,)))
    result = evaluate_solution(two_targets, solution)
    assert result.resource_cost == 2 * (100 + 200 + 300)
    assert isclose(result.exposure_risk, (.2 + .3 + .4) / 1.4)
    assert result.concentration == 1
    assert result.loads["A"] == (2, 0)


def test_zero_total_risk_is_rejected_at_instance_and_solution_boundary(sample, config):
    case = replace(sample.case, resources=tuple(replace(node, exposure_risk=0)
                                                 for node in sample.case.resources))
    report = validate_case(case, config)
    assert not report.layers["L1"]
    assert any(error["code"] == "L1_RISK_DENOMINATOR" for error in report.errors)
    solution = ConstructionSolution.from_certificate(sample.check.certificate)
    evaluated = evaluate_solution(case, solution)
    assert "CASE_RISK_DENOMINATOR" in codes(evaluated)
    assert evaluated.damage_threat is None and not evaluated.feasible


def test_certificate_and_evaluator_use_the_same_constraints(sample):
    solution = ConstructionSolution.from_certificate(sample.check.certificate)
    result = evaluate_solution(sample.case, solution)
    errors, loads = validate_witness(sample.case, sample.check.certificate)
    assert result.feasible and not errors
    assert loads == {kind: list(values) for kind, values in result.loads.items()}


@pytest.mark.parametrize("seed", list(range(1001, 1011)))
def test_all_ten_seeded_certificates_evaluate_feasibly(config, seed):
    generated = generate_verified_case(config, seed)
    solution = ConstructionSolution.from_certificate(generated.check.certificate)
    result = evaluate_solution(generated.case, solution)
    assert result.structure_valid and result.feasible
    assert len(result.target_probabilities) == 20
    assert all(isfinite(value) for value in (result.strike_benefit, result.resource_cost,
                                             result.damage_threat, *result.minimization_vector))
    assert result.loads == {kind: tuple(values) for kind, values in generated.check.witness_loads.items()}
