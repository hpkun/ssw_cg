from dataclasses import replace

import pytest

from ssw_cg.evaluation_v2 import (enumerate_valid_paths, evaluate_solution_v2,
                                  path_success_probability, target_success_probability)
from ssw_cg.models_v2 import (ConstructionSolutionV2, ResourceV2, SyntheticCaseV2, TargetV2)


def hand_case() -> SyntheticCaseV2:
    resources = tuple(ResourceV2(name, name[0], 1, cost) for name, cost in
                      (("S01", 10), ("S02", 20), ("D01", 30), ("D02", 40),
                       ("A01", 50), ("A02", 60)))
    return SyntheticCaseV2("synthetic_case_v2g1", "construction_v2", "v2g1", "manual", 0,
                           "manual", "manual", resources, (TargetV2("T01", 1000, 0.5),),
                           ((0.8,), (0.7,)), ((0.9,), (0.8,)), ((0.5,), (0.4,)),
                           ((1, 1),), ((1, 0), (0, 1)), ((1, 0), (0, 1)), ((1,), (1,)))


def test_two_valid_paths_probability_and_three_objectives():
    case = hand_case()
    solution = ConstructionSolutionV2(((0, 1),), ((0, 1),), ((0, 1),))
    assert enumerate_valid_paths(case, solution, 0) == ((0, 0, 0), (1, 1, 1))
    assert path_success_probability(case, 0, 0, 0, 0) == pytest.approx(0.36)
    assert target_success_probability(case, solution, 0) == pytest.approx((0.50336, 2))
    result = evaluate_solution_v2(case, solution)
    assert result.feasible and result.target_path_counts == (2,)
    assert result.target_probabilities == pytest.approx((0.50336,))
    assert result.strike_benefit == pytest.approx(503.36)
    assert result.resource_cost == 210
    assert result.strike_concentration == pytest.approx(0.5)
    assert result.minimization_vector == pytest.approx((-503.36, 210, 0.5))
    assert result.loads == {"S": (1, 1), "D": (1, 1), "A": (1, 1)}


def test_missing_path_and_invalid_structure():
    case = hand_case()
    missing = evaluate_solution_v2(case, ConstructionSolutionV2(((0,),), ((1,),), ((1,),)))
    assert missing.structure_valid and not missing.feasible
    assert missing.target_probabilities == (0.0,) and missing.target_path_counts == (0,)
    assert {item["code"] for item in missing.violations} == {"PATH_CLOSURE", "PROBABILITY_THRESHOLD"}
    invalid = evaluate_solution_v2(case, ConstructionSolutionV2(((True,),), ((0,),), ((0,),)))
    assert not invalid.structure_valid and invalid.minimization_vector is None
    duplicate = evaluate_solution_v2(case, ConstructionSolutionV2(((0, 0),), ((0,),), ((0,),)))
    assert not duplicate.structure_valid and duplicate.loads is None


def test_shared_node_counts_once_per_target_but_twice_across_targets():
    case = replace(hand_case(), A_DA=((1, 0), (1, 0)))
    shared = ConstructionSolutionV2(((0, 1),), ((0, 1),), ((0,),))
    evaluated = evaluate_solution_v2(case, shared)
    assert evaluated.feasible and evaluated.target_path_counts == (2,)
    assert evaluated.target_probabilities[0] == pytest.approx(1 - (1 - 0.36) * (1 - 0.28))
    assert evaluated.loads["A"] == (1, 0)
    assert evaluated.strike_concentration == pytest.approx(1.0)

    two_targets = replace(hand_case(), targets=(TargetV2("T01", 1000, 0.3),
                                                TargetV2("T02", 1000, 0.3)),
                          capability_S=((0.8, 0.8), (0.7, 0.7)),
                          capability_D=((0.9, 0.9), (0.8, 0.8)),
                          capability_A=((0.5, 0.5), (0.4, 0.4)),
                          B_TS=((1, 1), (1, 1)), B_AT=((1, 1), (1, 1)))
    assignment = ConstructionSolutionV2(((0,), (0,)), ((0,), (0,)), ((0,), (0,)))
    result = evaluate_solution_v2(two_targets, assignment)
    assert not result.feasible and result.loads == {"S": (2, 0), "D": (2, 0), "A": (2, 0)}
    assert result.resource_cost == 180
    assert sum(item["code"] == "CAPACITY_EXCEEDED" for item in result.violations) == 3
