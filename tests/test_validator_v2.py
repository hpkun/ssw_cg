from copy import deepcopy
from dataclasses import replace

from ssw_cg.config import config_hash
from ssw_cg.validator_v2 import validate_case_v2, validate_witness_v2


def test_v2_l1_rejects_wrong_dimensions_and_bool_matrix(sample_v2, config_v2):
    case = sample_v2.case
    short = replace(case, B_TS=case.B_TS[:-1])
    report = validate_case_v2(short, config_v2)
    assert not report.layers["L1"] and not report.layers["L2"]
    assert any(item["code"] == "L1_RELATION_MATRIX" and item["matrix"] == "B_TS"
               for item in report.errors)
    binary = list(case.A_SD)
    binary[0] = (True, *binary[0][1:])
    report = validate_case_v2(replace(case, A_SD=tuple(binary)), config_v2)
    assert any(item["code"] == "L1_RELATION_MATRIX" for item in report.errors)
    wrong = replace(case, capability_A=case.capability_A[:-1])
    assert any(item["code"] == "L1_CAPABILITY_MATRIX"
               for item in validate_case_v2(wrong, config_v2).errors)


def test_v2_l2_needs_paths_and_capacity_but_not_every_node_connected(sample_v2, config_v2):
    case = sample_v2.case
    absent = replace(case, B_TS=((0,) * 10, *case.B_TS[1:]))
    report = validate_case_v2(absent, config_v2)
    assert report.layers == {"L1": True, "L2": False, "L3": False}
    assert any(item["code"] == "L2_PATH_CLOSURE" for item in report.errors)
    limited = replace(case, resources=tuple(
        replace(node, capacity=2) if node.resource_type == "D" else node
        for node in case.resources))
    report = validate_case_v2(limited, config_v2)
    assert any(item["code"] == "L2_CAPACITY_TOTAL" for item in report.errors)
    assert not report.layers["L2"]

    sd = tuple(tuple(0 if d == 3 else value for d, value in enumerate(row)) for row in case.A_SD)
    da = tuple(tuple(0 if d == 3 or a == 11 else value for a, value in enumerate(row))
               for d, row in enumerate(case.A_DA))
    fast_config = deepcopy(config_v2)
    fast_config["max_local_candidates_per_target"] = 5
    fast_config["feasibility_node_limit"] = 1
    digest = config_hash(fast_config)
    unused = replace(case, A_SD=sd, A_DA=da, config_hash=digest,
                     instance_id=f"base_v2_seed_{case.seed:04d}_{digest[:8]}")
    assert validate_case_v2(unused, fast_config).layers["L2"]


def test_v2_l3_capacity_conflict_and_bounded_search(sample_v2, config_v2):
    case = sample_v2.case
    restricted = replace(case, B_TS=tuple((1,) * 10 for _ in range(20)),
                         A_SD=tuple((1, 0, 0, 0) for _ in range(10)),
                         A_DA=((1,) * 12, (0,) * 12, (0,) * 12, (0,) * 12),
                         B_AT=tuple((1,) * 20 for _ in range(12)),
                         resources=tuple(replace(node, capacity=10)
                                         if node.resource_type == "D" else node
                                         for node in case.resources))
    config = deepcopy(config_v2)
    config["max_local_candidates_per_target"] = 5
    config["feasibility_node_limit"] = 30
    # Rebind the configuration digest so L1 assesses this modified test instance.
    restricted = replace(restricted, config_hash=config_hash(config),
                         instance_id=f"base_v2_seed_{case.seed:04d}_{config_hash(config)[:8]}")
    report = validate_case_v2(restricted, config)
    assert report.layers["L1"] and report.layers["L2"] and not report.layers["L3"]
    assert report.feasibility_status == "未验证" and report.search_nodes <= 30
    assert report.candidate_truncated


def test_v2_l2_probability_upper_bound_is_only_necessary(sample_v2, config_v2):
    case = sample_v2.case
    one_path = replace(
        case,
        targets=tuple(replace(target, success_threshold=0.6) for target in case.targets),
        capability_S=tuple((0.7,) * 20 for _ in range(10)),
        capability_D=tuple((0.7,) * 20 for _ in range(4)),
        capability_A=tuple((0.7,) * 20 for _ in range(12)),
        B_TS=tuple((1,) + (0,) * 9 for _ in range(20)),
        A_SD=((1, 0, 0, 0), *((0,) * 4 for _ in range(9))),
        A_DA=((1,) + (0,) * 11, *((0,) * 12 for _ in range(3))),
        B_AT=((1,) * 20, *((0,) * 20 for _ in range(11))),
    )
    report = validate_case_v2(one_path, config_v2)
    assert report.layers == {"L1": True, "L2": False, "L3": False}
    assert report.potential_path_counts == [1] * 20
    assert any(item["code"] == "L2_PROBABILITY_UPPER_BOUND" for item in report.errors)


def test_v2_witness_independent_recheck_and_tampering(sample_v2):
    case = sample_v2.case
    certificate = sample_v2.check.certificate
    errors, loads = validate_witness_v2(case, certificate, sample_v2.check.witness_loads)
    assert not errors and loads == sample_v2.check.witness_loads
    bad = deepcopy(certificate)
    bad[0]["sensors"] = [999]
    assert validate_witness_v2(case, bad)[0]
    bad[0]["sensors"] = []
    assert validate_witness_v2(case, bad)[0]
    bad[0]["sensors"] = [0, 0]
    assert validate_witness_v2(case, bad)[0]
    wrong_loads = deepcopy(loads)
    wrong_loads["D"][0] += 1
    assert any(item["code"] == "L3_WITNESS_LOADS"
               for item in validate_witness_v2(case, certificate, wrong_loads)[0])
