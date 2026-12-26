from copy import deepcopy
from math import isfinite

import pytest

from ssw_cg.config import canonical_json
from ssw_cg.generator import generate_case, generate_verified_case


def test_generated_shape_ids_and_ranges(sample, config):
    case = sample.case
    assert len(case.resources) == 26 and len(case.targets) == 20
    assert [node.resource_id for node in case.resources] == (
        [f"S{i:02d}" for i in range(1, 11)] +
        [f"D{i:02d}" for i in range(1, 5)] +
        [f"A{i:02d}" for i in range(1, 13)])
    assert [target.target_id for target in case.targets] == [f"T{i:02d}" for i in range(1, 21)]
    assert (len(case.R), len(case.R[0]), len(case.C), len(case.C[0])) == (10, 4, 4, 12)
    assert all(value in (0, 1) and type(value) is int for row in (*case.R, *case.C) for value in row)
    assert all(sum(row) == config["relation"]["sensor_command_degree"] for row in case.R)
    assert all(sum(case.C[d][a] for d in range(4)) == config["relation"]["attacker_command_degree"]
               for a in range(12))
    assert all(isfinite(value) and .8 <= value <= .9
               for matrix in (case.p_S, case.p_D, case.p_A) for row in matrix for value in row)
    assert all(2 <= node.capacity <= 10 and 100 <= node.call_cost <= 800 and
               0 <= node.exposure_risk <= 1 for node in case.resources)


def test_seed_and_config_control_canonical_instance(config):
    one = generate_case(config, 1001)
    again = generate_case(config, 1001)
    other = generate_case(config, 1002)
    assert canonical_json(one.to_dict()) == canonical_json(again.to_dict())
    assert canonical_json(one.to_dict()) != canonical_json(other.to_dict())
    changed = deepcopy(config)
    changed["relation"]["sensor_command_degree"] = 3
    varied = generate_case(changed, 1001)
    assert varied.instance_id != one.instance_id
    assert canonical_json(varied.to_dict()) != canonical_json(one.to_dict())


def test_retry_limit_reports_failure(config, monkeypatch):
    changed = deepcopy(config)
    changed["max_attempts_per_seed"] = 2
    monkeypatch.setattr("ssw_cg.generator.validate_case", lambda case, config:
                        type("R", (), {"feasibility_status": "未验证", "errors": [{"message": "测试失败"}]})())
    with pytest.raises(RuntimeError, match="2 次采样"):
        generate_verified_case(changed, 1001)
