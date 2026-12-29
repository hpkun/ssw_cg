from copy import deepcopy

import pytest

from ssw_cg.config_v2 import (load_config_v2, model_config_hash, run_config_hash,
                              validate_config_v2)


def test_v2_default_matches_model(config_v2):
    assert load_config_v2() == config_v2
    assert config_v2["counts"] == {"S": 10, "D": 4, "A": 12, "T": 20}
    assert config_v2["relation_generation"] == {"method": "uniform_binary"}
    assert config_v2["ranges"] == {"capability": [0.7, 0.9], "target_value": [600, 900],
                                   "success_threshold": [0.4, 0.6], "call_cost": [100, 800],
                                   "capacity": [2, 10]}
    assert len(model_config_hash(config_v2)) == len(run_config_hash(config_v2)) == 64


@pytest.mark.parametrize("change", [
    lambda value: value.update(mu=1),
    lambda value: value["counts"].update(S=9),
    lambda value: value["ranges"].update(capability=[0.5, 0.9]),
    lambda value: value["ranges"].update(capability=[0.75, 0.85]),
    lambda value: value["ranges"].update(capacity=[2.0, 10]),
    lambda value: value.update(feasibility_node_limit=0),
    lambda value: value["relation_generation"].update(method="fixed_degree"),
    lambda value: value.update(schema_version="synthetic_case_v1"),
])
def test_v2_rejects_invalid_configuration(config_v2, change):
    candidate = deepcopy(config_v2)
    change(candidate)
    with pytest.raises(ValueError):
        validate_config_v2(candidate)
