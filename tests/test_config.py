from copy import deepcopy

import pytest

from ssw_cg.config import config_hash, load_config, validate_config


def test_default_config_has_one_fixed_model(config):
    assert config["counts"] == {"S": 10, "D": 4, "A": 12, "T": 20}
    assert len(config["seeds"]) == 10
    assert config["ranges"]["probability"] == [.8, .9]
    assert config["mu"] == 1
    assert load_config() == config


def test_bad_config_reports_field(config):
    changed = deepcopy(config)
    changed["ranges"]["capacity"] = [1, 10]
    with pytest.raises(ValueError, match="ranges.capacity"):
        validate_config(changed)
    changed = deepcopy(config)
    changed["relation"]["sensor_command_degree"] = 5
    with pytest.raises(ValueError, match="sensor_command_degree"):
        validate_config(changed)
    changed = deepcopy(config)
    del changed["seeds"]
    with pytest.raises(ValueError, match="seeds"):
        validate_config(changed)


def test_changed_generation_config_changes_digest(config):
    changed = deepcopy(config)
    changed["relation"]["sensor_command_degree"] = 3
    assert config_hash(changed) != config_hash(config)
