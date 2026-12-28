"""Task A: model identity is independent from run/search settings."""
from copy import deepcopy
import json

import pytest

from ssw_cg.config import canonical_json
from ssw_cg.config_v2 import model_config_hash, run_config_hash
from ssw_cg.export_v2 import generate_batch_v2, save_case_v2, validate_existing_v2
from ssw_cg.generator_v2 import _draw_v2, generate_verified_case_v2
from ssw_cg.validator_v2 import validate_case_layers_v2


@pytest.mark.parametrize("key,value", [
    ("feasibility_node_limit", 1),
    ("feasibility_restarts", 1),
    ("max_local_candidates_per_target", 1),
    ("seeds", list(range(2001, 2011))),
])
def test_a01_a04_run_settings_do_not_change_model_hash(config_v2, key, value):
    changed = deepcopy(config_v2)
    changed[key] = value
    assert model_config_hash(changed) == model_config_hash(config_v2)
    assert run_config_hash(changed) != run_config_hash(config_v2)


@pytest.mark.parametrize("name", ["counts", "ranges"])
def test_a05_model_change_changes_both_hashes(config_v2, name):
    changed = deepcopy(config_v2)
    if name == "counts":
        changed[name]["S"] += 1
    else:
        changed[name]["capacity"][0] += 1
    assert model_config_hash(changed) != model_config_hash(config_v2)
    assert run_config_hash(changed) != run_config_hash(config_v2)


def test_a06_a07_draw_identity_and_generation_version(config_v2):
    changed = deepcopy(config_v2)
    changed["feasibility_node_limit"] = 1
    changed["feasibility_restarts"] = 1
    changed["max_local_candidates_per_target"] = 1
    first = _draw_v2(config_v2, 1003)
    second = _draw_v2(changed, 1003)
    assert first.instance_id == second.instance_id
    assert canonical_json(first.to_dict()) == canonical_json(second.to_dict())
    changed["generation_version"] = "v2g2"
    newer = _draw_v2(changed, 1003)
    assert newer.instance_id != first.instance_id
    assert newer.resources != first.resources


def test_a08_existing_certificate_survives_budget_change(tmp_path, sample_v2, config_v2):
    destination, _ = save_case_v2(sample_v2, config_v2, tmp_path)
    before = (destination / "instance.json").read_bytes()
    changed = deepcopy(config_v2)
    changed["seeds"] = [1003, *(seed for seed in changed["seeds"] if seed != 1003)]
    changed["feasibility_node_limit"] = 1
    changed["max_local_candidates_per_target"] = 1
    result = generate_batch_v2(changed, quick=True, root=tmp_path)
    assert result.reused == 1
    assert (destination / "instance.json").read_bytes() == before
    assert validate_existing_v2(changed, tmp_path) == (1, 1, [])


def test_a09_tampered_certificate_and_instance_detected(tmp_path, sample_v2, config_v2):
    destination, _ = save_case_v2(sample_v2, config_v2, tmp_path)
    check_path = destination / "check.json"
    check = json.loads(check_path.read_text(encoding="utf-8"))
    check["certificate"][0]["sensors"] = [999]
    check_path.write_bytes(canonical_json(check))
    assert validate_existing_v2(config_v2, tmp_path)[1] == 0
    check_path.write_bytes(canonical_json(sample_v2.check.to_dict()))
    instance_path = destination / "instance.json"
    instance_path.write_bytes(instance_path.read_bytes() + b" ")
    assert validate_existing_v2(config_v2, tmp_path)[1] == 0


def test_a10_infeasible_fixed_seed_fails_without_retry(config_v2):
    case = _draw_v2(config_v2, 1001)
    report = validate_case_layers_v2(case, config_v2)
    assert not report.layers["L2"]
    assert any(item["code"] == "L2_CAPACITY_TOTAL" for item in report.errors)
    with pytest.raises(RuntimeError, match="固定实例未获证书"):
        generate_verified_case_v2(config_v2, 1001)
    assert _draw_v2(config_v2, 1001) == case


def test_failed_batch_records_seed_and_does_not_publish_latest(tmp_path, config_v2):
    config_v2 = deepcopy(config_v2)
    config_v2["seeds"] = [1001, *(seed for seed in config_v2["seeds"] if seed != 1001)][:10]
    with pytest.raises(RuntimeError, match="种子 1001"):
        generate_batch_v2(config_v2, quick=True, root=tmp_path)
    batch = next((tmp_path / "batches_v2").iterdir())
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["failure"]["seed"] == 1001
    assert manifest["failure"]["status"] == "failed"
    assert not (tmp_path / "latest_v2.txt").exists()
    assert not (tmp_path / "instances_v2").exists()
