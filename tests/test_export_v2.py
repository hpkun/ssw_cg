import csv
import hashlib
import json
from dataclasses import replace
from copy import deepcopy

import pytest

from ssw_cg.export_v2 import (_verify_saved_files_v2, generate_batch_v2, save_case_v2,
                              validate_existing_v2)
from ssw_cg.models_v2 import SyntheticCaseV2
from ssw_cg.validator_v2 import validate_case_v2, validate_witness_v2


def test_v2_save_roundtrip_hashes_reuse_and_isolation(tmp_path, sample_v2, config_v2):
    old = tmp_path / "instances" / "legacy"
    old.mkdir(parents=True)
    (old / "instance.json").write_text("V1 untouched", encoding="utf-8")
    destination, reused = save_case_v2(sample_v2, config_v2, tmp_path)
    assert not reused and destination.parent.name == "instances_v2"
    assert (old / "instance.json").read_text(encoding="utf-8") == "V1 untouched"
    raw = json.loads((destination / "instance.json").read_text(encoding="utf-8"))
    case = SyntheticCaseV2.from_dict(raw)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["instance_sha256"] == hashlib.sha256((destination / "instance.json").read_bytes()).hexdigest()
    assert len(manifest["files_sha256"]) == 12
    _verify_saved_files_v2(destination, manifest["instance_sha256"])
    check = json.loads((destination / "check.json").read_text(encoding="utf-8"))
    assert all(check["layers"].values()) and validate_case_v2(case, config_v2).layers["L3"]
    assert check["search_budget"] == {"feasibility_restarts": 50,
                                      "feasibility_node_limit": 100000,
                                      "max_local_candidates_per_target": 1000}
    assert not validate_witness_v2(case, check["certificate"], check["witness_loads"])[0]
    with (destination / "relation_B_TS.csv").open(encoding="utf-8-sig", newline="") as file:
        relation = list(csv.DictReader(file))
    assert len(relation) == 20 and len(relation[0]) == 11
    with (destination / "capability_A.csv").open(encoding="utf-8-sig", newline="") as file:
        capabilities = list(csv.DictReader(file))
    assert len(capabilities) == 12 and len(capabilities[0]) == 21
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    assert save_case_v2(sample_v2, config_v2, tmp_path) == (destination, True)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}
    assert validate_existing_v2(config_v2, tmp_path) == (1, 1, [])

    changed_node = replace(case.resources[0], call_cost=case.resources[0].call_cost + 0.01)
    changed = replace(sample_v2, case=replace(case, resources=(changed_node, *case.resources[1:])))
    with pytest.raises(FileExistsError, match="同名"):
        save_case_v2(changed, config_v2, tmp_path)
    (destination / "relation_B_TS.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        _verify_saved_files_v2(destination, manifest["instance_sha256"])
    assert validate_existing_v2(config_v2, tmp_path)[1] == 0


def test_v2_quick_batch_index_and_latest(tmp_path, config_v2):
    chosen = deepcopy(config_v2)
    chosen["seeds"] = [1003, *(seed for seed in chosen["seeds"] if seed != 1003)]
    result = generate_batch_v2(chosen, quick=True, root=tmp_path)
    assert result.generated == result.validated == 1
    assert (result.directory / "index.csv").is_file()
    assert (result.directory / "summary.txt").is_file()
    with (result.directory / "index.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["seed"] == "1003" and rows[0]["feasibility_status"] == "已验证可行"
    assert rows[0]["min_potential_paths"] and rows[0]["search_nodes"]
    assert (tmp_path / "latest_v2.txt").read_text(encoding="utf-8").strip()
