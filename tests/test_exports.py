import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ssw_cg.export import generate_batch, save_case, validate_existing
from ssw_cg.generator import GeneratedCase


def test_instance_json_csv_round_trip_and_duplicate_skip(tmp_path, config, sample):
    location, reused = save_case(sample, config, tmp_path)
    assert not reused
    raw = json.loads((location / "instance.json").read_text(encoding="utf-8"))
    with (location / "resources.csv").open(encoding="utf-8-sig", newline="") as file:
        resources = list(csv.DictReader(file))
    with (location / "targets.csv").open(encoding="utf-8-sig", newline="") as file:
        targets = list(csv.DictReader(file))
    assert len(resources) == len(raw["resources"]) == 26
    assert len(targets) == len(raw["targets"]) == 20
    assert float(resources[0]["call_cost"]) == raw["resources"][0]["call_cost"]
    assert float(targets[0]["damage_threshold"]) == raw["targets"][0]["damage_threshold"]
    with (location / "relation_R.csv").open(encoding="utf-8-sig", newline="") as file:
        r_rows = list(csv.DictReader(file))
    with (location / "relation_C.csv").open(encoding="utf-8-sig", newline="") as file:
        c_rows = list(csv.DictReader(file))
    assert len(r_rows) == 10 and len(c_rows) == 4
    assert [[int(row[f"D{d + 1:02d}"]) for d in range(4)] for row in r_rows] == raw["R"]
    assert [[int(row[f"A{a + 1:02d}"]) for a in range(12)] for row in c_rows] == raw["C"]
    manifest = json.loads((location / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["code_sha256"] == manifest["last_verified_code_sha256"]
    assert manifest["instance_sha256"] == manifest["files_sha256"]["instance.json"]
    assert save_case(sample, config, tmp_path) == (location, True)
    changed = replace(sample.case, resources=(replace(sample.case.resources[0], call_cost=101),)
                      + sample.case.resources[1:])
    with pytest.raises(FileExistsError, match="同名但内容不同"):
        save_case(GeneratedCase(changed, sample.check, 0), config, tmp_path)
    assert validate_existing(config, tmp_path) == (1, 1, [])


def test_batch_is_index_only_and_checks_tampering(tmp_path, config):
    result = generate_batch(config, quick=True, root=tmp_path)
    assert result.generated == result.validated == 1
    assert (result.directory / "index.csv").exists()
    assert not list(result.directory.glob("instance.json"))
    assert (tmp_path / "latest.txt").read_text(encoding="utf-8").strip().startswith("batches/")
    location = next((tmp_path / "instances").iterdir())
    (location / "resources.csv").write_text("tampered", encoding="utf-8")
    count, passed, errors = validate_existing(config, tmp_path)
    assert (count, passed) == (1, 0)
    assert "SHA-256" in errors[0]


def test_batch_permission_failure_has_log(tmp_path, config, monkeypatch):
    def fail(*args, **kwargs):
        raise PermissionError("测试写入权限")
    monkeypatch.setattr("ssw_cg.export.save_case", fail)
    with pytest.raises(RuntimeError, match="error.txt"):
        generate_batch(config, quick=True, root=tmp_path)
    assert len(list((tmp_path / "batches").glob("*/error.txt"))) == 1


def test_menu_starts_from_another_directory(tmp_path):
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run([sys.executable, "-m", "ssw_cg"], input="0\n", text=True,
                            cwd=tmp_path, env=environment, capture_output=True, timeout=20)
    assert result.returncode == 0
    assert "合成实验环境管理工具" in result.stdout
