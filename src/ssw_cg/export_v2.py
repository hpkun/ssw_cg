"""V2-only canonical export, file integrity, and isolated instance batches."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import ROOT, canonical_json
from .config_v2 import config_hash, validate_config_v2
from .generator_v2 import GeneratedCaseV2, generate_verified_case_v2
from .models_v2 import SyntheticCaseV2
from .report_v2 import summarize_batch_v2, summarize_case_v2
from .validator_v2 import validate_case_v2, validate_witness_v2

OUTPUT_ROOT = ROOT / "outputs"
SOURCE_FILES = ("config.py", "config_v2.py", "models_v2.py", "generator_v2.py",
                "evaluation_v2.py", "validator_v2.py", "export_v2.py", "report_v2.py",
                "v2_cli.py")
INSTANCE_FILES = ("instance.json", "resources.csv", "targets.csv", "relation_B_TS.csv",
                  "relation_A_SD.csv", "relation_A_DA.csv", "relation_B_AT.csv",
                  "capability_S.csv", "capability_D.csv", "capability_A.csv",
                  "check.json", "summary.txt")


@dataclass(frozen=True)
class BatchResultV2:
    directory: Path
    generated: int
    validated: int
    reused: int


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"CSV 无数据行：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _code_sha() -> str:
    base = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((base / name).read_bytes() for name in SOURCE_FILES)).hexdigest()


def _verify_saved_files_v2(destination: Path, expected_instance_hash: str) -> None:
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"V2 manifest 缺失：{destination}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("instance_sha256") != expected_instance_hash or
            manifest.get("schema_version") != "synthetic_case_v2" or
            manifest.get("model_version") != "construction_v2"):
        raise ValueError("V2 manifest 版本或实例哈希不一致")
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(INSTANCE_FILES):
        raise ValueError("V2 manifest 文件哈希清单不完整")
    for name in INSTANCE_FILES:
        if not (destination / name).is_file() or _sha(destination / name) != hashes[name]:
            raise ValueError(f"V2 文件缺失或 SHA-256 不一致：{name}")


def _matrix_csv(path: Path, matrix: tuple[tuple, ...], row_label: str,
                row_ids: list[str], column_ids: list[str]) -> None:
    _write_csv(path, [{row_label: row_id, **dict(zip(column_ids, row))}
                      for row_id, row in zip(row_ids, matrix)])


def _derived_tables(case: SyntheticCaseV2, destination: Path) -> None:
    _write_csv(destination / "resources.csv", [
        {"resource_id": node.resource_id, "resource_type": node.resource_type,
         "capacity": node.capacity, "call_cost": node.call_cost} for node in case.resources])
    _write_csv(destination / "targets.csv", [
        {"target_id": target.target_id, "value": target.value,
         "success_threshold": target.success_threshold} for target in case.targets])
    ids = {kind: [node.resource_id for node in case.resources if node.resource_type == kind]
           for kind in "SDA"}
    target_ids = [target.target_id for target in case.targets]
    for name, matrix, row_label, rows, columns in (
        ("relation_B_TS", case.B_TS, "target_id", target_ids, ids["S"]),
        ("relation_A_SD", case.A_SD, "sensor_id", ids["S"], ids["D"]),
        ("relation_A_DA", case.A_DA, "command_id", ids["D"], ids["A"]),
        ("relation_B_AT", case.B_AT, "attacker_id", ids["A"], target_ids),
        ("capability_S", case.capability_S, "sensor_id", ids["S"], target_ids),
        ("capability_D", case.capability_D, "command_id", ids["D"], target_ids),
        ("capability_A", case.capability_A, "attacker_id", ids["A"], target_ids),
    ):
        _matrix_csv(destination / f"{name}.csv", matrix, row_label, rows, columns)


def save_case_v2(record: GeneratedCaseV2, config: dict,
                 root: Path = OUTPUT_ROOT) -> tuple[Path, bool]:
    validate_config_v2(config)
    case = record.case
    if not validate_case_v2(case, config).layers["L3"]:
        raise ValueError("V2 实例未通过 L1/L2/L3，不能保存")
    instances_root = root / "instances_v2"
    instances_root.mkdir(parents=True, exist_ok=True)
    destination = instances_root / case.instance_id
    if not destination.resolve().is_relative_to(instances_root.resolve()):
        raise ValueError("V2 实例 ID 导致输出路径越界")
    payload = canonical_json(case.to_dict())
    instance_hash = hashlib.sha256(payload).hexdigest()
    if destination.exists():
        if not (destination / "instance.json").is_file() or (destination / "instance.json").read_bytes() != payload:
            raise FileExistsError(f"V2 同名实例与现有数据不同：{destination}")
        _verify_saved_files_v2(destination, instance_hash)
        saved = SyntheticCaseV2.from_dict(json.loads((destination / "instance.json").read_text(encoding="utf-8")))
        if not validate_case_v2(saved, config).layers["L3"]:
            raise ValueError(f"已有 V2 实例复核失败：{destination}")
        return destination, True

    staging = Path(tempfile.mkdtemp(prefix=".v2_staging_", dir=instances_root))
    if not staging.resolve().is_relative_to(instances_root.resolve()):
        raise RuntimeError("V2 临时目录越界")
    try:
        (staging / "instance.json").write_bytes(payload)
        saved = SyntheticCaseV2.from_dict(json.loads((staging / "instance.json").read_text(encoding="utf-8")))
        checked = validate_case_v2(saved, config)
        if not checked.layers["L3"] or checked.certificate is None:
            raise RuntimeError("V2 实例落盘后未通过 L3 复核")
        witness_errors, witness_loads = validate_witness_v2(saved, checked.certificate,
                                                              checked.witness_loads)
        if witness_errors or witness_loads != checked.witness_loads:
            raise RuntimeError("V2 证书落盘后未通过独立评价复核")
        _derived_tables(saved, staging)
        (staging / "check.json").write_bytes(canonical_json(checked.to_dict()))
        (staging / "summary.txt").write_text(summarize_case_v2(saved, checked), encoding="utf-8")
        files = {name: _sha(staging / name) for name in INSTANCE_FILES}
        manifest = {"schema_version": case.schema_version, "model_version": case.model_version,
                    "implementation_version": "v2_environment_v1.0", "code_sha256": _code_sha(),
                    "instance_id": case.instance_id, "seed": case.seed,
                    "config_hash": config_hash(config), "instance_sha256": instance_hash,
                    "retry_count": record.retry_count,
                    "feasibility_status": checked.feasibility_status,
                    "generated_at": datetime.now().astimezone().isoformat(),
                    "python_version": sys.version.split()[0], "platform": platform.platform(),
                    "files_sha256": files}
        (staging / "manifest.json").write_bytes(canonical_json(manifest))
        _verify_saved_files_v2(staging, instance_hash)
        if destination.exists():
            raise FileExistsError(f"保存时出现同名 V2 实例：{destination}")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination, False


def _batch_row(record: GeneratedCaseV2, destination: Path, root: Path) -> dict:
    check = record.check
    return {"instance_id": record.case.instance_id, "seed": record.case.seed,
            "retry_count": record.retry_count, "instance_sha256": _sha(destination / "instance.json"),
            "min_potential_paths": min(check.potential_path_counts),
            "capacity_S": sum(node.capacity for node in record.case.resources if node.resource_type == "S"),
            "capacity_D": sum(node.capacity for node in record.case.resources if node.resource_type == "D"),
            "capacity_A": sum(node.capacity for node in record.case.resources if node.resource_type == "A"),
            "local_candidates_total": sum(check.local_candidate_counts),
            "candidate_truncated": check.candidate_truncated,
            "search_nodes": check.search_nodes, "feasibility_status": check.feasibility_status,
            "relative_path": str(destination.relative_to(root)).replace("\\", "/")}


def generate_batch_v2(config: dict, quick: bool = False,
                      root: Path = OUTPUT_ROOT) -> BatchResultV2:
    validate_config_v2(config)
    seeds = config["seeds"][:1] if quick else config["seeds"]
    batch = root / "batches_v2" / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{config['preset']}{len(seeds)}"
    batch.mkdir(parents=True, exist_ok=False)
    rows = []
    reused = 0
    try:
        for seed in seeds:
            record = generate_verified_case_v2(config, seed)
            destination, skipped = save_case_v2(record, config, root)
            reused += skipped
            rows.append(_batch_row(record, destination, root))
        _write_csv(batch / "index.csv", rows)
        (batch / "summary.txt").write_text(summarize_batch_v2(rows), encoding="utf-8")
        (root / "latest_v2.txt").write_text(str(batch.relative_to(root)).replace("\\", "/") + "\n",
                                              encoding="utf-8")
    except Exception as error:
        (batch / "error.txt").write_text(f"V2 批次失败：{type(error).__name__}: {error}\n",
                                         encoding="utf-8")
        raise
    return BatchResultV2(batch, len(rows), len(rows), reused)


def validate_existing_v2(config: dict, root: Path = OUTPUT_ROOT) -> tuple[int, int, list[str]]:
    validate_config_v2(config)
    folder = root / "instances_v2"
    if not folder.exists():
        return 0, 0, ["尚无 V2 实例"]
    checked = passed = 0
    errors = []
    for path in sorted(folder.glob("*/instance.json")):
        checked += 1
        try:
            case = SyntheticCaseV2.from_dict(json.loads(path.read_text(encoding="utf-8")))
            _verify_saved_files_v2(path.parent, _sha(path))
            report = validate_case_v2(case, config)
            if not report.layers["L3"]:
                raise ValueError("；".join(item["message"] for item in report.errors))
            saved = json.loads((path.parent / "check.json").read_text(encoding="utf-8"))
            if not all(saved["layers"].values()) or saved["certificate"] is None:
                raise ValueError("已保存的 V2 检查结果未含完整证书")
            expected_budget = {key: config[key] for key in
                               ("feasibility_restarts", "feasibility_node_limit",
                                "max_local_candidates_per_target")}
            if saved.get("search_budget") != expected_budget:
                raise ValueError("V2 已保存搜索预算与当前配置不一致")
            witness_errors, loads = validate_witness_v2(case, saved["certificate"],
                                                         saved["witness_loads"])
            if witness_errors or loads != saved["witness_loads"]:
                raise ValueError("V2 已保存证书复核失败")
            passed += 1
        except Exception as error:
            errors.append(f"{path.parent.name}：{error}")
    return checked, passed, errors
