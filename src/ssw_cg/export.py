"""规范实例 JSON、派生 CSV、检查记录和批次索引。"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import ROOT, canonical_json, config_hash, validate_config
from .generator import GeneratedCase, generate_verified_case
from .models import SyntheticCase
from .report import summarize_batch, summarize_case
from .validator import validate_case

OUTPUT_ROOT = ROOT / "outputs"


@dataclass(frozen=True)
class BatchResult:
    directory: Path
    generated: int
    validated: int
    reused: int


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_sha() -> str:
    files = sorted((*ROOT.glob("src/ssw_cg/*.py"), ROOT / "pyproject.toml", ROOT / "run.ps1"))
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


def _read_case(path: Path) -> SyntheticCase:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SyntheticCase.from_dict(raw)


def _verify_saved_files(destination: Path, expected_instance_hash: str) -> None:
    manifest_path = destination / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("缺少实例 manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("instance_sha256") != expected_instance_hash:
        raise ValueError("实例 SHA-256 与 manifest 不一致")
    files = manifest.get("files_sha256")
    required = {"instance.json", "resources.csv", "targets.csv", "relation_R.csv",
                "relation_C.csv", "check.json", "summary.txt"}
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError("manifest 的文件哈希清单不完整")
    for filename, expected in files.items():
        path = destination / filename
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"文件缺失或 SHA-256 不一致：{filename}")


def _derived_tables(case: SyntheticCase, location: Path) -> None:
    _write_csv(location / "resources.csv", [
        {"resource_id": resource.resource_id, "resource_type": resource.resource_type,
         "capacity": resource.capacity, "call_cost": resource.call_cost,
         "exposure_risk": resource.exposure_risk} for resource in case.resources])
    _write_csv(location / "targets.csv", [
        {"target_id": target.target_id, "value": target.value,
         "damage_threshold": target.damage_threshold} for target in case.targets])
    _write_csv(location / "relation_R.csv", [
        {"sensor_id": f"S{s + 1:02d}", **{f"D{d + 1:02d}": value for d, value in enumerate(row)}}
        for s, row in enumerate(case.R)])
    _write_csv(location / "relation_C.csv", [
        {"command_id": f"D{d + 1:02d}", **{f"A{a + 1:02d}": value for a, value in enumerate(row)}}
        for d, row in enumerate(case.C)])


def save_case(record: GeneratedCase, config: dict, root: Path = OUTPUT_ROOT) -> tuple[Path, bool]:
    """Save a new instance or reuse byte-identical content; never overwrite a different instance."""
    validate_config(config)
    case = record.case
    destination = root / "instances" / case.instance_id
    path = destination / "instance.json"
    payload = canonical_json(case.to_dict())
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if (not path.exists() or not manifest_path.exists() or path.read_bytes() != payload or
                json.loads(manifest_path.read_text(encoding="utf-8")).get("instance_sha256") !=
                hashlib.sha256(payload).hexdigest()):
            raise FileExistsError(f"已有同名但内容不同或不完整的实例：{destination}")
        _verify_saved_files(destination, hashlib.sha256(payload).hexdigest())
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata.get("last_verified_code_sha256") != _code_sha():
            metadata["last_verified_code_sha256"] = _code_sha()
            metadata["last_verified_at"] = datetime.now().astimezone().isoformat()
            manifest_path.write_bytes(canonical_json(metadata))
        return destination, True
    destination.mkdir(parents=True)
    path.write_bytes(payload)
    saved = _read_case(path)
    checked = validate_case(saved, config)
    if checked.feasibility_status != "已验证可行":
        raise RuntimeError(f"保存后的实例未通过 L3 检查：{case.instance_id}")
    _derived_tables(saved, destination)
    (destination / "check.json").write_bytes(canonical_json(checked.to_dict()))
    (destination / "summary.txt").write_text(summarize_case(saved, checked), encoding="utf-8")
    files = {name: _sha(destination / name) for name in
             ("instance.json", "resources.csv", "targets.csv", "relation_R.csv", "relation_C.csv",
              "check.json", "summary.txt")}
    manifest = {"schema_version": case.schema_version, "model_version": case.model_version,
                "program_version": "1.0.0", "code_sha256": _code_sha(),
                "last_verified_code_sha256": _code_sha(),
                "instance_id": case.instance_id, "seed": case.seed, "config_hash": config_hash(config),
                "instance_sha256": files["instance.json"], "retry_count": record.retry_count,
                "feasibility_status": checked.feasibility_status,
                "generated_at": datetime.now().astimezone().isoformat(),
                "python_version": sys.version.split()[0], "platform": platform.platform(),
                "files_sha256": files}
    (destination / "manifest.json").write_bytes(canonical_json(manifest))
    return destination, False


def generate_batch(config: dict, quick: bool = False, root: Path = OUTPUT_ROOT) -> BatchResult:
    validate_config(config)
    seeds = config["seeds"][:1] if quick else config["seeds"]
    batch = root / "batches" / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{config['preset']}{len(seeds)}"
    batch.mkdir(parents=True, exist_ok=False)
    rows, reused = [], 0
    try:
        for seed in seeds:
            record = generate_verified_case(config, seed)
            location, skipped = save_case(record, config, root)
            reused += skipped
            manifest = json.loads((location / "manifest.json").read_text(encoding="utf-8"))
            rows.append({"instance_id": record.case.instance_id, "seed": seed,
                         "retry_count": record.retry_count, "instance_sha256": manifest["instance_sha256"],
                         "feasibility_status": record.check.feasibility_status,
                         "relative_path": str(location.relative_to(root)).replace("\\", "/")})
        _write_csv(batch / "index.csv", rows)
        (batch / "summary.txt").write_text(summarize_batch(rows), encoding="utf-8")
        (root / "latest.txt").write_text(str(batch.relative_to(root)).replace("\\", "/") + "\n",
                                         encoding="utf-8")
    except Exception as error:
        (batch / "error.txt").write_text(f"批次失败：{type(error).__name__}: {error}\n", encoding="utf-8")
        raise RuntimeError(f"批次失败；详情见 {batch / 'error.txt'}：{error}") from error
    return BatchResult(batch, len(rows), len(rows), reused)


def validate_existing(config: dict, root: Path = OUTPUT_ROOT) -> tuple[int, int, list[str]]:
    validate_config(config)
    folder = root / "instances"
    if not folder.exists():
        return 0, 0, ["尚无实例，请先选择生成。"]
    checked = passed = 0
    errors = []
    for path in sorted(folder.glob("*/instance.json")):
        checked += 1
        try:
            case = _read_case(path)
            result = validate_case(case, config)
            _verify_saved_files(path.parent, _sha(path))
            if result.feasibility_status != "已验证可行":
                raise ValueError("；".join(error["message"] for error in result.errors))
            passed += 1
        except Exception as error:
            errors.append(f"{path.parent.name}：{error}")
    return checked, passed, errors
