import csv
import gzip
import json

from ssw_cg.experiments import run_experiment
from ssw_cg.verification import verify_export


def _export(tmp_path):
    out = tmp_path / "export"
    run_experiment({"run_role": "pilot", "event": "data/events/E1.json",
                    "algorithms": ["nsga2"], "seeds": [9],
                    "population_size": 20, "max_fes": 20}, out)
    return out


def _rewrite(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def test_required_export_field_and_cv_are_checked(tmp_path):
    out = _export(tmp_path)
    assert verify_export(out)["valid"]
    path = out / "pareto_solutions.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rows[0].pop("completion")
    _rewrite(path, rows)
    report = verify_export(out)
    assert not report["valid"] and "missing field: completion" in report["schema_errors"]
    rows[0]["completion"] = json.dumps({})
    rows[0]["CV"] = "0.5"
    _rewrite(path, rows)
    report = verify_export(out)
    assert any("CV mismatch" in row["errors"] for row in report["row_errors"])


def test_metadata_hash_is_checked(tmp_path):
    out = _export(tmp_path)
    manifest = out / "manifest.json"
    data = json.loads(manifest.read_text())
    data["environment_hash"] = "wrong"
    manifest.write_text(json.dumps(data))
    report = verify_export(out)
    assert "environment_hash mismatch" in report["metadata_errors"]


def test_detection_probability_export_is_checked(tmp_path):
    out = _export(tmp_path)
    path = out / "pareto_solutions.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    probabilities = json.loads(rows[0]["detection_probabilities"])
    task = next(key for key, value in probabilities.items() if value is not None)
    probabilities[task] = 0.0
    rows[0]["detection_probabilities"] = json.dumps(probabilities)
    _rewrite(path, rows)
    report = verify_export(out)
    assert not report["valid"]
    assert any("detection_probabilities mismatch" in row["errors"] for row in report["row_errors"])
