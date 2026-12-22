import csv
import json

import pytest

from ssw_cg.experiments import run_experiment
from ssw_cg.metrics import bounds, igd, igd_plus, normalize


def test_reference_metric_edge_cases():
    with pytest.raises(ValueError):
        bounds([])
    with pytest.raises(ValueError):
        igd([(0, 0, 0)], [])
    with pytest.raises(ValueError):
        igd_plus([(0, 0, 0)], [])
    assert normalize([(2, 1, 1)], ((1, 1), (0, 2), (0, 2)))[0][0] == 1


def test_formal_run_requires_matching_external_reference(tmp_path):
    basic = {"event": "data/events/E6.json", "algorithms": ["nsga2"],
             "seeds": [2001], "population_size": 20, "max_fes": 20}
    with pytest.raises(ValueError):
        run_experiment({**basic, "run_role": "comparison"}, tmp_path / "missing")
    reference = tmp_path / "reference"
    run_experiment({**basic, "run_role": "reference"}, reference)
    metadata = json.loads((reference / "reference_metadata.json").read_text())
    assert metadata["reference_front_count"] > 0
    formal = tmp_path / "formal"
    run_experiment({**basic, "run_role": "comparison", "seeds": [1001],
                    "reference_front": str(reference / "reference_front.csv")}, formal)
    with (formal / "run_summary.csv").open() as file:
        row = next(csv.DictReader(file))
    assert row["fes"] == "20"
    tampered = reference / "reference_front.csv"
    tampered.write_text(tampered.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        run_experiment({**basic, "run_role": "comparison", "seeds": [1002],
                        "reference_front": str(tampered)}, tmp_path / "tampered")
