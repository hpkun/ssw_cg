import csv
import json

from scripts.audit_v2_environment import audit


def test_audit_freezes_only_independently_verified_candidates(tmp_path):
    folder = audit(1003, 1004, 1, save_passing=True, root=tmp_path)
    with (folder / "candidate_audit.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frozen = json.loads((folder / "frozen_candidates.json").read_text(encoding="utf-8"))
    assert frozen["complete"] and frozen["selected_seeds"] == [1003]
    assert rows[0]["certificate_recheck"] == "True"
    assert rows[0]["final_selection"] == "True"
    assert (tmp_path / rows[0]["saved_path"] / "instance.json").is_file()
