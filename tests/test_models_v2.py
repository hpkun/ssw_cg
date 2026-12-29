import json

import pytest

from ssw_cg.models_v2 import ConstructionSolutionV2, SyntheticCaseV2


def test_v2_roundtrip_and_legacy_shape_rejection(sample_v2):
    payload = sample_v2.case.to_dict()
    assert SyntheticCaseV2.from_dict(json.loads(json.dumps(payload))) == sample_v2.case
    with pytest.raises(ValueError, match="V1"):
        SyntheticCaseV2.from_dict({key: value for key, value in payload.items()
                                   if key != "B_AT"})
    payload["resources"][0]["exposure_risk"] = 0.3
    with pytest.raises(ValueError, match="resources"):
        SyntheticCaseV2.from_dict(payload)


def test_certificate_sorts_sets_and_rejects_duplicates(sample_v2):
    certificate = sample_v2.check.certificate
    assert certificate is not None
    row = dict(certificate[0])
    row["sensors"] = list(reversed(row["sensors"]))
    copy = [row, *certificate[1:]]
    solution = ConstructionSolutionV2.from_certificate(copy)
    assert solution.sensors_by_target[0] == tuple(sorted(row["sensors"]))
    bad = [dict(item) for item in certificate]
    bad[0]["sensors"] = [0, 0]
    with pytest.raises(ValueError, match="sensors"):
        ConstructionSolutionV2.from_certificate(bad)
    bad[0]["sensors"] = [True]
    with pytest.raises(ValueError, match="sensors"):
        ConstructionSolutionV2.from_certificate(bad)
    bad[0]["sensors"] = [0]
    bad[0]["target_id"] = "T99"
    with pytest.raises(ValueError, match="目标"):
        ConstructionSolutionV2.from_certificate(bad)
