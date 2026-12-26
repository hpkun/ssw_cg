from dataclasses import replace

from ssw_cg.models import Resource, SyntheticCase
from ssw_cg.validator import validate_case, validate_witness


def _codes(report):
    return {item["code"] for item in report.errors}


def test_valid_case_has_rechecked_global_certificate(sample, config):
    report = validate_case(sample.case, config)
    assert report.layers == {"L1": True, "L2": True, "L3": True}
    assert report.feasibility_status == "已验证可行"
    assert len(report.certificate) == len(report.local_candidate_counts) == 20
    errors, loads = validate_witness(sample.case, report.certificate)
    assert not errors
    assert sum(loads["S"]) == sum(loads["D"]) == 20
    assert sum(loads["A"]) >= 20


def test_bad_matrix_dimension_nonbinary_and_nan_are_reported(sample, config):
    case = sample.case
    for broken in (replace(case, R=case.R[:-1]),
                   replace(case, C=((2,) + case.C[0][1:],) + case.C[1:]),
                   replace(case, p_S=((float("nan"),) + case.p_S[0][1:],) + case.p_S[1:])):
        report = validate_case(broken, config)
        assert "L1_MATRIX" in _codes(report)
        assert report.feasibility_status == "未验证"


def test_local_choices_do_not_prove_global_feasibility(sample, config):
    case = sample.case
    r = tuple(tuple(1 if d == 0 or d == (s % 3) + 1 else 0 for d in range(4))
              for s in range(10))
    c = (tuple(1 for _ in range(12)),) + tuple(
        tuple(1 if a == d - 1 else 0 for a in range(12)) for d in range(1, 4))
    resources = tuple(replace(node, capacity=2 if node.resource_id == "D01" else 10)
                      for node in case.resources)
    targets = tuple(replace(target, damage_threshold=.6) for target in case.targets)
    p_s = tuple((.8,) * 20 for _ in range(10))
    p_d = tuple((.8,) * 20 for _ in range(4))
    p_a = tuple((.8,) * 20 for _ in range(12))
    trapped = replace(case, R=r, C=c, resources=resources, targets=targets,
                      p_S=p_s, p_D=p_d, p_A=p_a)
    report = validate_case(trapped, config)
    assert report.layers["L1"] and report.layers["L2"]
    assert min(report.local_candidate_counts) > 0
    assert report.feasibility_status == "未验证"
    assert "L3_WITNESS_NOT_FOUND" in _codes(report)


def test_tampered_certificate_is_rejected(sample):
    certificate = [dict(row) for row in sample.check.certificate]
    certificate[0] = {"sensor": 0, "command": 0, "attackers": []}
    errors, _ = validate_witness(sample.case, certificate)
    assert any(error["code"] == "SOLUTION_ATTACKER_SET" for error in errors)


def test_old_schema_is_rejected():
    try:
        SyntheticCase.from_dict({"environment_id": "air_defense_32", "events": []})
    except ValueError as error:
        assert "旧环境" in str(error)
    else:
        raise AssertionError("legacy data must be rejected")
