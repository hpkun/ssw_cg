from ssw_cg.common import canonical_json
from ssw_cg.generator_v2 import _draw_v2, generate_verified_case_v2


def test_v2_dimensions_ranges_and_seed_determinism(config_v2, sample_v2):
    case = sample_v2.case
    assert len(case.resources) == 26 and len(case.targets) == 20
    for matrix, dimensions in ((case.B_TS, (20, 10)), (case.A_SD, (10, 4)),
                               (case.A_DA, (4, 12)), (case.B_AT, (12, 20))):
        assert len(matrix) == dimensions[0]
        assert all(len(row) == dimensions[1] and all(type(value) is int and value in (0, 1)
                                                      for value in row) for row in matrix)
    for kind, count in (("S", 10), ("D", 4), ("A", 12)):
        matrix = getattr(case, f"capability_{kind}")
        assert len(matrix) == count and all(len(row) == 20 and
                                            all(type(value) is float and 0.7 <= value <= 0.9
                                                for value in row)
                                            for row in matrix)
    assert all(type(node.capacity) is int and 2 <= node.capacity <= 10 and
               type(node.call_cost) is float and 100 <= node.call_cost <= 800
               for node in case.resources)
    assert all(type(target.value) is float and 600 <= target.value <= 900 and
               type(target.success_threshold) is float and 0.4 <= target.success_threshold <= 0.6
               for target in case.targets)
    same = generate_verified_case_v2(config_v2, case.seed)
    assert canonical_json(same.case.to_dict()) == canonical_json(case.to_dict())
    assert _draw_v2(config_v2, 1001) != _draw_v2(config_v2, 1002)
