import hashlib
import json
from pathlib import Path

from ssw_cg.config import canonical_json, load_config
from ssw_cg.generator import generate_case
from ssw_cg.models import SyntheticCase
from ssw_cg.validator import validate_case


def test_example_is_a_fixed_readable_case(config):
    path = Path(__file__).resolve().parents[1] / "data/example/instance.json"
    raw = path.read_bytes()
    case = SyntheticCase.from_dict(json.loads(raw))
    assert raw == canonical_json(case.to_dict())
    assert raw == canonical_json(generate_case(config, config["seeds"][0]).to_dict())
    assert validate_case(case, config).feasibility_status == "已验证可行"
    assert hashlib.sha256(raw).hexdigest()
