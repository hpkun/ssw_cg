import pytest

from ssw_cg.config_v2 import load_config_v2
from ssw_cg.generator_v2 import generate_verified_case_v2


@pytest.fixture(scope="module")
def config_v2():
    return load_config_v2()


@pytest.fixture(scope="module")
def sample_v2(config_v2):
    return generate_verified_case_v2(config_v2, 1003)
