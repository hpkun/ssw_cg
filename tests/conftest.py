import pytest

from ssw_cg.config import load_config
from ssw_cg.generator import generate_verified_case
from ssw_cg.config_v2 import load_config_v2
from ssw_cg.generator_v2 import generate_verified_case_v2


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def sample(config):
    return generate_verified_case(config, config["seeds"][0])


@pytest.fixture(scope="module")
def config_v2():
    return load_config_v2()


@pytest.fixture(scope="module")
def sample_v2(config_v2):
    return generate_verified_case_v2(config_v2, config_v2["seeds"][0])
