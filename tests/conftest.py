import pytest

from ssw_cg.config import load_config
from ssw_cg.generator import generate_verified_case


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def sample(config):
    return generate_verified_case(config, config["seeds"][0])
