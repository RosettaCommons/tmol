import pytest

from .preparation import single_prep


@pytest.fixture
def prep():
    return single_prep()
