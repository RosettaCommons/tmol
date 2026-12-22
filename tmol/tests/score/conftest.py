import pytest
import torch

from tmol.score.ljlk._params import LJLKParamResolver


@pytest.fixture
def ljlk_params(default_database):
    return LJLKParamResolver.from_database(
        default_database.chemical, default_database.scoring.ljlk, torch.device("cpu")
    )
