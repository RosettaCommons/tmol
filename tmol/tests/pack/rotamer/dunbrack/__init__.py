import pytest


@pytest.fixture()
def dun_sampler(default_database, torch_device):
    from tmol.pack import create_dunbrack_sampler_from_database

    return create_dunbrack_sampler_from_database(default_database, device=torch_device)


def get_compiled():
    from tmol._load_ext import _load_module

    return _load_module(
        __name__,
        __file__,
        ["compiled.pybind.cpp", "test_cpu.cpp", "test_cuda.cu"],
        "tmol.tests.pack.rotamer.dunbrack._ext",
    )
