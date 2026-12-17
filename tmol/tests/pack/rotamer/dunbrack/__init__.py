import numpy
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


def table_indices(resolver, names, torch_device):
    """Look up indices by name since adding mirrored libraries shifts later tables."""
    return [
        int(i)
        for i in resolver._indices_from_names(
            resolver.all_table_indices,
            numpy.array([list(names)], dtype=object),
            torch_device,
        )[0]
    ]
