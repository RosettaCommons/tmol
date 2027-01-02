"""Run each scientific test once per selected frontend and device."""

from functools import cache, partial
import os
import sys

import pytest


def pytest_configure(config):
    if "jax-cpu" in config.getoption("backend"):
        # Exercise real cross-device validation on CPU-only machines.
        os.environ.setdefault("JAX_NUM_CPU_DEVICES", "2")
    config.addinivalue_line("markers", "cross_backend: compare Torch and JAX together")
    config.addinivalue_line("markers", "jax_only: exercise a JAX-specific API")


def pytest_runtest_teardown(item, nextitem):
    # Compiled JAX executables can exhaust Linux's memory map limit in a full run.
    if (
        nextitem is not None
        and item.path.parent != nextitem.path.parent
        and "jax" in sys.modules
    ):
        sys.modules["jax"].clear_caches()


def pytest_generate_tests(metafunc):
    if metafunc.definition.get_closest_marker("cross_backend"):
        return
    metafunc.parametrize("backend", metafunc.config.getoption("backend"), indirect=True)


def pytest_collection_modifyitems(config, items):
    """Report unsupported combinations as deselected, including marked parameters."""
    frameworks = {name.split("-")[0] for name in config.getoption("backend")}
    keep, deselected = [], []
    for item in items:
        if item.get_closest_marker("cross_backend"):
            selected = len(frameworks) == 2
        elif item.get_closest_marker("jax_only"):
            selected = item.callspec.params["backend"].startswith("jax-")
        else:
            selected = True
        (keep if selected else deselected).append(item)
    if deselected:
        items[:] = keep
        config.hook.pytest_deselected(items=deselected)


@pytest.fixture(autouse=True)
def backend(request, monkeypatch):
    from tmol_core.backend import use_backend
    from .execution import Execution

    if request.node.get_closest_marker("cross_backend"):
        yield
        return

    execution = Execution(request.param)
    if execution.framework == "torch":
        monkeypatch.setenv(
            "TMOL_MPS_OFFLOAD", "1" if execution.requested_device == "mps" else "0"
        )
    with use_backend(execution.framework), execution.device_ctx():
        yield execution


@pytest.fixture
def api(backend):
    return backend.api()


@pytest.fixture
def default_database(api):
    return api.ParameterDatabase.get_default()


@pytest.fixture(scope="module")
def host():
    from tmol_core._native import Host

    path = os.getenv("TMOL_PLAN_CPU_LIBRARY")
    if not path:
        pytest.importorskip("tmol_native")
    return Host(path)


@pytest.fixture
def device(backend):
    return backend.device


@pytest.fixture
def ubiquitin(api, device, ubq_pdb):
    """Build fresh 1UBQ poses, optionally truncated to the first n residues."""
    from .pose import pdb_fragment

    return partial(pdb_fragment, api, ubq_pdb, device)


@pytest.fixture
def default_restype_set(api):
    return api.chemical.ResidueTypeSet.get_default()


@pytest.fixture
def fresh_default_restype_set(api, default_database):
    return api.chemical.ResidueTypeSet.from_database(default_database.chemical)


@pytest.fixture
def pbt(api, fresh_default_restype_set, device):
    types = fresh_default_restype_set
    return api.PackedBlockTypes.from_restype_list(
        types.chem_db, types, types.residue_types, device=device
    )


@pytest.fixture
def conformer_execution():
    """Supply the shared NumPy refinement adapter to direct calls into core chemistry."""
    from tmol_core.ligand import _numpy_conformer
    from tmol_core.ligand.execution import use_conformer_execution

    with use_conformer_execution(_numpy_conformer):
        yield _numpy_conformer


@pytest.fixture(scope="module")
def metal_builders():
    from .io.metal_fixtures import build_metal_fixture

    return cache(build_metal_fixture)


@pytest.fixture
def metal_fixture(metal_builders, api, device):
    return metal_builders(api, device)
