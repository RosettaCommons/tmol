"""Run each scientific test once per selected frontend and device."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "cross_backend: compare Torch and JAX together")
    config.addinivalue_line("markers", "jax_only: exercise a JAX-specific API")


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
