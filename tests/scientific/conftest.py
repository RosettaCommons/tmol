"""Explicit device lanes for common scientific contracts."""

import os

import pytest


@pytest.fixture(
    params=os.environ.get(
        "TMOL_TEST_BACKENDS", "torch-cpu,torch-cuda,torch-mps,jax-cpu,jax-cuda"
    ).split(",")
)
def backend(request, monkeypatch):
    from .execution import Execution

    execution = Execution(request.param)
    if execution.framework == "torch":
        monkeypatch.setenv(
            "TMOL_MPS_OFFLOAD", "1" if execution.requested_device == "mps" else "0"
        )
    return execution
