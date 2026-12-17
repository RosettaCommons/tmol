"""Select scientific backends before pytest discovers the Torch-only suite."""

import os
from pathlib import Path

import pytest

pytest_plugins = ("tests.data", "tests.fold_forests")

LANES = ("torch-cpu", "torch-cuda", "torch-mps", "jax-cpu", "jax-cuda")


def _backends(value):
    selected = []
    for name in value.split(","):
        name = name.strip()
        matches = [lane for lane in LANES if name in (lane, lane.split("-")[0])]
        if not matches:
            raise pytest.UsageError(
                f"Unknown test backend {name!r}. Choose torch, jax or {', '.join(LANES)}."
            )
        selected.extend(matches)
    return tuple(dict.fromkeys(selected))


def pytest_addoption(parser):
    parser.addoption(
        "--backend",
        type=_backends,
        default=os.getenv("TMOL_TEST_BACKENDS", ",".join(LANES)),
        help="Scientific backends, e.g. torch, jax or torch-cpu,jax-cpu (default all).",
    )


def pytest_configure(config):
    if any(lane.startswith("torch-") for lane in config.getoption("backend")):
        return
    torch_tests = Path(__file__).parent / "tmol" / "tests"
    if any(
        Path(arg.split("::")[0]).resolve().is_relative_to(torch_tests)
        for arg in config.args
    ):
        raise pytest.UsageError(
            "tmol/tests requires Torch. Use pytest --backend jax tests/scientific."
        )
    config.option.ignore = [*(config.option.ignore or ()), str(torch_tests)]
