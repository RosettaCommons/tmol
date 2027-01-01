"""Support functions for pytest_benchmark."""

from functools import singledispatch
import inspect
import logging
import types
import warnings

import pandas
import pytest_benchmark
from pytest_benchmark.fixture import BenchmarkFixture
import toolz


def _new_benchmark_fixture(**kwargs) -> BenchmarkFixture:
    """Construct a fixture across supported pytest-benchmark releases."""
    if "precision" in inspect.signature(BenchmarkFixture).parameters:
        kwargs.update(precision=3, confidence=0.95)
    return BenchmarkFixture(**kwargs)


def make_fixture(
    name="",
    add_stats=None,
    min_rounds=3,
    min_time=0.000005,
    max_time=1.0,
    timer=pytest_benchmark.utils.NameWrapper(  # noqa
        pytest_benchmark.timers.default_timer
    ),
    calibration_precision=10,
    warmup=False,
    warmup_iterations=0,
    disable_gc=False,
    logger=logging,
    warner=warnings,
    disabled=False,
    cprofile=False,
    cprofile_loops=None,
    cprofile_dump=None,
    **extra_info,
):
    """Create a pytest_benchmark fixture."""
    node = types.SimpleNamespace(name=name, nodeid=name, _nodeid=name)
    benchmark = _new_benchmark_fixture(
        node=node,
        add_stats=add_stats if add_stats is not None else lambda s: None,
        min_rounds=min_rounds,
        min_time=min_time,
        max_time=max_time,
        timer=timer,
        calibration_precision=calibration_precision,
        warmup=warmup,
        warmup_iterations=warmup_iterations,
        disable_gc=disable_gc,
        logger=logger,
        warner=warner,
        disabled=disabled,
        cprofile=cprofile,
        cprofile_loops=cprofile_loops,
        cprofile_dump=cprofile_dump,
    )
    benchmark.extra_info.update(extra_info)
    return benchmark


def make_subfixture(
    parent: BenchmarkFixture, name_suffix: str, set_mode=True, **extra_info
) -> BenchmarkFixture:
    """Create subfixture, cloning parent configuration."""
    full = parent.fullname + name_suffix
    node = types.SimpleNamespace(
        name=parent.name + name_suffix, nodeid=full, _nodeid=full
    )
    private_attrs = (
        "disable_gc",
        "min_rounds",
        "min_time",
        "max_time",
        "warmup",
        "calibration_precision",
        "add_stats",
        "logger",
        "warner",
    )
    public_attrs = ("disabled", "cprofile", "cprofile_loops", "cprofile_dump")
    kwargs = {
        **{k: getattr(parent, f"_{k}") for k in private_attrs},
        **{k: getattr(parent, k) for k in public_attrs},
        "timer": pytest_benchmark.utils.NameWrapper(parent._timer),
        "warmup_iterations": parent._warmup,
    }
    benchmark = _new_benchmark_fixture(node=node, **kwargs)
    benchmark.extra_info.update(parent.extra_info)
    benchmark.extra_info.update(extra_info)
    if set_mode:
        parent._mode = "subfixture"
    return benchmark


def subfixture(parent, set_mode=True, **extra_info):
    """Decorator benchmarking function as named subfixture."""

    def subfixture_decorator(fun):
        return make_subfixture(parent, name_suffix="." + fun.__name__, **extra_info)(
            fun
        )

    return subfixture_decorator


@singledispatch
def stat_frame(benchmark_stats):
    """Convert benchmark stats object into DataFrame of run times."""
    return pandas.DataFrame.from_dict(
        toolz.merge(
            {"name": benchmark_stats["name"], "time": benchmark_stats["stats"]["data"]},
            benchmark_stats["extra_info"],
        )
    )


@stat_frame.register(pytest_benchmark.stats.Metadata)
def stat_frame_from_metadata(metadata):
    return stat_frame(metadata.as_dict())


@stat_frame.register(list)
def stat_frame_from_result_list(result_list):
    return pandas.concat(map(stat_frame, result_list))
