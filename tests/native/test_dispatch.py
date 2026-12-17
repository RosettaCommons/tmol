"""Integer limits for kernel launches, without allocating tensors."""

import importlib.util
from pathlib import Path
import sys
import sysconfig

import pytest

from . import compile_cpp, requires_cxx

pytestmark = requires_cxx


@pytest.fixture(scope="module")
def ext(tmp_path_factory):
    import pybind11

    path = tmp_path_factory.mktemp("dispatch") / (
        "_dispatch" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    flags = ["-shared", "-fPIC", "-fvisibility=hidden"]
    if sys.platform == "darwin":
        flags.extend(["-undefined", "dynamic_lookup"])
    build = compile_cpp(
        Path(__file__).with_name("dispatch.cpp"),
        path,
        includes=[sysconfig.get_paths()["include"], pybind11.get_include()],
        defines=flags,
        run=True,
    )
    assert build.returncode == 0, build.stderr
    spec = importlib.util.spec_from_file_location("_dispatch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("count", [2**31 - 2, 2**31 - 1])
def test_checked_dispatch_size_accepts_int32_boundary(ext, count):
    assert ext.test_checked_dispatch_size(count) == count


@pytest.mark.parametrize("count", [-1, 2**31])
def test_checked_dispatch_size_rejects_out_of_range(ext, count):
    with pytest.raises(OverflowError, match="signed 32-bit native dispatch limit"):
        ext.test_checked_dispatch_size(count)


@pytest.mark.parametrize(
    "lhs,rhs,expected",
    [(1, 2**31 - 1, 2**31 - 1), (46340, 46340, 2147395600)],
)
def test_checked_dispatch_product_accepts_int32_boundary(ext, lhs, rhs, expected):
    assert ext.test_checked_dispatch_product(lhs, rhs) == expected


@pytest.mark.parametrize("lhs,rhs", [(46341, 46341), (2**63 - 1, 2)])
def test_checked_dispatch_product_rejects_overflow(ext, lhs, rhs):
    with pytest.raises(OverflowError, match="(signed 32-bit|signed 64-bit)"):
        ext.test_checked_dispatch_product(lhs, rhs)


@pytest.mark.parametrize(
    "count,include_diagonal,expected",
    [
        (0, True, 0),
        (0, False, 0),
        (1, True, 1),
        (1, False, 0),
        (2, True, 3),
        (2, False, 1),
        (65535, True, 2147450880),
        (65536, False, 2147450880),
    ],
)
def test_checked_triangular_size_accepts_int32_boundary(
    ext, count, include_diagonal, expected
):
    assert ext.test_checked_triangular_size(count, include_diagonal) == expected


@pytest.mark.parametrize(
    "count,include_diagonal",
    [
        (-1, True),
        (65536, True),
        (65537, False),
        (2**63 - 1, True),
        (2**63 - 1, False),
    ],
)
def test_checked_triangular_size_rejects_overflow(ext, count, include_diagonal):
    with pytest.raises(OverflowError, match="(negative|signed (32|64)-bit)"):
        ext.test_checked_triangular_size(count, include_diagonal)


@pytest.mark.parametrize(
    "linear_index,dimension,expected",
    [
        (0, 4, (0, 1)),
        (2, 4, (0, 3)),
        (3, 4, (1, 2)),
        (5, 4, (2, 3)),
        (0, 65536, (0, 1)),
        (65534, 65536, (0, 65535)),
        (65535, 65536, (1, 2)),
        (2147450879, 65536, (65534, 65535)),
    ],
)
def test_upper_triangle_indices_avoid_intermediate_overflow(
    ext, linear_index, dimension, expected
):
    assert ext.test_upper_triangle_indices(linear_index, dimension) == expected


def test_dispatch_ceiling_division_does_not_overflow(ext):
    assert ext.test_safe_div_up(2**31 - 1, 32) == 2**26
