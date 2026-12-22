"""Check both scalar Hermite implementations at the value and slope endpoints."""

import math

from hypothesis import given, settings, strategies as st
import pytest

from . import ROOT, load_pybind, requires_cxx


@pytest.fixture(
    scope="module", params=["python", pytest.param("native", marks=requires_cxx)]
)
def hermite(request, tmp_path_factory):
    """Import the extension before Hypothesis starts generating examples."""
    if request.param == "python":
        from tmol_core import cubic_hermite as module

        return module, st.floats(allow_infinity=False, width=16), False

    module = load_pybind(
        tmp_path_factory.mktemp("hermite"),
        "_cubic_hermite_polynomial",
        ROOT / "tmol/score/common/_cubic_hermite_polynomial.cpp",
    )

    real = (
        st.decimals(allow_infinity=False, places=3, max_value=1e5, min_value=-1e5)
        .filter(lambda v: not v.is_snan())
        .map(float)
    )
    return module, real, True


@pytest.mark.parametrize("unit", [True, False], ids=["unit", "interval"])
@pytest.mark.parametrize("to_zero", [False, True], ids=["general", "to-zero"])
@settings(deadline=None, derandomize=True, max_examples=100)
@given(st.data())
def test_interpolate(hermite, unit, to_zero, data):
    module, real, native = hermite
    start = data.draw(st.tuples(real, real))
    stop = (0.0, 0.0) if to_zero else data.draw(st.tuples(real, real))
    if unit:
        x0, x1 = 0.0, 1.0
        params = start
        value, slope = (
            (module._interpolate_to_zero_t, module._interpolate_to_zero_dt)
            if to_zero
            else (module._interpolate_t, module._interpolate_dt)
        )
    else:
        x0, x1 = data.draw(st.tuples(real, real))
        params = (x0, *start, x1)
        value, slope = (
            (module._interpolate_to_zero, module._interpolate_to_zero_dx)
            if to_zero
            else (module._interpolate, module._interpolate_dx)
        )
    if not to_zero:
        params += stop

    for x, expected in ((x0, start), (x1, stop)):
        # Python division raises on a zero interval. The native functions return NaN.
        if x0 == x1 and not native:
            for fn in (value, slope):
                with pytest.raises(ZeroDivisionError):
                    fn(x, *params)
        elif x0 == x1 or any(map(math.isnan, params)):
            assert math.isnan(value(x, *params))
            assert math.isnan(slope(x, *params))
        else:
            approx = pytest.approx(expected, rel=1e-5, abs=max(map(abs, params)) * 1e-5)
            assert (value(x, *params), slope(x, *params)) == approx
            if native and to_zero and not unit:
                assert module._interpolate_to_zero_V_dV(x, *params) == approx
