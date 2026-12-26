import pytest

from math import pi
import tmol_core.units as units
import pint


def test_angle_parsing():
    valid_values = [
        ".5 pi",
        "1/2 pi rad",
        "90 deg",
        ".5 * 180 deg",
        "90 degrees",
        0.5 * pi,
        0.5 * units.ureg.pi,
        0.5 * units.ureg.pi * units.ureg.rad,
        90 * units.ureg.deg,
    ]

    invalid_values = [
        "3 pi rad",  # Out of range
        90,  # Degree, mistakenly out of range
        720 * units.ureg.deg,
        10 * units.ureg.rad,
        1.4 * units.ureg.angstrom,
        "180",  # Degree, mistakenly out of range
        "pi meters",
    ]

    for v in valid_values:
        assert units._parse_angle(v) == 1 / 2 * pi

    for i in invalid_values:
        with pytest.raises((pint.DimensionalityError, ValueError)):
            units._parse_angle(i)

    units._parse_angle("1/2 pi", (units.u("0"), units.u("pi")))
    units._parse_angle("1/2 pi rad", (units.u("0"), None))

    units._parse_angle("-1/2 pi rad", (None, units.u("pi")))
    with pytest.raises(ValueError):
        units._parse_angle("-1/2 pi rad", (units.u("0"), units.u("pi")))
    with pytest.raises(ValueError):
        units._parse_angle("-1/2 pi rad", (units.u("0"), None))


def test_units_lazy_exports_and_thread_safe_init():
    from concurrent.futures import ThreadPoolExecutor
    import importlib
    import importlib.util
    import threading

    spec = importlib.util.spec_from_file_location("_tmol_units_fresh", units.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)

    assert {"pint", "u", "ureg"} <= set(fresh.__all__)
    assert {"pint", "u", "ureg"} <= set(dir(fresh))

    barrier = threading.Barrier(8)

    def _get(_):
        barrier.wait()
        return id(fresh.ureg), id(fresh.u)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_get, range(8)))
    assert len(set(results)) == 1

    # Reloading must not leave stale ureg/u bindings in module globals.
    _ = units.ureg
    importlib.reload(units)
    from tmol_core.units import ureg as reloaded_ureg

    assert "ureg" not in units.__dict__ and "u" not in units.__dict__
    assert units._get_ureg() is reloaded_ureg
    assert units._parse_angle("1/2 pi") == pytest.approx(0.5 * pi)
    assert units._parse_angle(0.5 * reloaded_ureg.pi) == pytest.approx(0.5 * pi)
