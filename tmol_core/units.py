"""`pint <pint:index>`-based unit support functions."""

import math
import numbers
import threading

from typing import Any, Union, Tuple, NewType

import cattr

__all__ = [  # noqa: F822
    "Angle",
    "BondAngle",
    "DihedralAngle",
    "parse_angle",
    "pint",
    "u",
    "ureg",
]

_pint = _ureg = _u = None
_ureg_lock = threading.Lock()
_LAZY_EXPORTS = ("pint", "u", "ureg")


def _get_pint():
    global _pint
    if _pint is None:
        with _ureg_lock:
            if _pint is None:
                import pint as pint_mod

                _pint = pint_mod
    return _pint


def _get_ureg():
    global _ureg, _u
    if _ureg is None:
        pint_mod = _get_pint()
        with _ureg_lock:
            if _ureg is None:
                reg = pint_mod.UnitRegistry()
                _u = reg.parse_expression
                _ureg = reg
    return _ureg


def __getattr__(name: str):
    if name in ("ureg", "u"):
        reg = _get_ureg()
        return reg if name == "ureg" else _u
    if name == "pint":
        return _get_pint()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def _simple_angle(angle: str):
    fields = angle.split()
    if len(fields) != 2 or fields[1] not in ("deg", "rad"):
        return None
    try:
        value = float(fields[0])
    except ValueError:
        return None
    return math.radians(value) if fields[1] == "deg" else value


def _parse_angle(
    angle: Union[float, str], lim: Tuple[float, float] = (-2 * math.pi, 2 * math.pi)
) -> float:
    """Parse a unit-qualified angle or radian float via pint and check bounds."""
    if isinstance(angle, str):
        val = _simple_angle(angle)
        if val is None:
            val = _get_ureg().parse_expression(angle)
    else:
        val = angle
    if not isinstance(val, (int, float, numbers.Number)):
        val.to(_get_ureg().rad)
    if lim:
        minv, maxv = lim
        if (minv is not None and val < minv) or (maxv is not None and val > maxv):
            raise ValueError(f"angle: {angle!r} outside of allowed range: {lim}")
    return float(val)


Angle = NewType("Angle", float)
BondAngle = NewType("BondAngle", float)
DihedralAngle = NewType("DihedralAngle", float)
for _tp, _lim in (
    (Angle, (-2 * math.pi, 2 * math.pi)),
    (BondAngle, (0.0, math.pi)),
    (DihedralAngle, (-math.pi, math.pi)),
):
    cattr.register_structure_hook(_tp, lambda v, t, lim=_lim: _parse_angle(v, lim=lim))
del _tp, _lim


def parse_angle(v: Any) -> float:
    """Parse a number or unit-qualified string into radians."""
    if v is None:
        return v  # type: ignore[return-value]
    if isinstance(v, (int, float)):
        return float(v)
    if not isinstance(v, str):
        raise TypeError(f"Cannot parse angle from type {type(v).__name__}: {v!r}")
    parts = v.strip().split()
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) != 2:
        raise ValueError(f"Cannot parse angle: {v!r}")
    val, unit = float(parts[0]), parts[1].lower()
    if unit in ("rad", "radian", "radians"):
        return val
    if unit in ("deg", "degree", "degrees"):
        return val * math.pi / 180.0
    raise ValueError(f"Unknown angle unit: {unit!r} in {v!r}")
