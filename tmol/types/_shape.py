"""Runtime-validatable tensor shape specifications.

Basic dimensionality and fixed-size dimensions are specified via slices or ints:

- ``[:]`` - ndim 1, any shape
- ``[3]`` or ``[:3]`` - ndim 1, shape ``(3,)``
- ``[:, 3]`` - ndim 2, shape ``(n, 3)``
- ``[3, 3]`` - ndim 2, shape ``(3, 3)``

Optional leading broadcastable dimensions are represented by an ellipsis:

- ``[..., :3]`` - ndim 1+, shape ``(..., 3)``
- ``[..., :, :3]`` - ndim 2+, shape ``(..., n, 3)``
- ``[..., :3, :3]`` - ndim 2+, shape ``(..., 3, 3)``
"""

from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import attr


def _to_size(size: Any) -> Any:
    if isinstance(size, Dim):
        return size.size
    if size is None or size is Ellipsis:
        return size
    if isinstance(size, slice):
        if size.start is not None or size.step is not None:
            raise ValueError("Invalid slice.", size)
        return size.stop
    return int(size)


def _to_dims(dims: Iterable[Any]) -> tuple["Dim", ...]:
    return tuple(d if isinstance(d, Dim) else Dim(d) for d in dims)


@attr.s(frozen=True, slots=True)
class Dim:
    """One dimension in a runtime-validated tensor shape."""

    size = attr.ib(converter=_to_size)

    @size.validator
    def _valid_size(self, _: Any, size: Any) -> None:
        if size is None or size is Ellipsis:
            return
        if not isinstance(size, int) or size < 1:
            raise ValueError("size must be None, Ellipsis, or >1", size)

    def __str__(self) -> str:
        if self.size is Ellipsis:
            return "..."
        if self.size is None:
            return ":"
        return str(self.size)


def _compute_shape_spec(
    parsed: tuple[Dim, ...],
) -> tuple[bool, int, tuple[tuple[int, int], ...]]:
    n = len(parsed)
    has_ellipsis = parsed[0].size is Ellipsis
    if has_ellipsis:
        min_ndim = n - 1
        fixed = tuple(
            (i - n, d.size) for i, d in enumerate(parsed[1:], 1) if d.size is not None
        )
    else:
        min_ndim = n
        fixed = tuple((i, d.size) for i, d in enumerate(parsed) if d.size is not None)
    return has_ellipsis, min_ndim, fixed


_compile_shape_spec_cached = lru_cache(maxsize=512)(_compute_shape_spec)


def _compile_shape_spec(
    parsed: tuple[Dim, ...],
) -> tuple[bool, int, tuple[tuple[int, int], ...]]:
    try:
        return _compile_shape_spec_cached(parsed)
    except TypeError:
        return _compute_shape_spec(parsed)


@attr.s(slots=True, frozen=True)
class Shape:
    """Runtime-validatable tensor shape specification."""

    class Factory:
        """Construct ``Shape`` objects through subscription syntax."""

        @staticmethod
        def __getitem__(args: Any) -> "Shape":
            return Shape(args if isinstance(args, tuple) else (args,))

    spec = Factory()

    dims = attr.ib(converter=_to_dims)

    @dims.validator
    def _valid_dims(self, _: Any, dims: tuple[Dim, ...]) -> None:
        if len(dims) < 1:
            raise ValueError("Must have at least one dim.")
        if any(e.size is Ellipsis for e in dims[1:]):
            raise ValueError("Invalid dims", dims)

    def validate(self, shape: Iterable[int]) -> bool:
        """Validate concrete dimensions against this specification."""
        if not isinstance(shape, (tuple, list)):
            shape = tuple(shape)
        n = len(shape)
        has_ellipsis, min_ndim, fixed = _compile_shape_spec(self.dims)
        if has_ellipsis:
            if n < min_ndim:
                raise ValueError(
                    f"Fewer than expected dims in shape. "
                    f"expected: {self!s} received: {list(shape)}"
                )
        elif n != min_ndim:
            msg = (
                "No implied broadcast to shape."
                if (n > min_ndim or min_ndim - n == 1)
                else "Fewer than expected dims in shape."
            )
            raise ValueError(f"{msg} expected: {self!s} received: {list(shape)}")

        for axis, expected in fixed:
            actual = shape[axis]
            if actual != expected:
                raise ValueError(
                    f"Invalid dimension size. expected: {self!s} "
                    f"received: {list(shape)} dim: {expected} size: {actual}"
                )

        return True

    def __call__(self, _trait: Any, value: Any) -> Any:
        """Validate shape for given array."""
        try:
            self.validate(value.shape)
            return value
        except ValueError as vex:
            raise ValueError(f"Invalid shape: {value.shape} expected: {self}") from vex

    def __str__(self) -> str:
        return "[{}]".format(",".join(map(str, self.dims)))

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        assert not cycle
        p.text(str(self))
