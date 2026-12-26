"""Tensor type attributes for torch arrays."""

from functools import singledispatch
import numbers
import typing

import numpy
import torch

from ._tensor import _TensorType, _cat_internal

_torch_dtype_mapping = {
    float: torch.float32,
    bool: torch.bool,
    numpy.float16: torch.float16,
    numpy.float32: torch.float32,
    numpy.float64: torch.float64,
    numpy.uint8: torch.uint8,
    numpy.bool_: torch.uint8,
    numpy.int8: torch.int8,
    numpy.int16: torch.int16,
    numpy.int32: torch.int32,
    numpy.int64: torch.int64,
}


@singledispatch
def _torch_dtype(dt):
    """Resolve a torch dtype via numpy's dtype parsing system."""
    explicit_dtype = _torch_dtype_mapping.get(dt)
    if explicit_dtype is not None:
        return explicit_dtype

    numeric_type = numpy.dtype(dt).type
    torch_type = _torch_dtype_mapping.get(numeric_type)
    if torch_type is None:
        raise ValueError(f"Unsupported dtype: {dt} numeric type: {numeric_type}")

    return torch_type


@_torch_dtype.register(torch.dtype)
def _torch_dtype_impl(dt):
    return dt


def _like_kwargs(t: torch.Tensor):
    """Extract kwargs args needed to initialize an identical tensor."""
    return dict(dtype=t.dtype, layout=t.layout, device=t.device)


class Tensor(_TensorType):
    """Runtime-checkable PyTorch tensor annotation with dtype and shape metadata."""

    _module: typing.ClassVar = torch
    _tensortype: typing.ClassVar = torch.Tensor

    @classmethod
    def _convert_dtype(cls, t):
        return _torch_dtype(t)

    @classmethod
    def convert(cls, value):
        if not isinstance(value, torch.Tensor):
            if isinstance(value, numpy.ndarray):
                if value.dtype.type == numpy.bool_:
                    value = value.astype("u1")
                value = torch.from_numpy(value)
            elif isinstance(value, numbers.Number):
                value = torch.Tensor([value])[0]
            else:
                value = torch.Tensor(value)

        if value.dtype != cls.dtype:
            value = value.to(cls.dtype)

        if value.ndim == 0 and cls._shape_meta()[1]:
            value = value.reshape(1)

        cls.validate(value)
        return value


@_cat_internal.register(torch.Tensor)
def _cat_tensor(first, rest, dim=0, out=None):
    return torch.cat([first, *rest], dim=dim, out=out)
