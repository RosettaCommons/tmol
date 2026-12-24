"""Bounded derived-data caches for immutable, possibly unhashable owners."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from operator import attrgetter

import numpy
import torch

from tmol_core.weak_identity_cache import WeakIdentityLRU as _WeakIdentityLRU

# Exact types that cannot contain CUDA tensors or participate in container cycles.
_LEAF_TYPES = frozenset(
    (
        str,
        bytes,
        bytearray,
        int,
        float,
        complex,
        bool,
        type(None),
        type,
        range,
        slice,
        numpy.ndarray,
        numpy.dtype,
        torch.device,
        torch.dtype,
    )
)

_KIND_LEAF = 0
_KIND_TENSOR = 1
_KIND_DICT = 2
_KIND_MAPPING = 3
_KIND_SEQ = 4
_KIND_SINGLE_FIELD = 5
_KIND_MULTI_FIELD = 6

_TYPE_PLAN_MAXSIZE = 4096
_TYPE_PLAN: dict[type, tuple[int, object]] = {}


def _plan_for_type(cls: type) -> tuple[int, object]:
    plan = _TYPE_PLAN.get(cls)
    if plan is not None:
        return plan
    # Exact-class host-only marker: check cls.__dict__ directly so subclasses
    # that add a tensor field are still traversed.
    if (
        cls in _LEAF_TYPES
        or cls.__dict__.get("_tmol_host_only") is True
        or issubclass(cls, (numpy.generic, type))
    ):
        plan = (_KIND_LEAF, None)
    elif cls is torch.Tensor or issubclass(cls, torch.Tensor):
        plan = (_KIND_TENSOR, None)
    elif cls is dict:
        plan = (_KIND_DICT, None)
    elif cls is tuple or cls is list or cls is set or cls is frozenset:
        plan = (_KIND_SEQ, None)
    elif issubclass(cls, Mapping):
        plan = (_KIND_MAPPING, None)
    elif issubclass(cls, (tuple, list, set, frozenset)):
        plan = (_KIND_SEQ, None)
    elif is_dataclass(cls):
        names = tuple(field.name for field in fields(cls))
        if not names:
            plan = (_KIND_LEAF, None)
        elif len(names) == 1:
            plan = (_KIND_SINGLE_FIELD, attrgetter(names[0]))
        else:
            plan = (_KIND_MULTI_FIELD, attrgetter(*names))
    else:
        attrs_fields = getattr(cls, "__attrs_attrs__", ())
        if not attrs_fields:
            plan = (_KIND_LEAF, None)
        elif len(attrs_fields) == 1:
            plan = (_KIND_SINGLE_FIELD, attrgetter(attrs_fields[0].name))
        else:
            plan = (
                _KIND_MULTI_FIELD,
                attrgetter(*(field.name for field in attrs_fields)),
            )
    if len(_TYPE_PLAN) >= _TYPE_PLAN_MAXSIZE:
        _TYPE_PLAN.clear()
    _TYPE_PLAN[cls] = plan
    return plan


def _cuda_devices(value):
    """Find CUDA tensor devices nested in supported cache value containers."""
    if not torch.cuda.is_initialized():
        return set()
    devices = set()
    pending = [value]
    seen = set()
    leaf_types = _LEAF_TYPES
    type_plan = _TYPE_PLAN
    while pending:
        item = pending.pop()
        item_type = type(item)
        if item_type in leaf_types:
            continue
        plan = type_plan.get(item_type)
        if plan is None:
            plan = _plan_for_type(item_type)
        kind, getter = plan
        if kind == _KIND_LEAF:
            continue
        if kind == _KIND_TENSOR:
            if item.device.type == "cuda":
                devices.add(item.device)
            continue

        item_id = id(item)
        if item_id in seen:
            continue
        seen.add(item_id)

        if kind == _KIND_DICT:
            if item:
                pending.extend(item.keys())
                pending.extend(item.values())
        elif kind == _KIND_SEQ:
            if item:
                pending.extend(item)
        elif kind == _KIND_MAPPING:
            pending.extend(item.keys())
            pending.extend(item.values())
        elif kind == _KIND_SINGLE_FIELD:
            pending.append(getter(item))
        else:
            pending.extend(getter(item))
    return devices


def _record_cuda_readiness(value):
    """Record producer-stream readiness for every CUDA device in a value."""
    readiness = []
    for device in sorted(_cuda_devices(value), key=lambda item: item.index):
        with torch.cuda.device(device):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
        readiness.append((device, event))
    return tuple(readiness)


def _wait_for_cuda_readiness(readiness):
    """Make each device's caller-current stream wait for cached production."""
    for device, event in readiness:
        torch.cuda.current_stream(device).wait_event(event)


class WeakIdentityLRU(_WeakIdentityLRU):
    """Shared owner-identity cache with Torch CUDA stream readiness."""

    @staticmethod
    def _record_readiness(value):
        return _record_cuda_readiness(value)

    @staticmethod
    def _wait_readiness(readiness):
        _wait_for_cuda_readiness(readiness)
