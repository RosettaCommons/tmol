"""PyTorch CUDA-readiness binding for shared ``tmol_core.cache`` annotations."""

from itertools import product

import torch

from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import (
    _cuda_devices,
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)
from tmol_core.cache import (  # noqa: F401
    AnnotationKey,
    _AnnotationLRU,
    _DEFAULT_ANNOTATION_CACHE_SIZE,
    _annotation_cache_size,
    _cached_annotation,
    _invalidate_annotation,
    _latest_annotation,
    _store_annotation as _core_store_annotation,
    register_annotation_hooks,
)

_ANNOTATION_CACHE_SIZE = _annotation_cache_size()


def _normalize_setting(value):
    if isinstance(value, torch.device):
        value = resolve_device(value)
        return torch.device("cpu") if value.type == "cpu" else value
    if isinstance(value, tuple):
        return tuple(_normalize_setting(item) for item in value)
    return value


register_annotation_hooks(
    cuda_devices=_cuda_devices,
    record_readiness=_record_cuda_readiness,
    wait_readiness=_wait_for_cuda_readiness,
    normalize_setting=_normalize_setting,
)


def _store_annotation(owner, attribute, key, value, *, fields=(), block_fields=()):
    # Enumerate residue bindings only when publishing a new palette.
    bindings = product(owner.active_block_types, block_fields) if block_fields else ()
    return _core_store_annotation(
        owner,
        attribute,
        key,
        value,
        fields=fields,
        bindings=bindings,
        capacity=_ANNOTATION_CACHE_SIZE,
    )


def _get_or_store_annotation(
    owner, attribute, key, build, *, fields=(), block_fields=(), attr=None
):
    cached = _cached_annotation(owner, attribute, key)
    if cached is not None:
        return cached
    value = build()
    if attr is not None:
        setattr(owner, attr, value)
        fields = fields or (attr,)
    return _store_annotation(
        owner, attribute, key, value, fields=fields, block_fields=block_fields
    )
