"""Torch storage adapter for shared scientific parameter identity."""

from threading import Lock

import torch
from tmol_core.database.content_hash import _content_hash as _host_content_hash

# Torch removes process-wide class aliases when a safe_globals context exits.
_archive_lock = Lock()


def _tensor_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return None


def _content_hash(*parts):
    return _host_content_hash(*parts, array_view=_tensor_array)


def _load_legacy_torch_archive(fname: str, old_module: str, classes, extra=()):
    """Load a versioned Torch scoring archive with legacy pickle class aliases."""
    safe = []
    for cls in classes:
        safe.append(cls)
        safe.append((cls, f"{old_module}.{cls.__name__}"))
    safe.extend(extra)
    with _archive_lock, torch.serialization.safe_globals(safe):
        return torch.load(fname, map_location="cpu", mmap=True, weights_only=True)
