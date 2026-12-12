"""Aligned tensor records with bounded decoding and one device transfer."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import zstandard

_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
}
_ALIGNMENT = 64
_HEADER_LIMIT = 16 * 2**20


def _tensor_key(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _aligned(size: int) -> int:
    return (size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _invalid_constant(value):
    raise ValueError(f"Nonfinite tensor record metadata: {value}")


def encode_tensor_record(state, shared: dict[str, int] | None = None) -> bytes:
    """Serialize only tensors and primitive containers, deduplicating tensors."""
    shared = {} if shared is None else shared
    indices = {}
    tensors = []
    size = 0

    def encode(value):
        nonlocal size
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise ValueError(
                    "Prepared tensor records cannot contain live gradients"
                )
            tensor = value.detach().cpu().contiguous()
            kind = str(tensor.dtype).removeprefix("torch.")
            if kind not in _DTYPES:
                raise ValueError(f"Unsupported tensor dtype: {tensor.dtype}")
            key = _tensor_key(tensor)
            if key in shared:
                return {"shared": shared[key]}
            if key not in indices:
                indices[key] = len(tensors)
                tensors.append((size, tensor, kind))
                size += _aligned(tensor.nbytes)
            return {"tensor": indices[key]}
        if type(value) is dict:
            if not all(type(key) is str for key in value):
                raise ValueError("Tensor record mappings require string keys")
            return {"dict": {key: encode(item) for key, item in value.items()}}
        if type(value) in (tuple, list):
            return {type(value).__name__: [encode(item) for item in value]}
        if type(value) in (str, int, float, bool, type(None)):
            return value
        raise ValueError(f"Unsupported tensor record value: {type(value).__name__}")

    tree = encode(state)
    index = [(offset, tuple(t.shape), kind) for offset, t, kind in tensors]
    header = json.dumps([tree, index], separators=(",", ":"), allow_nan=False).encode()
    if len(header) > _HEADER_LIMIT:
        raise ValueError("Tensor record header exceeds its byte budget")
    start = _aligned(len(header) + 8)
    result = bytearray(start + size)
    result[:8] = len(header).to_bytes(8, "little")
    result[8 : 8 + len(header)] = header
    for offset, tensor, _ in tensors:
        result[start + offset : start + offset + tensor.nbytes] = (
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    return bytes(result)


def _decode(tree, tensors, shared):
    # A module-level recursion avoids a closure cycle retaining device buffers.
    if type(tree) is not dict:
        if type(tree) not in (str, int, float, bool, type(None)):
            raise ValueError("Invalid tensor record value")
        return tree
    if len(tree) != 1:
        raise ValueError("Invalid tensor record tag")
    tag, value = next(iter(tree.items()))
    if tag in ("tensor", "shared"):
        source = tensors if tag == "tensor" else shared
        if type(value) is not int or not 0 <= value < len(source):
            raise ValueError("Invalid tensor reference")
        return source[value]
    if tag == "dict" and type(value) is dict:
        return {key: _decode(item, tensors, shared) for key, item in value.items()}
    if tag in ("tuple", "list") and type(value) is list:
        items = [_decode(item, tensors, shared) for item in value]
        return tuple(items) if tag == "tuple" else items
    raise ValueError("Unknown tensor record tag")


def _parse_tensor_record_host(
    data: bytes,
    *,
    shared=(),
    max_bytes: int = 256 * 2**20,
    pin_memory: bool = False,
) -> tuple[object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
    """Validate layout on CPU and stage one contiguous host byte tensor."""
    if len(data) < 8 or len(data) > max_bytes:
        raise ValueError("Truncated tensor record")
    length = int.from_bytes(data[:8], "little")
    start = _aligned(length + 8)
    if length > _HEADER_LIMIT or start > len(data):
        raise ValueError("Invalid tensor record header size")
    try:
        header = json.loads(data[8 : 8 + length], parse_constant=_invalid_constant)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("Invalid tensor record header") from error
    if type(header) is not list or len(header) != 2 or type(header[1]) is not list:
        raise ValueError("Invalid tensor record index")
    tree, index = header
    width = len(data) - start
    checked = []
    expected_offset = 0
    for item in index:
        if type(item) is not list or len(item) != 3:
            raise ValueError("Invalid tensor record layout")
        offset, shape, kind = item
        if (
            type(offset) is not int
            or offset != expected_offset
            or type(kind) is not str
            or kind not in _DTYPES
            or type(shape) is not list
            or len(shape) > 64
            or any(type(dim) is not int or not 0 <= dim < 2**63 for dim in shape)
        ):
            raise ValueError("Invalid tensor record layout")
        dtype = _DTYPES[kind]
        size = math.prod(shape) * dtype.itemsize
        if offset + size > width or math.prod(max(dim, 1) for dim in shape) >= 2**63:
            raise ValueError("Tensor extends beyond its record")
        checked.append((offset, size, dtype, shape))
        expected_offset += _aligned(size)
    if expected_offset != width:
        raise ValueError("Tensor record has trailing or missing bytes")
    # Check references before allocating pinned host or device storage.
    _decode(tree, [None] * len(checked), shared)
    if not width:
        host = torch.empty(0, dtype=torch.uint8)
    elif pin_memory:
        host = torch.empty(width, dtype=torch.uint8, pin_memory=True)
        host.numpy()[:] = np.frombuffer(data, dtype=np.uint8, offset=start)
    else:
        host = torch.from_numpy(
            np.frombuffer(data, dtype=np.uint8, offset=start).copy()
        )
    return tree, checked, host


def _materialize_tensor_record(
    parsed: tuple[object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor],
    *,
    device: torch.device,
    shared=(),
    non_blocking: bool = False,
):
    """Transfer a validated host tensor record in one device copy."""
    tree, checked, host = parsed
    device = torch.device(device)
    if any(type(t) is not torch.Tensor or t.device != device for t in shared):
        raise ValueError("Shared tensors must use the requested device")
    buffer = host.to(device, non_blocking=non_blocking)
    tensors = [
        buffer.narrow(0, offset, size).view(dtype).reshape(shape)
        for offset, size, dtype, shape in checked
    ]
    return _decode(tree, tensors, shared)


def decode_tensor_record(
    data: bytes, *, device: torch.device, shared=(), max_bytes=256 * 2**20
):
    """Validate the complete layout on CPU before allocating device storage."""
    parsed = _parse_tensor_record_host(data, shared=shared, max_bytes=max_bytes)
    return _materialize_tensor_record(parsed, device=device, shared=shared)


def write_tensor_record(path: Path, state, *, shared=None) -> dict:
    data = encode_tensor_record(state, shared)
    compressed = zstandard.ZstdCompressor(level=1).compress(data)
    path.write_bytes(compressed)
    return {
        "file": path.name,
        "bytes": len(compressed),
        "decoded_bytes": len(data),
        "sha256": hashlib.sha256(compressed).hexdigest(),
    }


def _read_tensor_record_host(
    root: Path,
    spec: dict,
    *,
    shared=(),
    max_bytes: int = 256 * 2**20,
    pin_memory: bool = False,
) -> tuple[object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
    """Read, checksum, decompress and validate one record on CPU."""
    if (
        type(spec) is not dict
        or set(spec) != {"file", "bytes", "decoded_bytes", "sha256"}
        or type(spec["file"]) is not str
        or Path(spec["file"]).name != spec["file"]
        or type(spec["bytes"]) is not int
        or type(spec["decoded_bytes"]) is not int
        or type(spec["sha256"]) is not str
    ):
        raise ValueError("Invalid tensor record specification")
    path = (root / spec["file"]).resolve()
    if path.parent != root.resolve():
        raise ValueError("Tensor record path leaves its archive")
    if (
        not 8 <= spec["decoded_bytes"] <= max_bytes
        or not 0 < spec["bytes"] <= max_bytes
    ):
        raise ValueError("Tensor record exceeds its byte budget")
    with path.open("rb") as handle:
        compressed = handle.read(spec["bytes"] + 1)
    if (
        len(compressed) != spec["bytes"]
        or hashlib.sha256(compressed).hexdigest() != spec["sha256"]
    ):
        raise ValueError("Tensor record checksum differs")
    try:
        frame = zstandard.get_frame_parameters(compressed)
        # max_output_size alone does not bound a frame with a declared size.
        # Require our writer's exact size and bound its window before decoding.
        if frame.content_size != spec["decoded_bytes"] or frame.window_size > max_bytes:
            raise ValueError("Tensor record decoded size or window differs")
        data = zstandard.ZstdDecompressor().decompress(
            compressed, max_output_size=spec["decoded_bytes"], allow_extra_data=False
        )
    except zstandard.ZstdError as error:
        raise ValueError("Invalid compressed tensor record") from error
    if len(data) != spec["decoded_bytes"]:
        raise ValueError("Tensor record decoded size differs")
    return _parse_tensor_record_host(
        data, shared=shared, max_bytes=max_bytes, pin_memory=pin_memory
    )


def read_tensor_record(
    root: Path, spec: dict, *, device: torch.device, shared=(), max_bytes=256 * 2**20
):
    """Verify bounded bytes before decoding a trusted, version-bound record."""
    parsed = _read_tensor_record_host(root, spec, shared=shared, max_bytes=max_bytes)
    return _materialize_tensor_record(parsed, device=device, shared=shared)
