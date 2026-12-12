import gc
import hashlib
import json
import weakref

import pytest
import torch
import zstandard

from tmol.utility._tensor_record import (
    _tensor_key,
    decode_tensor_record,
    encode_tensor_record,
    read_tensor_record,
    write_tensor_record,
)


def test_record_roundtrip_and_release(torch_device, tmp_path):
    tensors = [
        torch.arange(12).reshape(3, 4).t(),
        torch.tensor(1.25, dtype=torch.float64),
        torch.empty((0, 3)),
        torch.tensor([True, False]),
        torch.tensor([1.5, -2], dtype=torch.bfloat16),
    ]
    state = {"tensors": tensors, "alias": tensors[0].clone(), "tuple": (1, False, None)}
    spec = write_tensor_record(tmp_path / "record.bin", state)
    restored = read_tensor_record(tmp_path, spec, device=torch_device)
    for got, want in zip(restored["tensors"], tensors, strict=True):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
        assert got.device == torch_device
    assert restored["tuple"] == (1, False, None)
    assert type(restored["tuple"]) is tuple
    assert restored["alias"] is restored["tensors"][0]
    # Views share one allocation, with no recursive decoder closure retaining it.
    assert len({t.untyped_storage().data_ptr() for t in restored["tensors"]}) == 1
    ref = weakref.ref(restored["alias"])
    del restored
    gc.collect()
    assert ref() is None


def test_record_shared_table_reference(torch_device):
    table = torch.arange(7)
    data = encode_tensor_record((table, table), {_tensor_key(table): 0})
    shared = table.to(torch_device)
    result = decode_tensor_record(data, device=torch_device, shared=(shared,))
    assert result[0] is result[1] is shared
    with pytest.raises(ValueError, match="reference"):
        decode_tensor_record(data, device=torch_device)


def _record(tree, index, width=64):
    header = json.dumps([tree, index]).encode()
    start = (len(header) + 8 + 63) // 64 * 64
    return (
        len(header).to_bytes(8, "little")
        + header
        + bytes(start - 8 - len(header) + width)
    )


@pytest.mark.parametrize(
    "tree,index,width",
    [
        ({"tensor": -1}, [[0, [1], "int64"]], 64),
        ({"tensor": True}, [[0, [1], "int64"]], 64),
        ({"tensor": 0}, [[1, [1], "int64"]], 64),
        ({"tensor": 0}, [[0, [9], "int64"]], 64),
        ({"tensor": 0}, [[0, [-1], "int64"]], 64),
        ({"tensor": 0}, [[0, [0, 2**63], "int64"]], 0),
        ({"tensor": 0}, [[0, [1], "bogus"]], 64),
        ({"tensor": 0}, [[0, [1], []]], 64),
        ({"tensor": 0}, [[0, [1], "int64"], [0, [1], "int64"]], 64),
        ({"dict": []}, [], 0),
        ({"list": {}}, [], 0),
        ({"tuple": 1}, [], 0),
        (float("nan"), [], 0),
        (None, [], 64),
    ],
)
def test_invalid_layout_rejected_before_device_transfer(tree, index, width):
    # An unavailable device is intentional: layout validation must precede allocation.
    with pytest.raises(ValueError):
        decode_tensor_record(
            _record(tree, index, width), device=torch.device("cuda:999")
        )


def test_record_checksum_size_and_path_guards(tmp_path):
    path = tmp_path / "record.bin"
    spec = write_tensor_record(path, torch.arange(4))
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="budget"):
        read_tensor_record(tmp_path, spec, device=cpu, max_bytes=1)
    for field, value in (
        ("file", "../record.bin"),
        ("bytes", True),
        ("decoded_bytes", 1.5),
    ):
        with pytest.raises(ValueError):
            read_tensor_record(tmp_path, {**spec, field: value}, device=cpu)
    data = path.read_bytes()
    path.write_bytes(data + b"extra")
    with pytest.raises(ValueError, match="checksum"):
        read_tensor_record(tmp_path, spec, device=cpu)
    # A matching compressed checksum must not bypass the decompressed byte budget.
    data = zstandard.ZstdCompressor().compress(b"a" * 100_000)
    path.write_bytes(data)
    spec.update(
        bytes=len(data), decoded_bytes=64, sha256=hashlib.sha256(data).hexdigest()
    )
    with pytest.raises(ValueError, match="decoded size"):
        read_tensor_record(tmp_path, spec, device=cpu)


def test_live_gradients_and_objects_cannot_be_exported():
    for state in (torch.ones(3, requires_grad=True), object(), {1: None}):
        with pytest.raises(ValueError):
            encode_tensor_record(state)


@pytest.mark.parametrize(
    "encoding", ["unknown_size", "truncated", "trailing", "concatenated"]
)
def test_invalid_compressed_frame_rejected(tmp_path, encoding):
    raw = encode_tensor_record(torch.arange(4))
    payload = zstandard.ZstdCompressor(
        write_content_size=encoding != "unknown_size"
    ).compress(raw)
    if encoding == "truncated":
        payload = payload[:-1]
    elif encoding == "trailing":
        payload += b"extra"
    elif encoding == "concatenated":
        payload += zstandard.ZstdCompressor().compress(raw)
    (tmp_path / "record.bin").write_bytes(payload)
    spec = dict(
        file="record.bin",
        bytes=len(payload),
        decoded_bytes=len(raw),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    with pytest.raises(ValueError):
        read_tensor_record(tmp_path, spec, device=torch.device("cpu"))


def test_host_staging_and_non_blocking_materialize(torch_device, tmp_path):
    from tmol.utility._tensor_record import (
        _materialize_tensor_record,
        _read_tensor_record_host,
    )

    state = {
        "ints": torch.arange(19, dtype=torch.int32),
        "floats": torch.linspace(-1.0, 2.0, 11, dtype=torch.float64),
    }
    spec = write_tensor_record(tmp_path / "record.bin", state)
    pin = torch_device.type == "cuda"
    parsed = _read_tensor_record_host(tmp_path, spec, pin_memory=pin)
    assert parsed[2].is_pinned() == pin
    restored = _materialize_tensor_record(parsed, device=torch_device, non_blocking=pin)
    if pin:
        torch.cuda.synchronize(torch_device)
    torch.testing.assert_close(restored["ints"].cpu(), state["ints"], rtol=0, atol=0)
    torch.testing.assert_close(
        restored["floats"].cpu(), state["floats"], rtol=0, atol=0
    )
