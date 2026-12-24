import contextlib

import pytest
import torch

from tmol.utility._device import _numpy_from_tensors, _synchronize_device


def test_synchronize_device_is_a_cpu_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_synchronize(device: torch.device) -> None:
        raise AssertionError(f"unexpected CUDA synchronization on {device}")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_synchronize)

    _synchronize_device(torch.device("cpu"))


def test_synchronize_device_targets_a_concrete_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronized: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)

    _synchronize_device(torch.device("cuda"))

    assert synchronized == [torch.device("cuda", 2)]


def test_resolve_device_maps_none_to_the_default_device() -> None:
    from tmol.utility._device import resolve_device

    assert resolve_device(None) == torch.device("cpu")
    previous = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        assert resolve_device(None) == torch.device("meta")
    finally:
        torch.set_default_device(previous)


def test_check_same_device_accepts_matching_inputs() -> None:
    from tmol.utility._device import _check_same_device

    cpu = torch.device("cpu")
    _check_same_device(("a", cpu), ("b", "cpu"), ("c", torch.zeros(1)), ("d", None))
    _check_same_device(("only", cpu))
    _check_same_device(("a", None), ("b", None))
    _check_same_device(("a", torch.device("mps")), ("b", torch.device("mps", 0)))


def test_check_same_device_matches_unindexed_cuda_to_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tmol.utility._device import _check_same_device

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    _check_same_device(("a", torch.device("cuda")), ("b", torch.device("cuda", 0)))
    with pytest.raises(ValueError, match="b is on device 'cuda:1' but a is on"):
        _check_same_device(("a", torch.device("cuda")), ("b", torch.device("cuda", 1)))


def test_check_same_device_names_both_arguments_and_devices() -> None:
    from tmol.utility._device import _check_same_device

    with pytest.raises(ValueError) as error:
        _check_same_device(
            ("pose_stack", torch.device("cpu")),
            ("mask", None),
            ("sfxn", torch.device("meta")),
        )
    message = str(error.value)
    assert "sfxn is on device 'meta'" in message
    assert "pose_stack is on device 'cpu'" in message

    with pytest.raises(ValueError, match="mask is on device 'meta'"):
        _check_same_device(
            ("pose_stack", "cpu"), ("mask", torch.zeros(1, device="meta"))
        )


def test_check_same_device_reads_device_attributes() -> None:
    from types import SimpleNamespace

    from tmol.utility._device import _check_same_device

    _check_same_device(
        ("pose_stack", SimpleNamespace(device=torch.device("cpu"))), ("mask", None)
    )
    with pytest.raises(ValueError, match="sfxn is on device 'meta'"):
        _check_same_device(
            ("pose_stack", SimpleNamespace(device=torch.device("cpu"))),
            ("sfxn", SimpleNamespace(device=torch.device("meta"))),
        )


def test_check_same_device_infers_an_omitted_device_from_the_inputs() -> None:
    from tmol.utility._device import _check_same_device

    meta = torch.device("meta")
    assert (
        _check_same_device(("device", None), ("x", torch.zeros(1, device=meta))) == meta
    )
    assert _check_same_device(("device", None)) == torch.get_default_device()
    with pytest.raises(ValueError, match="x is on device 'meta' but device is on"):
        _check_same_device(("device", "cpu"), ("x", torch.zeros(1, device=meta)))


def test_metadata_download_preserves_views_and_observes_current_stream(torch_device):
    device = torch_device
    stream_ctx = (
        torch.cuda.stream(torch.cuda.Stream(device=device))
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with stream_ctx:
        matrix = torch.arange(30, dtype=torch.int64, device=device).view(5, 6)
        for shift in (0, 7):
            matrix.add_(shift)
            views = (matrix.T, matrix[:, 3:3], matrix[0, 0], matrix[::2, 1::2] > 8)
            for host, view in zip(_numpy_from_tensors(*views), views, strict=True):
                expected = view.cpu()
                actual = torch.from_numpy(host)
                assert actual.dtype == expected.dtype
                assert torch.equal(actual, expected)
