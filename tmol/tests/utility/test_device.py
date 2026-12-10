import pytest
import torch

from tmol.utility._device import _synchronize_device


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
