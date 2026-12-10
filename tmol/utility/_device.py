import torch


def resolve_device(device: torch.device | str | None) -> torch.device:
    """Resolve a device to the concrete device that tensors would land on.

    ``None`` becomes PyTorch's default device (``torch.get_default_device()``),
    an unindexed CUDA device becomes the current CUDA device, and any CPU
    device becomes ``"cpu"``.
    """
    device = torch.get_default_device() if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu") if device.type == "cpu" else device


def _synchronize_device(device: torch.device) -> None:
    """Wait for queued CUDA work on ``device``; do nothing for CPU devices."""
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
