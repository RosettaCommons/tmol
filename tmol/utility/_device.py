import numpy
import torch


def resolve_device(device: torch.device | str | None) -> torch.device:
    """Resolve ``device`` to the concrete device that tensors land on."""
    device = torch.get_default_device() if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu") if device.type == "cpu" else device


def _dev_tensor(
    arr: numpy.ndarray,
    device: torch.device,
    dtype: torch.dtype | None = None,
    *,
    non_blocking: bool = False,
) -> torch.Tensor:
    """Keep contiguous native strides even for empty NumPy tables."""
    if arr.size == 0:
        return torch.empty(
            arr.shape,
            dtype=dtype if dtype is not None else torch.from_numpy(arr).dtype,
            device=device,
        )
    t = torch.from_numpy(numpy.ascontiguousarray(arr))
    return t.to(
        device=device,
        dtype=dtype if dtype is not None else t.dtype,
        non_blocking=non_blocking,
    )


def _numpy_from_tensors(*tensors: torch.Tensor) -> tuple[numpy.ndarray, ...]:
    """Copy same-device metadata to the host with one CUDA stream wait."""
    if not tensors:
        return ()
    device = tensors[0].device
    if any(x.device != device for x in tensors):
        raise ValueError("metadata tensors must share a device")
    if device.type == "cpu":
        return tuple(x.detach().numpy() for x in tensors)
    cuda = device.type == "cuda"
    host = [x.detach().to("cpu", non_blocking=cuda) for x in tensors]
    if cuda:
        torch.cuda.current_stream(device).synchronize()
    return tuple(x.numpy() for x in host)


def _synchronize_device(device: torch.device) -> None:
    """Wait for queued CUDA or MPS work on ``device``; no-op on CPU."""
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _comparable_device(device: torch.device | str) -> torch.device:
    """Resolve ``device`` so equivalent spellings (e.g. ``mps`` and ``mps:0``) match."""
    device = resolve_device(device)
    if device.type not in ("cpu", "cuda") and device.index is None:
        return torch.device(device.type, 0)
    return device


def _check_same_device(*named: tuple[str, object]) -> torch.device:
    """Return the shared device of non-None ``(name, value)`` inputs or raise ``ValueError``."""
    ref_name = ref = ref_resolved = None
    for name, value in named:
        if value is None:
            continue
        device = value if isinstance(value, (torch.device, str)) else value.device
        if ref is None:
            ref_name, ref = name, device
        elif device != ref:
            if ref_resolved is None:
                ref_resolved = _comparable_device(ref)
            if _comparable_device(device) != ref_resolved:
                raise ValueError(
                    f"{name} is on device '{device}' but {ref_name} is on "
                    f"device '{ref}'; pass inputs on the same device"
                )
    return resolve_device(ref)
