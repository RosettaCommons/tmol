import numpy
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
    return t.to(device=device, dtype=dtype or t.dtype, non_blocking=non_blocking)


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
    """Resolve ``device`` so that two spellings of one device compare equal.

    Beyond ``resolve_device``, an unindexed non-CUDA accelerator such as
    ``mps`` is the same device as its only indexed form, ``mps:0``.
    """
    device = resolve_device(device)
    if device.type not in ("cpu", "cuda") and device.index is None:
        return torch.device(device.type, 0)
    return device


def _check_same_device(*named: tuple[str, object]) -> torch.device:
    """Return the device shared by the named inputs, or raise if they disagree.

    Pass a function's ``device`` argument as the first pair: when it is
    ``None`` it is skipped, so the device comes from the other inputs, and
    only an explicit ``device`` can disagree with them.

    Args:
        named: ``(argument name, value)`` pairs. A value is a device, a device
            string, or anything with a ``device`` attribute (a tensor,
            ``PoseStack``, ``ScoreFunction``, ``MoveMap``, ``PackerTask``,
            ``ConstraintSet``, ``PackedBlockTypes``); ``None`` marks an omitted
            optional argument and is skipped. The first remaining pair is the
            reference the others are compared with.

    Returns:
        The reference device, resolved with ``resolve_device``; PyTorch's
        default device when every value is ``None``.

    Raises:
        ValueError: An input's device differs from the reference input's. The
            message names both arguments and both devices.
    """
    reference_name = reference = reference_resolved = None
    for name, value in named:
        if value is None:
            continue
        device = value if isinstance(value, (torch.device, str)) else value.device
        if reference is None:
            reference_name, reference = name, device
            continue
        if device == reference:
            continue
        if reference_resolved is None:
            reference_resolved = _comparable_device(reference)
        if _comparable_device(device) != reference_resolved:
            raise ValueError(
                f"{name} is on device '{device}' but {reference_name} is on "
                f"device '{reference}'; pass inputs on the same device"
            )
    return resolve_device(reference)
