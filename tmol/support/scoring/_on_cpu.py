"""Build database tensors on the CPU whatever PyTorch's default device is."""

import functools
from collections.abc import Callable

import torch


def on_cpu[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Run ``function`` with the CPU as the device for new tensors.

    The converters build tensors without naming a device, and torch.save
    records each tensor's device in the file. Without this, a converter run
    under a GPU default device would write a database that loads onto the GPU.
    """

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with torch.device("cpu"):
            return function(*args, **kwargs)

    return wrapper
