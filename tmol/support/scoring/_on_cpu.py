"""Build database tensors on the CPU whatever PyTorch's default device is."""

import functools

import torch


def on_cpu(function):
    """Run ``function`` with the CPU as the device for new tensors.

    The converters build tensors without naming a device, and torch.save
    records each tensor's device in the file. Without this, a converter run
    under a GPU default device would write a database that loads onto the GPU.
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with torch.device("cpu"):
            return function(*args, **kwargs)

    return wrapper
