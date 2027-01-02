"""Bind shared host preparation lazily on the first eager JAX call."""

from functools import lru_cache, partial

from tmol_core._host_ops import bind_host
from tmol_jax.score._native import native_symbol


@lru_cache(maxsize=1)
def _dispatcher():
    return bind_host(partial(native_symbol, "cpu"))


def invoke(operation, *arguments):
    return _dispatcher()(operation, *arguments)
