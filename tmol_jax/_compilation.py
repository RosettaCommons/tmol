"""Compilation contracts shared by JAX execution adapters."""

from functools import lru_cache, wraps

import jax

try:
    from jax._src.core import trace_ctx as _trace_ctx
except Exception:  # pragma: no cover
    _trace_ctx = None


def is_tracing(value=()):
    """Return True inside an active JAX trace (even with concrete operands)."""
    # A top-level call has no active transform. Avoid flattening all the
    # scorer's parameter arrays on every invocation just to check for tracers.
    if _trace_ctx is not None:
        return not _trace_ctx.is_top_level()
    if isinstance(value, jax.core.Tracer):
        return True
    if isinstance(value, jax.Array):
        return False
    return any(
        isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(value)
    )


def _jit(function, *, compiler_options, static_argnames=(), donate_argnums=()):
    compiled = jax.jit(
        function,
        static_argnames=static_argnames,
        donate_argnums=donate_argnums,
        compiler_options=compiler_options,
    )

    @wraps(function)
    def execute(*args, **kwargs):
        # Compiler options belong to the outermost jit. An enclosing user
        # transformation owns compilation and receives the ordinary array graph.
        if is_tracing((args, kwargs)):
            return function(*args, **kwargs)
        return compiled(*args, **kwargs)

    execute.lower = compiled.lower
    execute._tmol_jit_options = dict(
        compiler_options=compiler_options,
        static_argnames=static_argnames,
        donate_argnums=donate_argnums,
    )
    return execute


def jit_without_autotuning(function, *, static_argnames=(), donate_argnums=()):
    """Compile without GPU autotuning; enclosing transforms own compilation."""
    return _jit(
        function,
        static_argnames=static_argnames,
        donate_argnums=donate_argnums,
        compiler_options={"xla_gpu_autotune_level": 0},
    )


@lru_cache(maxsize=64)
def with_cuda_graph(function, enabled):
    """Select XLA command-buffer execution without caching numeric operands."""
    settings = dict(getattr(function, "_tmol_jit_options", {}))
    options = dict(settings.pop("compiler_options", {}))
    options["xla_gpu_enable_command_buffer"] = (
        "FUSION,CUSTOM_CALL,CUBLAS,CUDNN" if enabled else ""
    )
    if enabled:
        options["xla_gpu_graph_min_graph_size"] = 1
    return _jit(
        getattr(function, "__wrapped__", function),
        compiler_options=options,
        **settings,
    )
