"""Helpers to choose between precompiled extensions and JIT dev mode."""

from __future__ import annotations

from functools import cache
import logging
import os

from tmol._cpp_lib import (
    TmolExtensionIncompatibleError,
    TmolExtensionNotBuiltError,
    _ensure_loaded,
)

logger = logging.getLogger(__name__)

_BRIDGE_SOURCES = (
    "torch_bridge.cpp",
    "torch_bridge_cpu_exact_score.cpp",
    "torch_bridge_cpu_exact_kin.cpp",
    "torch_bridge_cpu_nb_pair.cpp",
    "torch_bridge_cpu_nb_fused.cpp",
    "torch_bridge_plan.cpp",
    "torch_bridge_exact_pose_fwd.cuda.cu",
    "torch_bridge_exact_pose_bwd.cuda.cu",
    "torch_bridge_exact_na_constraint.cuda.cu",
    "torch_bridge_exact_rot_fwd.cuda.cu",
    "torch_bridge_exact_rot_bwd.cuda.cu",
    "torch_bridge_exact_kin.cuda.cu",
    "torch_bridge_exact_pack.cuda.cu",
    "torch_bridge_exact_plan.cuda.cu",
    "torch_bridge_nb_pair_pose_fwd.cuda.cu",
    "torch_bridge_nb_hbond_pose_fwd.cuda.cu",
    "torch_bridge_nb_pair_pose_bwd.cuda.cu",
    "torch_bridge_nb_pair_rot.cuda.cu",
    "torch_bridge_nb_ljlk_pose.cuda.cu",
    "torch_bridge_nb_ljlk_rot_plan.cuda.cu",
    "torch_bridge_nb_lk_ball_pose.cuda.cu",
    "torch_bridge_nb_lk_ball_rot.cuda.cu",
    "torch_bridge_nb_lk_ball_plan.cuda.cu",
    "torch_bridge_nb_hbond_plan.cuda.cu",
    "../cuda/score/common/whole_pose_scoring.cuda.cu",
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _ensure_compiled_or_jit() -> bool:
    """Return True if JIT should be used, False if precompiled _C is loaded."""
    if _env_flag("TMOL_USE_JIT"):
        logger.info("tmol: TMOL_USE_JIT=1; using JIT extensions.")
        return True
    try:
        _ensure_loaded()
        return False
    except (TmolExtensionNotBuiltError, TmolExtensionIncompatibleError) as exc:
        if _env_flag("TMOL_JIT_FALLBACK"):
            logger.warning(
                "tmol: precompiled extensions unavailable (%s); falling back to JIT.",
                exc,
            )
            return True
        raise


def _jit_load(module_name: str, file: str, sources, **kwargs):
    from tmol.utility._cpp_extension import (
        _cuda_if_available,
        _load,
        _modulename,
        _relpaths,
    )

    return _load(
        _modulename(module_name),
        _cuda_if_available(_relpaths(file, sources)),
        **kwargs,
    )


def _load_ops(
    module_name: str,
    file: str,
    sources,
    ops_name: str,
    *,
    extra_namespaces: tuple[str, ...] = (),
):
    """JIT-compile and register torch ops if needed, then return ``torch.ops.<ops_name>``."""
    if _ensure_compiled_or_jit():
        _jit_load(module_name, file, sources, is_python_module=False)
        from tmol._cpp_lib import _register_namespace_dispatch

        for ns in (ops_name, *extra_namespaces):
            _register_namespace_dispatch(ns)
    import torch

    return getattr(torch.ops, ops_name)


@cache
def _load_bridge():
    """Return the unified ``torch.ops.tmol_bridge`` namespace."""
    from pathlib import Path

    return _load_ops(
        "tmol.backends.torch",
        str(Path(__file__).parent / "backends/torch/_bridge.py"),
        _BRIDGE_SOURCES,
        "tmol_bridge",
        extra_namespaces=("tmol_constraint",),
    )


def _load_module(module_name: str, file: str, sources, precompiled_path: str):
    """JIT-compile or import a precompiled pybind11 module."""
    if _ensure_compiled_or_jit():
        return _jit_load(module_name, file, sources)
    import importlib

    return importlib.import_module(precompiled_path)
