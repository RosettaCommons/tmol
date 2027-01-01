"""Auto-configure CUDA environment for pip-installed CUDA toolkit.

Discovers pip-installed ``nvcc`` under ``site-packages/nvidia/cu*/`` when
``CUDA_HOME`` / ``CUDA_PATH`` are unset, configures ``CUDA_HOME``, ``PATH``,
and ``LD_LIBRARY_PATH``, creates PyTorch compatibility symlinks, and locates
CCCL headers. Call :func:`_setup` before importing ``torch.utils.cpp_extension``.
"""

from __future__ import annotations

import contextlib
import glob
import logging
import os
import site

log = logging.getLogger(__name__)
_setup_done = False


def _prepend_env_path(var: str, entry: str, *, always_sep: bool = False) -> None:
    cur = os.environ.get(var, "")
    if entry not in cur.split(os.pathsep):
        os.environ[var] = f"{entry}{os.pathsep}{cur}" if cur or always_sep else entry


def _ensure_symlink(link_path: str, target: str, desc: str, hint: str) -> None:
    if os.path.exists(link_path):
        return
    try:
        os.symlink(target, link_path)
        log.info("tmol: created %s %s -> %s", desc, link_path, target)
    except OSError as exc:
        log.warning(
            "tmol: could not create %s: %s. %s Fix: ln -s %s %s",
            desc,
            exc,
            hint,
            target,
            link_path,
        )


def _site_packages() -> list[str]:
    paths: list[str] = []
    with contextlib.suppress(AttributeError):
        paths.extend(site.getsitepackages())
    if user_sp := getattr(site, "getusersitepackages", lambda: None)():
        paths.append(user_sp)
    return paths


def _find_pip_cuda_home() -> str | None:
    for sp in _site_packages():
        nvidia_dir = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia_dir):
            continue
        for cuda_dir in sorted(
            glob.glob(os.path.join(nvidia_dir, "cu*")), reverse=True
        ):
            nvcc = os.path.join(cuda_dir, "bin", "nvcc")
            if os.path.isfile(nvcc) and os.access(nvcc, os.X_OK):
                return cuda_dir
    return None


def _setup() -> None:
    """Discover pip-installed CUDA toolkit and configure the environment (idempotent)."""
    global _setup_done
    if _setup_done:
        return
    _setup_done = True

    if existing := os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        log.debug("CUDA_HOME already set (%s); skipping pip CUDA auto-setup.", existing)
        return
    if (cuda_home := _find_pip_cuda_home()) is None:
        log.debug("No pip-installed nvcc found; skipping CUDA auto-setup.")
        return

    log.info("tmol: auto-detected pip CUDA toolkit at %s", cuda_home)
    os.environ["CUDA_HOME"] = cuda_home
    _prepend_env_path("PATH", os.path.join(cuda_home, "bin"), always_sep=True)
    lib_dir = os.path.join(cuda_home, "lib")
    _prepend_env_path("LD_LIBRARY_PATH", lib_dir)

    unversioned = os.path.join(lib_dir, "libcudart.so")
    if not os.path.exists(unversioned):
        if candidates := sorted(glob.glob(os.path.join(lib_dir, "libcudart.so.*"))):
            _ensure_symlink(
                unversioned,
                os.path.basename(candidates[-1]),
                f"libcudart.so symlink in {lib_dir}",
                "JIT compilation may fail at link time.",
            )

    cuda_dirname = os.path.basename(cuda_home)
    if cuda_dirname != "cu12":
        _ensure_symlink(
            os.path.join(os.path.dirname(cuda_home), "cu12"),
            cuda_dirname,
            "cu12 compat symlink",
            "PyTorch JIT compilation may fail to locate nvcc.",
        )


def _get_cccl_include() -> str | None:
    """Return the pip-installed CCCL include directory, or ``None`` if absent."""
    for sp in _site_packages():
        cccl_inc = os.path.join(sp, "nvidia", "cuda_cccl", "include")
        if os.path.isdir(cccl_inc):
            return cccl_inc
    return None
