import os
import pathlib
import shutil
import sys
import warnings
from functools import wraps

from .. import _include_paths
from .._cuda_env import _get_cccl_include, _setup as _cuda_env_setup
from ..extern import include_paths as extern_include_paths

# PyTorch reads CUDA_HOME when torch.utils.cpp_extension is imported.
_cuda_env_setup()

import torch.utils.cpp_extension  # noqa: E402
from torch.utils.cpp_extension import _is_cuda_file  # noqa: E402

# Add warning filter for use of c++ (rather than g++) for extension
# compilation. c++ is provided by g++ on our platform.
warnings.filterwarnings(
    "ignore",
    message=r"(\n|.)*"
    r"x86_64-conda_cos6-linux-gnu-c\+\+.*"
    r"is not compatible with the compiler Pytorch(\n|.)*",
)

_default_include_paths = [*_include_paths(), *extern_include_paths()]

# Add CCCL include path (nv/target, cub/, thrust/) from pip-installed nvidia-cuda-cccl
_cccl_include = _get_cccl_include()
if _cccl_include:
    _default_include_paths.append(_cccl_include)

# Match the release build for both CPU and CUDA JIT extensions.
_default_flags = ["-O3"]
_default_cuda_flags = ["-O3"]
if os.environ.get("DEBUG"):
    _default_flags.append("-DDEBUG")


def _get_torch_version():
    return torch.__version__.split(".")[0:2]


torch_major, torch_minor = _get_torch_version()


def _required_cxx_standard(torch_major, torch_minor):
    """Return the language standard required by this PyTorch release."""
    version = int(torch_major), int(torch_minor)
    return 20 if version >= (2, 13) else 17


_cxx_standard = _required_cxx_standard(torch_major, torch_minor)
_required_flags = [
    f"--std=c++{_cxx_standard}",
    "-fno-math-errno",
    "-DWITH_NVTX",
    "-w",
]

_required_cuda_flags = [
    f"-std=c++{_cxx_standard}",
    "--expt-extended-lambda",
    "-DWITH_NVTX",
    "-w",
    f"-DTORCH_VERSION_MAJOR={torch_major}",
    f"-DTORCH_VERSION_MINOR={torch_minor}",
]


def _jit_openmp_flags(platform, parallel_info):
    """Return compiler and linker flags for Torch's OpenMP CPU backend.

    Linux Torch wheels use OpenMP for ``at::parallel_for``. Unlike the CMake
    build, ``torch.utils.cpp_extension`` does not propagate Torch's OpenMP
    flags to extensions, so JIT-built CPU kernels would otherwise run serially.
    Other Torch backends and platforms need no additional flags here.
    """
    if (
        platform.startswith("linux")
        and "ATen parallel backend: OpenMP" in parallel_info
    ):
        return ["-fopenmp"], ["-fopenmp"]
    return [], []


_openmp_cflags, _openmp_ldflags = _jit_openmp_flags(
    sys.platform, torch.__config__.parallel_info()
)


def _select_cuda_architecture(arch_list, device_capability):
    """Choose the active device from a possibly multi-architecture setting."""
    current = ".".join(str(part) for part in device_capability)
    if not arch_list:
        return current
    requested = arch_list.replace(" ", ";").split(";")
    requested = [arch.removesuffix("+PTX") for arch in requested if arch]
    if not requested:
        return current
    # A multi-architecture value commonly comes from a wheel/container build
    # environment and can lag newly installed hardware. A local JIT build is
    # for the active device, so do not silently compile its first (often
    # oldest) entry when the device is absent. Preserve a single explicit
    # architecture as the user's deliberate cross-compilation request.
    return current if len(requested) > 1 else requested[0]


if torch.cuda.is_available():
    _major, _minor = _select_cuda_architecture(
        os.environ.get("TORCH_CUDA_ARCH_LIST"), torch.cuda.get_device_capability()
    ).split(".")
    _required_cuda_flags.append(f"--gpu-architecture=sm_{_major}{_minor}")

    try:
        import nvidia.nvtx as _nvtx
    except ImportError:
        # Some conda installations place NVTX beside the compiler's Python.
        if _nvcc := shutil.which("nvcc"):
            _lib = pathlib.Path(_nvcc).parent.parent / "lib"
            _version = f"python{sys.version_info.major}.{sys.version_info.minor}"
            _default_include_paths.append(
                str(_lib / _version / "site-packages/nvidia/nvtx/include")
            )
    else:
        _nvtx_include = os.path.join(_nvtx.__path__[0], "include")
        if os.path.isdir(_nvtx_include):
            _default_include_paths.append(_nvtx_include)


def _augment_kwargs(name, sources, **kwargs):
    kwargs["extra_cflags"] = (
        _default_flags
        + list(kwargs.get("extra_cflags", []))
        + _required_flags
        + _openmp_cflags
    )
    kwargs["extra_cuda_cflags"] = (
        _default_cuda_flags
        + list(kwargs.get("extra_cuda_cflags", []))
        + _required_cuda_flags
    )
    kwargs["extra_include_paths"] = (
        list(kwargs.get("extra_include_paths", [])) + _default_include_paths
    )
    kwargs["extra_ldflags"] = list(kwargs.get("extra_ldflags", [])) + _openmp_ldflags

    if kwargs.get("with_cuda") is None:
        kwargs["with_cuda"] = any(map(_is_cuda_file, sources))

    if kwargs["with_cuda"]:
        kwargs["extra_cflags"] += ["-DWITH_CUDA", "-DUSE_CUDA"]
        kwargs["extra_cuda_cflags"] += ["-DWITH_CUDA", "-DUSE_CUDA"]

    if os.environ.get("TMOL_TORCH_EXTENSIONS_VERBOSE"):
        kwargs["verbose"] = True

    return kwargs


def _cuda_if_available(sources):
    """Filter cuda sources if cuda is not available."""
    if torch.cuda.is_available():
        return sources
    return [s for s in sources if not _is_cuda_file(s)]


@wraps(torch.utils.cpp_extension.load)
def _load(name, sources, **kwargs):
    """Jit-compile torch cpp_extension with tmol paths."""
    kwargs = _augment_kwargs(name, sources, **kwargs)
    if name == "tmol_backends_torch":
        from tmol_core.scoring.native import write_header

        build = torch.utils.cpp_extension._get_build_directory(name, verbose=False)
        write_header(build)
        kwargs["extra_include_paths"].append(build)
    return torch.utils.cpp_extension.load(name, sources, **kwargs)


@wraps(torch.utils.cpp_extension.load_inline)
def _load_inline(name, sources, **kwargs):
    """Jit-compile torch cpp_extension with tmol paths."""
    kwargs = _augment_kwargs(name, sources, **kwargs)
    return torch.utils.cpp_extension.load_inline(name, sources, **kwargs)


def _relpaths(src_path, paths):
    """Resolve sources relative to the calling module's ``__file__``."""
    if isinstance(paths, str | bytes):
        paths = [paths]

    parent = pathlib.Path(src_path).parent
    return [str(_source_path(parent, s)) for s in paths]


def _source_path(parent, name):
    """Resolve a source beside its module, or in ``tmol/backends/<kind>/``.

    Moved ``*.cpu.cpp`` and ``*.cuda.cu`` files live under ``tmol/backends``
    at the path mirroring their module's directory. Existing local sources
    (including test extensions) take precedence.
    """
    local = parent / name
    if local.is_file():
        return local
    for suffix, backend in ((".cpu.cpp", "cpu"), (".cuda.cu", "cuda")):
        if name.endswith(suffix):
            root = pathlib.Path(__file__).resolve().parents[1]
            rel = parent.resolve().relative_to(root)
            return pathlib.Path(
                os.path.normpath(root / "backends" / backend / rel / name)
            )
    return parent / name


def _modulename(src_name):
    """Adapt module name to valid cpp extension name.

    Used to adapt a module __name__ to a valid extension name.

    Example:
        name = modulename(__name__)
    """

    return src_name.replace(".", "_")
