"""Locations of optional framework-free native execution libraries."""

from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path

ABI_VERSION = 17


def _cuda_root():
    root = Path(__file__).parent
    candidates = []
    if any(root.glob("_tmol_cuda*.so")):
        candidates.append(root)
    for major in ("12", "13"):
        package = f"tmol_jax_native_cu{major}"
        spec = find_spec(package)
        if spec is not None and spec.origin is not None:
            if version(package) != version("tmol-jax-native"):
                raise RuntimeError(f"{package} and tmol-jax-native versions differ")
            candidates.append(Path(spec.origin).parent)
    if len(candidates) > 1:
        raise RuntimeError("Install only one TMol JAX CUDA adapter per environment")
    return candidates[0] if candidates else None


def library_path(platform="cpu") -> Path | None:
    """Find the requested platform library; absent CUDA is an explicit capability."""
    platform = platform.lower()
    if platform not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported TMol native platform {platform!r}")
    root = _cuda_root() if platform == "cuda" else Path(__file__).parent
    if root is None:
        return None
    libraries = tuple(root.glob(f"_tmol_{platform}*.so"))
    if len(libraries) != 1:
        raise RuntimeError(
            f"tmol-jax-native does not contain exactly one {platform.upper()} library"
        )
    return libraries[0]


def build_info():
    """Exact staged sources, compiler settings and native artifact identities."""
    root = Path(__file__).parent
    roots = {root}
    if (cuda := _cuda_root()) is not None:
        roots.add(cuda)
    return {
        "source": json.loads((root / "source.json").read_text()),
        "builds": {
            path.stem.removeprefix("build-"): json.loads(path.read_text())
            for directory in sorted(roots)
            for path in sorted(directory.glob("build-*.json"))
        },
    }


__all__ = ["ABI_VERSION", "library_path", "build_info"]
