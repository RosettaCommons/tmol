"""Verify the runtime actually mapped by the installed scoring adapters."""

import base64
import csv
import ctypes
import hashlib
import io
from importlib.metadata import distribution
from pathlib import Path
import sys
from zipfile import ZipFile


def loaded_paths():
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        for i in range(dyld._dyld_image_count()):
            yield Path(dyld._dyld_get_image_name(i).decode())
    else:
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6:
                yield Path(fields[-1])


def check_loaded(target, paths=None, *, cuda_target=None):
    """Reject missing libraries, private copies, and mismatched CUDA majors."""
    libraries = {
        p.resolve()
        for p in (loaded_paths() if paths is None else paths)
        if "libtmol_plan" in p.name
    }
    ext = "dylib" if sys.platform == "darwin" else "so"

    def installed(device):
        suffix = "" if device == "cpu" else "_" + device
        package = "tmol_native" + suffix
        return Path(
            distribution(package).locate_file(f"{package}/libtmol_plan{suffix}.{ext}")
        ).resolve()

    expected = installed(target)
    allowed = {expected, installed("cpu")}
    # A CUDA-enabled Torch adapter also dispatches CPU tensors.
    if target == "cpu" and cuda_target:
        allowed.add(installed(cuda_target))
    if expected not in libraries or libraries - allowed:
        raise RuntimeError(f"expected shared {expected}, loaded {sorted(libraries)}")
    print(f"Verified one shared {target} runtime at {expected}")


def verify_installed_libraries(wheel):
    """Compare installed binaries to the validated, post-repair wheel RECORD."""
    project = distribution(wheel.name.partition("-")[0])
    with ZipFile(wheel) as archive:
        (record,) = (p for p in archive.namelist() if p.endswith(".dist-info/RECORD"))
        for path, digest, _ in csv.reader(io.StringIO(archive.read(record).decode())):
            if not path.endswith((".so", ".dylib")):
                continue
            with project.locate_file(path).open("rb") as installed:
                actual = hashlib.file_digest(installed, "sha256").digest()
            if (
                digest
                != "sha256=" + base64.urlsafe_b64encode(actual).rstrip(b"=").decode()
            ):
                raise ValueError(f"{path} differs from {wheel.name}")


if __name__ == "__main__":
    for candidate in sys.argv[1:]:
        verify_installed_libraries(Path(candidate))
