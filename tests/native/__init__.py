"""Compile source-tree kernel probes without importing either frontend."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBES = ROOT / "tmol/tests/utility/portable"
POISON = PROBES / "poison"

requires_cxx = pytest.mark.skipif(
    shutil.which("c++") is None, reason="no host C++ compiler available"
)


def compile_cpp(source, out, includes=(), defines=(), run=False):
    cmd = [
        shutil.which("c++"),
        "-std=c++17",
        "-O1",
        *defines,
        *(f"-I{inc}" for inc in includes),
        f"-I{ROOT}",
        f"-I{ROOT / 'tmol' / 'extern'}",
        str(source),
    ]
    cmd += ["-o", str(out)] if run else ["-fsyntax-only"]
    return subprocess.run(cmd, capture_output=True, text=True)


def check_header(tmp_path, header, *, defines=()):
    """Compile the header first so no sibling can supply missing includes."""
    source = tmp_path / "standalone.cc"
    source.write_text(f"#include <{header}>\n")
    proc = compile_cpp(source, tmp_path / "standalone", defines=defines)
    assert proc.returncode == 0, proc.stderr


def load_pybind(tmp_path, name, source):
    """Compile and load one Python extension in a private test directory."""
    import importlib.util
    import sys
    import sysconfig

    import pybind11

    path = tmp_path / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    flags = ["-shared", "-fPIC", "-fvisibility=hidden"]
    if sys.platform == "darwin":
        flags.extend(["-undefined", "dynamic_lookup"])
    build = compile_cpp(
        source,
        path,
        includes=[sysconfig.get_paths()["include"], pybind11.get_include()],
        defines=[*flags, f"-DTORCH_EXTENSION_NAME={name}"],
        run=True,
    )
    assert build.returncode == 0, build.stderr
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
