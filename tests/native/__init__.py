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
