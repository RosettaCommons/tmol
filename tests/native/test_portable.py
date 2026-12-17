"""Source-only checks for portable math, C++ kernel headers and CUDA workspace."""

import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

from . import POISON, PROBES, ROOT, check_header, compile_cpp, requires_cxx


@requires_cxx
def test_freestanding_math_needs_only_the_portable_layer(tmp_path):
    """Tier 1: compiles with no Eigen, no torch, nothing but the portable layer."""
    proc = compile_cpp(
        PROBES / "portable_cone.cc",
        tmp_path / "cone",
        includes=[POISON],
    )
    assert proc.returncode == 0, proc.stderr


@requires_cxx
def test_guard_trips_when_eigen_is_reintroduced(tmp_path):
    """The guard must actually fail -- a guard that cannot fail proves nothing."""
    src = tmp_path / "regressed.cc"
    src.write_text(
        "#include <Eigen/Core>\n" + (PROBES / "portable_cone.cc").read_text()
    )
    proc = compile_cpp(src, tmp_path / "regressed", includes=[POISON])
    assert proc.returncode != 0
    assert "must stay portable" in proc.stderr


@requires_cxx
def test_portable_headers_use_no_std_containers():
    """Metal has no standard library; the portable headers may not need one."""
    banned = (
        "#include <tuple>",
        "#include <vector>",
        "#include <algorithm>",
        "#include <type_traits>",
        "std::tuple",
        "std::vector",
    )
    for name in ("qualifiers.hh", "math.hh", "matrix.hh", "tuple.hh"):
        text = (ROOT / "tmol" / "utility" / "portable" / name).read_text()
        code = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("//")
        )
        for token in banned:
            assert token not in code, f"{name} uses {token}"


@requires_cxx
def test_portable_matrix_matches_eigen(tmp_path):
    """Byte layout identical to Eigen; arithmetic equal to within rounding."""
    binary = tmp_path / "equivalence"
    proc = compile_cpp(
        PROBES / "portable_equivalence.cc",
        binary,
        includes=[sysconfig.get_paths()["include"]],
        run=True,
    )
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_project_header_guards():
    """KER1 puts the guard before all includes, even in adapter headers."""
    for path in (ROOT / "tmol").rglob("*"):
        if path.suffix not in {".h", ".hh", ".cuh"} or path.name.startswith("."):
            continue
        if path.is_relative_to(ROOT / "tmol/extern"):
            continue
        with path.open() as source:
            first = next((s.strip() for s in source if s.lstrip().startswith("#")), "")
        assert first == "#pragma once", path.relative_to(ROOT)


@requires_cxx
@pytest.mark.parametrize(
    "header",
    sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tmol/kernels").glob("[!.]*.hh")
        if not p.name.endswith("_cuda.hh")
    )
    + [
        "tmol/score/common/bonded.hh",
        "tmol/score/common/count_pair.hh",
        "tmol/score/ljlk/potentials/ljlk_elec_tile.hh",
        "tmol/score/cartbonded/potentials/cartbonded_pair.hh",
        "tmol/score/disulfide/potentials/potentials.hh",
        "tmol/score/dunbrack/potentials/dunbrack_pose_kernels.hh",
        "tmol/score/genbonded/potentials/genbonded_pair.hh",
    ],
)
def test_kernel_header_is_self_contained(tmp_path, header):
    check_header(tmp_path, header)


@requires_cxx
@pytest.mark.parametrize(
    "filename",
    [
        "native_headers_freestanding.cc",
        "dihedral_precision.cc",
        "native_buffers.cc",
        "block_pair.cc",
        "tile_pairs.cc",
        "bonded_paths.cc",
    ],
)
def test_native_headers_without_frameworks(tmp_path, filename):
    out = tmp_path / Path(filename).stem
    run = filename != "native_headers_freestanding.cc"
    flags = ["-DNDEBUG"] if filename == "native_buffers.cc" else []
    proc = compile_cpp(PROBES / filename, out, defines=flags, run=run)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if run:
        res = subprocess.run([str(out)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="no nvcc compiler available")
def test_native_load_balance_workspace_cuda(tmp_path):
    """Compile and execute CUDA load-balance workspace checks without a GPU."""
    binary = tmp_path / "load_balance_workspace"
    cmd = [
        shutil.which("nvcc"),
        "-std=c++17",
        "-O1",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        f"-I{ROOT}",
        f"-I{ROOT / 'tmol' / 'extern'}",
        str(PROBES / "native_load_balance_workspace.cu"),
        "-o",
        str(binary),
    ]
    for step in (cmd, [str(binary)]):
        res = subprocess.run(step, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
