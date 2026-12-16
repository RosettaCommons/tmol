"""Guards for the portable math layer shared with the Metal backend.

These compile C++ in a subprocess rather than going through a pybind module:
what they assert is a property of the *headers* -- that tmol's kernel-evaluated
math neither reaches Eigen nor the C++ standard library's containers -- which a
compiled extension could not express.

Two tiers, because the math is in two states:

* Tier 1 (``portable_cone.cc``) compiles against nothing but the portable
  layer. No Eigen, no torch, no std containers: the state a Metal translation
  unit requires.
* Tier 2 (``portable_cone_tensor.cc``) covers math that still reads through
  TView/TensorAccessor. It cannot be freestanding until TView gains a Metal
  accessor, but it is already Eigen-free and must stay that way.
"""

import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
POISON = HERE / "poison"

requires_cxx = pytest.mark.skipif(
    shutil.which("c++") is None, reason="no host C++ compiler available"
)


def _torch_flags():
    """Tier 2 reaches the tensor layer, which needs torch's headers."""
    import torch

    inc = Path(torch.__file__).parent / "include"
    return [
        f"-I{inc}",
        f"-I{inc / 'torch' / 'csrc' / 'api' / 'include'}",
        f"-I{sysconfig.get_paths()['include']}",
        "-DTORCH_TARGET_VERSION=0x020b000000000000",
    ]


def _compile(source, out, includes=(), defines=(), run=False):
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


@requires_cxx
def test_freestanding_math_needs_only_the_portable_layer(tmp_path):
    """Tier 1: compiles with no Eigen, no torch, nothing but the portable layer."""
    proc = _compile(
        HERE / "portable_cone.cc",
        tmp_path / "cone",
        includes=[POISON],
    )
    assert proc.returncode == 0, proc.stderr


@requires_cxx
def test_tensor_dependent_math_does_not_reach_eigen(tmp_path):
    """Tier 2: Eigen must not reach math that still uses the tensor layer."""
    proc = _compile(
        HERE / "portable_cone_tensor.cc",
        tmp_path / "cone_tensor",
        includes=[POISON],
        defines=_torch_flags(),
    )
    assert proc.returncode == 0, proc.stderr


@requires_cxx
def test_guard_trips_when_eigen_is_reintroduced(tmp_path):
    """The guard must actually fail -- a guard that cannot fail proves nothing."""
    src = tmp_path / "regressed.cc"
    src.write_text("#include <Eigen/Core>\n" + (HERE / "portable_cone.cc").read_text())
    proc = _compile(src, tmp_path / "regressed", includes=[POISON])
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
    proc = _compile(
        HERE / "portable_equivalence.cc",
        binary,
        includes=[sysconfig.get_paths()["include"]],
        run=True,
    )
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


@requires_cxx
@pytest.mark.parametrize("stable", [False, True])
def test_native_gradient_copy_compiles_for_both_torch_abis(tmp_path, stable):
    flags = _torch_flags()
    if not stable:
        flags = [f for f in flags if not f.startswith("-DTORCH_TARGET_VERSION")] + [
            "-std=c++20"
        ]
    proc = _compile(HERE / "native_copy.cc", tmp_path / "copy", defines=flags)
    assert proc.returncode == 0, proc.stderr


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
        "tmol/score/common/sphere_overlap.impl.hh",
        "tmol/score/unresolved_atom.hh",
    ],
)
def test_kernel_header_is_self_contained(tmp_path, header):
    """Compile each host header first so a sibling cannot supply missing includes."""
    source = tmp_path / "standalone.cc"
    source.write_text(f"#include <{header}>\n")
    flags = (
        _torch_flags()
        if header.endswith(
            (
                "sphere_overlap.impl.hh",
                "unresolved_atom.hh",
                "disulfide/potentials/potentials.hh",
            )
        )
        else []
    )
    proc = _compile(source, tmp_path / "standalone", defines=flags)
    assert proc.returncode == 0, proc.stderr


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
    proc = _compile(HERE / filename, out, defines=flags, run=run)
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
        str(HERE / "native_load_balance_workspace.cu"),
        "-o",
        str(binary),
    ]
    for step in (cmd, [str(binary)]):
        res = subprocess.run(step, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
