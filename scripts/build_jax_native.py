#!/usr/bin/env python3
"""Build CPU and optional CUDA XLA bindings from the shared scientific source."""

import argparse
from pathlib import Path
import os
import shutil
import tempfile

from build_source import ROOT, build_stage, copy_sources, stamp_package


def stage_native_headers(root, stage):
    source, include = root / "tmol", stage / "include/tmol"
    # Grid scoring is only available in the Torch frontend.
    potentials = (source / "score").glob("[!.]*/potentials")
    for relative in (
        "io/details/compiled",
        "kernels",
        "kinematics/compiled",
        "numeric",
        "optimization",
        "pack/compiled",
        "pack/rotamer",
        "score/common",
        "utility/portable",
        "utility/tensor",
        *(p.relative_to(source) for p in potentials if p.parent.name != "gridscore"),
    ):
        copy_sources(source / relative, include / relative, ".h", ".hh", ".cuh")
    for relative in (
        "score/hbond/identification.hh",
        "score/bonded_atom.hh",
        "score/unresolved_atom_types.hh",
        "utility/nvtx.hh",
    ):
        (include / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, include / relative)

    # Eigen also exposes extensionless headers such as <Eigen/Core>.
    eigen = source / "extern/Eigen"
    copy_sources(
        eigen,
        include / "extern/Eigen",
        "",
        ".h",
        *(p.name for p in eigen.glob("COPYING.*")),
    )
    copy_sources(
        source / "extern/moderngpu", include / "extern/moderngpu", ".hxx", "LICENSE.md"
    )


def stage_native_licenses(root, stage):
    licenses = stage / "licenses"
    licenses.mkdir()
    eigen_licenses = licenses / "Eigen"
    eigen_licenses.mkdir()
    for path in (root / "tmol/extern/Eigen").glob("COPYING.*"):
        shutil.copyfile(path, eigen_licenses / path.name)
    shutil.copyfile(
        root / "tmol/extern/Eigen/COPYING.APACHE", licenses / "APACHE-2.0.txt"
    )
    shutil.copyfile(
        root / "tmol/extern/moderngpu/LICENSE.md", licenses / "moderngpu-LICENSE.md"
    )


def stage_native(root, stage, source_revision=None):
    package = root / "packages/jax-native"
    for name in ("pyproject.toml", "setup.py", "NOTICE"):
        shutil.copyfile(package / name, stage / name)
    shutil.copyfile(root / "LICENSE", stage / "LICENSE")
    shutil.copyfile(root / "tmol/backends/README.md", stage / "README.md")
    copy_sources(package / "tmol_jax_native", stage / "tmol_jax_native", ".py")
    copy_sources(root / "tmol/backends/jax", stage, ".cpp", ".cu", ".hh")
    stage_native_headers(root, stage)
    stamp_package(root, stage, "tmol_jax_native", source_revision, sources=stage)
    stage_native_licenses(root, stage)
    (stage / "MANIFEST.in").write_text(
        "include VERSION *.hh *.cu *.cpp\nrecursive-include include *\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("dist/jax-native"))
    parser.add_argument(
        "--cuda", action="store_true", help="Include CUDA as well as CPU"
    )
    parser.add_argument("--cuda-architectures", help="Semicolon-separated SM values")
    parser.add_argument(
        "--source-revision",
        help="Verified full Git SHA for an immutable source archive",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tmol-jax-native-") as temporary:
        stage = Path(temporary)
        stage_native(ROOT, stage, args.source_revision)
        environment = os.environ.copy()
        environment["TMOL_JAX_NATIVE_CUDA"] = "1" if args.cuda else "0"
        if args.cuda_architectures:
            environment["CMAKE_CUDA_ARCHITECTURES"] = args.cuda_architectures
        build_stage(stage, args.outdir, no_isolation=True, env=environment)


if __name__ == "__main__":
    main()
