#!/usr/bin/env python3
"""Build TMol component wheels or development tables from this checkout."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def source_identity(root, revision=None):
    root = Path(root).resolve()
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("source revision must be the verified full Git commit SHA")

    def git(*args, stderr=None):
        return subprocess.check_output(
            ["git", "-C", root, *args], text=True, stderr=stderr
        ).strip()

    try:
        top = Path(
            git("rev-parse", "--show-toplevel", stderr=subprocess.DEVNULL)
        ).resolve()
    except (FileNotFoundError, subprocess.CalledProcessError):
        top = None
    if top != root:
        if revision is None:
            raise ValueError(
                "Source archives require --source-revision with verified SHA"
            )
        return dict(revision=revision, dirty=None)

    actual = git("rev-parse", "HEAD")
    if revision is not None and revision != actual:
        raise ValueError("source revision disagrees with the checkout")
    # Check all tracked changes, but only new files under build inputs.
    inputs = ("tmol", "tmol_core", "tmol_jax", "scripts", "packages", "native")
    dirty = git("status", "--porcelain", "--untracked-files=no") or git(
        "ls-files", "--others", "--exclude-standard", "--", *inputs
    )
    return dict(revision=actual, dirty=bool(dirty))


def copy_sources(source, destination, *include):
    """Stage only the requested file names or suffixes from a developer tree."""
    for path in source.iterdir():
        if path.name.startswith(".") or path.name == "__pycache__":
            continue
        target = destination / path.name
        if path.is_dir():
            if not path.is_symlink():
                copy_sources(path, target, *include)
        elif path.name in include or path.suffix in include:
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def file_hashes(sources, suffixes=None):
    return {
        str(path.relative_to(sources)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(sources.rglob("*"))
        if path.is_file()
        and path.name != "source.json"
        and (suffixes is None or path.suffix in suffixes)
    }


def stamp_package(root, stage, package, revision, *, sources):
    """Hash package contents for pure builds and staged inputs for native builds."""
    record = source_identity(root, revision)
    record["sha256"] = file_hashes(sources)
    (stage / package / "source.json").write_text(json.dumps(record, indent=2) + "\n")
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    (stage / "VERSION").write_text(project["version"] + "\n")


def build_pure(name, prepare_data, outdir, *, no_isolation=False, source_revision=None):
    package = f"tmol_{name}"
    with tempfile.TemporaryDirectory(prefix=f"tmol-{name}-build-") as temporary:
        stage = Path(temporary)
        directory = stage / package
        copy_sources(
            ROOT / package, directory, ".py", "NOTICE", "LICENSE.md", "PYTORCH_LICENSE"
        )
        if prepare_data is not None:
            prepare_data(directory)
        for filename in ("pyproject.toml", "README.md"):
            shutil.copyfile(ROOT / "packages" / name / filename, stage / filename)
        shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
        stamp_package(ROOT, stage, package, source_revision, sources=directory)
        (stage / "MANIFEST.in").write_text(
            f"include VERSION\ninclude {package}/source.json\n"
        )
        build_stage(stage, outdir, no_isolation=no_isolation)


def build_stage(stage, outdir, *, no_isolation=False, env=None):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            *(["--no-isolation"] if no_isolation else []),
            "--outdir",
            str(Path(outdir).resolve()),
            str(stage),
        ],
        check=True,
        env=env,
    )


def export_parameters(source, destination):
    """Include just the portable, framework-free inputs in the core wheel."""
    copy_sources(source, destination, ".yaml", ".sfxn", ".npz")


def convert_legacy(source, destination):
    """Regenerate portable archives using the historical Torch readers."""
    import attr
    import numpy as np
    import yaml

    from tmol.database.scoring import (
        RamaDatabase,
        OmegaBBDepDatabase,
        DunbrackRotamerLibrary,
    )

    # Parameter tables and their legacy deserializers must belong to the same
    # checkout; an installed tmol with the same version is not sufficient.
    legacy = ROOT / "tmol/database/default/scoring"
    loader_root = ROOT / "tmol/database/scoring"
    for loader in (RamaDatabase, OmegaBBDepDatabase, DunbrackRotamerLibrary):
        module = Path(inspect.getfile(loader)).resolve()
        if not module.is_relative_to(loader_root):
            raise ValueError(
                f"Parameter loader {module} does not belong to {loader_root}"
            )

    copy_sources(source, destination, ".yaml", ".sfxn")
    for name, cls, field, values in (
        ("rama", RamaDatabase, "rama_tables", ("table",)),
        ("omega_bbdep", OmegaBBDepDatabase, "bbdep_omega_tables", ("mu", "sigma")),
    ):
        database = cls.from_file(str(legacy / f"{name}.zip"))
        tables = getattr(database, field)
        # The serialized database is authoritative: its lookup includes
        # generated variant mappings absent from the historical YAML source.
        lookup_field = "rama_lookup" if name == "rama" else "bbdep_omega_lookup"
        yaml_field = "rama_lookup" if name == "rama" else "omega_bbdep_lookup"
        (destination / "scoring" / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {
                    yaml_field: [
                        attr.asdict(row) for row in getattr(database, lookup_field)
                    ]
                },
                sort_keys=False,
            )
        )
        arrays = {"__n_tables": np.array(len(tables), dtype=np.int32)}
        for i, table in enumerate(tables):
            for field in ("table_id", "bbstep", "bbstart", *values):
                arrays[f"t{i}__{field}"] = np.asarray(getattr(table, field))
        np.savez_compressed(destination / "scoring" / f"{name}.npz", **arrays)
    library = DunbrackRotamerLibrary.from_file(str(legacy / "dunbrack.bin"))
    arrays = {
        "__n_rot": np.array(len(library.rotameric_libraries), dtype=np.int32),
        "__n_semi": np.array(len(library.semi_rotameric_libraries), dtype=np.int32),
    }
    for category, tables in (
        ("rot", library.rotameric_libraries),
        ("semi", library.semi_rotameric_libraries),
    ):
        for i, table in enumerate(tables):
            prefix = f"{category}{i}__"
            arrays[prefix + "table_name"] = np.array(table.table_name)
            for field in (
                "rotamers",
                "rotamer_probabilities",
                "rotamer_means",
                "rotamer_stdvs",
                "prob_sorted_rot_inds",
                "backbone_dihedral_start",
                "backbone_dihedral_step",
                "rotamer_alias",
            ):
                arrays[prefix + "data__" + field] = np.asarray(
                    getattr(table.rotameric_data, field)
                )
            arrays[prefix + "data__backbone_is_mirrored"] = np.asarray(
                table.rotameric_data.backbone_is_mirrored
            )
            if table.rotameric_data.backbone_source_start is not None:
                arrays[prefix + "data__backbone_source_start"] = np.asarray(
                    table.rotameric_data.backbone_source_start
                )
            if category == "semi":
                for field in (
                    "non_rot_chi_start",
                    "non_rot_chi_step",
                    "non_rot_chi_period",
                    "rotameric_chi_rotamers",
                    "nonrotameric_chi_probabilities",
                    "rotamer_boundaries",
                ):
                    arrays[prefix + field] = np.asarray(getattr(table, field))
    np.savez_compressed(destination / "scoring/dunbrack.npz", **arrays)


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


def stage_native(root, stage, source_revision=None, *, cuda_major=None):
    package = root / "packages/jax-native"
    for name in ("pyproject.toml", "setup.py", "NOTICE"):
        shutil.copyfile(package / name, stage / name)
    shutil.copyfile(root / "LICENSE", stage / "LICENSE")
    shutil.copyfile(root / "tmol/backends/README.md", stage / "README.md")
    module = "tmol_jax_native"
    if cuda_major is None:
        copy_sources(package / module, stage / module, ".py")
    else:
        if cuda_major not in ("12", "13"):
            raise ValueError(f"unsupported CUDA major {cuda_major}")
        module = f"tmol_jax_native_cu{cuda_major}"
        metadata = stage / "pyproject.toml"
        metadata.write_text(
            metadata.read_text()
            .replace("tmol-jax-native", module.replace("_", "-"))
            .replace("tmol_jax_native", module)
            .replace("CPU and optional CUDA", f"CUDA {cuda_major}")
        )
        (stage / module).mkdir()
        (stage / module / "__init__.py").write_text(
            f'"""TMol XLA bindings for CUDA {cuda_major}."""\n'
        )
    copy_sources(root / "tmol/backends/jax", stage, ".cpp", ".cu", ".hh")
    stage_native_headers(root, stage)
    subprocess.run(
        [sys.executable, "-S", "-m", "tmol_core.scoring.native", stage / "include"],
        cwd=root,
        check=True,
    )
    stamp_package(root, stage, module, source_revision, sources=stage)
    stage_native_licenses(root, stage)
    (stage / "MANIFEST.in").write_text(
        "include VERSION *.hh *.cu *.cpp\nrecursive-include include *\n"
    )


def build_native(args):
    with tempfile.TemporaryDirectory(prefix="tmol-jax-native-") as temporary:
        stage = Path(temporary)
        major = args.target.partition("-cu")[2] or None
        stage_native(ROOT, stage, args.source_revision, cuda_major=major)
        environment = os.environ.copy()
        environment["TMOL_JAX_NATIVE_CUDA"] = "1" if args.cuda else "0"
        if args.cuda_architectures:
            environment["CMAKE_CUDA_ARCHITECTURES"] = args.cuda_architectures
        build_stage(stage, args.outdir, no_isolation=True, env=environment)


_COMPONENTS = ("torch-alias", "native", "native-cu12", "native-cu13")
_CUDA_ADAPTERS = ("jax-native-cu12", "jax-native-cu13")


def stage_component(root, stage, target, revision=None):
    """Stage a file-free forwarding wheel or one independent native library."""
    if target not in _COMPONENTS:
        raise ValueError(f"unknown component {target}")
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    alias = target == "torch-alias"
    template = root / "packages" / ("torch" if alias else "native")
    metadata = (
        (template / "pyproject.toml.in").read_text().replace("@VERSION@", version)
    )
    shutil.copyfile(root / "LICENSE", stage / "LICENSE")
    if not alias:
        name = f"tmol-{target}"
        major = target.partition("-cu")[2]
        metadata = (
            metadata.replace("@NAME@", name)
            .replace("@MODULE@", name.replace("-", "_"))
            .replace("@CUDA@", "ON" if major else "OFF")
            .replace("@MAJOR@", major)
        )
        copy_sources(
            root / "native", stage / "native", ".h", ".cpp", ".cu", "CMakeLists.txt"
        )
        if sys.platform == "darwin" and not major:
            copy_sources(root / "native", stage / "native", ".mm", ".cmake")
            copy_sources(root / "cmake", stage / "cmake", ".cmake", "metal_math")
            copy_sources(
                root / "tmol/backends/metal",
                stage / "include/tmol/backends/metal",
                ".hh",
                ".in",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "tmol_core.scoring.native",
                    stage / "include",
                ],
                cwd=root,
                check=True,
            )
        stage_native_headers(root, stage)
        stage_native_licenses(root, stage)
        shutil.copyfile(template / "NOTICE", stage / "NOTICE")
        stamp_package(root, stage, ".", revision, sources=stage)
    (stage / "pyproject.toml").write_text(metadata)


def build_component(args):
    with tempfile.TemporaryDirectory(prefix="tmol-component-") as temporary:
        stage = Path(temporary)
        stage_component(ROOT, stage, args.target, args.source_revision)
        env = os.environ.copy()
        if args.cuda_architectures:
            # CMake reads CUDAARCHS verbatim, preserving multi-architecture lists.
            env["CUDAARCHS"] = args.cuda_architectures
        build_stage(stage, args.outdir, no_isolation=args.no_isolation, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        choices=(
            *_COMPONENTS,
            *_CUDA_ADAPTERS,
            "core",
            "jax",
            "jax-python",
            "jax-native",
            "export",
            "check-export",
            "convert-legacy",
        ),
        help=(
            "jax builds all three packages. Use jax-python or jax-native "
            "for a split build. Use export to write development tables or "
            "check-export to compare them with this checkout."
        ),
    )
    parser.add_argument("--outdir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--source-revision", help="Verified full Git SHA for a source archive"
    )
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="Use the current build environment for pure Python packages",
    )
    parser.add_argument(
        "--cuda", action="store_true", help="Include CUDA in the native build"
    )
    parser.add_argument("--cuda-architectures", help="Semicolon-separated SM values")
    args = parser.parse_args()
    native = args.target in ("jax", "jax-native")
    if args.cuda and not native:
        parser.error("--cuda requires jax or jax-native")
    if args.target.startswith("native-cu") or args.target in _CUDA_ADAPTERS:
        if not args.cuda_architectures:
            parser.error("CUDA component builds require explicit --cuda-architectures")
    elif args.cuda_architectures and not args.cuda:
        parser.error("--cuda-architectures requires --cuda or a native-cu target")
    if args.target in _COMPONENTS:
        build_component(args)
        return
    if args.target in _CUDA_ADAPTERS:
        build_native(args)
        return

    source = ROOT / "tmol_core/default"
    if args.target == "convert-legacy":
        convert_legacy(source, args.outdir.resolve())
        return
    if args.target == "export":
        export_parameters(source, args.outdir.resolve())
        return

    if args.target == "check-export":
        with tempfile.TemporaryDirectory() as temp:
            export_parameters(source, Path(temp))
            expected = file_hashes(Path(temp))
        actual = file_hashes(args.outdir, {".yaml", ".sfxn", ".npz"})
        changed = sorted(
            k
            for k in expected.keys() | actual.keys()
            if expected.get(k) != actual.get(k)
        )
        if changed:
            parser.error("JAX tables differ from this checkout: " + ", ".join(changed))
        return

    def core_data(directory):
        export_parameters(source, directory / "default")

    options = dict(
        outdir=args.outdir,
        no_isolation=args.no_isolation,
        source_revision=args.source_revision,
    )
    if args.target != "jax-native":
        build_pure("core", core_data, **options)
    if args.target in ("jax", "jax-python"):
        build_pure("jax", None, **options)
    if native:
        build_native(args)


if __name__ == "__main__":
    main()
