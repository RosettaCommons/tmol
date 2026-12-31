#!/usr/bin/env python3
"""Build a private adapter wheel against matching, locally built TMol runtimes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZipFile

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import Version

from build_packages import ROOT, stage_component, stage_native


def runtime_library(directory, target, version, work, revision):
    """Verify all staged runtime inputs before linking a private ABI."""
    suffix = "" if target == "cpu" else f"_{target}"
    module = f"tmol_native{suffix}"
    compatible = set(sys_tags())
    matches = []
    for path in directory.glob(f"{module}-*.whl"):
        name, candidate, _, tags = parse_wheel_filename(path.name)
        if (
            name == module.replace("_", "-")
            and candidate == Version(version)
            and compatible.intersection(tags)
        ):
            matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected one compatible {module}=={version}, got {matches}")

    reference = work / f"reference{suffix}"
    reference.mkdir()
    stage_component(ROOT, reference, module[5:].replace("_", "-"), revision)
    expected = json.loads((reference / "source.json").read_text())
    ext = "dylib" if sys.platform == "darwin" else "so"
    library = work / module / f"libtmol_plan{suffix}.{ext}"
    with ZipFile(matches[0]) as wheel:
        actual = json.loads(wheel.read(f"{module}/source.json"))
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(
                f"{matches[0]} does not match this checkout's native sources"
            )
        library.parent.mkdir()
        library.write_bytes(wheel.read(f"{module}/{library.name}"))
    return library


def stage_torch(stage, target, version, libraries):
    """Keep the normal embedded build and its dependencies unchanged."""
    project = ROOT if target == "cpu" else ROOT / "packages" / target
    metadata = (project / "pyproject.toml").read_text()
    pins = [
        f"{lib.parent.name.replace('_', '-')}=={version}" for lib in libraries.values()
    ]
    marker = "dependencies = ["
    original = tomllib.loads(metadata)["project"]
    metadata = metadata.replace(marker, marker + json.dumps(pins)[1:-1] + ", ", 1)
    modified = tomllib.loads(metadata)["project"]
    if (
        modified["version"] != version
        or modified["dependencies"] != pins + original["dependencies"]
    ):
        raise ValueError("Unexpected Torch project metadata")
    (stage / "pyproject.toml").write_text(metadata)
    if target == "cpu":
        for name in ("README.md", "LICENSE"):
            shutil.copyfile(ROOT / name, stage / name)
        shutil.copytree(
            ROOT / "tmol",
            stage / "tmol",
            ignore=shutil.ignore_patterns(
                "tests", "__pycache__", "default", "*.so", "*.dylib", ".*"
            ),
        )


def build_linked(args, work):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    major = args.target.removeprefix("cu") if args.target != "cpu" else None
    targets = {"CUDA" if major else "CPU": args.target}
    if args.frontend == "torch" and major:
        # The CUDA Torch module also dispatches CPU tensors.
        targets["CPU"] = "cpu"
    libraries = {
        device: runtime_library(
            args.runtime_dir, target, version, work, args.source_revision
        )
        for device, target in targets.items()
    }
    stage = work / "adapter"
    stage.mkdir()
    env = os.environ.copy()
    if major:
        env["CMAKE_CUDA_ARCHITECTURES"] = args.cuda_architectures
    command = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-build-isolation",
        "--no-deps",
        "--wheel-dir",
        str(args.outdir.resolve()),
    ]
    if args.frontend == "jax":
        stage_native(ROOT, stage, args.source_revision, cuda_major=major)
        env.update(TMOL_PLAN_WHEEL="1", TMOL_JAX_NATIVE_CUDA="0")
        for device, library in libraries.items():
            env[f"TMOL_PLAN_{device}_LIBRARY"] = str(library)
    else:
        stage_torch(stage, args.target, version, libraries)
        command.extend(
            [
                f"-Ccmake.source-dir={ROOT}",
                f"-Cbuild-dir={work / 'build'}",
                "-Ccmake.define.TMOL_PLAN_WHEEL=ON",
            ]
        )
        for device, library in libraries.items():
            command.append(f"-Ccmake.define.TMOL_PLAN_{device}_LIBRARY={library}")
    subprocess.run([*command, str(stage)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frontend", choices=("torch", "jax"))
    parser.add_argument("target", choices=("cpu", "cu12", "cu13"))
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--source-revision", help="Verified Git SHA for source archives"
    )
    parser.add_argument("--cuda-architectures")
    args = parser.parse_args()
    if bool(args.cuda_architectures) != (args.target != "cpu"):
        parser.error("Supply --cuda-architectures only and always for CUDA")
    with tempfile.TemporaryDirectory(prefix="tmol-linked-") as directory:
        build_linked(args, Path(directory).resolve())


if __name__ == "__main__":
    main()
