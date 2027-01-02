#!/usr/bin/env python3
"""Build an adapter against the matching TMol runtimes and verify its links."""

import argparse
from email.parser import BytesParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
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
    component = "native" if target == "cpu" else f"native-{target}"
    stage_component(ROOT, reference, component, revision)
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


def _loader_entries(output, *, mac):
    """Keep CPU and CUDA module names distinct when checking loader paths."""
    if mac:
        paths = re.findall(r"^\s*path (.+) \(offset \d+\)", output, re.MULTILINE)
        needed = re.findall(r"^\s*name (.+) \(offset \d+\)", output, re.MULTILINE)
    else:
        paths = [
            path
            for entry in re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", output)
            for path in entry.split(":")
        ]
        needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", output)
    return set(paths), set(needed)


def _runtime_operations(device, *, torch, mac):
    """Names of the shared entry points used by one release adapter."""
    yield from ("plan", "structure", "scan", "packing", "anneal", "grid")
    # The Torch CUDA module queries the CPU runtime for its workspace layout.
    if not torch or device == "CPU":
        yield "workspace"
    if torch:
        yield from ("lbfgs", "armijo")
    elif device == "CPU":
        yield "rotamer_radial"
    if mac and device == "CPU":
        yield "anneal_metal"
        if torch:
            for name in (
                "pair",
                "neighbors",
                "reduce",
                "hbond",
                "rotamer",
                "grid",
                "anneal",
                "water",
                "lk_ball",
            ):
                yield f"{name}_shader"


def check_adapter(wheel, libraries):
    """Reject missing runtime pins, embedded kernels and build-tree search paths."""
    mac = sys.platform == "darwin"
    origin = "@loader_path" if mac else "$ORIGIN"
    with ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as tmp:
        if any("libtmol_plan" in Path(p).name for p in archive.namelist()):
            raise ValueError(f"{wheel} must not bundle the shared runtime")
        (metadata,) = [
            p for p in archive.namelist() if p.endswith(".dist-info/METADATA")
        ]
        info = BytesParser().parsebytes(archive.read(metadata))
        dependencies = {
            canonicalize_name(req.name): str(req.specifier)
            for req in map(Requirement, info.get_all("Requires-Dist", []))
            if not req.marker
        }
        (module,) = [
            p
            for p in archive.namelist()
            if p.endswith(".so") and Path(p).name.startswith(("_C.", "_tmol_"))
        ]
        binary = Path(tmp) / Path(module).name
        binary.write_bytes(archive.read(module))
        inspect = ["otool", "-l"] if mac else ["readelf", "-d"]
        nm = ["nm", "-u"] if mac else ["nm", "-D", "-u"]
        paths, needed = _loader_entries(
            subprocess.check_output([*inspect, binary], text=True), mac=mac
        )
        imports = {
            line.split()[-1].removeprefix("_" if mac else "")
            for line in subprocess.check_output([*nm, binary], text=True).splitlines()
            if line.strip()
        }
        for device, lib in libraries.items():
            package = lib.parent.name
            if dependencies.get(canonicalize_name(package)) != f"=={info['Version']}":
                raise ValueError(f"{wheel} must pin {package} to its version")
            dependency = f"@rpath/{lib.name}" if mac else lib.name
            if (
                f"{origin}/../{package}" not in paths
                or dependency not in needed
                or str(lib.parent) in paths
                or str(lib) in needed
            ):
                raise ValueError(f"{module} cannot locate the installed {package}")
            for operation in _runtime_operations(
                device, torch=Path(module).name.startswith("_C."), mac=mac
            ):
                symbol = f"tmol_{device.lower()}_{operation}_v1"
                if symbol not in imports:
                    raise ValueError(f"{module} does not import {symbol}")


def repair_adapter(wheel, libraries):
    """Keep the plan library external, even when the repair tool can find it."""
    if sys.platform != "darwin":
        subprocess.run(
            ["bash", ROOT / "scripts/repair_linux_wheel.sh", wheel.parent], check=True
        )
        (repaired,) = wheel.parent.glob("*.whl")
        return repaired
    from importlib.util import find_spec

    repaired = wheel.parent / "repaired"
    repaired.mkdir()
    paths = [libraries["CPU"].parent]
    if wheel.name.startswith("tmol-"):
        paths.append(Path(find_spec("torch").origin).parent / "lib")
    env = dict(os.environ, DYLD_LIBRARY_PATH=os.pathsep.join(map(str, paths)))
    subprocess.run(
        [
            sys.executable,
            shutil.which("delocate-wheel"),
            "--check-archs",
            "--require-archs",
            "arm64",
            "--exclude",
            "libtorch",
            "--exclude",
            "libc10",
            "--exclude",
            "libshm",
            "--exclude",
            "libomp",
            "--exclude",
            "libtmol_plan",
            "--wheel-dir",
            repaired,
            wheel,
        ],
        check=True,
        env=env,
    )
    (result,) = repaired.glob("*.whl")
    return result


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
        str(work / "wheel"),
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
                "-Ccmake.define.TMOL_ENABLE_CUDA=" + ("ON" if major else "OFF"),
            ]
        )
        for device, library in libraries.items():
            command.append(f"-Ccmake.define.TMOL_PLAN_{device}_LIBRARY={library}")
    subprocess.run([*command, str(stage)], env=env, check=True)
    (wheel,) = (work / "wheel").glob("*.whl")
    if args.repair:
        wheel = repair_adapter(wheel, libraries)
    check_adapter(wheel, libraries)
    args.outdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(wheel, args.outdir / wheel.name)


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
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Repair release wheels before checking installed paths",
    )
    args = parser.parse_args()
    if bool(args.cuda_architectures) != (args.target != "cpu"):
        parser.error(
            "CUDA builds require --cuda-architectures. Omit it for CPU builds."
        )
    with tempfile.TemporaryDirectory(prefix="tmol-linked-") as directory:
        build_linked(args, Path(directory).resolve())


if __name__ == "__main__":
    main()
