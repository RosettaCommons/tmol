"""Bind the JAX wheels and optional CUDA adapter to one source."""

import argparse
from email.parser import BytesParser
import hashlib
from importlib.util import find_spec
from importlib.metadata import distribution
import json
from pathlib import Path
import zipfile

PACKAGES = ("tmol_core", "tmol_jax", "tmol_jax_native")
CUDA_PACKAGES = ("tmol_jax_native_cu12", "tmol_jax_native_cu13")
RUNTIMES = {"tmol_native", "tmol_native_cu12", "tmol_native_cu13"}


def check_packages(wheels):
    runtimes = set(wheels) & RUNTIMES
    extra = set(wheels).difference(PACKAGES, runtimes)
    if (
        not set(PACKAGES).issubset(wheels)
        or len(extra) > 1
        or extra.difference(CUDA_PACKAGES)
    ):
        raise ValueError(
            "release requires core, JAX, native and at most one CUDA wheel"
        )
    if extra and any(
        name.startswith("_tmol_cuda") for name in wheels["tmol_jax_native"]["libraries"]
    ):
        raise ValueError("cannot combine a bundled CUDA library with a CUDA wheel")
    expected = {"tmol_native"} | {p.replace("jax_", "") for p in extra}
    if runtimes and runtimes != expected:
        raise ValueError(f"expected matching runtimes {sorted(expected)}")
    if any(
        wheels[p].get("linked") != bool(runtimes) for p in ("tmol_jax_native", *extra)
    ):
        raise ValueError("linked adapters require matching runtime wheels")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wheel_record(path, package, revision):
    with zipfile.ZipFile(path) as archive:
        source = archive.read(f"{package}/source.json")
        identity = json.loads(source)
        if identity["revision"] != revision or identity["dirty"] is True:
            raise ValueError(f"{path}: source identity does not match clean {revision}")
        builds = {}
        linked = False
        if package in RUNTIMES:
            suffix = package.removeprefix("tmol_native")
            ext = "dylib" if "macosx" in path.name else "so"
            lib = f"libtmol_plan{suffix}.{ext}"
            if [p for p in archive.namelist() if p.endswith((".so", ".dylib"))] != [
                f"{package}/{lib}"
            ]:
                raise ValueError(f"{path}: expected a single {lib}")
            builds[lib] = digest(archive.read(f"{package}/{lib}"))
        if package == "tmol_jax_native" or package in CUDA_PACKAGES:
            for entry in archive.namelist():
                if entry.endswith(".dist-info/METADATA"):
                    requirements = (
                        BytesParser()
                        .parsebytes(archive.read(entry))
                        .get_all("Requires-Dist", [])
                    )
                    linked = any(req.startswith("tmol-native") for req in requirements)
            for name in archive.namelist():
                if name.startswith(package + "/build-") and name.endswith(".json"):
                    platform = Path(name).stem.removeprefix("build-")
                    build = json.loads(archive.read(name))
                    libraries = [
                        p
                        for p in archive.namelist()
                        if p.startswith(f"{package}/_tmol_{platform}")
                        and p.endswith(".so")
                    ]
                    if (
                        len(libraries) != 1
                        or digest(archive.read(libraries[0])) != build["library_sha256"]
                    ):
                        raise ValueError(f"{path}: native binary digest mismatch")
                    builds[Path(libraries[0]).name] = build["library_sha256"]
            payload = {
                Path(p).name
                for p in archive.namelist()
                if p.startswith(f"{package}/_tmol_") and p.endswith(".so")
            }
            if payload != set(builds):
                raise ValueError(f"{path}: unrecorded native library")
            if package in CUDA_PACKAGES:
                if len(builds) != 1 or not next(iter(builds)).startswith("_tmol_cuda"):
                    raise ValueError("CUDA wheel must contain one CUDA library")
            elif not any(name.startswith("_tmol_cpu") for name in builds):
                raise ValueError("native wheel has no recorded CPU library")
    return dict(
        filename=path.name,
        sha256=digest(path.read_bytes()),
        source_sha256=digest(source),
        libraries=builds,
        linked=linked,
    )


def verify_artifacts(manifest, wheels):
    check_packages(manifest["wheels"])
    if set(wheels) != set(manifest["wheels"]):
        raise ValueError("wheel set differs from release manifest")
    for package, wheel in wheels.items():
        if (
            wheel_record(wheel, package, manifest["revision"])
            != manifest["wheels"][package]
        ):
            raise ValueError(f"{package}: artifact differs from release manifest")


def verify_installed(manifest):
    check_packages(manifest["wheels"])
    for package, record in manifest["wheels"].items():
        if package in RUNTIMES:
            root = distribution(package).locate_file(package)
        else:
            spec = find_spec(package)
            if spec is None or spec.origin is None:
                raise ValueError(f"{package}: missing installed package")
            root = Path(spec.origin).parent
        source = (root / "source.json").read_bytes()
        if digest(source) != record["source_sha256"]:
            raise ValueError(f"{package}: installed source identity mismatch")
        identity = json.loads(source)
        files = record["libraries"] or identity["sha256"]
        for relative, expected in files.items():
            if digest((root / relative).read_bytes()) != expected:
                raise ValueError(f"{package}/{relative}: installed content mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--core-wheel", required=True, type=Path)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--native-wheel", required=True, type=Path)
    parser.add_argument("--cuda-wheel", type=Path)
    parser.add_argument("--runtime-wheel", type=Path, action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    wheels = dict(zip(PACKAGES, (args.core_wheel, args.wheel, args.native_wheel)))
    for path in args.runtime_wheel:
        package = path.name.partition("-")[0]
        if package not in RUNTIMES or package in wheels:
            parser.error(f"unexpected runtime wheel {path}")
        wheels[package] = path
    if args.cuda_wheel:
        package = args.cuda_wheel.name.partition("-")[0]
        if package not in CUDA_PACKAGES:
            parser.error("--cuda-wheel requires a tmol-jax-native-cu12 or cu13 wheel")
        wheels[package] = args.cuda_wheel
    manifest = dict(
        revision=args.revision,
        wheels={
            package: wheel_record(path, package, args.revision)
            for package, path in wheels.items()
        },
    )
    check_packages(manifest["wheels"])
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
