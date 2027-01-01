#!/usr/bin/env python3
"""Validate core/JAX wheel and sdist provenance, contents and dependencies."""

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging import utils

_REQUIRED = {
    "tmol-core": {
        "chemical/patching.py",
        "default/chemical/chemical.yaml",
        "default/chemical/metals.yaml",
        "default/scoring/dunbrack.npz",
        "default/scoring/rama.npz",
        "default/scoring/omega_bbdep.npz",
        "default/scoring/dunbrack.yaml",
        "default/scoring/rama.yaml",
        "default/scoring/omega_bbdep.yaml",
        "default/score_functions/beta2016.sfxn",
        "default/score_functions/beta_soft.sfxn",
        "extern/pysmiles/LICENSE.md",
    },
    "tmol-jax": {"database/__init__.py", "score/__init__.py"},
}


def check_dependencies(name, version, requirements):
    forbidden = {"torch", "tmol"}
    if name == "tmol-core":
        forbidden.update(("jax", "jaxlib", "tmol-jax"))
    core = []
    for raw in requirements:
        requirement = Requirement(raw)
        dependency = utils.canonicalize_name(requirement.name)
        if dependency in forbidden:
            raise ValueError(f"{name} cannot depend on {raw}")
        if dependency == "tmol-core":
            core.append(requirement)
    if name == "tmol-jax":
        # Exactly one unconditional dependency, with the same pin on any extras.
        if sum(r.marker is None for r in core) != 1 or any(
            str(r.specifier) != f"=={version}" for r in core
        ):
            raise ValueError(f"{name} requires a matching tmol-core=={version} pin")


def _check_payload(artifact, package, expected, files):
    """Verify every staged file, including tables outside the required subset."""
    seen = set()
    for path, data in files:
        relative = path.removeprefix(f"{package}/")
        if relative == "source.json":
            continue
        if (
            relative in seen
            or expected.get(relative) != hashlib.sha256(data).hexdigest()
        ):
            raise ValueError(f"{artifact}: unexpected or changed file {path}")
        seen.add(relative)
    if missing := expected.keys() - seen:
        raise ValueError(f"{artifact}: missing staged files {sorted(missing)}")


def check_pure(wheel, sdist, *, revision=None):
    name, version, _, _ = utils.parse_wheel_filename(wheel.name)
    if name not in _REQUIRED or utils.parse_sdist_filename(sdist.name) != (
        name,
        version,
    ):
        raise ValueError(f"Expected matching core or JAX artifacts: {wheel}, {sdist}")
    package = name.replace("-", "_")
    stamp = f"{package}/source.json"
    required = {
        f"{package}/{path}" for path in _REQUIRED[name] | {"NOTICE", "source.json"}
    }
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        if any(path.startswith("tmol_jax/database/default/") for path in names):
            raise ValueError(f"{wheel} embeds core-owned parameter tables")
        info = f"{package}-{version}.dist-info"
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        check_dependencies(name, version, metadata.get_all("Requires-Dist", []))
        packages = {path.partition("/")[0] for path in names}
        if packages != {package, info}:
            raise ValueError(
                f"Unexpected wheel contents in {wheel}: {sorted(packages)}"
            )
        missing = (required | {f"{info}/licenses/LICENSE"}) - names
        if missing:
            raise ValueError(f"{wheel} is missing {sorted(missing)}")
        source = archive.read(stamp)
        identity = json.loads(source)
        if revision is not None:
            if identity["revision"] != revision or identity["dirty"] is not False:
                raise ValueError(
                    f"{wheel} was not built from clean revision {revision}"
                )
        files = (
            (item.filename, archive.read(item))
            for item in archive.infolist()
            if not item.is_dir() and item.filename.startswith(f"{package}/")
        )
        _check_payload(wheel, package, identity["sha256"], files)

    with tarfile.open(sdist) as archive:
        paths = {path.partition("/")[2] for path in archive.getnames()}
        missing = (required | {"pyproject.toml", "VERSION"}) - paths
        if missing:
            raise ValueError(f"{sdist} is missing {sorted(missing)}")
        forbidden = {"tmol", "tmol_core", "tmol_jax"} - {package}
        if any(forbidden.intersection(path.split("/")) for path in paths):
            raise ValueError(f"{sdist} contains another package's files")
        if archive.extractfile(f"{package}-{version}/{stamp}").read() != source:
            raise ValueError(f"{wheel} and {sdist} were built from different sources")
        prefix = f"{package}-{version}/"
        files = (
            (item.name.removeprefix(prefix), archive.extractfile(item).read())
            for item in archive
            if item.isfile() and item.name.startswith(f"{prefix}{package}/")
        )
        _check_payload(sdist, package, identity["sha256"], files)
    print(f"validated {name} {version} wheel and sdist")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    parser.add_argument("--revision", help="Require a clean build of this commit")
    args = parser.parse_args()
    check_pure(args.wheel, args.sdist, revision=args.revision)
