#!/usr/bin/env python3
"""Validate the complete TMol wheel graph and prepare per-project indexes."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import shutil
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import quote

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

from check_pure_artifacts import check_dependencies
from jax_release_manifest import wheel_record
from validate_release_manifest import validate_manifest


def check_links(name, version, requirements):
    """Require the exact device-specific closure, including conditional extras."""
    cuda = ("cu12", "cu13")
    dependencies = {
        "tmol-core": set(),
        "tmol": {"tmol-core", "tmol-native"},
        "tmol-torch": {"tmol"},
        "tmol-jax": {"tmol-core", "tmol-jax-native"},
        "tmol-jax-native": {"tmol-native"},
        "tmol-native": set(),
    }
    for target in cuda:
        runtime = f"tmol-native-{target}"
        dependencies[runtime] = set()
        dependencies[f"tmol-ops-{target}"] = {"tmol", "tmol-native", runtime}
        dependencies[f"tmol-jax-native-{target}"] = {"tmol-jax-native", runtime}
    if name not in dependencies:
        raise ValueError(f"unexpected release project: {name}")
    base = set()
    extras = {}
    frontend = {"tmol": "tmol-ops", "tmol-jax": "tmol-jax-native", "tmol-torch": "tmol"}
    for req in requirements:
        dep = canonicalize_name(req.name)
        if dep != "tmol" and not dep.startswith("tmol-"):
            if name == "tmol-torch" or name.startswith("tmol-native"):
                raise ValueError(f"{name} must not depend on {dep}")
            continue
        if str(req.specifier) != f"=={version}" or dep not in dependencies:
            raise ValueError(f"{name} must pin {dep} to its version")
        if req.marker is None and not req.extras:
            if dep in base:
                raise ValueError(f"{name} duplicates dependency {dep}")
            base.add(dep)
        else:
            if str(req.marker) in extras:
                raise ValueError(f"{name} duplicates extra {req.marker}")
            extras[str(req.marker)] = (dep, req.extras)
    if base != dependencies[name]:
        raise ValueError(
            f"{name} requires {sorted(dependencies[name])}, found {sorted(base)}"
        )
    expected = {}
    if name in frontend:
        for target in cuda:
            expected[f'extra == "{target}"'] = (
                ("tmol", {target})
                if name == "tmol-torch"
                else (f"{frontend[name]}-{target}", set())
            )
    if name == "tmol-jax":
        for extra in ("native", "native-cuda"):
            expected[f'extra == "{extra}"'] = ("tmol-jax-native", set())
        for major in ("12", "13"):
            if not any(
                r.name == "jax"
                and r.extras == {"cuda" + major}
                and str(r.marker) == f'extra == "cu{major}"'
                for r in requirements
            ):
                raise ValueError(f"missing JAX CUDA {major} extra")
    if extras != expected:
        raise ValueError(f"invalid TMol extras for {name}: {extras}")


def validate_wheel(source: Path, *, revision=None) -> None:
    """Check package identity, stable ABI requirements, and RECORD hashes."""
    name, version, _, tags = parse_wheel_filename(source.name)
    if version.local:
        raise ValueError(f"unexpected native package wheel: {source.name}")
    prefix = f"{name.replace('-', '_')}-{version}.dist-info/"
    with zipfile.ZipFile(source) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if len(names) != len(set(names)) or any(
            p.startswith("/") or ".." in Path(p).parts for p in names
        ):
            raise ValueError("unsafe or duplicate wheel paths")
        metadata = BytesParser().parsebytes(archive.read(prefix + "METADATA"))
        if metadata["Name"].replace("_", "-") != name or metadata["Version"] != str(
            version
        ):
            raise ValueError("wheel filename and metadata disagree")
        requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist", [])]
        torch = name == "tmol" or name.startswith("tmol-ops-")
        if torch and [
            str(r.specifier) for r in requirements if r.name == "torch" and not r.marker
        ] != [">=2.11"]:
            raise ValueError("wheel must target the stable PyTorch ABI (torch>=2.11)")
        if not torch and any(r.name == "torch" for r in requirements):
            raise ValueError(f"unexpected torch dependency in {name}")
        check_links(name, version, requirements)
        module = name.replace("-", "_")
        if name in ("tmol-core", "tmol-jax"):
            check_dependencies(name, version, metadata.get_all("Requires-Dist", []))
        if name == "tmol-torch" and any(not p.startswith(prefix) for p in names):
            raise ValueError("the Torch alias must contain only metadata")
        if any(
            p.startswith(("tmol/", "tmol_"))
            and not p.startswith(
                (prefix, module + "/", prefix.replace(".dist-info/", ".data/"))
            )
            for p in names
        ):
            raise ValueError(f"{name} must not overwrite another TMol package")
        if not name.startswith("tmol-native") and any(
            "libtmol_plan" in Path(p).name for p in names
        ):
            raise ValueError(f"{name} bundles a private copy of the shared runtime")
        if revision and name.startswith(("tmol-native", "tmol-jax-native")):
            wheel_record(source, module, revision)
        if any(r.url for r in requirements):
            raise ValueError("release dependencies must come from package indexes")
        wheel_metadata = BytesParser().parsebytes(archive.read(prefix + "WHEEL"))
        if set(wheel_metadata.get_all("Tag", [])) != {str(tag) for tag in tags}:
            raise ValueError("wheel filename and internal compatibility tags disagree")
        record = prefix + "RECORD"
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        if len(rows) != len(names) or {row[0] for row in rows} != set(names):
            raise ValueError("wheel RECORD does not cover exactly its contents")
        for path, digest, size in rows:
            if path == record:
                if digest or size:
                    raise ValueError("RECORD must not hash itself")
                continue
            with archive.open(path) as stream:
                computed = hashlib.file_digest(stream, "sha256").digest()
            if digest != "sha256=" + base64.urlsafe_b64encode(computed).rstrip(
                b"="
            ).decode() or size != str(archive.getinfo(path).file_size):
                raise ValueError(f"invalid wheel RECORD: {path}")


def write_index(files: list[Path], target: Path, base_url: str) -> None:
    """Write a static pip link page with content hashes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    links = []
    for path in sorted(files):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        url = base_url.rstrip("/") + "/" + quote(path.name) + "#sha256=" + digest
        links.append(
            f'<a href="{html.escape(url, quote=True)}">{html.escape(path.name)}</a><br>'
        )
    target.write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>TMol wheels</title></head><body>\n"
        + "\n".join(links)
        + "\n</body></html>\n",
        encoding="utf-8",
    )


def prepare(wheels: Path, sdist: Path, destination: Path, revision: str) -> None:
    """Prepare public distributions and versioned indexes from validated assets."""
    paths = sorted(wheels.glob("*.whl"))
    version = validate_manifest(paths).public
    if sdist.name != f"tmol-{version}.tar.gz":
        raise ValueError("source and wheel versions disagree")
    pypi = destination / "pypi"
    pypi.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sdist, pypi / sdist.name)
    variants: dict[str, list[Path]] = {}
    for path in paths:
        validate_wheel(path, revision=revision)
        package = parse_wheel_filename(path.name)[0]
        variants.setdefault(package, []).append(path)
        shutil.copy2(path, pypi / path.name)
    for variant, files in variants.items():
        write_index(
            files,
            destination / "wheels" / f"v{version}" / variant / "index.html",
            f"https://github.com/RosettaCommons/tmol/releases/download/v{version}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--sdist", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    prepare(args.wheels, args.sdist, args.output, args.revision)
