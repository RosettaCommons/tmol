"""Package namespace, native license staging, and release-manifest contracts."""

import json
from pathlib import Path
import sys
import tarfile
import tomllib
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_packages  # noqa: E402
from build_packages import copy_sources, source_identity, stage_native  # noqa: E402
from check_pure_artifacts import _REQUIRED, check_dependencies, check_pure  # noqa: E402
import jax_release_manifest as release  # noqa: E402


def test_frontends_require_matching_core_and_own_separate_namespaces():
    torch = tomllib.loads((ROOT / "pyproject.toml").read_text())
    jax = tomllib.loads((ROOT / "packages/jax/pyproject.toml").read_text())
    core = tomllib.loads((ROOT / "packages/core/pyproject.toml").read_text())
    dep = f'tmol-core=={torch["project"]["version"]}'
    native_dep = f'tmol-jax-native=={torch["project"]["version"]}'
    assert dep in torch["project"]["dependencies"]
    assert dep in jax["project"]["dependencies"]
    assert native_dep in jax["project"]["optional-dependencies"]["native"]
    assert native_dep in jax["project"]["optional-dependencies"]["native-cuda"]
    assert torch["tool"]["scikit-build"]["wheel"]["packages"] == ["tmol"]
    assert jax["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_jax*"]
    assert core["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_core*"]
    assert "ligand" not in torch["project"]["optional-dependencies"]
    assert all(
        "torch" not in r and "jax" not in r for r in core["project"]["dependencies"]
    )


def test_release_dependencies_use_normalized_project_names():
    for name in ("TOrch", "tmol_jax", "tmol.jax"):
        with pytest.raises(ValueError, match="cannot depend"):
            check_dependencies("tmol-core", "1.0", [name])
    requirements = ["TMol_Core==1.0"]
    check_dependencies("tmol-jax", "1.0", requirements)
    with pytest.raises(ValueError, match="matching tmol-core"):
        check_dependencies(
            "tmol-jax", "1.0", [*requirements, 'tmol.core==0; extra == "foo"']
        )


def test_archive_requires_verified_revision(tmp_path):
    with pytest.raises(ValueError, match="--source-revision"):
        source_identity(tmp_path)
    with pytest.raises(ValueError, match="full Git commit SHA"):
        source_identity(tmp_path, "abcdef")
    revision = "a" * 40
    assert source_identity(tmp_path, revision) == dict(revision=revision, dirty=None)


def test_pure_artifacts_require_the_same_source_at_a_fixed_version(tmp_path):
    root = tmp_path / "tmol_core-1.0"
    package = root / "tmol_core"
    for path in _REQUIRED["tmol-core"] | {"NOTICE"}:
        (package / path).parent.mkdir(parents=True, exist_ok=True)
        (package / path).touch()
    (root / "VERSION").write_text("1.0\n")
    (root / "pyproject.toml").touch()
    wheel = tmp_path / "tmol_core-1.0-py3-none-any.whl"
    sdist = tmp_path / "tmol_core-1.0.tar.gz"
    revision = "a" * 40

    def build(*, dirty=False, sdist_only=False):
        source = dict(revision=revision, dirty=dirty, sha256={})
        (package / "source.json").write_text(json.dumps(source))
        with tarfile.open(sdist, "w:gz") as archive:
            archive.add(root, arcname=root.name)
        if not sdist_only:
            with zipfile.ZipFile(wheel, "w") as archive:
                for path in package.rglob("*"):
                    archive.write(path, path.relative_to(root))
                archive.writestr("tmol_core-1.0.dist-info/licenses/LICENSE", "")
                archive.writestr("tmol_core-1.0.dist-info/METADATA", "")

    build()
    check_pure(wheel, sdist, revision=revision)
    with pytest.raises(ValueError, match="clean revision"):
        check_pure(wheel, sdist, revision="b" * 40)
    build(dirty=True, sdist_only=True)
    with pytest.raises(ValueError, match="different sources"):
        check_pure(wheel, sdist)
    build(dirty=True)
    with pytest.raises(ValueError, match="clean revision"):
        check_pure(wheel, sdist, revision=revision)


def test_stage_sources_only_copies_requested_inputs(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "nested").mkdir(parents=True)
    for name in (
        "kernel.hh",
        "._kernel.hh",
        ".DS_Store",
        "kernel.cu",
        "cache.pyc",
        "_compiled.cpython-312-darwin.so",
        "generated.o",
    ):
        (src / "nested" / name).touch()
    copy_sources(src, dst, ".hh")
    assert list((dst / "nested").iterdir()) == [dst / "nested/kernel.hh"]


def test_check_export_reports_differences_without_writing(
    tmp_path, monkeypatch, capsys
):
    def export(source, destination):
        (destination / "data.npz").write_bytes(b"current")

    monkeypatch.setattr(build_packages, "export_parameters", export)
    monkeypatch.setattr(
        sys, "argv", ["build_packages.py", "check-export", "--outdir", str(tmp_path)]
    )
    export(None, tmp_path)
    build_packages.main()
    (tmp_path / "data.npz").write_bytes(b"old")
    (tmp_path / "extra.yaml").touch()
    with pytest.raises(SystemExit):
        build_packages.main()
    assert "data.npz, extra.yaml" in capsys.readouterr().err
    assert (tmp_path / "data.npz").read_bytes() == b"old"


def test_native_license_files_and_metadata(tmp_path):
    stage_native(ROOT, tmp_path)
    sources = json.loads((tmp_path / "tmol_jax_native/source.json").read_text())[
        "sha256"
    ]
    for name in (
        "tmol_jax_native/__init__.py",
        "xla_bridge.cpp",
        "include/tmol/native_scores.hh",
        "include/tmol/utility/nvtx.hh",
        "include/tmol/extern/Eigen/Core",
        "include/tmol/extern/moderngpu/kernel_scan.hxx",
    ):
        assert sources[name] == release.digest((tmp_path / name).read_bytes())
    assert not any(
        "__pycache__" in name or name.endswith((".so", ".o")) for name in sources
    )
    proj = tomllib.loads((ROOT / "packages/jax-native/pyproject.toml").read_text())[
        "project"
    ]
    assert set(proj["license"].split(" AND ")) == {
        "BSD-3-Clause",
        "Apache-2.0",
        "MPL-2.0",
        "BSD-2-Clause",
        "0BSD",
    }
    assert proj["urls"]["Repository"] == "https://github.com/RosettaCommons/tmol"
    declared = {
        p.relative_to(tmp_path)
        for pat in proj["license-files"]
        for p in tmp_path.glob(pat)
        if p.is_file()
    }
    staged = {
        p.relative_to(tmp_path)
        for p in (tmp_path / "licenses").rglob("*")
        if p.is_file()
    } | {Path("LICENSE"), Path("NOTICE")}
    assert declared == staged
    for src in (ROOT / "tmol/extern/Eigen").glob("COPYING.*"):
        assert (tmp_path / "licenses/Eigen" / src.name).read_bytes() == src.read_bytes()
    assert (tmp_path / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    assert (tmp_path / "licenses/moderngpu-LICENSE.md").read_bytes() == (
        ROOT / "tmol/extern/moderngpu/LICENSE.md"
    ).read_bytes()
    notice = (tmp_path / "NOTICE").read_text()
    assert "Copyright 2023 The OpenXLA Authors" in notice
    assert "Copyright (c) Fabian Giesen, 2016" in notice


def test_release_rejects_swapped_artifact_and_changed_native_binary(tmp_path):
    rev = "a" * 40

    def wheel(pkg, source_rev=rev, binary=b"native"):
        path = tmp_path / f"{pkg}-0.2.0-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as arc:
            arc.writestr(
                f"{pkg}/source.json",
                json.dumps(dict(revision=source_rev, dirty=False, sha256={})),
            )
            if pkg == "tmol_jax_native":
                arc.writestr(f"{pkg}/_tmol_cpu.so", binary)
                arc.writestr(
                    f"{pkg}/build-cpu.json",
                    json.dumps(dict(library_sha256=release.digest(b"native"))),
                )
        return path

    wheels = {pkg: wheel(pkg) for pkg in release.PACKAGES}
    manifest = dict(
        revision=rev,
        wheels={p: release.wheel_record(w, p, rev) for p, w in wheels.items()},
    )
    release.verify_artifacts(manifest, wheels)
    original = wheels["tmol_core"].read_bytes()
    wheel("tmol_core", "b" * 40)
    with pytest.raises(ValueError, match="source identity"):
        release.verify_artifacts(manifest, wheels)
    # Restore the exact archive, including ZIP timestamps covered by its digest.
    wheels["tmol_core"].write_bytes(original)
    wheel("tmol_jax_native", binary=b"different")
    with pytest.raises(ValueError, match="binary digest mismatch"):
        release.verify_artifacts(manifest, wheels)
