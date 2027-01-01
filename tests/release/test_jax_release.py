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


def _toml(prefix=""):
    return tomllib.loads((ROOT / f"{prefix}pyproject.toml").read_text())


def test_frontends_require_matching_core_and_own_separate_namespaces():
    torch, jax, core = (_toml(p) for p in ("", "packages/jax/", "packages/core/"))
    ver = torch["project"]["version"]
    for pkg in (torch, jax):
        assert f"tmol-core=={ver}" in pkg["project"]["dependencies"]
    opt = jax["project"]["optional-dependencies"]
    assert all(f"tmol-jax-native=={ver}" in opt[e] for e in ("native", "native-cuda"))
    assert torch["tool"]["scikit-build"]["wheel"]["packages"] == ["tmol"]
    assert jax["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_jax*"]
    assert core["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_core*"]
    assert "ligand" not in torch["project"]["optional-dependencies"]
    deps = core["project"]["dependencies"]
    assert all("torch" not in r and "jax" not in r for r in deps)


def test_release_dependencies_use_normalized_project_names():
    for name in ("TOrch", "tmol_jax", "tmol.jax"):
        with pytest.raises(ValueError, match="cannot depend"):
            check_dependencies("tmol-core", "1.0", [name])
    reqs = ["TMol_Core==1.0"]
    check_dependencies("tmol-jax", "1.0", reqs)
    with pytest.raises(ValueError, match="matching tmol-core"):
        check_dependencies("tmol-jax", "1.0", [*reqs, 'tmol.core==0; extra == "foo"'])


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
    rev = "a" * 40

    def build(*, dirty=False, sdist_only=False):
        (package / "source.json").write_text(
            json.dumps(dict(revision=rev, dirty=dirty, sha256={}))
        )
        with tarfile.open(sdist, "w:gz") as archive:
            archive.add(root, arcname=root.name)
        if not sdist_only:
            with zipfile.ZipFile(wheel, "w") as archive:
                for path in package.rglob("*"):
                    archive.write(path, path.relative_to(root))
                archive.writestr("tmol_core-1.0.dist-info/licenses/LICENSE", "")
                archive.writestr("tmol_core-1.0.dist-info/METADATA", "")

    build()
    check_pure(wheel, sdist, revision=rev)
    with pytest.raises(ValueError, match="clean revision"):
        check_pure(wheel, sdist, revision="b" * 40)
    build(dirty=True, sdist_only=True)
    with pytest.raises(ValueError, match="different sources"):
        check_pure(wheel, sdist)
    build(dirty=True)
    with pytest.raises(ValueError, match="clean revision"):
        check_pure(wheel, sdist, revision=rev)


def test_stage_sources_only_copies_requested_inputs(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "nested").mkdir(parents=True)
    for name in (
        "kernel.hh ._kernel.hh .DS_Store kernel.cu cache.pyc "
        "_compiled.cpython-312-darwin.so generated.o"
    ).split():
        (src / "nested" / name).touch()
    copy_sources(src, dst, ".hh")
    assert list((dst / "nested").iterdir()) == [dst / "nested/kernel.hh"]


def test_check_export_reports_differences_without_writing(
    tmp_path, monkeypatch, capsys
):
    def export(source, destination):
        (destination / "data.npz").write_bytes(b"current")

    monkeypatch.setattr(build_packages, "export_parameters", export)
    argv = ["build_packages.py", "check-export", "--outdir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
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
    src_json = tmp_path / "tmol_jax_native/source.json"
    sources = json.loads(src_json.read_text())["sha256"]
    for name in (
        "tmol_jax_native/__init__.py xla_bridge.cpp include/tmol/native_scores.hh "
        "include/tmol/utility/nvtx.hh include/tmol/extern/Eigen/Core "
        "include/tmol/extern/moderngpu/kernel_scan.hxx"
    ).split():
        assert sources[name] == release.digest((tmp_path / name).read_bytes())
    assert not any("__pycache__" in n or n.endswith((".so", ".o")) for n in sources)
    proj = _toml("packages/jax-native/")["project"]
    expected = set("BSD-3-Clause Apache-2.0 MPL-2.0 BSD-2-Clause 0BSD".split())
    assert set(proj["license"].split(" AND ")) == expected
    assert proj["urls"]["Repository"] == "https://github.com/RosettaCommons/tmol"

    def rel(paths):
        return {p.relative_to(tmp_path) for p in paths if p.is_file()}

    declared = rel(p for pat in proj["license-files"] for p in tmp_path.glob(pat))
    staged = rel((tmp_path / "licenses").rglob("*")) | {Path("LICENSE"), Path("NOTICE")}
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
    build_json = json.dumps(dict(library_sha256=release.digest(b"native")))

    def wheel(pkg, source_rev=rev, binary=b"native"):
        path = tmp_path / f"{pkg}-0.2.0-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as arc:
            arc.writestr(
                f"{pkg}/source.json",
                json.dumps(dict(revision=source_rev, dirty=False, sha256={})),
            )
            if pkg == "tmol_jax_native":
                arc.writestr(f"{pkg}/_tmol_cpu.so", binary)
                arc.writestr(f"{pkg}/build-cpu.json", build_json)
        return path

    wheels = {pkg: wheel(pkg) for pkg in release.PACKAGES}
    recs = {p: release.wheel_record(w, p, rev) for p, w in wheels.items()}
    manifest = dict(revision=rev, wheels=recs)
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
