"""Package namespace, native license staging, and release-manifest contracts."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import tarfile
import tomllib
import zipfile

import pytest
from packaging.requirements import Requirement
from packaging.tags import sys_tags

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_packages  # noqa: E402
from build_linked import _loader_entries, runtime_library, stage_torch  # noqa: E402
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
    assert f"tmol-jax-native=={ver}" in jax["project"]["dependencies"]
    assert set(jax["project"]["optional-dependencies"]) == {"cu12", "cu13"}
    assert torch["tool"]["scikit-build"]["wheel"]["packages"] == ["tmol"]
    assert jax["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_jax*"]
    assert core["tool"]["setuptools"]["packages"]["find"]["include"] == ["tmol_core*"]
    assert "ligand" not in torch["project"]["optional-dependencies"]
    deps = core["project"]["dependencies"]
    assert all("torch" not in r and "jax" not in r for r in deps)


@pytest.mark.parametrize("frontend", ["torch", "jax", "both"])
@pytest.mark.parametrize("extra", [None, "cu12", "cu13"])
def test_frontend_profiles(tmp_path, frontend, extra):
    build_packages.stage_component(ROOT, tmp_path, "torch-alias")
    alias = tomllib.loads((tmp_path / "pyproject.toml").read_text())
    assert alias["tool"]["setuptools"]["packages"] == []
    base = _toml("")["project"]
    version = base["version"]
    jax = _toml("packages/jax/")["project"]

    def dependencies(project):
        reqs = list(project["dependencies"])
        if extra:
            reqs += project["optional-dependencies"][extra]
        return [Requirement(req) for req in reqs]

    if frontend in ("torch", "both"):
        forwards = dependencies(alias["project"])
        assert [r.name for r in forwards] == ["tmol"] * len(forwards)
        assert all(str(r.specifier) == f"=={version}" for r in forwards)
        assert forwards[0].extras == set()
        assert forwards[-1].extras == ({extra} if extra else set())
        ops = {r.name for r in dependencies(base) if r.name.startswith("tmol-ops")}
        assert ops == ({f"tmol-ops-{extra}"} if extra else set())

    if frontend in ("jax", "both"):
        deps = dependencies(jax)
        check_dependencies("tmol-jax", version, [str(r) for r in deps])
        bindings = {r.name for r in deps if r.name.startswith("tmol-jax-native")}
        expected = {"tmol-jax-native"}
        if extra:
            expected.add(f"tmol-jax-native-{extra}")
        assert bindings == expected
        assert all(
            str(r.specifier) == f"=={version}" for r in deps if r.name in bindings
        )
        cuda = {e for r in deps if r.name == "jax" for e in r.extras}
        assert cuda == ({extra.replace("cu", "cuda")} if extra else set())


@pytest.mark.parametrize("major", ["12", "13"])
def test_isolated_cuda_packages(tmp_path, major):
    plugin, runtime = tmp_path / "xla", tmp_path / "runtime"
    plugin.mkdir()
    runtime.mkdir()
    stage_native(ROOT, plugin, cuda_major=major)
    build_packages.stage_component(ROOT, runtime, f"native-cu{major}")
    package = tomllib.loads((plugin / "pyproject.toml").read_text())
    assert package["project"]["name"] == f"tmol-jax-native-cu{major}"
    assert (plugin / f"tmol_jax_native_cu{major}/__init__.py").exists()
    assert not (plugin / "tmol_jax_native").exists()
    lib = tomllib.loads((runtime / "pyproject.toml").read_text())
    assert lib["project"]["name"] == f"tmol-native-cu{major}"
    assert not lib["project"].get("dependencies")
    build = lib["tool"]["scikit-build"]
    assert build["wheel"]["install-dir"] == f"tmol_native_cu{major}"
    assert build["cmake"]["define"]["TMOL_PLAN_CUDA_MAJOR"] == major


def test_cpu_runtime_source_is_portable(tmp_path, monkeypatch):
    # A Linux-built CPU sdist must also contain the Apple Silicon build inputs.
    monkeypatch.setattr(sys, "platform", "linux")
    build_packages.stage_component(ROOT, tmp_path, "native")
    sources = json.loads((tmp_path / "source.json").read_text())["sha256"]
    for path in (
        "native/Metal.cmake",
        "native/metal.mm",
        "cmake/TmolMetalShader.cmake",
        "cmake/EmbedMetalSource.cmake",
        "cmake/mslstub/metal_math",
        "include/tmol/native_scores.hh",
        "include/tmol/backends/metal/score/common/atom_pair_mps_kernels.metal.in",
    ):
        assert sources[path] == release.digest((tmp_path / path).read_bytes())


def test_linked_adapter_requires_a_single_matching_runtime(tmp_path):
    version = _toml("")["project"]["version"]
    directory = tmp_path / "dist"
    directory.mkdir()
    platform = next(sys_tags()).platform
    stem = f"tmol_native-{version}-py3-none"
    wheel = directory / f"{stem}-{platform}.whl"
    (directory / f"{stem}-unsupported.whl").touch()
    (directory / f"tmol_native-0.0-py3-none-{platform}.whl").touch()

    def resolve(name):
        work = tmp_path / name
        work.mkdir()
        return runtime_library(directory, "cpu", version, work, None)

    with pytest.raises(ValueError, match="one compatible"):
        resolve("missing")
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tmol_native/source.json", '{"sha256": {}}')
    with pytest.raises(ValueError, match="native sources"):
        resolve("stale")

    source = tmp_path / "runtime"
    source.mkdir()
    build_packages.stage_component(ROOT, source, "native")
    ext = "dylib" if sys.platform == "darwin" else "so"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.write(source / "source.json", "tmol_native/source.json")
        archive.writestr(f"tmol_native/libtmol_plan.{ext}", b"private library")
    library = resolve("matched")
    assert library.parent.name == "tmol_native"
    assert library.read_bytes() == b"private library"
    (directory / f"tmol_native-{version}-1-py3-none-{platform}.whl").touch()
    with pytest.raises(ValueError, match="one compatible"):
        resolve("ambiguous")


@pytest.mark.parametrize("target", ["cpu", "cu12", "cu13"])
def test_linked_torch_runtime_pins(tmp_path, target):
    version = _toml("")["project"]["version"]
    libraries = {"CPU": tmp_path / "tmol_native/libtmol_plan.so"}
    expected = {f"tmol-native=={version}"}
    if target != "cpu":
        libraries["CUDA"] = tmp_path / f"tmol_native_{target}/libtmol_plan_{target}.so"
        expected.add(f"tmol-native-{target}=={version}")
    stage_torch(tmp_path, target, version, libraries)
    project = tomllib.loads((tmp_path / "pyproject.toml").read_text())["project"]
    base = _toml("" if target == "cpu" else f"packages/{target}/")["project"]
    assert set(project["dependencies"]) == expected | set(base["dependencies"])
    assert not (tmp_path / "tmol/database/default").exists()
    assert not (tmp_path / "tmol/tests").exists()


def test_linked_adapter_loader_uses_exact_runtime_names():
    paths, needed = _loader_entries(
        "(NEEDED) Shared library: [libtmol_plan_cu12.so]\n"
        "(RUNPATH) Library runpath: [$ORIGIN/../tmol_native_cu12:$ORIGIN]",
        mac=False,
    )
    assert paths == {"$ORIGIN/../tmol_native_cu12", "$ORIGIN"}
    assert needed == {"libtmol_plan_cu12.so"}
    paths, needed = _loader_entries(
        "  name @rpath/libtmol_plan.dylib (offset 24)\n"
        "  path @loader_path/../tmol_native (offset 12)\n",
        mac=True,
    )
    assert paths == {"@loader_path/../tmol_native"}
    assert needed == {"@rpath/libtmol_plan.dylib"}


def test_cuda_adapter_selection(tmp_path, monkeypatch):
    spec = spec_from_file_location(
        "loader", ROOT / "packages/jax-native/tmol_jax_native/__init__.py"
    )
    loader = module_from_spec(spec)
    spec.loader.exec_module(loader)
    installed = {}
    monkeypatch.setattr(loader, "find_spec", installed.get)
    monkeypatch.setattr(loader, "version", lambda name: "1.3")
    assert loader.library_path("cuda") is None
    for major in ("12", "13"):
        name = f"tmol_jax_native_cu{major}"
        root = tmp_path / name
        root.mkdir()
        installed[name] = spec_from_file_location(name, root / "__init__.py")
        path = root / "_tmol_cuda.so"
        path.touch()
        if major == "12":
            assert loader.library_path("cuda") == path
    with pytest.raises(RuntimeError, match="only one"):
        loader.library_path("cuda")
    monkeypatch.setattr(loader, "version", lambda name: "1.3" if "-" in name else "1.2")
    with pytest.raises(RuntimeError, match="versions differ"):
        loader.library_path("cuda")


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
    hashes = build_packages.file_hashes(package)

    def build(*, dirty=False, sdist_only=False):
        (package / "source.json").write_text(
            json.dumps(dict(revision=rev, dirty=dirty, sha256=hashes))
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
    table = package / "default/scoring/rama.npz"
    table.write_bytes(b"stale table")
    build(sdist_only=True)
    with pytest.raises(ValueError, match=r"tar\.gz: .*rama\.npz"):
        check_pure(wheel, sdist)
    build()
    with pytest.raises(ValueError, match=r"whl: .*rama\.npz"):
        check_pure(wheel, sdist)
    table.write_bytes(b"")
    build()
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


@pytest.mark.parametrize("cuda", [None, *release.CUDA_PACKAGES])
def test_release_rejects_swapped_artifact_and_changed_native_binary(tmp_path, cuda):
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
            if pkg in release.CUDA_PACKAGES:
                arc.writestr(f"{pkg}/_tmol_cuda.so", binary)
                arc.writestr(f"{pkg}/build-cuda.json", build_json)
        return path

    wheels = {pkg: wheel(pkg) for pkg in release.PACKAGES}
    if cuda:
        wheels[cuda] = wheel(cuda)
    recs = {p: release.wheel_record(w, p, rev) for p, w in wheels.items()}
    manifest = dict(revision=rev, wheels=recs)
    release.verify_artifacts(manifest, wheels)
    if cuda:
        with pytest.raises(ValueError, match="wheel set"):
            release.verify_artifacts(manifest, {p: wheels[p] for p in release.PACKAGES})
        with pytest.raises(ValueError, match="at most one"):
            release.check_packages({**recs, **dict.fromkeys(release.CUDA_PACKAGES)})
        with pytest.raises(ValueError, match="bundled CUDA"):
            release.check_packages(
                dict(recs, tmol_jax_native={"libraries": {"_tmol_cuda.so": "digest"}})
            )
    original = wheels["tmol_core"].read_bytes()
    wheel("tmol_core", "b" * 40)
    with pytest.raises(ValueError, match="source identity"):
        release.verify_artifacts(manifest, wheels)
    # Restore the exact archive, including ZIP timestamps covered by its digest.
    wheels["tmol_core"].write_bytes(original)
    wheel(cuda or "tmol_jax_native", binary=b"different")
    with pytest.raises(ValueError, match="binary digest mismatch"):
        release.verify_artifacts(manifest, wheels)
