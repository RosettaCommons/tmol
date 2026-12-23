"""Disk snapshot cache and lazy D-amino-acid Dunbrack mirroring tests."""

import os
import subprocess
import sys

import pytest

from tmol_core.database._disk_cache import load_or_build_snapshot
from tmol_core.database.mirrored_dunbrack import _PENDING_MIRRORS


def test_disk_cache_roundtrip_disable_and_corruption_recovery(tmp_path, monkeypatch):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    data_file = src_dir / "params.txt"
    data_file.write_text("v1")
    cache_dir = tmp_path / "cache"

    monkeypatch.setenv("TMOL_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("TMOL_DISABLE_PARAM_CACHE", raising=False)

    calls = 0

    def build():
        nonlocal calls
        calls += 1
        return {"payload": data_file.read_text(), "build": calls}

    first = load_or_build_snapshot("test-ns", (str(src_dir),), build)
    second = load_or_build_snapshot("test-ns", (str(src_dir),), build)
    assert first == second == {"payload": "v1", "build": 1}
    assert calls == 1

    # Corrupting the snapshot must fall back to rebuilding cleanly.
    snapshot_files = list((cache_dir / "param_db").glob("test-ns-*.pkl"))
    assert len(snapshot_files) == 1
    snapshot_files[0].write_bytes(b"TMOLDB01corrupted-bytes")
    rebuilt = load_or_build_snapshot("test-ns", (str(src_dir),), build)
    assert rebuilt == {"payload": "v1", "build": 2}
    assert calls == 2

    # Content change invalidates the cache key.
    data_file.write_text("v2")
    updated = load_or_build_snapshot("test-ns", (str(src_dir),), build)
    assert updated == {"payload": "v2", "build": 3}
    assert calls == 3

    # TMOL_DISABLE_PARAM_CACHE=1 bypasses both read and write.
    monkeypatch.setenv("TMOL_DISABLE_PARAM_CACHE", "1")
    uncached = load_or_build_snapshot("test-ns", (str(src_dir),), build)
    assert uncached == {"payload": "v2", "build": 4}
    assert calls == 4


def test_import_tmol_defers_native_init_and_lazy_dunbrack_mirrors(tmp_path):
    env = os.environ.copy()
    env["TMOL_CACHE_DIR"] = str(tmp_path / "cache")
    env.pop("TMOL_DISABLE_PARAM_CACHE", None)
    code = (
        "import sys\n"
        "import tmol\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'tmol._C' not in sys.modules\n"
        "from tmol.database import ParameterDatabase\n"
        "from tmol_core.database.mirrored_dunbrack import _PENDING_MIRRORS\n"
        "db = ParameterDatabase.get_default()\n"
        "assert id(db.scoring.dun) in _PENDING_MIRRORS\n"
        "lookup_names = {r.residue_name for r in db.scoring.dun.dun_lookup}\n"
        "assert 'DARG' in lookup_names\n"
        "assert id(db.scoring.dun) in _PENDING_MIRRORS\n"
        "rot = db.scoring.dun.rotameric_libraries\n"
        "semi = db.scoring.dun.semi_rotameric_libraries\n"
        "assert id(db.scoring.dun) not in _PENDING_MIRRORS\n"
        "assert any(lib.rotameric_data.backbone_is_mirrored for lib in rot)\n"
        "assert any(lib.rotameric_data.backbone_is_mirrored for lib in semi)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("disable", ["0", "1"])
def test_default_database_matches_between_cached_and_uncached(tmp_path, disable):
    env = os.environ.copy()
    env["TMOL_CACHE_DIR"] = str(tmp_path / "cache")
    env["TMOL_DISABLE_PARAM_CACHE"] = disable
    code = (
        "from tmol.database import ParameterDatabase\n"
        "from tmol_core.chemical.default import default_patched_chemical_database\n"
        "db = ParameterDatabase.get_default()\n"
        "assert db.chemical is default_patched_chemical_database()\n"
        "assert len(db.scoring.dun.rotameric_libraries) > 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
