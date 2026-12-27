"""Database startup contracts for custom grids, YAML and disk snapshots."""

import gc
import hashlib
import os
import weakref

import numpy as np
import pytest
import yaml

from tmol_core._yaml import _SAFE_LOADER
from tmol_core.database._disk_cache import (
    _directory_content_digest,
    load_or_build_snapshot,
)
from tmol_core.database._yaml import _load_yaml
from tmol_core.database.content_hash import _content_hash
from tmol_core.database.library_records import DunMappingParams
from tmol_core.database.mirrored_dunbrack import (
    _PENDING_MIRRORS,
    _mirror_rotameric_data,
    _reflect,
    _with_mirrored_libraries,
)
from tmol_core.database.numpy_libraries import (
    DunbrackRotamerLibrary,
    RotamericAADunbrackLibrary,
    RotamericDataForAA,
    _archive_array,
)


@pytest.mark.parametrize(
    "shape,axes",
    [
        ((3, 4, 5), (1, 2)),
        ((3, 4, 5), (-1, 0)),
        ((3, 4, 5), (1, 1)),
        ((0, 4), (0, 1)),
        ((257, 257), (0, 1)),
        ((1, 256, 256), (1, 2)),
    ],
)
def test_reflect_matches_independent_axis_gathers(shape, axes):
    source = np.arange(np.prod(shape), dtype=">i4").reshape(shape)
    if axes != (1, 2):
        source = source[::-1]
    source.setflags(write=False)
    expected = source
    for axis, offset in zip(axes, (-1, 3)):
        n = shape[axis]
        expected = expected.take((offset - np.arange(n)) % n, axis=axis)
    got = _reflect(source, axes, [1.25, -4], [2, 3])
    np.testing.assert_array_equal(got, expected, strict=True)
    assert not np.shares_memory(source, got)
    if axes == (1, 2):
        perms = np.ix_(
            *((k - np.arange(shape[a])) % shape[a] for a, k in zip(axes, (-1, 3)))
        )
        indexed = source[:, perms[0], perms[1]]
        assert (
            got.strides == indexed.strides
            and got.flags.owndata == indexed.flags.owndata
        )
        packed = _reflect(source, axes, [1.25, -4], [2, 3], contiguous=True)
        np.testing.assert_array_equal(packed, expected, strict=True)
        assert packed.flags.c_contiguous


def test_mirror_negation_preserves_numpy_dtype_promotion():
    means = np.array([[0.0, -0.0]], dtype=np.dtype(float).newbyteorder("S"))
    empty = np.empty(0)
    rot = np.ones((1, 2), dtype=np.int32)
    data = RotamericDataForAA(rot, empty, means, means, empty, empty, empty, rot[:0])
    got = _mirror_rotameric_data(data).rotamer_means
    expected = -means
    assert got.dtype == expected.dtype and got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("order,n", [("C", 3), ("F", 3), ("C", 0)])
def test_archive_array_keeps_owned_readonly_c_order(tmp_path, order, n):
    source = np.array(np.arange(4 * n).reshape(n, 4), dtype=">i4", order=order)
    path = tmp_path / "tables.npz"
    np.savez_compressed(path, table=source)
    with np.load(path, allow_pickle=False) as archive:
        got = _archive_array(archive, "table")
    np.testing.assert_array_equal(source, got, strict=True)
    assert got.strides == source.copy().strides
    assert got.flags.owndata and got.flags.c_contiguous and not got.flags.writeable


def test_custom_scoring_yaml_matches_safe_loader(tmp_path, monkeypatch):
    path = tmp_path / "params.yaml"
    path.write_text(
        'a: &a {atom: !!str no, weights: [1, true, null, "1", 0x10]}\nb: {<<: *a}\nc: *a\n'
    )
    got = _load_yaml(path)
    assert got == yaml.load(path.read_text(), Loader=_SAFE_LOADER)
    assert got["a"] is got["c"] and got["a"]["weights"] is got["b"]["weights"]
    monkeypatch.setitem(
        _SAFE_LOADER.yaml_constructors,
        _SAFE_LOADER.DEFAULT_SCALAR_TAG,
        lambda loader, node: node.value.upper(),
    )
    assert _load_yaml(path) == yaml.load(path.read_text(), Loader=_SAFE_LOADER)


def test_snapshot_digest_framing_and_unwritable_cache(tmp_path, monkeypatch):
    root = tmp_path / "source"
    (root / "z").mkdir(parents=True)
    files = {"b": b"", "z/a": bytes(range(256)) * 32769}

    def frame(raw):
        return len(raw).to_bytes(8, "big") + raw

    for name, raw in files.items():
        (root / name).write_bytes(raw)
    want = (
        b"dir:"
        + len(files).to_bytes(8, "big")
        + b"".join(frame(k.encode()) + frame(v) for k, v in files.items())
    )
    digest = _directory_content_digest((root,))
    assert digest == hashlib.sha256(want).hexdigest()
    data = root / "z/a"
    stat = data.stat()
    with data.open("r+b") as stream:
        stream.seek(-4, os.SEEK_END)
        stream.write(b"abcd")
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert _directory_content_digest((root,)) != digest
    monkeypatch.delenv("TMOL_DISABLE_PARAM_CACHE", raising=False)
    monkeypatch.setenv("TMOL_CACHE_DIR", str(data))  # ENOTDIR even when run as root
    assert load_or_build_snapshot("db", (root,), lambda: 123) == 123


def test_unmaterialized_mirrors_and_cached_hash_release_owners():
    row = DunMappingParams("a", "A")
    base = DunbrackRotamerLibrary((row,), (RotamericAADunbrackLibrary("a", None),))
    owner = _with_mirrored_libraries(base, {"A": "DA"})
    key = id(owner)
    assert key in _PENDING_MIRRORS
    assert _content_hash(row) == _content_hash(DunMappingParams("a", "A"))
    row_ref, owner_ref = weakref.ref(row), weakref.ref(owner)
    del owner, base, row
    gc.collect()
    assert key not in _PENDING_MIRRORS and owner_ref() is row_ref() is None
