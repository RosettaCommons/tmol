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


def test_cartbonded_from_cartres_dict_canonical_hash_and_injection():
    import attr
    import cattr
    import json
    from tmol_core.database.cartbonded import (
        AngleGroup,
        CartBondedDatabase,
        CartRes,
        ConnectionCartRes,
        LengthGroup,
    )
    from tmol_core.database.context import _inject_residue_params

    res_a = CartRes((LengthGroup("N", "CA", 1.46, 300.0, 0),), (), (), (), ())
    res_b = CartRes((LengthGroup("C1", "C2", 1.54, 250.0, 0),), (), (), (), ())
    res_c = CartRes((LengthGroup("C3", "C4", 1.39, 400.0, 0),), (), (), (), ())
    conn = ConnectionCartRes(
        "ALA",
        "up",
        "GLY",
        "down",
        (LengthGroup("C", "+N", 1.33, 500.0, 0),),
        (AngleGroup("CA", "C", "+N", 2.0, 80.0, 1),),
        "test",
    )
    for conns in ((), (conn,)):
        db = CartBondedDatabase.from_cartres_dict({"ALA": res_a}, conns)
        raw = cattr.unstructure({"ALA": res_a})
        if conns:
            raw = {"residue_params": raw, "connection_params": cattr.unstructure(conns)}
        expected = hashlib.sha256(
            json.dumps(raw, sort_keys=True).encode("utf-8")
        ).hexdigest()
        assert db.database_hash == expected

    # Direct construction, batched update, and sequential updates in either order
    # all produce the identical canonical hash and deduplicate connections.
    @attr.s(auto_attribs=True, frozen=True)
    class _FakeChem:
        atom_types: tuple = ()

        def with_added_residues(self, residue_types, atom_types=()):
            return self

    @attr.s(auto_attribs=True, frozen=True)
    class _FakeScoring:
        cartbonded: CartBondedDatabase
        elec: object = None

    @attr.s(auto_attribs=True, frozen=True)
    class _FakeDB:
        chemical: _FakeChem
        scoring: _FakeScoring

    chem = _FakeChem()
    base_db = _FakeDB(
        chem, _FakeScoring(CartBondedDatabase.from_cartres_dict({"ALA": res_a}))
    )
    direct = CartBondedDatabase.from_cartres_dict(
        {"ALA": res_a, "L1": res_b, "L2": res_c}, (conn,)
    )
    batched = _inject_residue_params(
        base_db,
        (),
        cartbonded_params={"L1": res_b, "L2": res_c},
        connection_params=(conn, conn),
    ).scoring.cartbonded
    seq1 = _inject_residue_params(
        _inject_residue_params(
            base_db, (), cartbonded_params={"L1": res_b}, connection_params=(conn,)
        ),
        (),
        cartbonded_params={"L2": res_c},
        connection_params=(conn,),
    ).scoring.cartbonded
    seq2 = _inject_residue_params(
        _inject_residue_params(base_db, (), cartbonded_params={"L2": res_c}),
        (),
        cartbonded_params={"L1": res_b},
        connection_params=(conn,),
    ).scoring.cartbonded
    assert (
        direct.database_hash
        == batched.database_hash
        == seq1.database_hash
        == seq2.database_hash
    )
    assert batched.connection_params == seq1.connection_params == (conn,)

    # Two attr.evolve parents with different residue records never collide.
    evolved_a = attr.evolve(direct, residue_params={"ALA": res_a})
    evolved_b = attr.evolve(direct, residue_params={"ALA": res_b})
    upd_a = _inject_residue_params(
        _FakeDB(chem, _FakeScoring(evolved_a)), (), cartbonded_params={"L2": res_c}
    ).scoring.cartbonded
    upd_b = _inject_residue_params(
        _FakeDB(chem, _FakeScoring(evolved_b)), (), cartbonded_params={"L2": res_c}
    ).scoring.cartbonded
    assert upd_a.database_hash != upd_b.database_hash


def test_disk_cache_invalidates_same_size_preserved_mtime_by_default(
    tmp_path, monkeypatch
):
    """Same-size replacement preserving mtime must invalidate the disk cache."""
    src_dir = tmp_path / "db"
    sub_dir = src_dir / "sub"
    sub_dir.mkdir(parents=True)
    f_a = src_dir / "a.bin"
    f_b = sub_dir / "b.bin"
    f_a.write_bytes(b"alpha-1")
    f_b.write_bytes(b"beta-1")
    old_ns = 1_700_000_000_000_000_000
    for path in (f_a, f_b):
        os.utime(path, ns=(old_ns, old_ns))

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TMOL_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("TMOL_DISABLE_PARAM_CACHE", raising=False)

    builds = 0

    def build():
        nonlocal builds
        builds += 1
        return {
            "files": sorted(
                (p.relative_to(src_dir).as_posix(), p.read_bytes())
                for p in src_dir.rglob("*")
                if p.is_file()
            ),
            "builds": builds,
        }

    first = load_or_build_snapshot("content-ns", (str(src_dir),), build)
    assert builds == 1
    assert ("sub/b.bin", b"beta-1") in first["files"]

    # Warm hit reuses cached snapshot without rebuilding.
    second = load_or_build_snapshot("content-ns", (str(src_dir),), build)
    assert second == first and builds == 1

    # Same-size replacement preserving old atime/mtime must invalidate by default.
    st_b = f_b.stat()
    f_b.write_bytes(b"beta-2")
    os.utime(f_b, ns=(st_b.st_atime_ns, st_b.st_mtime_ns))
    updated = load_or_build_snapshot("content-ns", (str(src_dir),), build)
    assert builds == 2
    assert ("sub/b.bin", b"beta-2") in updated["files"]
