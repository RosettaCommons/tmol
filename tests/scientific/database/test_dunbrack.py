"""Generate requested D libraries without inferring coverage from table names."""

import attr
import pytest

from tests.scientific.score.dunbrack import (
    mirror_operations,
    sample_missing_backbone,
    with_library,
)
from tmol_core.database.content_hash import is_deeply_immutable
from tmol_core.database.library_records import DunMappingParams


@pytest.fixture
def mirror(default_database):
    return default_database._with_mirrored_libraries


@pytest.fixture
def original_libraries(default_database):
    db = default_database.scoring.dun
    rot, semi = (
        tuple(x for x in libs if not x.rotameric_data.backbone_is_mirrored)
        for libs in (db.rotameric_libraries, db.semi_rotameric_libraries)
    )
    names = {x.table_name for x in (*rot, *semi)}
    return attr.evolve(
        db,
        rotameric_libraries=rot,
        semi_rotameric_libraries=semi,
        dun_lookup=tuple(r for r in db.dun_lookup if r.dun_table_name in names),
    )


def tables(database):
    return {
        x.table_name: x
        for x in (*database.rotameric_libraries, *database.semi_rotameric_libraries)
    }


def lookup(database):
    m = {r.residue_name: r.dun_table_name for r in database.dun_lookup}
    assert len(m) == len(database.dun_lookup), "Competing library mappings"
    return m


def _assert_only_added(before_db, after_db, res):
    before, after, added = tables(before_db), tables(after_db), lookup(after_db)[res]
    assert set(after) - set(before) == {added}
    assert all(after[k] is v for k, v in before.items())
    return after[added]


@pytest.mark.parametrize("requested", [{}, {"ALA": "DALA"}])
def test_no_required_library_is_a_no_op(mirror, original_libraries, requested):
    assert mirror(original_libraries, requested) is original_libraries


def test_generate_only_the_requested_library(mirror, original_libraries):
    res = mirror(original_libraries, {"ARG": "DARG"})
    assert _assert_only_added(
        original_libraries, res, "DARG"
    ).rotameric_data.backbone_is_mirrored
    assert mirror(res, {"ARG": "DARG"}) is res


def test_original_table_name_starting_with_d_does_not_disable_generation(
    mirror, original_libraries
):
    db, old, new = (
        original_libraries,
        lookup(original_libraries)["ARG"],
        "different_original",
    )
    rot = tuple(
        attr.evolve(x, table_name=new) if x.table_name == old else x
        for x in db.rotameric_libraries
    )
    lkp = tuple(
        attr.evolve(r, dun_table_name=new) if r.dun_table_name == old else r
        for r in db.dun_lookup
    )
    renamed = attr.evolve(db, rotameric_libraries=rot, dun_lookup=lkp)
    assert lookup(mirror(renamed, {"ARG": "DARG"}))["DARG"] == "d" + new


def test_incremental_generation_preserves_existing_libraries(
    mirror, original_libraries
):
    first = mirror(original_libraries, {"ARG": "DARG"})
    second = mirror(first, {"ARG": "DARG", "PHE": "DPHE"})
    _assert_only_added(first, second, "DPHE")
    assert "DPHE" not in lookup(first)
    assert is_deeply_immutable(second) == is_deeply_immutable(original_libraries)


def test_explicit_target_mapping_is_authoritative(mirror, original_libraries):
    db = original_libraries
    chosen = lookup(db)["LEU"]
    src = attr.evolve(db, dun_lookup=(*db.dun_lookup, DunMappingParams(chosen, "DARG")))
    res = mirror(src, {"ARG": "DARG", "PHE": "DPHE"})
    assert lookup(res)["DARG"] == chosen
    assert set(tables(res)) - set(tables(src)) == {lookup(res)["DPHE"]}


def test_generated_name_collision_is_explicit(mirror, original_libraries):
    db = original_libraries
    dup = attr.evolve(db.rotameric_libraries[0], table_name="d" + lookup(db)["ARG"])
    src = attr.evolve(db, rotameric_libraries=(*db.rotameric_libraries, dup))
    with pytest.raises(ValueError, match="collision"):
        mirror(src, {"ARG": "DARG"})


def test_missing_source_table_fails_at_generation(mirror, original_libraries):
    db = original_libraries
    src = attr.evolve(
        db, dun_lookup=(*db.dun_lookup, DunMappingParams("absent", "PRIVATE"))
    )
    with pytest.raises(ValueError, match="absent"):
        mirror(src, {"PRIVATE": "DPRIVATE"})


def test_conflicting_target_requests_are_rejected(mirror, original_libraries):
    with pytest.raises(ValueError, match="Conflicting"):
        mirror(original_libraries, {"ARG": "PRIVATE", "PHE": "PRIVATE"})


def test_selective_libraries_preserve_native_sampling(
    original_libraries, default_database, backend, mirror
):
    selective = mirror(original_libraries, {"ARG": "DARG"})

    def sample(db):
        return sample_missing_backbone(
            backend, backend.dunbrack_tables(db), ("ARG", "DARG", "PHE"), [4, 4, 2]
        )

    before = sample(default_database)
    after = sample(with_library(default_database, selective))
    assert len(before) == 4
    for a, b in zip(before, after, strict=True):
        backend.assert_close(a, b)


@pytest.mark.parametrize("semi", [False, True])
@pytest.mark.parametrize("custom_origin", [False, True])
def test_double_reflection_restores_all_library_data(
    default_database, backend, semi, custom_origin
):
    db = default_database.scoring.dun
    orig = (db.semi_rotameric_libraries if semi else db.rotameric_libraries)[
        0
    ].rotameric_data
    xp, ops = mirror_operations(backend)
    if custom_origin:
        st = orig.backbone_dihedral_start
        shift = xp.asarray([1.25, -2.0], dtype=st.dtype, device=st.device)
        orig = attr.evolve(orig, backbone_dihedral_start=st + shift)
    mirrored = ops._mirror_rotameric_data(orig)
    restored = ops._mirror_rotameric_data(mirrored)
    assert (
        mirrored.backbone_is_mirrored is True and restored.backbone_is_mirrored is False
    )
    for f in attr.fields(type(orig)):
        if f.name == "backbone_is_mirrored":
            continue
        actual, expected = getattr(restored, f.name), getattr(orig, f.name)
        if expected is None:
            assert actual is None
        else:
            backend.assert_close(actual, expected)
