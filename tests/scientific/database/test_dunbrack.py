"""Generate requested D libraries without inferring coverage from table names."""

import attr
import pytest

from tmol_core.database.content_hash import is_deeply_immutable
from tmol_core.database.library_records import DunMappingParams
from tests.scientific.score.dunbrack import (
    mirror_operations,
    sample_missing_backbone,
    with_library,
)


@pytest.fixture
def mirror(default_database):
    return default_database._with_mirrored_libraries


@pytest.fixture
def original_libraries(default_database):
    database = default_database.scoring.dun
    rot = tuple(
        lib
        for lib in database.rotameric_libraries
        if not lib.rotameric_data.backbone_is_mirrored
    )
    semi = tuple(
        lib
        for lib in database.semi_rotameric_libraries
        if not lib.rotameric_data.backbone_is_mirrored
    )
    names = {lib.table_name for lib in (*rot, *semi)}
    return attr.evolve(
        database,
        rotameric_libraries=rot,
        semi_rotameric_libraries=semi,
        dun_lookup=tuple(
            row for row in database.dun_lookup if row.dun_table_name in names
        ),
    )


def tables(database):
    return {
        lib.table_name: lib
        for lib in (*database.rotameric_libraries, *database.semi_rotameric_libraries)
    }


def lookup(database):
    mapping = {row.residue_name: row.dun_table_name for row in database.dun_lookup}
    assert len(mapping) == len(database.dun_lookup), "Competing library mappings"
    return mapping


@pytest.mark.parametrize("requested", [{}, {"ALA": "DALA"}])
def test_no_required_library_is_a_no_op(mirror, original_libraries, requested):
    assert mirror(original_libraries, requested) is original_libraries


def test_generate_only_the_requested_library(mirror, original_libraries):
    result = mirror(original_libraries, {"ARG": "DARG"})
    before, after = tables(original_libraries), tables(result)
    assert set(after) - set(before) == {lookup(result)["DARG"]}
    assert all(after[name] is lib for name, lib in before.items())
    assert after[lookup(result)["DARG"]].rotameric_data.backbone_is_mirrored
    assert mirror(result, {"ARG": "DARG"}) is result


def test_original_table_name_starting_with_d_does_not_disable_generation(
    mirror,
    original_libraries,
):
    old_name = lookup(original_libraries)["ARG"]
    renamed = attr.evolve(
        original_libraries,
        rotameric_libraries=tuple(
            (
                attr.evolve(lib, table_name="different_original")
                if lib.table_name == old_name
                else lib
            )
            for lib in original_libraries.rotameric_libraries
        ),
        dun_lookup=tuple(
            (
                attr.evolve(row, dun_table_name="different_original")
                if row.dun_table_name == old_name
                else row
            )
            for row in original_libraries.dun_lookup
        ),
    )
    result = mirror(renamed, {"ARG": "DARG"})
    assert lookup(result)["DARG"] == "ddifferent_original"


def test_incremental_generation_preserves_existing_libraries(
    mirror, original_libraries
):
    first = mirror(original_libraries, {"ARG": "DARG"})
    second = mirror(first, {"ARG": "DARG", "PHE": "DPHE"})
    before, after = tables(first), tables(second)
    assert set(after) - set(before) == {lookup(second)["DPHE"]}
    assert all(after[name] is lib for name, lib in before.items())
    assert "DPHE" not in lookup(first)
    assert is_deeply_immutable(second) == is_deeply_immutable(original_libraries)


def test_explicit_target_mapping_is_authoritative(mirror, original_libraries):
    chosen = lookup(original_libraries)["LEU"]
    source = attr.evolve(
        original_libraries,
        dun_lookup=(*original_libraries.dun_lookup, DunMappingParams(chosen, "DARG")),
    )
    result = mirror(source, {"ARG": "DARG", "PHE": "DPHE"})
    assert lookup(result)["DARG"] == chosen
    assert set(tables(result)) - set(tables(source)) == {lookup(result)["DPHE"]}


def test_generated_name_collision_is_explicit(mirror, original_libraries):
    name = "d" + lookup(original_libraries)["ARG"]
    colliding = attr.evolve(original_libraries.rotameric_libraries[0], table_name=name)
    source = attr.evolve(
        original_libraries,
        rotameric_libraries=(*original_libraries.rotameric_libraries, colliding),
    )
    with pytest.raises(ValueError, match="collision"):
        mirror(source, {"ARG": "DARG"})


def test_missing_source_table_fails_at_generation(mirror, original_libraries):
    source = attr.evolve(
        original_libraries,
        dun_lookup=(
            *original_libraries.dun_lookup,
            DunMappingParams("absent", "PRIVATE"),
        ),
    )
    with pytest.raises(ValueError, match="absent"):
        mirror(source, {"PRIVATE": "DPRIVATE"})


def test_conflicting_target_requests_are_rejected(mirror, original_libraries):
    with pytest.raises(ValueError, match="Conflicting"):
        mirror(original_libraries, {"ARG": "PRIVATE", "PHE": "PRIVATE"})


def test_selective_libraries_preserve_native_sampling(
    original_libraries, default_database, backend, mirror
):
    # Removing unused D tables shifts PHE. Check both library families and DARG.
    selective = mirror(original_libraries, {"ARG": "DARG"})

    def sample(database):
        resolver = backend.dunbrack_tables(database)
        return sample_missing_backbone(
            backend, resolver, ("ARG", "DARG", "PHE"), [4, 4, 2]
        )

    before = sample(default_database)
    after = sample(with_library(default_database, selective))
    assert len(before) == 4
    for first, second in zip(before, after, strict=True):
        backend.assert_close(first, second)


@pytest.mark.parametrize("semi", [False, True])
@pytest.mark.parametrize("custom_origin", [False, True])
def test_double_reflection_restores_all_library_data(
    default_database, backend, semi, custom_origin
):
    db = default_database.scoring.dun
    library = (db.semi_rotameric_libraries if semi else db.rotameric_libraries)[0]
    original = library.rotameric_data
    xp, ops = mirror_operations(backend)
    if custom_origin:
        start = original.backbone_dihedral_start
        original = attr.evolve(
            original,
            backbone_dihedral_start=start
            + xp.asarray([1.25, -2.0], dtype=start.dtype, device=start.device),
        )
    mirrored = ops._mirror_rotameric_data(original)
    restored = ops._mirror_rotameric_data(mirrored)
    assert mirrored.backbone_is_mirrored is True
    assert restored.backbone_is_mirrored is False
    for field in attr.fields(type(original)):
        if field.name == "backbone_is_mirrored":
            continue
        actual, expected = getattr(restored, field.name), getattr(original, field.name)
        if expected is None:
            assert actual is None
        else:
            backend.assert_close(actual, expected)
