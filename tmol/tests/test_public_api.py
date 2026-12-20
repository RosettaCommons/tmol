"""Torch-only packages and canonical import paths."""

from importlib import import_module

import pytest

from tests.scientific import assert_public_exports


def test_score_helpers_accept_an_explicit_instance(
    default_database, default_restype_set
):
    from tmol.score import CartBondedEnergyTerm, DunbrackEnergyTerm

    term = CartBondedEnergyTerm(default_database, device="cpu")
    assert type(term).get_atom_unique_id_name(term, "ALA", "CA") == "UNIQUE_ID:ALA:CA"
    assert type(term).get_atom_wildcard_id_name(term, "CA") == "WILDCARD_ID:CA"
    assert type(term).get_atom_cross_id_name(term, "CA") == "CROSS_ID:CA"

    dunbrack = DunbrackEnergyTerm(default_database, device="cpu")
    block = default_restype_set.residue_types[0]
    assert DunbrackEnergyTerm.get_torsion(dunbrack, "missing", block) is None


@pytest.mark.parametrize(
    "module_name",
    [
        "tmol.dock",
        "tmol.numeric",
        "tmol.ops",
        "tmol.pack.rotamer",
        "tmol.pack.rotamer.dunbrack",
        "tmol.score.constraint",
        "tmol.score.gridscore",
        "tmol.score.na_torsion",
        "tmol.score.terms",
        "tmol.utility",
    ],
)
def test_public_package_all_is_explicit_and_resolvable(module_name):
    assert_public_exports(import_module(module_name))


def test_chemical_schema_import_preserves_type_identity():
    from tmol.database import chemical
    import tmol_core.chemical as schema

    assert chemical is not schema
    assert_public_exports(chemical)
    assert {"RawResidueType", "GEOMETRY_SITE_COUNT"} <= set(chemical.__all__)
    assert all(
        getattr(chemical, name) is getattr(schema, name) for name in chemical.__all__
    )


def test_pose_builder_uses_its_canonical_module():
    from tmol import PoseStackBuilder
    from tmol_core.pose import builder

    assert PoseStackBuilder is builder.PoseStackBuilder
    for name in (
        "tmol.pose._connections",
        "tmol.pose._pose_stack_builder",
        "tmol.io._build_context",
        "tmol.io.details._build_missing_context",
        "tmol.pack.rotamer._conjugated_groups",
    ):
        with pytest.raises(ModuleNotFoundError):
            import_module(name)
