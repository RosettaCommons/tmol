"""Torch-only packages and canonical import paths."""

from importlib import import_module

import pytest

from tests.scientific import assert_public_exports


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
