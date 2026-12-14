import importlib

import pytest

PUBLIC_PACKAGES = (
    "tmol",
    "tmol.chemical",
    "tmol.database",
    "tmol.dock",
    "tmol.io",
    "tmol.kinematics",
    "tmol.ligand",
    "tmol.numeric",
    "tmol.ops",
    "tmol.optimization",
    "tmol.pack",
    "tmol.pack.rotamer",
    "tmol.pack.rotamer.dunbrack",
    "tmol.pose",
    "tmol.relax",
    "tmol.score",
    "tmol.score.constraint",
    "tmol.score.gridscore",
    "tmol.score.na_torsion",
    "tmol.score.terms",
    "tmol.types",
    "tmol.utility",
)


@pytest.mark.parametrize("module_name", PUBLIC_PACKAGES)
def test_public_package_all_is_explicit_and_resolvable(module_name):
    module = importlib.import_module(module_name)

    exported = module.__all__
    assert isinstance(exported, list)
    assert len(exported) == len(set(exported))
    assert all(not name.startswith("_") for name in exported)
    assert all(hasattr(module, name) for name in exported)


def test_legacy_imports_preserve_module_identity():
    # Two old paths share one implementation. Introspection must keep
    # identifying that module even after importing both aliases.
    module = importlib.import_module("tmol_core.pose.builder")
    for name in ("tmol.pose._connections", "tmol.pose._pose_stack_builder"):
        assert importlib.import_module(name) is module
        assert module.__spec__.name == module.__name__ == "tmol_core.pose.builder"


def test_ligand_all_excludes_vendored_and_internal_helpers():
    from tmol import ligand

    assert "ArgParseFuncs" not in ligand.__all__
    assert "Protonate" not in ligand.__all__
    assert "main" not in ligand.__all__
    assert "print_header" not in ligand.__all__


def test_ligand_all_contains_user_facing_names():
    from tmol import ligand

    expected = {
        # errors, return types and format constant users need to name
        "LigandPreparationError",
        "NonStandardResidueInfo",
        "TMOL_FORMAT_VERSION",
        # SMILES helpers paired with the public pose-level ones
        "smiles_from_block_type",
        "smiles_from_pose_stack",
        "ligand_smiles_from_atom_array",
        "nonstandard_residue_info_from_mol2",
        "nonstandard_residue_info_from_smiles_via_mol2",
    }
    assert expected <= set(ligand.__all__)
    for name in expected:
        assert getattr(ligand, name) is not None
    assert "LigandPreparation" not in ligand.__all__


def test_documented_fragment_interaction_helper_is_public():
    import tmol

    # tutorial_api_usage.csv makes it a top-level API name.
    assert "calculate_fragment_interactions" in tmol.__all__


def test_relax_minimizers_are_public():
    import tmol
    from tmol import relax
    from tmol.relax._fast_relax import (
        CartesianRelaxMinimizer,
        KinematicRelaxMinimizer,
    )

    names = {"CartesianRelaxMinimizer", "KinematicRelaxMinimizer"}
    assert names <= set(relax.__all__)
    assert names <= set(tmol.__all__)
    assert relax.CartesianRelaxMinimizer is CartesianRelaxMinimizer
    assert relax.KinematicRelaxMinimizer is KinematicRelaxMinimizer
    assert tmol.CartesianRelaxMinimizer is CartesianRelaxMinimizer
    assert tmol.KinematicRelaxMinimizer is KinematicRelaxMinimizer
