"""Check both public frontends, including generated constructor signatures."""

from importlib import import_module
from inspect import Parameter, signature
from operator import attrgetter
from typing import get_type_hints

import pytest

from tmol_core import relax
from tmol_core.data import default_directory
from . import assert_public_exports
from .execution import both_backends


def test_default_score_parameters(api, device):
    database = api.ParameterDatabase.get_default()
    assert api.ScoreFunction(device=device).param_db is database
    path = default_directory() / "score_functions" / "beta2016.sfxn"
    score = api.ScoreFunction.from_sfxn_file(path, device=device)
    assert score.param_db is database
    assert score.get_weight(api.ScoreType.fa_ljatr) == 1


@pytest.mark.cross_backend
def test_shared_molecular_calls(pytestconfig):
    def parameters(api, name):
        return [
            (p.name, p.kind, p.default)
            for p in signature(attrgetter(name)(api)).parameters.values()
        ]

    _, torch, _, _, jax, _ = both_backends(pytestconfig.getoption("backend"))
    for name in (
        "beta2016_score_function",
        "score_and_grad",
        "pose_stack_from_file",
        "atom37_slot_map_for_ordering",
        "calculate_fragment_interactions",
        "get_named_torsions",
        "set_named_torsions",
        "pack.PreparedOptHTask",
        "pack.PreparedOptHTask.bind",
        "pack.PreparedOptHTask.snapshot",
        "fast_relax",
    ):
        assert parameters(torch, name) == parameters(jax, name), name

    # Bind portable calls while preserving framework-specific options and
    # historical positional forms for existing callers.
    calls = [
        (
            "pose_stack_from_atom37",
            4,
            (
                "slot_map",
                "res_not_connected",
                "optimize_hydrogens",
                "backprop_compatible_rebuild",
            ),
        ),
        ("prepare_atom37_pose_builder", 2, ("unknown_residues",)),
        (
            "pack_rotamers",
            3,
            ("seed", "anneal_device", "n_anneal_trajectories", "verbose"),
        ),
        (
            "run_cart_min",
            1,
            ("sfxn", "coord_mask", "optimizer_kwargs", "verbose", "cuda_graph"),
        ),
        (
            "run_kin_min",
            1,
            (
                "sfxn",
                "fold_forest",
                "move_map",
                "kin_dtype",
                "movable_blocks",
                "optimizer_kwargs",
                "verbose",
                "cuda_graph",
            ),
        ),
    ]
    for api in (torch, jax):
        for name, positional, keywords in calls:
            signature(getattr(api, name)).bind(
                *([None] * positional), **dict.fromkeys(keywords)
            )
        signature(api.ScoreFunction.render_whole_pose_scoring_module).bind(
            None, None, movable_blocks=None, include_frozen_energy=True
        )
        signature(api.ScoreFunction.render_rotamer_scoring_module).bind(
            None, None, None
        )


@pytest.mark.parametrize(
    "package",
    [
        pytest.param("", id="root"),
        "chemical",
        "database",
        "io",
        "kinematics",
        "ligand",
        "optimization",
        "pack",
        "pose",
        "relax",
        "score",
        "types",
    ],
)
def test_public_package_all_is_explicit_and_resolvable(api, package):
    module = import_module(f"{api.__name__}.{package}" if package else api.__name__)
    assert_public_exports(module)


def test_ligand_all_excludes_vendored_and_internal_helpers(api):
    internal = {"ArgParseFuncs", "Protonate", "main", "print_header"}
    assert internal.isdisjoint(api.ligand.__all__)


def test_ligand_all_contains_user_facing_names(api):
    ligand = api.ligand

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


def test_documented_fragment_interaction_helper_is_public(api):
    assert "calculate_fragment_interactions" in api.__all__


def test_relax_minimizers_are_public(api):
    for name in ("CartesianRelaxMinimizer", "KinematicRelaxMinimizer"):
        assert name in api.relax.__all__ and name in api.__all__
        assert getattr(api, name) is getattr(api.relax, name) is getattr(relax, name)


@pytest.mark.parametrize(
    "constructor, names",
    [
        (
            "chemical.RefinedResidueType",
            ("hydrogens_regenerated", "is_ligand_fragment", "reference_mirrored"),
        ),
        (
            "ligand.NonStandardResidueInfo",
            ("covalently_linked", "protonate", "in_polymer_entity"),
        ),
        ("pack.NaChiRotamerSampler", ("sample_syn",)),
        ("pack.OptHSampler", ("flip_NHQ",)),
        ("ConstraintSet", ("device",)),
        ("PackedBlockTypes", ("device",)),
        ("PoseStack", ("device",)),
    ],
)
def test_generated_options_are_keyword_only(api, backend, constructor, names):
    cls = attrgetter(constructor)(api)
    parameters = signature(cls).parameters
    # attrs uses the converter's input annotation in the public constructor.
    assert not [p.name for p in parameters.values() if p.annotation is Parameter.empty]
    if constructor in (
        "pack.NaChiRotamerSampler",
        "pack.OptHSampler",
        "PackedBlockTypes",
    ):
        assert parameters.keys() <= get_type_hints(cls.__init__).keys()
    if constructor == "pack.NaChiRotamerSampler" and backend.framework == "torch":
        names += ("device",)
    for name in names:
        assert parameters[name].kind is Parameter.KEYWORD_ONLY
    if "device" in parameters:
        assert parameters["device"].default is None


def test_old_positional_sampler_flag_cannot_become_a_budget(api):
    with pytest.raises(TypeError):
        api.pack.OptHSampler(False)
    assert api.pack.OptHSampler(flip_NHQ=False).flip_NHQ is False


def test_database_hash_has_a_clear_constructor_name_and_preserves_read_alias(api):
    CartBondedDatabase = api.database.scoring.CartBondedDatabase
    database = CartBondedDatabase(residue_params={}, database_hash="content-key")
    assert "hash" not in signature(CartBondedDatabase).parameters
    assert database.database_hash == database.hash == "content-key"


def test_model_specific_constructors_are_not_public(api):
    for name in ("pose_stack_from_openfold", "pose_stack_from_rosettafold2"):
        assert not hasattr(api, name)
        assert not hasattr(api.io, name)


def test_dunbrack_factory(api):
    assert isinstance(
        api.pack.default_dunbrack_chi_sampler(), api.pack.DunbrackChiSampler
    )
    sampler = api.pack.create_dunbrack_sampler_from_database(
        api.ParameterDatabase.get_default(), device=None
    )
    assert isinstance(sampler, api.pack.DunbrackChiSampler)
    assert sampler.metadata is not None
