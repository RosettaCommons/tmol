"""Torch-only packages and canonical import paths."""

from importlib import import_module
from inspect import Parameter, signature
from typing import get_type_hints
import subprocess
import sys
import textwrap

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


def test_score_helpers_keep_their_public_annotations():
    """Include the methods inherited by dynamically registered terms."""
    from tmol import score
    from tmol.pack import RotamerSet
    from tmol_core.scoring.channels import TERM_CLASSES

    hints = get_type_hints(score.ScoreFunction.render_rotamer_scoring_module)
    assert hints["rotamer_set"] is RotamerSet

    def check(helper):
        sig = signature(helper)
        assert sig.return_annotation is not sig.empty, helper
        for param in sig.parameters.values():
            if param.name != "self" and param.kind != Parameter.VAR_POSITIONAL:
                assert param.annotation is not Parameter.empty, (helper, param.name)

    for name in TERM_CLASSES.values():
        term = getattr(score, name)
        check(term.setup_block_type)
        check(term.setup_packed_block_types)
        check(term.get_pose_score_term_function)
        check(term.get_rotamer_score_term_function)
        check(term.get_score_term_attributes)
        check(term.get_rotamer_score_term_attributes)

    check(score.constrain_all_ca)
    check(score.constrain_closest_interchain_ca_pair)
    check(score.ConstraintEnergyTerm.harmonic)
    check(score.ConstraintEnergyTerm.get_torsion_angle_test)
    check(score.HBondEnergyTerm.pose_score_hbond)
    check(score.HBondEnergyTerm.rotamer_score_hbond)
    check(score.HBondEnergyTerm.iter_packing_rotamer_scores)
    check(score.LKBallEnergyTerm.pose_score_lk_ball)
    check(score.LKBallEnergyTerm.rotamer_score_lk_ball)
    check(score.GenBondedEnergyTerm.find_torsion_subgraphs)
    check(score.GenBondedEnergyTerm.find_improper_subgraphs)


def test_failed_backend_switch_preserves_default(monkeypatch):
    """Start before the first successful PyTorch import in this process."""
    monkeypatch.setenv("TMOL_BACKEND", "jax")
    code = textwrap.dedent("""
        import sys
        import pytest
        import tmol

        # A PyPI 1.1.0 wheel can coexist with a newer JAX frontend.
        with pytest.MonkeyPatch.context() as patch:
            patch.delattr(tmol, "_torch_backend_view")
            with pytest.raises(ImportError, match="same checkout"):
                tmol.set_backend("torch")
            assert tmol.active_backend() == "jax"

        sys.modules["tmol._load_ext"] = None
        for _ in range(2):
            with pytest.raises(ModuleNotFoundError) as error:
                tmol.set_backend("torch")
            assert error.value.name == "tmol._load_ext"
            assert tmol.active_backend() == "jax"

        del sys.modules["tmol._load_ext"]
        assert tmol.set_backend("torch") == "jax"
        sys.modules["jax"] = None
        with pytest.raises(ModuleNotFoundError) as error:
            tmol.set_backend("jax")
        assert error.value.name == "jax"
        assert tmol.active_backend() == "torch"
        assert tmol.CanonicalOrdering is tmol.get_backend("torch").CanonicalOrdering
        assert "atomworks" not in sys.modules
    """)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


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


def test_lazy_database_exports(monkeypatch):
    database = import_module("tmol.database")
    monkeypatch.delitem(vars(database), "ChemicalDatabase", raising=False)
    assert "ChemicalDatabase" in dir(database)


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


@pytest.mark.parametrize(
    "package,names",
    [
        (
            "tmol",
            "EnergyTensorPlan EnergyTensorStore BoundEnergyTensors "
            "ScoringTensorParameters build_context_from_atom_array",
        ),
        ("tmol.database", "ChemicalDatabase ParameterDatabase ScoringDatabase"),
        ("tmol.score", "ScoreType EnergyTerm calculate_fragment_interactions"),
        (
            "tmol.pack",
            "PackerTask SetPackerTask PackerPalette pack_rotamers "
            "mutate_residue mutate_to_sequence",
        ),
        (
            "tmol.io",
            "pose_stack_from_file atom_array_from_file pose_stack_from_atom_array",
        ),
        ("tmol.kinematics", "MoveMap FoldForest"),
    ],
)
def test_discoverable_exports(package, names):
    module = import_module(package)
    for name in names.split():
        assert name in module.__all__
        assert getattr(module, name) is not None


@pytest.mark.parametrize(
    "package,names",
    [
        (
            "pose",
            "atom_label get_named_torsions get_polymer_type_mask metal_blocks "
            "residue_label",
        ),
        ("kinematics", "set_named_torsions"),
        ("relax", "RelaxMinimizer"),
        (
            "io",
            "atom37_slot_map_for_ordering atomworks_from_pose_stack "
            "pose_stack_from_atom37 pose_stack_from_atom37_and_topology "
            "pose_stack_from_canonical_aa_atom37 prepare_atom37_pose_builder",
        ),
    ],
)
def test_root_workflow_exports(package, names):
    import tmol

    module = import_module(f"tmol.{package}")
    for name in names.split():
        assert name in tmol.__all__ and name in module.__all__
        assert getattr(tmol, name) is getattr(module, name)


@pytest.mark.parametrize("name", ["BoundEnergyTensors", "TensorModule"])
def test_tensor_constructor_annotations(name):
    constructor = getattr(import_module("tmol.score"), name)
    for parameter in signature(constructor).parameters.values():
        assert parameter.annotation is not Parameter.empty, parameter.name
