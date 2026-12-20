"""Torch-only packages and historical import paths."""

from importlib import import_module
from inspect import Parameter, signature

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
    from tmol_core.scoring.channels import TERM_CLASSES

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


def test_legacy_imports_preserve_module_identity():
    # Two old paths share one implementation. Introspection must keep
    # identifying that module even after importing both aliases.
    module = import_module("tmol_core.pose.builder")
    for name in ("tmol.pose._connections", "tmol.pose._pose_stack_builder"):
        assert import_module(name) is module
        assert module.__spec__.name == module.__name__ == "tmol_core.pose.builder"
