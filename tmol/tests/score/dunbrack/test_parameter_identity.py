"""Shared chemical types must not couple independent Dunbrack scoring terms."""

import attr
import pytest
import torch

import tmol
from tmol.score import DunbrackEnergyTerm
from tests.scientific.execution import prepare_torch_term
from tests.scientific.score.dunbrack import (
    changed_database,
    fresh_scoring_pose,
    ubiquitin,
    with_library,
)
from . import evaluate


@pytest.fixture
def pose(ubq_pdb, torch_device):
    return fresh_scoring_pose(ubiquitin(tmol, ubq_pdb, torch_device, 8))


def test_packed_setup_refreshes_shared_block_annotations(
    pose, default_database, torch_device
):
    first = DunbrackEnergyTerm(default_database, device=torch_device)
    prepare_torch_term(first, pose)
    second = DunbrackEnergyTerm(
        changed_database(default_database, "remove"), device=torch_device
    )
    second.setup_packed_block_types(pose.packed_block_types)
    for bt in pose.packed_block_types.active_block_types:
        if bt.base_name == "ILE":
            assert bt.dunbrack_attrs.rotamer_table_set == -1


def test_scoring_setup_does_not_read_per_residue_device_scalars(
    pose, default_database, torch_device, monkeypatch
):
    term = DunbrackEnergyTerm(default_database, device=torch_device)

    def scalar_read(*args, **kwargs):
        raise AssertionError("Scoring setup must use its host metadata")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", scalar_read)
        prepare_torch_term(term, pose)


def test_rendered_scorer_survives_parameter_owner_expiry(
    pose, default_database, torch_device
):
    import gc
    import weakref

    database = changed_database(default_database, "remap")
    term = DunbrackEnergyTerm(database, device=torch_device)
    prepare_torch_term(term, pose)
    module = term.render_whole_pose_scoring_module(pose)
    expected = evaluate(module, pose, normalize=False)
    owner_ref = weakref.ref(database.scoring.dun)
    resolver_ref = weakref.ref(term.global_params)
    del term, database
    gc.collect()
    assert owner_ref() is None
    assert resolver_ref() is None
    for actual, wanted in zip(evaluate(module, pose, normalize=False), expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_duplicate_lookup_names_are_rejected(default_database, torch_device):
    dun = default_database.scoring.dun
    duplicate = attr.evolve(dun, dun_lookup=(*dun.dun_lookup, dun.dun_lookup[0]))
    database = with_library(default_database, duplicate)
    with pytest.raises(ValueError, match="lookup names must be unique"):
        DunbrackEnergyTerm(database, device=torch_device)
