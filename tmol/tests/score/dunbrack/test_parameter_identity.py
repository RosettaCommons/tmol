"""Shared chemical types must not couple independent Dunbrack scoring terms."""

import pytest
import torch

import tmol
from tmol.score import DunbrackEnergyTerm
from tests.scientific.execution import prepare_torch_term
from tests.scientific.score.dunbrack import (
    changed_database,
    fresh_scoring_pose,
    ubiquitin,
)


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
