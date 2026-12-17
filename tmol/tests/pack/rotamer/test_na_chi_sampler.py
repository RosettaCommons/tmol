"""Torch-specific device placement of nucleic acid rotamer tables."""

import torch

from tmol.io._canonical_ordering import _default_packed_block_types
from tmol.pack import NaChiRotamerSampler
from tmol_core.scoring.na_torsion import BASE_FOR_NAME3


def test_na_sampler_builds_for_nucleotides_only(default_database, torch_device):
    sampler = NaChiRotamerSampler.from_database(
        default_database, device=torch.device(torch_device.type)
    )
    assert sampler.device == torch_device
    assert sampler.params.chi_means.device == torch_device
    pbt = _default_packed_block_types(torch_device)
    for bt in pbt.active_block_types:
        assert sampler.defines_rotamers_for_residue_type(bt) == (
            bt.name3 in BASE_FOR_NAME3
        ), bt.name
