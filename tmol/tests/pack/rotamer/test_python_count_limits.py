"""Sampler allocation bounds must be checked before count narrowing."""

import pytest
import torch


@pytest.mark.parametrize("combos", [2**32, 2**31, 2**62, -1])
def test_nucleotide_counts_checked_before_cast_and_row_allocation(
    combos, rna_pdb, default_database, torch_device, monkeypatch
):
    from tmol import PackerPalette, PackerTask
    from tmol.pack import SetPackerTask
    from tmol.pack import NaChiRotamerSampler
    from tmol.tests.pack.rotamer.test_na_chi_sampler import _pose_stack

    pose = _pose_stack(rna_pdb, torch_device)
    sampler = NaChiRotamerSampler.from_database(
        default_database, device=torch_device, chi_sample_level=1
    )
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    concrete = SetPackerTask.from_packer_task(task)
    cache = dict(sampler.annotate_packed_block_types(pose.packed_block_types))
    cache["n_combos"] = torch.full_like(cache["n_combos"], combos)
    monkeypatch.setattr(
        NaChiRotamerSampler, "annotate_packed_block_types", lambda self, pbt: cache
    )

    def premature_allocation(*args, **kwargs):
        raise AssertionError("Invalid counts must fail before rotamer row allocation")

    monkeypatch.setattr(torch, "repeat_interleave", premature_allocation)
    with pytest.raises(ValueError, match="Sampling count"):
        sampler.sample_chi_for_poses(pose, concrete)
