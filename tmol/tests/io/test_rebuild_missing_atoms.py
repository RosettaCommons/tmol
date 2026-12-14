"""Tests for public tmol.io.rebuild_missing_atoms, PoseBuildContext, and add_conjugated_group_sampler."""

from __future__ import annotations


import numpy as np
import pytest
import torch

from tmol import (
    PackedBlockTypes,
    PackerPalette,
    PackerTask,
    ParameterDatabase,
    PoseStackBuilder,
    pose_stack_from_file,
)
from tmol.chemical import ResidueTypeSet
from tmol.io import (
    PoseBuildContext,
    build_context_from_atom_array,
    rebuild_missing_atoms,
)
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    add_conjugated_group_sampler,
)
from tmol.tests.data import data_path


def test_pose_build_context_and_conjugated_sampler_public_exports(torch_device):
    pose = pose_stack_from_file(
        data_path("pdb/1ubq.pdb"),
        residue_start=0,
        residue_end=8,
        optimize_hydrogens=False,
        device=torch_device,
    )
    from tmol import atom_array_from_pose_stack

    arr = atom_array_from_pose_stack(pose)
    ctx = build_context_from_atom_array(arr, device=torch_device)
    assert isinstance(ctx, PoseBuildContext)

    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    add_conjugated_group_sampler(task)


def test_rebuild_missing_atoms_preserves_heavy_and_rebuilds_terminal_and_hydrogens(
    torch_device,
):
    pose = pose_stack_from_file(
        data_path("pdb/1ubq.pdb"),
        residue_start=70,
        residue_end=76,
        optimize_hydrogens=False,
        device=torch_device,
    )
    pbt = pose.packed_block_types
    types = pose.block_type_ind64
    _, block_real = pose.expand_coords()
    block_h = pbt.atom_is_hydrogen[types].bool() & block_real

    # Also mask C-terminal OXT heavy leaf atom for reconstruction alongside hydrogens
    last_bt = pbt.active_block_types[int(types[0, -1])]
    oxt_idx = last_bt.atom_to_idx["OXT"]
    rebuild_mask = block_h.clone()
    rebuild_mask[0, -1, oxt_idx] = True

    packed_rebuild = torch.zeros_like(pose.real_atoms)
    packed_rebuild[pose.real_atoms] = rebuild_mask[block_real]
    live_heavy_mask = pose.real_atoms & ~packed_rebuild

    shift = torch.tensor([3.25, -1.75, 4.5], device=torch_device)
    poisoned = torch.full_like(pose.coords, 999.0)
    poisoned[live_heavy_mask] = pose.coords[live_heavy_mask] + shift
    working = pose.replace(coords=poisoned)

    rebuilt = rebuild_missing_atoms(working, rebuild_mask)
    assert bool(torch.isfinite(rebuilt.coords[rebuilt.real_atoms]).all())
    torch.testing.assert_close(
        rebuilt.coords[live_heavy_mask],
        pose.coords[live_heavy_mask] + shift,
        rtol=0,
        atol=0,
    )
    assert not torch.allclose(
        rebuilt.coords[packed_rebuild],
        torch.full_like(rebuilt.coords[packed_rebuild], 999.0),
    )

    # Autograd flows cleanly back to unmasked heavy coordinates
    live_coords = poisoned.detach().clone().requires_grad_()
    rebuilt_live = rebuild_missing_atoms(pose.replace(coords=live_coords), rebuild_mask)
    (grad,) = torch.autograd.grad(rebuilt_live.coords.sum(), live_coords)
    expected = live_heavy_mask[..., None].expand_as(grad).to(grad.dtype)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)

    # Unmasked nonfinite heavy coordinates must raise ValueError
    bad = poisoned.clone()
    bad[live_heavy_mask] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        rebuild_missing_atoms(pose.replace(coords=bad), rebuild_mask)


def test_rebuild_missing_atoms_small_component_water(torch_device):
    db = ParameterDatabase.get_default()
    water = next(r for r in db.chemical.residues if r.name == "HOH")
    bt = ResidueTypeSet._refine(water)
    rts = ResidueTypeSet.from_restype_list(db.chemical, [bt])
    pbt = PackedBlockTypes.from_restype_list(
        db.chemical, rts, [bt], device=torch_device
    )
    ideal = torch.tensor(
        np.asarray([bt.ideal_coords[bt.icoors_index[a.name]] for a in bt.atoms]),
        dtype=torch.float32,
        device=torch_device,
    )[None]
    pose = PoseStackBuilder.from_block_type_names(pbt, [[bt.name]], [[1]])
    pose.coords = ideal
    h_mask = pbt.atom_is_hydrogen[0].bool()[None]

    def rebuild(shift, poison):
        coords = pose.coords + shift
        coords[h_mask] = poison
        return rebuild_missing_atoms(pose.replace(coords=coords), h_mask).coords

    first = rebuild(0, 1234.0)
    assert bool(torch.isfinite(first).all())
    disp = torch.tensor([6.0, -2.5, 1.25], device=torch_device)
    torch.testing.assert_close(
        rebuild(disp, -777.0), first + disp, rtol=1e-5, atol=2e-5
    )


def test_rebuild_empty_mask_preserves_gradients_and_independent_storage():
    pose = pose_stack_from_file(
        data_path("pdb/1ubq.pdb"),
        residue_end=3,
        optimize_hydrogens=False,
        device=torch.device("cpu"),
    )
    pose.coords = pose.coords.double().requires_grad_(True)
    offsets = pose.block_coord_offset64
    out = rebuild_missing_atoms(pose, torch.zeros_like(pose.real_atoms))
    assert out.block_coord_offset64 is offsets
    assert out.coords.data_ptr() != pose.coords.data_ptr()
    torch.testing.assert_close(out.coords, pose.coords, rtol=0, atol=0)
    (grad,) = torch.autograd.grad(out.coords.sum(), pose.coords)
    torch.testing.assert_close(grad, torch.ones_like(grad), rtol=0, atol=0)


def test_public_context_does_not_install_private_module_redirects():
    from importlib.util import find_spec
    from tmol_core.io.build_context import PoseBuildContext as CoreContext

    assert PoseBuildContext is CoreContext
    assert find_spec("tmol.io._build_context") is None
    assert find_spec("tmol.io.details._build_missing_context") is None
    assert find_spec("tmol.pack.rotamer._conjugated_groups") is None
