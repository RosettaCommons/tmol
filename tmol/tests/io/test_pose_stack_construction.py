import copy
import torch

from tmol.io._canonical_ordering import (
    _default_canonical_ordering,
    _default_packed_block_types,
    _canonical_form_from_pdb,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form


def _ubq_pose_with_atom_mapping(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    pose_stack, opt_vals = _pose_stack_from_canonical_form(
        co, pbt, *canonical_form, return_atom_mapping=True
    )
    return (
        pose_stack,
        canonical_form.coords,
        opt_vals["can_atom_mapping"],
        opt_vals["ps_atom_mapping"],
    )


def test_restore_canonical_input_coords_skips_rebuilt_sidechains(torch_device, ubq_pdb):
    """Only the backbone of a repacked residue is restored from the input.

    The packer rebuilds every atom downstream of chi1's third atom, including
    ones that were observed. Restoring the observed ones would splice input
    atoms onto the rotamer that the packer chose.
    """
    from tmol.io._pose_stack_from_biotite import _restore_canonical_input_coords
    from tmol.pack import FixedAAChiSampler, create_dunbrack_sampler_from_database
    from tmol.database import ParameterDatabase
    from tmol.pack._build_missing_sidechains import _atoms_placed_by_samplers

    pose_stack, canonical_coords, can_map, ps_map = _ubq_pose_with_atom_mapping(
        torch_device, ubq_pdb
    )
    samplers = (
        create_dunbrack_sampler_from_database(
            ParameterDatabase.get_default(), device=torch_device
        ),
        FixedAAChiSampler(),
    )
    pbt = pose_stack.packed_block_types

    # a residue with a real sidechain (not GLY/ALA) to be "repacked"
    res = next(
        i
        for i in range(pose_stack.max_n_blocks)
        if pbt.active_block_types[int(pose_stack.block_type_ind[0, i])].base_name
        == "GLN"
    )
    bt = pbt.active_block_types[int(pose_stack.block_type_ind[0, res])]
    placed = _atoms_placed_by_samplers(bt, samplers)
    assert placed[bt.atom_to_idx["CB"]] and placed[bt.atom_to_idx["OE1"]]
    assert not placed[bt.atom_to_idx["CA"]] and not placed[bt.atom_to_idx["C"]]

    # What the packer hands back: backbone from the input (to rounding) and a
    # sidechain that is a different rotamer from the observed one.
    offset = int(pose_stack.block_coord_offset[0, res])
    packed = pose_stack.coords.clone()
    for a in range(bt.n_atoms):
        packed[0, offset + a] += 0.75 if placed[a] else 1e-3
    packed_pose = copy.copy(pose_stack)
    packed_pose.coords = packed

    repacked = torch.zeros(
        pose_stack.block_type_ind.shape, dtype=torch.bool, device=torch_device
    )
    repacked[0, res] = True
    restored = _restore_canonical_input_coords(
        packed_pose, canonical_coords, can_map, ps_map, repacked, samplers
    )

    for a in range(bt.n_atoms):
        if bt.atoms[a].name.startswith("H") and not _atom_observed(
            can_map, ps_map, res, offset + a
        ):
            continue
        in_input = pose_stack.coords[0, offset + a]
        got = restored.coords[0, offset + a]
        if placed[a]:
            # untouched: still the packer's rotamer, not the input
            assert torch.equal(got, packed[0, offset + a]), bt.atoms[a].name
        else:
            assert torch.equal(got, in_input), bt.atoms[a].name

    # every other residue is restored in full, as before
    other = torch.ones_like(pose_stack.real_atoms[0])
    other[offset : offset + bt.n_atoms] = False
    other &= pose_stack.real_atoms[0]
    assert torch.equal(restored.coords[0][other], pose_stack.coords[0][other])


def _atom_observed(can_map, ps_map, res, pose_atom):
    rows = (can_map[:, 1] == res) & (ps_map[:, 1] == pose_atom)
    return bool(rows.any())


def test_restore_canonical_input_coords_unchanged_without_repacked_blocks(
    torch_device, ubq_pdb
):
    from tmol.io._pose_stack_from_biotite import _restore_canonical_input_coords

    pose_stack, canonical_coords, can_map, ps_map = _ubq_pose_with_atom_mapping(
        torch_device, ubq_pdb
    )
    perturbed = copy.copy(pose_stack)
    perturbed.coords = pose_stack.coords + 0.5
    for repacked in (
        None,
        torch.zeros_like(pose_stack.block_type_ind, dtype=torch.bool),
    ):
        restored = _restore_canonical_input_coords(
            perturbed, canonical_coords, can_map, ps_map, repacked
        )
        assert torch.equal(
            restored.coords[0][ps_map[:, 1]], pose_stack.coords[0][ps_map[:, 1]]
        )
