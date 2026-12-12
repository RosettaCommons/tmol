import copy
import torch
import numpy

from tmol.io._canonical_form import CanonicalForm
from tmol.io._canonical_ordering import (
    _default_canonical_ordering,
    _default_packed_block_types,
    _canonical_form_from_pdb,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form


def test_build_pose_stack_from_canonical_form_ubq(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.pdb_info.chain_labels.dtype.type is numpy.object_
    assert pose_stack.pdb_info.residue_labels.dtype.type is numpy.int_
    assert pose_stack.pdb_info.residue_insertion_codes.dtype.type is numpy.object_
    assert pose_stack.pdb_info.atom_occupancy.shape == pose_stack.coords.shape[:2]
    assert pose_stack.pdb_info.atom_b_factor.shape == pose_stack.coords.shape[:2]
    assert pose_stack.pdb_info.atom_occupancy.dtype.type is numpy.float32
    assert pose_stack.pdb_info.atom_b_factor.dtype.type is numpy.float32

    chain_labels_gold = numpy.array([["A"] * 76])
    numpy.testing.assert_array_equal(
        pose_stack.pdb_info.chain_labels, chain_labels_gold
    )
    assert pose_stack.device == torch_device


# def test_build_pose_stack_w_chain_labels(torch_device, ubq_pdb):
#     co = default_canonical_ordering()
#     pbt = default_packed_block_types(torch_device)
#     canonical_form = canonical_form_from_pdb(co, ubq_pdb, torch_device)
#     pose_stack = pose_stack_from_canonical_form(co, pbt, *canonical_form)

#     assert pose_stack.packed_block_types.device == torch_device
#     assert pose_stack.coords.device == torch_device
#     assert pose_stack.block_coord_offset.device == torch_device
#     assert pose_stack.block_coord_offset64.device == torch_device
#     assert pose_stack.inter_residue_connections.device == torch_device
#     assert pose_stack.inter_residue_connections64.device == torch_device
#     assert pose_stack.inter_block_bondsep.device == torch_device
#     assert pose_stack.block_type_ind.device == torch_device
#     assert pose_stack.block_type_ind64.device == torch_device
#     assert pose_stack.device == torch_device
#     assert chain_labels.shape == pose_stack.block_type_ind.shape
#     assert chain_labels.dtype.type is numpy.object_


def test_build_pose_stack_from_canonical_form_pert(torch_device, pertuzumab_pdb):
    co = _default_canonical_ordering()
    canonical_form = _canonical_form_from_pdb(co, pertuzumab_pdb, torch_device)
    pbt = _default_packed_block_types(torch_device)
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device


def test_build_pose_stack_from_canonical_form_pert_w_dslf(torch_device, pertuzumab_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, pertuzumab_pdb, torch_device)

    canonical_form.disulfides = torch.tensor(
        [[0, 22, 87], [0, 213, 435], [0, 133, 193], [0, 235, 309], [0, 359, 415]],
        dtype=torch.int64,
        device=torch_device,
    )

    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device


def test_build_pose_stack_from_canonical_form_1r21(torch_device, pdb_1r21):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, pdb_1r21, torch_device)

    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device


def test_build_pose_stack_w_disconn_segs(
    torch_device, pertuzumab_and_nearby_erbb2_pdb_and_segments
):
    (
        pert_and_erbb2_lines,
        res_not_connected,
    ) = pertuzumab_and_nearby_erbb2_pdb_and_segments

    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, pert_and_erbb2_lines, torch_device)
    canonical_form.res_not_connected = torch.tensor(
        res_not_connected, device=torch_device
    )

    canonical_form.disulfides = torch.tensor(
        [[0, 22, 87], [0, 213, 435], [0, 133, 193], [0, 235, 309], [0, 359, 415]],
        dtype=torch.int64,
        device=torch_device,
    )

    pose_stack = _pose_stack_from_canonical_form(
        co,
        pbt,
        *canonical_form,
        find_additional_disulfides=True,
    )

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device


def test_build_pose_stack_w_disconn_segs_and_insertions(
    torch_device, pertuzumab_and_nearby_erbb2_pdb_and_segments
):
    (
        pert_and_erbb2_lines,
        res_not_connected,
    ) = pertuzumab_and_nearby_erbb2_pdb_and_segments
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, pert_and_erbb2_lines, torch_device)

    def get_add_two_fill_shape(x):
        if len(x.shape) >= 3:
            fill_shape = (x.shape[0], 2, *x.shape[2:])
        else:
            fill_shape = (x.shape[0], 2)
        return fill_shape

    def add_two_res(x, fill_value):
        if isinstance(x, numpy.ndarray):
            fill_shape = get_add_two_fill_shape(x)
            return numpy.concatenate(
                [
                    x[:, :50],
                    numpy.full(fill_shape, fill_value, dtype=x.dtype),
                    x[:, 50:],
                ],
                axis=1,
            )
        else:
            fill_shape = get_add_two_fill_shape(x)
            return torch.cat(
                [
                    x[:, :50],
                    torch.full(fill_shape, fill_value, dtype=x.dtype, device=x.device),
                    x[:, 50:],
                ],
                dim=1,
            )

    canonical_form = CanonicalForm(
        **{
            n: add_two_res(getattr(canonical_form, n), fill)
            for n, fill in [
                ("chain_id", -1),
                ("res_types", -1),
                ("coords", -1),
                ("res_labels", -1),
                ("residue_insertion_codes", ""),
                ("chain_labels", ""),
                ("atom_occupancy", 1.0),
                ("atom_b_factor", 0.0),
            ]
        },
        disulfides=None,
        res_not_connected=None,
    )

    res_not_connected = torch.tensor(res_not_connected, device=torch_device)
    canonical_form.res_not_connected = add_two_res(res_not_connected, False)

    canonical_form.disulfides = torch.tensor(
        [[0, 22, 89], [0, 215, 437], [0, 135, 195], [0, 237, 311], [0, 361, 417]],
        dtype=torch.int64,
        device=torch_device,
    )

    pose_stack, opt_vals = _pose_stack_from_canonical_form(
        co,
        pbt,
        *canonical_form,
        find_additional_disulfides=True,
        return_chain_ind=True,
    )
    chain_ind = opt_vals["chain_ind"]

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device
    assert chain_ind.shape == pose_stack.block_type_ind.shape
    assert chain_ind.device == pose_stack.block_type_ind.device


def test_build_pose_stack_from_canonical_form_ubq_w_atom_mapping(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    pose_stack, opt_vals = _pose_stack_from_canonical_form(
        co, pbt, *canonical_form, return_atom_mapping=True
    )
    cf_map = opt_vals["can_atom_mapping"]
    ps_map = opt_vals["ps_atom_mapping"]
    coords = canonical_form.coords

    cf_atom_coords = torch.full_like(coords, numpy.nan)
    cf_atom_coords[cf_map[:, 0], cf_map[:, 1], cf_map[:, 2]] = pose_stack.coords[
        ps_map[:, 0], ps_map[:, 1]
    ]

    numpy.testing.assert_equal(coords.cpu().numpy(), cf_atom_coords.cpu().numpy())


def test_build_pose_stack_with_masked_residues(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    # now let's "mask out" some residues by setting their res_types to -1
    canonical_form.chain_id[0, ::10] = -1
    canonical_form.res_types[0, ::10] = -1
    canonical_form.coords[0, ::10] = numpy.nan
    canonical_form.res_not_connected = torch.full(
        (1, 76, 2), False, device=torch_device
    )
    canonical_form.res_not_connected[0, 1::10, 0] = True
    canonical_form.res_not_connected[0, 9::10, 1] = True
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    assert pose_stack.packed_block_types.device == torch_device
    assert pose_stack.coords.device == torch_device
    assert pose_stack.block_coord_offset.device == torch_device
    assert pose_stack.block_coord_offset64.device == torch_device
    assert pose_stack.inter_residue_connections.device == torch_device
    assert pose_stack.inter_residue_connections64.device == torch_device
    assert pose_stack.inter_block_bondsep.device == torch_device
    assert pose_stack.block_type_ind.device == torch_device
    assert pose_stack.block_type_ind64.device == torch_device
    assert pose_stack.device == torch_device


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
