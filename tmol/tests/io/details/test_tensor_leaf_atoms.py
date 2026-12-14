"""Live leaf, hydrogen, and metal-virtual placement must match native builders."""

from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest
import torch

from tmol import (
    beta2016_score_function,
    pose_stack_from_atom_array,
    pose_stack_from_file,
)
from tmol_core.chemical import _metal_table
from tmol.io import build_context_from_atom_array
from tmol.io.details._missing_atoms import _build_missing_leaf_atoms
from tmol.io.details._canonical_details import (
    _declared_assignment,
    _place_site_virtuals,
)
from tmol.io.details._tensor_leaf_atoms import (
    _TensorLeafPlan,
    _free_ion_frames,
    _place_free_ions,
)
from tmol.score import EnergyTensorPlan


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_tensor_leaf_placement(request, fixture, torch_device):
    pose = pose_stack_from_file(
        request.getfixturevalue(fixture),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pbt = pose.packed_block_types
    types = pose.block_type_ind64
    atom = torch.arange(pbt.max_n_atoms, device=pose.device)
    real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types][..., None])
    missing = pbt.atom_is_hydrogen[types].bool() & real
    if fixture == "rna_pdb":
        residue = pbt.active_block_types[int(types[0, 1])]
        missing[0, 1, residue.atom_to_idx["OP1"]] = True
    source = torch.where(~missing[real])[0].flip(0)
    plan = _TensorLeafPlan.from_pose(pose, source)
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source] + displacement * torch.sin(
            pose.coords[0, source]
        )
        packed = torch.full_like(pose.coords, float("nan"))
        packed[0, source] = heavy
        block = packed.new_zeros((*real.shape, 3))
        block[real] = packed[pose.real_atoms]
        expected = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        actual = plan(heavy)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[0, source], heavy, rtol=0, atol=0)
    with pytest.raises(ValueError, match="mapping"):
        _TensorLeafPlan.from_pose(pose, source.repeat(2))
    with pytest.raises(ValueError, match="layout"):
        plan(heavy[:-1])


@pytest.mark.parametrize(
    "name", ["MG_octahedral", "CU_square_planar", "CU_trigonal_bipyramidal"]
)
@pytest.mark.parametrize("n_donors", [0, 1, 3])
def test_free_ion_frames_match_native(
    default_restype_set, torch_device, name, n_donors
):
    metal = next(bt for bt in default_restype_set.residue_types if bt.name == name)
    donor = next(bt for bt in default_restype_set.residue_types if bt.name == "ALA")
    site = metal.metal_sites[0]
    count = metal.n_atoms + n_donors * donor.n_atoms
    block_count = 1 + n_donors
    types = torch.tensor([[0] + [1] * n_donors], device=torch_device)
    offsets = [0] + [metal.n_atoms + i * donor.n_atoms for i in range(n_donors)]
    connections = torch.full(
        (1, block_count, len(metal.connections), 2), -1, device=torch_device
    )
    for i in range(n_donors):
        connections[0, 0, metal.connection_to_cidx[site.site_connections[i]]] = (
            torch.tensor([i + 1, 0], device=torch_device)
        )
    pose = SimpleNamespace(
        packed_block_types=SimpleNamespace(active_block_types=[metal, donor]),
        block_type_ind64=types,
        block_coord_offset=torch.tensor([offsets], device=torch_device),
        inter_residue_connections=connections,
        real_atoms=torch.ones((1, count), dtype=torch.bool, device=torch_device),
        device=torch_device,
    )
    frames, virtual = _free_ion_frames(pose)
    assert int(virtual.sum()) == len(site.site_virts)
    verts = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    donor_atom = donor.atom_to_idx[donor.connections[0].atom]
    filled = tuple((i, i + 1, donor_atom) for i in range(n_donors))
    initial = (
        torch.arange(count * 3, device=torch_device, dtype=torch.float32)
        .reshape(1, count, 3)
        .sin()
        * 4
    )
    for displacement in (0.0, 0.031, -0.017):
        coords = initial + displacement * initial.sin()
        actual = coords.clone()
        actual[virtual] = float("nan")
        _place_free_ions(actual, frames)
        block = coords.new_zeros((1, block_count, max(metal.n_atoms, donor.n_atoms), 3))
        for i, bt in enumerate([metal] + [donor] * n_donors):
            block[0, i, : bt.n_atoms] = coords[0, offsets[i] : offsets[i] + bt.n_atoms]
        xyz = block[0].cpu().numpy()
        assignment = _declared_assignment(
            0,
            dict(element="test", oxidation_state=2),
            site.geometry,
            filled,
            xyz[0, metal.atom_to_idx[site.metal_atom]],
            xyz,
            verts,
        )
        missing = torch.zeros(block.shape[:-1], dtype=torch.bool, device=torch_device)
        missing[0, 0, [metal.atom_to_idx[v] for v in site.site_virts]] = True
        block, _ = _place_site_virtuals(
            pose.packed_block_types, types, block, missing, [((0, 0), assignment)]
        )
        torch.testing.assert_close(
            actual[0, : metal.n_atoms], block[0, 0, : metal.n_atoms], rtol=0, atol=0
        )
        torch.testing.assert_close(actual[~virtual], coords[~virtual], rtol=0, atol=0)


def test_tensor_leaf_plan_lone_heavy_hydrogen_and_rebuilt_leaf_metal_donor(
    torch_device,
):
    specs = [
        ([0.000, 0.000, 0.000], "A", 1, "ALA", "N", "N", 1, False),
        ([1.458, 0.000, 0.000], "A", 1, "ALA", "CA", "C", 0, False),
        ([2.009, 1.420, 0.000], "A", 1, "ALA", "C", "C", 0, False),
        ([1.251, 2.390, 0.000], "A", 1, "ALA", "O", "O", 0, False),
        ([3.250, 1.550, 0.000], "A", 1, "ALA", "OXT", "O", -1, False),
        ([1.986, -0.766, -1.216], "A", 1, "ALA", "CB", "C", 0, False),
        ([-0.500, -0.800, 0.350], "A", 1, "ALA", "H1", "H", 0, False),
        ([-0.500, 0.800, 0.350], "A", 1, "ALA", "H2", "H", 0, False),
        ([-0.300, 0.000, -0.950], "A", 1, "ALA", "H3", "H", 0, False),
        ([1.810, -0.510, 0.890], "A", 1, "ALA", "HA", "H", 0, False),
        ([3.070, -0.766, -1.216], "A", 1, "ALA", "HB1", "H", 0, False),
        ([1.620, -1.790, -1.216], "A", 1, "ALA", "HB2", "H", 0, False),
        ([1.620, -0.260, -2.110], "A", 1, "ALA", "HB3", "H", 0, False),
        ([4.950, 2.450, 0.250], "B", 2, "ZN", "ZN", "Zn", 2, True),
        ([6.550, 3.250, 0.550], "C", 3, "OH", "O", "O", -1, True),
        ([7.250, 2.650, 0.850], "C", 3, "OH", "HO", "H", 0, True),
    ]
    arr = struc.AtomArray(len(specs))
    arr.coord = np.array([s[0] for s in specs], dtype=np.float32)
    arr.chain_id = np.array([s[1] for s in specs])
    arr.res_id = np.array([s[2] for s in specs], dtype=int)
    arr.res_name = np.array([s[3] for s in specs])
    arr.atom_name = np.array([s[4] for s in specs])
    arr.element = np.array([s[5] for s in specs])
    arr.hetero = np.array([s[7] for s in specs], dtype=bool)
    arr.set_annotation("charge", np.array([s[6] for s in specs], dtype=int))
    bonds = struc.BondList(len(arr))
    for i, j in [
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 4),
        (1, 5),
        (0, 6),
        (0, 7),
        (0, 8),
        (1, 9),
        (5, 10),
        (5, 11),
        (5, 12),
        (14, 15),
    ]:
        bonds.add_bond(i, j, struc.BondType.SINGLE)
    bonds.add_bond(4, 13, struc.BondType.COORDINATION)
    bonds.add_bond(14, 13, struc.BondType.COORDINATION)
    arr.bonds = bonds

    ctx = build_context_from_atom_array(
        arr,
        device=torch_device,
        prepare_ligands=True,
        strict_ligands=True,
        ligand_hydrogens="input",
    )
    pose = pose_stack_from_atom_array(
        arr,
        device=torch_device,
        context=ctx,
        optimize_hydrogens=False,
        find_additional_metal_coordination=False,
    )
    pbt, types = pose.packed_block_types, pose.block_type_ind64
    atom_idx = torch.arange(pbt.max_n_atoms, device=pose.device)
    real = (types >= 0)[..., None] & (atom_idx < pbt.n_atoms[types][..., None])
    missing = pbt.atom_is_hydrogen[types].bool() & real
    virtual_packed = torch.zeros_like(pose.real_atoms)
    for b, t in enumerate(types[0].tolist()):
        bt = pbt.active_block_types[t]
        off = int(pose.block_coord_offset[0, b])
        for v in bt.properties.virtual:
            missing[0, b, bt.atom_to_idx[v]] = False
            virtual_packed[0, off + bt.atom_to_idx[v]] = True
        if "OXT" in bt.atom_to_idx:
            missing[0, b, bt.atom_to_idx["OXT"]] = True

    source = torch.where(~missing[real] & ~virtual_packed[0])[0]
    leaf_plan = _TensorLeafPlan.from_pose(pose, source)
    assert leaf_plan.post_leaf_steps
    heavy = pose.coords[0, source] + 0.025 * torch.cos(pose.coords[0, source])
    actual = leaf_plan(heavy)
    assert bool(torch.isfinite(actual).all())

    packed = torch.full_like(pose.coords, float("nan"))
    packed[0, source] = heavy
    packed[virtual_packed] = actual[virtual_packed]
    block = packed.new_zeros((*real.shape, 3))
    block[real] = packed[pose.real_atoms]
    expected = _build_missing_leaf_atoms(
        pbt, types, real, block, missing, pose.inter_residue_connections
    )[0]
    torch.testing.assert_close(
        actual[~virtual_packed], expected[~virtual_packed], rtol=0, atol=0
    )

    sfxn = beta2016_score_function(ctx.parameter_database, device=torch_device)
    bound = (
        EnergyTensorPlan.from_pose(
            pose,
            source_heavy_to_packed=source,
            scorer=sfxn.render_whole_pose_scoring_module(pose),
            orientation_score=sfxn,
        )
        .to(torch_device)
        .bind(device=torch_device)
    )
    live = heavy.clone().requires_grad_(True)
    energy = bound(live, seed=7)
    (grad,) = torch.autograd.grad(energy, live)
    assert bool(torch.isfinite(energy)) and bool(torch.isfinite(grad).all())
