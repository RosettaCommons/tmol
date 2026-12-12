"""Declared free-ion frames retain the native live-coordinate fit exactly."""

from types import SimpleNamespace

import numpy
import pytest
import torch

from tmol.database.chemical import _metal_table
from tmol.io.details._metal_detection import _declared_assignment, _place_site_virtuals
from tmol.io.details._tensor_metal_atoms import _free_ion_frames, _place_free_ions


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
    # Any actual connection port supplies a valid donor atom for the fit.
    port = 0
    for i in range(n_donors):
        connections[0, 0, metal.connection_to_cidx[site.site_connections[i]]] = (
            torch.tensor([i + 1, port], device=torch_device)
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
    donor_atom = donor.atom_to_idx[donor.connections[port].atom]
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
        assert numpy.isfinite(actual.cpu().numpy()).all()
