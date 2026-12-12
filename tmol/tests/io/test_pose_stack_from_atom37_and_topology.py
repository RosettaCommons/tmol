from operator import attrgetter
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io
import numpy as np
import pytest
import torch

from tmol.io._pose_stack_from_biotite import (
    Atom37MappingError,
    _canonical_ordering_for_biotite,
)
from tmol.io import (
    prepare_atom37_pose_builder,
    build_context_from_atom_array,
    canonical_form_from_biotite,
    pose_stack_from_atom37_and_topology,
)
from tmol import pose_stack_from_atom_array
from tmol.tests.data import data_path


def _first_residues(structure: struc.AtomArray, count: int) -> struc.AtomArray:
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    return structure[: starts[min(count, len(starts) - 1)]].copy()


def _atomized_atom37(
    structure: struc.AtomArray,
    device: torch.device,
    n_poses: int = 1,
) -> tuple[struc.AtomArray, torch.Tensor]:
    """Encode every input atom as one AtomWorks-style atomized token."""
    structure = structure.copy()
    n_atoms = structure.array_length()
    structure.set_annotation("token_id", np.arange(n_atoms, dtype=np.int64))
    structure.set_annotation("atom37_slot", np.ones(n_atoms, dtype=np.int64))

    atom37 = torch.full(
        (n_poses, n_atoms, 37, 3),
        torch.nan,
        dtype=torch.float32,
        device=device,
    )
    reference = torch.as_tensor(structure.coord, dtype=torch.float32, device=device)
    atom37[:, :, 1] = reference.unsqueeze(0)
    if n_poses > 1:
        atom37[1:, :, 1] += torch.arange(
            1, n_poses, dtype=torch.float32, device=device
        ).reshape(-1, 1, 1)
    return structure, atom37


def _load_structure(path: Path) -> struc.AtomArray:
    structure = biotite.structure.io.load_structure(str(path), model=1)
    assert isinstance(structure, struc.AtomArray)
    return structure


def test_canonical_form_routes_batched_atom37_and_gradients(biotite_1ubq, torch_device):
    structure, atom37 = _atomized_atom37(
        _first_residues(biotite_1ubq, 2), torch_device, n_poses=2
    )
    atom37.requires_grad_(True)

    cf = canonical_form_from_biotite(
        structure,
        device=torch_device,
        atom37_coords=atom37,
    )

    assert cf.coords.shape[0] == 2
    assert cf.atom_b_factor is not None
    assert cf.atom_b_factor.shape[0] == 2
    co = _canonical_ordering_for_biotite()
    n_index = co.restypes_atom_index_mapping[structure.res_name[0]]["N"]
    torch.testing.assert_close(cf.coords[:, 0, n_index], atom37[:, 0, 1])

    torch.nan_to_num(cf.coords).sum().backward()
    torch.testing.assert_close(
        atom37.grad[:, 0, 1], torch.ones_like(atom37.grad[:, 0, 1])
    )
    assert torch.count_nonzero(atom37.grad[:, :, 0]) == 0


def test_all_nan_atom37_coordinate_is_missing_not_reference_fallback(
    biotite_1ubq, torch_device
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    atom37[:, oxygen, 1] = torch.nan
    atom37.requires_grad_(True)

    cf = canonical_form_from_biotite(
        structure,
        device=torch_device,
        atom37_coords=atom37,
    )

    co = _canonical_ordering_for_biotite()
    oxygen_index = co.restypes_atom_index_mapping[structure.res_name[oxygen]]["O"]
    assert torch.isnan(cf.coords[0, 0, oxygen_index]).all()
    torch.nan_to_num(cf.coords).sum().backward()
    assert torch.count_nonzero(atom37.grad[:, oxygen, 1]) == 0


def _build_atom37_pose(adapter, atom37, structure, context):
    if adapter == "direct":
        return pose_stack_from_atom37_and_topology(
            atom37, structure, context, optimize_hydrogens=False
        )
    return prepare_atom37_pose_builder(structure, context)(
        atom37, optimize_hydrogens=False
    )


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
def test_atom37_mapped_coordinates_are_reference_independent(
    biotite_1ubq, torch_device, adapter
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    unresolved_reference = structure.copy()
    unresolved_reference.coord[:] = np.nan
    atom37 = atom37.requires_grad_(True)

    expected = _build_atom37_pose(adapter, atom37, structure, context)
    actual = _build_atom37_pose(adapter, atom37, unresolved_reference, context)

    assert actual.max_n_blocks == 1
    torch.testing.assert_close(actual.coords, expected.coords)
    actual.coords[actual.real_atoms].sum().backward()
    assert torch.count_nonzero(atom37.grad) > 0


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize(
    ("triplet", "message"),
    [
        ([np.nan, 1.0, 2.0], "partial NaN"),
        ([np.inf, 1.0, 2.0], "contains infinity"),
    ],
)
def test_atom37_rejects_malformed_mapped_triplets(
    biotite_1ubq, torch_device, adapter, triplet, message
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    atom37[0, 0, 1] = torch.tensor(triplet, device=torch_device)

    with pytest.raises(Atom37MappingError, match=message):
        _build_atom37_pose(adapter, atom37, structure, context)


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_required_mainchain_missing_from_both_sources_errors(
    biotite_1ubq, torch_device, adapter, reference_missing
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    nitrogen = int(np.flatnonzero(structure.atom_name == "N")[0])
    if reference_missing:
        structure.coord[nitrogen] = np.nan
    atom37[:, nitrogen, 1] = torch.nan

    with pytest.raises(
        Atom37MappingError,
        match="Required mainchain.*Atom37/Biotite.*never fall back",
    ):
        _build_atom37_pose(adapter, atom37, structure, context)


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_missing_leaf_completion_is_deterministic_and_differentiable(
    biotite_1ubq, torch_device, adapter, reference_missing
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    structure.coord[oxygen] = np.nan if reference_missing else [100.0, 100.0, 100.0]
    atom37[:, oxygen, 1] = torch.nan

    first_coords = atom37.detach().clone().requires_grad_(True)
    second_coords = atom37.detach().clone()
    first = _build_atom37_pose(adapter, first_coords, structure, context)
    second = _build_atom37_pose(adapter, second_coords, structure, context)
    torch.testing.assert_close(first.coords, second.coords)

    block_type = first.packed_block_types.active_block_types[
        int(first.block_type_ind[0, 0])
    ]
    pose_oxygen = int(first.block_coord_offset[0, 0]) + block_type.atom_to_idx["O"]
    assert torch.isfinite(first.coords[0, pose_oxygen]).all()
    if not reference_missing:
        assert not torch.all(first.coords[0, pose_oxygen] == 100)
    first.coords[0, pose_oxygen].sum().backward()
    assert torch.count_nonzero(first_coords.grad) > 0
    assert torch.count_nonzero(first_coords.grad[:, oxygen, 1]) == 0


@pytest.mark.parametrize("filename", ["1ubq.pdb", "1bna.pdb", "3zp8.pdb"])
def test_atom37_pose_supports_protein_dna_and_rna(filename, torch_device):
    structure = _first_residues(
        _load_structure(data_path("pdb", filename)),
        2,
    )
    structure, atom37 = _atomized_atom37(structure, torch_device, n_poses=2)
    atom37.requires_grad_(True)
    context = build_context_from_atom_array(structure, device=torch_device)

    pose = pose_stack_from_atom37_and_topology(atom37, structure, context)

    assert pose.n_poses == 2
    assert torch.isfinite(pose.coords[pose.real_atoms]).all()
    pose.coords[pose.real_atoms].sum().backward()
    assert atom37.grad is not None
    assert torch.count_nonzero(atom37.grad) > 0


@pytest.mark.parametrize(
    "filename,closed",
    [("1ubq.pdb", False), ("1bna.pdb", False), ("3zp8.pdb", False), ("1ubq.pdb", True)],
)
def test_prepared_atom37_builder_matches_direct_pose(filename, closed, torch_device):
    structure = _first_residues(_load_structure(data_path("pdb", filename)), 2)
    if closed:
        # Closing the peptide changes the terminal hydrogen complement.
        structure = structure[structure.element != "H"]
        structure.bonds = struc.BondList(structure.array_length())
        structure.bonds.add_bond(
            int(np.flatnonzero(structure.atom_name == "C")[-1]),
            int(np.flatnonzero(structure.atom_name == "N")[0]),
            struc.BondType.SINGLE,
        )
    structure, atom37 = _atomized_atom37(structure, torch_device, n_poses=2)
    context = build_context_from_atom_array(structure, device=torch_device)

    expected = pose_stack_from_atom37_and_topology(
        atom37, structure, context, optimize_hydrogens=False
    )
    builder = prepare_atom37_pose_builder(structure, context)
    if closed:
        bonds = builder._canonical_form(
            builder._canonical_coords(atom37)
        ).covalent_bonds
        assert bonds.shape == (2, 5)
        assert bonds[:, 0].tolist() == [0, 1]
    actual = builder(atom37, optimize_hydrogens=False)

    torch.testing.assert_close(actual.coords, expected.coords)
    torch.testing.assert_close(actual.block_type_ind, expected.block_type_ind)
    torch.testing.assert_close(
        actual.inter_residue_connections, expected.inter_residue_connections
    )


def test_prepared_atom37_builder_is_reusable_and_differentiable(
    biotite_1ubq, torch_device
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 2), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)

    first_coords = atom37.detach().clone().requires_grad_(True)
    first_pose = builder(first_coords, optimize_hydrogens=False)
    cached_pose = next(iter(builder._pose_topologies.values())).pose_stack
    assert cached_pose.coords.grad_fn is None
    assert first_pose.packed_block_types is context.packed_block_types
    assert cached_pose.packed_block_types is context.packed_block_types
    structural_tensors = (
        "coords",
        "block_coord_offset",
        "block_coord_offset64",
        "inter_residue_connections",
        "inter_residue_connections64",
        "inter_block_bondsep.near_blocks",
        "inter_block_bondsep.bondsep",
        "block_type_ind",
        "block_type_ind64",
        "chain_id",
        "chain_id64",
    )
    for name in structural_tensors:
        tensor = attrgetter(name)
        assert tensor(first_pose).data_ptr() != tensor(cached_pose).data_ptr()
    assert not np.shares_memory(
        first_pose.pdb_info.residue_labels, cached_pose.pdb_info.residue_labels
    )
    assert not np.shares_memory(
        first_pose.pdb_info.atom_occupancy, cached_pose.pdb_info.atom_occupancy
    )
    first_snapshot = first_pose.coords.detach().clone()
    first_pose.coords[first_pose.real_atoms].sum().backward()
    assert torch.count_nonzero(first_coords.grad) > 0

    first_pose.block_type_ind.fill_(-1)
    first_pose.block_coord_offset.add_(100)
    first_pose.inter_residue_connections.fill_(42)
    first_pose.pdb_info.residue_labels.fill(-100)
    first_pose.pdb_info.residue_insertion_codes.fill("X")
    first_pose.pdb_info.chain_labels.fill("Z")
    first_pose.pdb_info.atom_occupancy.fill(-1)
    first_pose.pdb_info.atom_b_factor.fill(-1)

    second_coords = atom37.detach().clone()
    second_coords[:, :, 1] += 1
    second_coords.requires_grad_(True)
    second_pose = builder(second_coords, optimize_hydrogens=False)
    expected_second = pose_stack_from_atom37_and_topology(
        second_coords, structure, context, optimize_hydrogens=False
    )
    assert second_pose.packed_block_types is context.packed_block_types
    torch.testing.assert_close(first_pose.coords, first_snapshot)
    for name in structural_tensors:
        tensor = attrgetter(name)
        torch.testing.assert_close(tensor(second_pose), tensor(expected_second))
        assert tensor(second_pose).data_ptr() != tensor(cached_pose).data_ptr()
        assert tensor(second_pose).data_ptr() != tensor(first_pose).data_ptr()
    for name in (
        "residue_labels",
        "residue_insertion_codes",
        "chain_labels",
        "atom_occupancy",
        "atom_b_factor",
    ):
        actual_metadata = getattr(second_pose.pdb_info, name)
        np.testing.assert_array_equal(
            actual_metadata, getattr(expected_second.pdb_info, name)
        )
        assert not np.shares_memory(
            actual_metadata, getattr(cached_pose.pdb_info, name)
        )
        assert not np.shares_memory(actual_metadata, getattr(first_pose.pdb_info, name))
    second_pose.coords[second_pose.real_atoms].sum().backward()
    assert torch.count_nonzero(second_coords.grad) > 0

    batched_coords = second_coords.detach().expand(2, -1, -1, -1).clone()
    batched_pose = builder(batched_coords, optimize_hydrogens=False)
    expected_batched = pose_stack_from_atom37_and_topology(
        batched_coords, structure, context, optimize_hydrogens=False
    )
    torch.testing.assert_close(batched_pose.coords, expected_batched.coords)
    assert set(builder._pose_topologies) == {1, 2}

    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    nonfinite_coords = second_coords.detach().clone()
    nonfinite_coords[:, oxygen, 1] = torch.nan
    actual_nonfinite = builder(nonfinite_coords, optimize_hydrogens=False)
    expected_nonfinite = pose_stack_from_atom37_and_topology(
        nonfinite_coords, structure, context, optimize_hydrogens=False
    )
    torch.testing.assert_close(actual_nonfinite.coords, expected_nonfinite.coords)

    for batch_size in (3, 4, 5):
        builder(
            second_coords.detach().expand(batch_size, -1, -1, -1),
            optimize_hydrogens=False,
        )
    assert set(builder._pose_topologies) == {1, 3, 4, 5}


@pytest.mark.parametrize(
    ("residue_start", "residue_stop", "res_name"),
    [(4, 8, "THR"), (64, 68, "HIS")],
)
def test_explicit_opth_flags_preserve_previous_results(
    biotite_1ubq, torch_device, residue_start, residue_stop, res_name
):
    starts = struc.get_residue_starts(biotite_1ubq, add_exclusive_stop=True)
    structure = biotite_1ubq[starts[residue_start] : starts[residue_stop]].copy()
    assert res_name in structure.res_name
    structure = structure[structure.element != "H"]
    structure, atom37 = _atomized_atom37(structure, torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)
    preserved = builder(atom37, optimize_hydrogens=False)
    coords = atom37.detach().requires_grad_(True)

    torch.manual_seed(0)
    expected = pose_stack_from_atom37_and_topology(
        coords, structure, context, optimize_hydrogens=True
    )
    torch.manual_seed(0)
    actual = builder(coords, optimize_hydrogens=True)

    torch.testing.assert_close(actual.block_type_ind, expected.block_type_ind)
    torch.testing.assert_close(actual.coords, expected.coords)
    # optH turns hydroxyl hydrogens; no NHQ flip, so histidine keeps its tautomer
    torch.testing.assert_close(actual.block_type_ind, preserved.block_type_ind)
    assert not torch.allclose(actual.coords, preserved.coords)
    actual.coords[actual.real_atoms].sum().backward()
    assert torch.count_nonzero(coords.grad) > 0


def test_atom37_opth_does_not_flip(biotite_1ubq, torch_device):
    structure = biotite_1ubq[biotite_1ubq.element != "H"]

    def od1(pose):
        """Each ASN's OD1."""
        pbt = pose.packed_block_types
        rows = []
        for b, t in enumerate(pose.block_type_ind[0].tolist()):
            bt = pbt.active_block_types[t] if t >= 0 else None
            if bt is not None and bt.base_name == "ASN":
                rows.append(int(pose.block_coord_offset[0, b]) + bt.atom_to_idx["OD1"])
        return pose.coords[0, rows]

    # a structure loaded from a file has amides flipped
    unflipped = pose_stack_from_atom_array(
        structure, device=torch_device, optimize_hydrogens=False
    )
    loaded = pose_stack_from_atom_array(structure, device=torch_device, packer_seed=0)
    assert torch.any((od1(loaded) - od1(unflipped)).norm(dim=-1) > 0.5)

    # the same structure through atom37 keeps every heavy atom and block type
    structure, atom37 = _atomized_atom37(structure, torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)
    given = pose_stack_from_atom37_and_topology(
        atom37, structure, context, optimize_hydrogens=False
    )
    for pose in (
        pose_stack_from_atom37_and_topology(
            atom37, structure, context, optimize_hydrogens=True, packer_seed=0
        ),
        builder(atom37, optimize_hydrogens=True),
    ):
        torch.testing.assert_close(pose.block_type_ind, given.block_type_ind)
        real = given.real_atoms
        pbt = given.packed_block_types
        p, b = torch.nonzero(given.block_type_ind64 >= 0, as_tuple=True)
        is_h = torch.cat(
            [
                pbt.atom_is_hydrogen[t, : pbt.n_atoms[t]]
                for t in given.block_type_ind64[p, b].tolist()
            ]
        ).bool()
        torch.testing.assert_close(
            pose.coords[real][~is_h], given.coords[real][~is_h], rtol=0, atol=0
        )
        assert not torch.equal(pose.coords[real][is_h], given.coords[real][is_h])


def test_atom37_opth_keeps_input_hydrogens(biotite_1ubq, torch_device):
    from tmol import beta2016_score_function
    from tmol.pack._build_missing_sidechains import _build_missing_sidechains

    # drop every other SER/THR hydroxyl hydrogen; every other hydrogen is given.
    # (A TYR without HH would be read as deprotonated.)
    structure = biotite_1ubq.copy()
    hydroxyl = np.flatnonzero(
        np.isin(structure.atom_name, ["HG", "HG1"])
        & np.isin(structure.res_name, ["SER", "THR"])
    )
    dropped = {
        (int(structure.res_id[i]) - 1, str(structure.atom_name[i]))
        for i in hydroxyl[::2]
    }
    structure = structure[~np.isin(np.arange(len(structure)), hydroxyl[::2])]
    structure, atom37 = _atomized_atom37(structure, torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)

    given = pose_stack_from_atom37_and_topology(
        atom37, structure, context, optimize_hydrogens=False
    )
    # optH as master ran it, with every hydrogen free to move
    unrestricted = _build_missing_sidechains(
        given,
        beta2016_score_function(device=torch_device),
        None,
        torch.zeros_like(given.block_type_ind64, dtype=torch.bool),
        has_missing_atoms=False,
        seed=0,
        flip_NHQ=False,
    )
    # optH is on by default for atom37
    pose = pose_stack_from_atom37_and_topology(
        atom37, structure, context, packer_seed=0
    )
    torch.testing.assert_close(pose.block_type_ind, given.block_type_ind)

    pbt = pose.packed_block_types
    blocks, atoms = [], []
    for b, t in enumerate(pose.block_type_ind[0].tolist()):
        if t < 0:
            continue
        for a, atom in enumerate(pbt.active_block_types[t].atoms):
            blocks.append((b, atom.name) in dropped)
            atoms.append(int(pose.block_coord_offset[0, b]) + a)
    missing = torch.tensor(blocks, device=torch_device)
    ind = torch.tensor(atoms, device=torch_device)
    assert int(missing.sum()) == len(dropped)

    # missing hydrogens: where master's optH puts them
    torch.testing.assert_close(
        pose.coords[0, ind[missing]],
        unrestricted.coords[0, ind[missing]],
        atol=1e-3,
        rtol=0,
    )
    assert torch.any(
        (pose.coords[0, ind[missing]] - given.coords[0, ind[missing]]).norm(dim=-1)
        > 1e-2
    )
    # every other atom, given hydroxyl hydrogens included, as the input gave it
    torch.testing.assert_close(
        pose.coords[0, ind[~missing]], given.coords[0, ind[~missing]], rtol=0, atol=0
    )


def test_atom37_missing_heavy_atoms_need_backprop_compatible_rebuild_off(
    biotite_1ubq, torch_device
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 3), torch_device)
    # Gln2's CD: a non-leaf side-chain atom only the packer can build
    cd = int(np.flatnonzero((structure.res_id == 2) & (structure.atom_name == "CD"))[0])
    atom37[:, cd] = torch.nan
    atom37.requires_grad_(True)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)

    # by default the caller wants gradients, which a packed side chain lacks
    for build in (
        lambda: pose_stack_from_atom37_and_topology(atom37, structure, context),
        lambda: builder(atom37),
        lambda: builder(atom37, optimize_hydrogens=False),
    ):
        with pytest.raises(ValueError, match=r"(?s)missing heavy atoms.*bt=GLN"):
            build()

    # without it the side chain is packed; given atoms keep their gradients
    for pose in (
        pose_stack_from_atom37_and_topology(
            atom37, structure, context, backprop_compatible_rebuild=False
        ),
        builder(atom37, backprop_compatible_rebuild=False),
    ):
        assert torch.isfinite(pose.coords[pose.real_atoms]).all()
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        start = int(pose.block_coord_offset[0, 1])
        built = pose.coords[0, start + bt.atom_to_idx["CD"]]
        given = pose.coords[0, start + bt.atom_to_idx["CA"]]
        (from_built,) = torch.autograd.grad(
            built.sum(), atom37, retain_graph=True, allow_unused=True
        )
        assert from_built is None or torch.count_nonzero(from_built) == 0
        (from_given,) = torch.autograd.grad(given.sum(), atom37)
        assert torch.count_nonzero(from_given) > 0


def test_prepared_atom37_builder_replays_variable_leaf_presence(
    biotite_1ubq, torch_device
):
    structure = _first_residues(biotite_1ubq, 2)
    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    structure.coord[oxygen] = np.nan
    structure, atom37 = _atomized_atom37(structure, torch_device, n_poses=2)
    atom37.requires_grad_(True)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)

    first = builder(atom37, optimize_hydrogens=False)
    assert torch.isfinite(first.coords[first.real_atoms]).all()

    guidance = first.coords[first.real_atoms].square().sum()
    guidance_grad = torch.autograd.grad(guidance, atom37, retain_graph=True)[0]
    assert torch.isfinite(guidance_grad).all()
    assert torch.count_nonzero(guidance_grad[:, oxygen, 1]) == 0

    ca_source = int(np.flatnonzero(structure.atom_name == "CA")[0])
    first_block_type = first.packed_block_types.active_block_types[
        int(first.block_type_ind[0, 0])
    ]
    ca_block_atom = next(
        i for i, atom in enumerate(first_block_type.atoms) if atom.name == "CA"
    )
    ca_pose_atom = int(first.block_coord_offset[0, 0]) + ca_block_atom
    mapped_grad = torch.autograd.grad(first.coords[:, ca_pose_atom].sum(), atom37)[0]
    expected_grad = torch.zeros_like(mapped_grad)
    expected_grad[:, ca_source, 1] = 1
    torch.testing.assert_close(mapped_grad, expected_grad)

    second_coords = atom37.detach().clone()
    second_coords[:, oxygen, 1] = torch.tensor([1.0, 2.0, 3.0], device=torch_device)
    expected_second = pose_stack_from_atom37_and_topology(
        second_coords, structure, context, optimize_hydrogens=False
    )
    actual_second = builder(second_coords, optimize_hydrogens=False)

    assert torch.isfinite(first.coords[first.real_atoms]).all()
    assert builder._topology_cache_safe
    # One topology, cached under the batch size it was prepared for.
    assert set(builder._pose_topologies) == {atom37.shape[0]}
    torch.testing.assert_close(actual_second.coords, expected_second.coords)


def test_prepared_atom37_builder_falls_back_for_ambiguous_histidine_hydrogen(
    biotite_1ubq, torch_device
):
    structure = biotite_1ubq[biotite_1ubq.res_name == "HIS"].copy()
    structure.atom_name[structure.atom_name == "HE2"] = "HN"
    structure, _ = _atomized_atom37(structure, torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)

    builder = prepare_atom37_pose_builder(structure, context)

    assert not builder._topology_cache_safe


@pytest.mark.parametrize("prebuilt", [True, False])
def test_atom37_pose_uses_ligand_context(torch_device, prebuilt):
    cif_path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    params_path = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    from tmol import atom_array_from_file

    structure = atom_array_from_file(cif_path)
    structure, atom37 = _atomized_atom37(structure, torch_device)
    atom37.requires_grad_(True)
    context = build_context_from_atom_array(
        structure,
        device=torch_device,
        prepare_ligands=True,
        ligand_params_files=[str(params_path)] if prebuilt else None,
        ligand_seed=20260909,
    )

    pose = pose_stack_from_atom37_and_topology(atom37, structure, context)

    assert any(
        block.name == "LG1" for block in pose.packed_block_types.active_block_types
    )
    assert torch.isfinite(pose.coords[pose.real_atoms]).all()
    pose.coords[pose.real_atoms].sum().backward()
    assert torch.count_nonzero(atom37.grad) > 0

    if prebuilt:
        return

    from tmol.io.details._build_missing_leaf_atoms import _apply_h_geometric_completion

    pbt = pose.packed_block_types
    missing = pbt.h_completion_ann.eligible[pose.block_type_ind.clamp_min(0).long()]
    assert missing.any()
    assert torch.autograd.gradcheck(
        lambda coords: _apply_h_geometric_completion(
            pbt,
            coords,
            missing,
            pose.block_coord_offset,
            pose.block_type_ind,
            pose.inter_residue_connections,
        )[pose.real_atoms],
        (pose.coords.detach().double().requires_grad_(),),
        fast_mode=True,
    )


def test_pose_stack_from_biotite_accepts_atom37_directly(biotite_1ubq, torch_device):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)

    pose = pose_stack_from_atom_array(
        structure,
        device=torch_device,
        context=context,
        atom37_coords=atom37,
        optimize_hydrogens=False,
    )

    assert pose.n_poses == 1
    assert torch.isfinite(pose.coords[pose.real_atoms]).all()


def test_atom37_pose_can_return_atom_mapping(biotite_1ubq, torch_device):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)

    pose, details = pose_stack_from_atom37_and_topology(
        atom37,
        structure,
        context,
        optimize_hydrogens=False,
        return_atom_mapping=True,
    )

    n_real_atoms = int(pose.real_atoms.sum())
    assert details["can_atom_mapping"].shape[0] == n_real_atoms
    assert details["ps_atom_mapping"].shape[0] == n_real_atoms


def test_atom37_gradients_survive_hydrogen_optimization(biotite_1ubq, torch_device):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    atom37.requires_grad_(True)
    context = build_context_from_atom_array(structure, device=torch_device)

    pose = pose_stack_from_atom37_and_topology(
        atom37,
        structure,
        context,
    )

    pose.coords[pose.real_atoms].sum().backward()
    assert pose.coords.requires_grad
    assert torch.count_nonzero(atom37.grad) > 0


@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    [
        (
            lambda structure, atom37: structure.del_annotation("atom37_slot"),
            ValueError,
            "atom37_slot",
        ),
        (
            lambda structure, atom37: structure.set_annotation(
                "atom37_slot", np.full(structure.array_length(), 37, dtype=np.int64)
            ),
            ValueError,
            "less than 37",
        ),
        (
            lambda structure, atom37: structure.set_annotation(
                "token_id",
                np.full(structure.array_length(), atom37.shape[1], dtype=np.int64),
            ),
            ValueError,
            "exceeds atom37_coords token count",
        ),
        (
            lambda structure, atom37: structure.set_annotation(
                "token_id", np.zeros(structure.array_length(), dtype=np.int64)
            ),
            ValueError,
            "unique",
        ),
    ],
)
def test_atom37_coordinate_mapping_validation(
    biotite_1ubq, torch_device, mutate, error, message
):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)
    mutate(structure, atom37)

    with pytest.raises(error, match=message) as exc_info:
        canonical_form_from_biotite(
            structure,
            device=torch_device,
            atom37_coords=atom37,
        )
    assert isinstance(exc_info.value, Atom37MappingError)


def test_atom37_coordinate_shape_and_pose_count_validation(biotite_1ubq, torch_device):
    structure, atom37 = _atomized_atom37(_first_residues(biotite_1ubq, 1), torch_device)

    with pytest.raises(ValueError, match="must have shape"):
        canonical_form_from_biotite(
            structure,
            device=torch_device,
            atom37_coords=atom37[:, :, :36],
        )

    stack = struc.stack([structure, structure, structure])
    with pytest.raises(ValueError, match="has 3 poses.*has 1"):
        canonical_form_from_biotite(
            stack,
            device=torch_device,
            atom37_coords=atom37,
        )


def test_geometric_gap_drops_bond_inferred_from_consecutive_numbering(
    tmp_path, torch_device
):
    """A residue deleted and the rest renumbered leaves consecutive numbering over
    a gap; the reader's inferred peptide bond must not reconnect it.

    Guards canonical_form_from_biotite in io/_pose_stack_from_biotite.py, where
    _break_connections_for_missing_density flagged the gap but covalent_bonds_np
    kept the bond inferred from numbering.
    """
    from tmol import atom_array_from_file

    lines = []
    for line in data_path("pdb", "1ubq.pdb").read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        resnum = int(line[22:26])
        if resnum > 10 or resnum == 5:
            continue
        if resnum > 5:
            line = f"{line[:22]}{resnum - 1:4d}{line[26:]}"
        lines.append(line)
    path = tmp_path / "ubq_gap.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")

    cf = canonical_form_from_biotite(atom_array_from_file(path), device=torch_device)

    # residues 4 and 5 (0-based 3 and 4) are the old 4 and 6
    assert bool(cf.res_not_connected[0, 3, 1]) and bool(cf.res_not_connected[0, 4, 0])
    bonds = cf.covalent_bonds
    across = ((bonds[:, 1] == 3) & (bonds[:, 3] == 4)) | (
        (bonds[:, 1] == 4) & (bonds[:, 3] == 3)
    )
    assert not bool(across.any())


def _gly_gln_gly_with_missing_oe1(device):
    """Gly-Gln-Gly as an AtomArray plus Atom37 coordinates lacking only GLN OE1."""
    atoms = [
        (150, "GLY", "N", "N", (24.148, 3.226, -38.132), 0),
        (150, "GLY", "CA", "C", (25.358, 2.929, -38.869), 1),
        (150, "GLY", "C", "C", (25.349, 3.550, -40.252), 2),
        (150, "GLY", "O", "O", (26.407, 3.790, -40.828), 3),
        (151, "GLN", "N", "N", (24.168, 3.897, -40.736), 0),
        (151, "GLN", "CA", "C", (23.942, 4.335, -42.120), 1),
        (151, "GLN", "C", "C", (24.898, 5.482, -42.454), 2),
        (151, "GLN", "O", "O", (25.628, 5.426, -43.444), 3),
        (151, "GLN", "CB", "C", (22.499, 4.818, -42.276), 4),
        (151, "GLN", "CG", "C", (21.669, 4.013, -43.253), 5),
        (151, "GLN", "CD", "C", (22.148, 4.168, -44.684), 6),
        (151, "GLN", "OE1", "O", (0.0, 0.0, 0.0), 7),
        (151, "GLN", "NE2", "N", (21.510, 5.069, -45.424), 8),
        (152, "GLY", "N", "N", (24.901, 6.515, -41.618), 0),
        (152, "GLY", "CA", "C", (25.774, 7.657, -41.836), 1),
        (152, "GLY", "C", "C", (27.245, 7.372, -41.574), 2),
        (152, "GLY", "O", "O", (28.111, 7.789, -42.339), 3),
    ]
    single, double = struc.BondType.SINGLE, struc.BondType.DOUBLE
    bonds = [
        (0, 1, single), (1, 2, single), (2, 3, double), (2, 4, single),
        (4, 5, single), (5, 6, single), (6, 7, double), (5, 8, single),
        (8, 9, single), (9, 10, single), (10, 11, double), (10, 12, single),
        (6, 13, single), (13, 14, single), (14, 15, single), (15, 16, double),
    ]  # fmt: skip
    array = struc.AtomArray(len(atoms))
    array.coord = np.asarray([a[4] for a in atoms], dtype=np.float32)
    array.res_id = np.asarray([a[0] for a in atoms], dtype=np.int32)
    array.res_name = np.asarray([a[1] for a in atoms])
    array.atom_name = np.asarray([a[2] for a in atoms])
    array.element = np.asarray([a[3] for a in atoms])
    array.chain_id = np.asarray(["A"] * len(atoms))
    array.hetero = np.zeros(len(atoms), dtype=bool)
    array.bonds = struc.BondList(
        len(atoms), np.asarray([(a, b, int(k)) for a, b, k in bonds], dtype=np.uint32)
    )
    token = {150: 0, 151: 1, 152: 2}
    array.set_annotation("token_id", np.asarray([token[a[0]] for a in atoms]))
    array.set_annotation("atom37_slot", np.asarray([a[5] for a in atoms]))
    coords = torch.full((1, 3, 37, 3), float("nan"), dtype=torch.float32)
    for res_id, _, name, _, xyz, slot in atoms:
        if (res_id, name) != (151, "OE1"):
            coords[0, token[res_id], slot] = torch.tensor(xyz)
    return array, coords.to(device)


def test_missing_gln_oe1_is_built_from_ne2_when_replayed(torch_device):
    """The cached replay path builds a missing OE1 from NE2, as the direct one does."""
    structure, atom37 = _gly_gln_gly_with_missing_oe1(torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    direct = pose_stack_from_atom37_and_topology(
        atom37, structure, context, optimize_hydrogens=False
    )
    builder = prepare_atom37_pose_builder(structure, context)
    first = builder(atom37, optimize_hydrogens=False)  # builds and caches the topology
    replayed = builder(atom37, optimize_hydrogens=False)  # replays through the cache

    for pose in (direct, first, replayed):
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        offset = int(pose.block_coord_offset[0, 1])
        xyz = {a.name: pose.coords[0, offset + i] for i, a in enumerate(bt.atoms)}
        # a normal amide: C-O bond, and OE1 on the NE2 side of the CG-CD axis
        assert 1.15 < float((xyz["CD"] - xyz["OE1"]).norm()) < 1.35
        assert float((xyz["OE1"] - xyz["NE2"]).norm()) < 2.5
    torch.testing.assert_close(replayed.coords, direct.coords)


def test_cached_terminal_chi_routes_use_current_atom_presence(torch_device):
    structure, atom37 = _gly_gln_gly_with_missing_oe1(torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)
    expected = builder(atom37, optimize_hydrogens=False)

    # A cached sibling route cannot substitute for an observed sibling. Both
    # atoms missing must take the non-leaf path, which requires packing.
    both_missing = atom37.clone()
    both_missing[0, 1, 8] = torch.nan
    with pytest.raises(ValueError, match="missing"):
        builder(both_missing, optimize_hydrogens=False)

    # Restoring the sibling must make the same cached topology usable again.
    restored = atom37.clone().requires_grad_(True)
    actual = builder(restored, optimize_hydrogens=False)
    torch.testing.assert_close(actual.coords, expected.coords)
    bt = actual.packed_block_types.active_block_types[int(actual.block_type_ind[0, 1])]
    oxygen = int(actual.block_coord_offset[0, 1]) + bt.atom_to_idx["OE1"]
    actual.coords[0, oxygen].sum().backward()
    assert torch.isfinite(restored.grad).all()
    assert torch.count_nonzero(restored.grad[0, 1, 8]) > 0
