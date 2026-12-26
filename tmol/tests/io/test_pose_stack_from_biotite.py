"""Torch canonical-form internals and differentiable reconstruction."""

import copy
import pytest
import torch

from tmol import pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array, canonical_form_from_biotite
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
import tmol
from tests.scientific.io import pose_with_renamed_ligand_carbon


def test_positional_reader_arguments(biotite_1ubq, torch_device):
    """Calls valid in 1.1.0 must still bind the context, database and ordering."""
    atoms = biotite_1ubq[biotite_1ubq.res_id <= 3]
    context = build_context_from_atom_array(atoms, device=torch_device)
    canonical = canonical_form_from_biotite(
        atoms, 2.4, None, context.canonical_ordering, device=torch_device
    )
    args = (atoms, 2.4, None, 7.4, None, None, None, "names", None, None)
    for ctx, db in ((context, None), (None, context.parameter_database)):
        pose = pose_stack_from_atom_array(
            *args, ctx, db, optimize_hydrogens=False, device=torch_device
        )
        assert pose.block_type_ind.shape == canonical.res_types.shape == (1, 3)


def test_proton_chi_input_hydrogens_preserve_coordinate_gradients(torch_device):
    from tmol.io._canonical import _canonical_form_from_pose_stack

    pose_stack, context = pose_with_renamed_ligand_carbon(tmol, torch_device)
    canonical = _canonical_form_from_pose_stack(context.canonical_ordering, pose_stack)
    canonical.coords.requires_grad_()
    trusted = _pose_stack_from_canonical_form(
        context.canonical_ordering,
        context.packed_block_types,
        **canonical.as_dict(),
        ligand_hydrogens="input",
    )
    trusted.coords.sum().backward()
    observed = torch.isfinite(canonical.coords)
    torch.testing.assert_close(
        canonical.coords.grad[observed], torch.ones_like(canonical.coords[observed])
    )


def test_atom_array_from_empty_pose_stack(torch_device):
    pose = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    empty = pose[0:0]
    exported = tmol.atom_array_from_pose_stack(empty)
    assert exported.stack_depth() == 0
    assert exported.array_length() == 0
    assert "occupancy" in exported.get_annotation_categories()
    assert "b_factor" in exported.get_annotation_categories()
    assert exported.occupancy.shape == (0,)
    assert exported.b_factor.shape == (0,)


def test_default_chain_labels_and_fragment_merge_identity(torch_device):
    import numpy as np
    from tmol.io._canonical import _to_pdb
    from tmol_core.io.pdb_writing import (
        default_chain_labels,
        dict_atom_records,
        format_atom_line,
        structured_atom_records,
    )
    from tmol_core.ligand.fragment_imposition import SplitBlockEntry, SplitBlockMapping

    labels = default_chain_labels(26 * 27)
    upper = [chr(ord("A") + i) for i in range(26)]
    expected = upper + [a + b for a in upper for b in upper]
    assert labels.tolist() == expected

    p1 = tmol.extended_pose_stack_from_sequences(["A"], device=torch_device)
    p2 = tmol.extended_pose_stack_from_sequences(["G"], device=torch_device)
    pbt = p1.packed_block_types
    bt0 = int(p1.block_type_ind[0, 0])
    bt1 = int(p2.block_type_ind[0, 0])
    n0 = int(pbt.n_atoms[bt0])
    n1 = int(pbt.n_atoms[bt1])
    coords = np.zeros((1, n0 + n1, 3), dtype=np.float32)

    # 27+ chains keep distinct 2-char chain labels in structured_atom_records
    # and fail loudly when serialized to 1-char fixed-column PDB.
    recs_wide = structured_atom_records(
        active_block_types=pbt.active_block_types,
        n_atoms_per_type=pbt.n_atoms.cpu().numpy(),
        max_n_atoms=pbt.max_n_atoms,
        chain_ind_for_block=np.array([[0, 26]], dtype=np.int64),
        block_types=np.array([[bt0, bt1]], dtype=np.int64),
        coords=coords,
        block_coord_offset=np.array([[0, n0]], dtype=np.int64),
        residue_labels=None,
        residue_insertion_codes=None,
        chain_labels=None,
        atom_occupancy=np.ones((1, n0 + n1), dtype=np.float32),
        atom_b_factor=np.full((1, n0 + n1), 30.0, dtype=np.float32),
    )
    assert (recs_wide["chain"][:n0] == "A").all()
    assert (recs_wide["chain"][n0:] == "AA").all()
    with pytest.raises(ValueError, match="single-character chain"):
        _to_pdb(recs_wide)
    with pytest.raises(ValueError, match="single-character chain"):
        format_atom_line(
            {"chain": "AA", "resi": 1, "atomi": 1, "x": 0.0, "y": 0.0, "z": 0.0}
        )

    # Dynamic chain width preserves >4-char chain IDs without truncation.
    recs_long = structured_atom_records(
        active_block_types=pbt.active_block_types,
        n_atoms_per_type=pbt.n_atoms.cpu().numpy(),
        max_n_atoms=pbt.max_n_atoms,
        chain_ind_for_block=np.array([[0, 1]], dtype=np.int64),
        block_types=np.array([[bt0, bt1]], dtype=np.int64),
        coords=coords,
        block_coord_offset=np.array([[0, n0]], dtype=np.int64),
        residue_labels=None,
        residue_insertion_codes=None,
        chain_labels=np.array([["LONG1", "LONG2"]], dtype=object),
        atom_occupancy=np.ones((1, n0 + n1), dtype=np.float32),
        atom_b_factor=np.full((1, n0 + n1), 30.0, dtype=np.float32),
    )
    assert (recs_long["chain"][:n0] == "LONG1").all()
    assert (recs_long["chain"][n0:] == "LONG2").all()

    # Same (res_id, res_name) across two blocks: only block 1 is a split fragment.
    mapping = SplitBlockMapping(
        entries=(
            SplitBlockEntry(
                pose_ind=0,
                block_ind=1,
                group_ind=0,
                orig_block_type_ind=bt1,
                orig_residue_label=99,
                orig_chain_label="AB",
                orig_ins_code="",
                split_to_orig_atom_inds=tuple(range(n1)),
            ),
        )
    )
    for res_labels, ins_codes, chain_labels in (
        (
            np.array([[1, 1]], dtype=np.int64),
            np.array([["", ""]], dtype="<U1"),
            np.array([["A", "A"]], dtype="<U1"),
        ),
        (None, None, None),
    ):
        recs = structured_atom_records(
            active_block_types=pbt.active_block_types,
            n_atoms_per_type=pbt.n_atoms.cpu().numpy(),
            max_n_atoms=pbt.max_n_atoms,
            chain_ind_for_block=np.array([[0, 0]], dtype=np.int64),
            block_types=np.array([[bt0, bt0]], dtype=np.int64),
            coords=np.zeros((1, n0 + n0, 3), dtype=np.float32),
            block_coord_offset=np.array([[0, n0]], dtype=np.int64),
            residue_labels=res_labels,
            residue_insertion_codes=ins_codes,
            chain_labels=chain_labels,
            atom_occupancy=np.ones((1, n0 + n0), dtype=np.float32),
            atom_b_factor=np.full((1, n0 + n0), 30.0, dtype=np.float32),
            split_block_mapping=mapping,
        )
        assert (recs["chain"][:n0] == "A").all() and (recs["resi"][:n0] == 1).all()
        assert (recs["chain"][n0:] == "AB").all() and (recs["resi"][n0:] == 99).all()
        assert (recs["chaini"][:n0] == 0).all()
        assert (recs["chaini"][n0:] == 1).all()

    # Torch exporters and dict_atom_records match split fragments by
    # (pose_ind, block_ind), even when two blocks share (res_id, res_name, chain).
    from tmol.io._canonical import _atom_records_from_pose_stack

    quad = tmol.extended_pose_stack_from_sequences(["AAAA"], device=torch_device)
    assert int(quad.block_type_ind[0, 1]) == int(quad.block_type_ind[0, 2])
    mid_bt = int(quad.block_type_ind[0, 1])
    mid_n = int(quad.packed_block_types.n_atoms[mid_bt])
    quad.pdb_info.residue_labels[0, :] = [1, 2, 2, 3]
    quad.pdb_info.chain_labels[0, :] = ["A", "A", "A", "A"]
    quad_mapping = SplitBlockMapping(
        entries=(
            SplitBlockEntry(
                pose_ind=0,
                block_ind=2,
                group_ind=0,
                orig_block_type_ind=mid_bt,
                orig_residue_label=99,
                orig_chain_label="L",
                orig_ins_code="",
                split_to_orig_atom_inds=tuple(range(mid_n)),
            ),
        )
    )
    frag_pose = quad.replace(split_block_mapping=quad_mapping)
    # Public Torch exporter works directly on CPU or CUDA poses.
    torch_recs = _atom_records_from_pose_stack(frag_pose)
    b1_mask = (torch_recs["chain"] == "A") & (torch_recs["resi"] == 2)
    b2_mask = (torch_recs["chain"] == "L") & (torch_recs["resi"] == 99)
    assert int(b1_mask.sum()) > 0 and int(b1_mask.sum()) == int(b2_mask.sum())
    assert (torch_recs["chaini"][b1_mask] == 0).all()
    assert (torch_recs["chaini"][b2_mask] == 1).all()

    arr = tmol.atom_array_from_pose_stack(frag_pose)
    assert int(((arr.chain_id == "A") & (arr.res_id == 2)).sum()) == int(b1_mask.sum())
    assert int(((arr.chain_id == "L") & (arr.res_id == 99)).sum()) == int(b2_mask.sum())

    pdb_text = tmol.file_from_pose_stack(frag_pose, file_format="pdb")
    pdb_lines = [line for line in pdb_text.splitlines() if line.startswith("ATOM")]
    assert sum(
        1 for line in pdb_lines if line[21] == "A" and int(line[22:26]) == 2
    ) == int(b1_mask.sum())
    assert sum(
        1 for line in pdb_lines if line[21] == "L" and int(line[22:26]) == 99
    ) == int(b2_mask.sum())

    # dict_atom_records operates on host/CPU poses.
    quad_cpu = tmol.extended_pose_stack_from_sequences(
        ["AAAA"], device=torch.device("cpu")
    )
    quad_cpu.pdb_info.residue_labels[0, :] = [1, 2, 2, 3]
    quad_cpu.pdb_info.chain_labels[0, :] = ["A", "A", "A", "A"]
    dict_recs = dict_atom_records(quad_cpu.replace(split_block_mapping=quad_mapping))
    b1_recs = [r for r in dict_recs if r["chain"] == "A" and r["resi"] == 2]
    b2_recs = [r for r in dict_recs if r["chain"] == "L" and r["resi"] == 99]
    assert len(b1_recs) == int(b1_mask.sum()) and len(b2_recs) == int(b2_mask.sum())
    assert all(r["chaini"] == 0 for r in b1_recs)
    assert all(r["chaini"] == 1 for r in b2_recs)

    # Item 1: non-integer and out-of-int64-range residue_labels must be rejected.
    bad_float = quad.replace()
    bad_float.pdb_info = copy.deepcopy(quad.pdb_info)
    bad_float.pdb_info.residue_labels = np.array([[1.0, 2.5, 3.0, 4.0]])
    with pytest.raises(TypeError, match="integer dtype"):
        _atom_records_from_pose_stack(bad_float)

    bad_bool = quad.replace()
    bad_bool.pdb_info = copy.deepcopy(quad.pdb_info)
    bad_bool.pdb_info.residue_labels = np.array([[True, False, True, False]])
    with pytest.raises(TypeError, match="integer dtype"):
        _atom_records_from_pose_stack(bad_bool)

    bad_u64 = quad.replace()
    bad_u64.pdb_info = copy.deepcopy(quad.pdb_info)
    bad_u64.pdb_info.residue_labels = np.array(
        [[1, 9223372036854775809, 3, 4]], dtype=np.uint64
    )
    with pytest.raises(OverflowError, match="int64"):
        _atom_records_from_pose_stack(bad_u64)

    # Item 2: unaffected poses preserve original chaini when another pose has split fragments.
    two_chain_alone = structured_atom_records(
        active_block_types=pbt.active_block_types,
        n_atoms_per_type=pbt.n_atoms.cpu().numpy(),
        max_n_atoms=pbt.max_n_atoms,
        chain_ind_for_block=np.array([[0, 1]], dtype=np.int64),
        block_types=np.array([[bt0, bt0]], dtype=np.int64),
        coords=np.zeros((1, n0 + n0, 3), dtype=np.float32),
        block_coord_offset=np.array([[0, n0]], dtype=np.int64),
        residue_labels=np.array([[1, 2]], dtype=np.int64),
        residue_insertion_codes=np.array([["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((1, n0 + n0), dtype=np.float32),
        atom_b_factor=np.full((1, n0 + n0), 30.0, dtype=np.float32),
    )
    assert (two_chain_alone["chaini"][:n0] == 0).all()
    assert (two_chain_alone["chaini"][n0:] == 1).all()

    pose1_only_mapping = SplitBlockMapping(
        entries=(
            SplitBlockEntry(
                pose_ind=1,
                block_ind=1,
                group_ind=0,
                orig_block_type_ind=bt1,
                orig_residue_label=99,
                orig_chain_label="AB",
                orig_ins_code="",
                split_to_orig_atom_inds=tuple(range(n1)),
            ),
        )
    )
    batch_recs = structured_atom_records(
        active_block_types=pbt.active_block_types,
        n_atoms_per_type=pbt.n_atoms.cpu().numpy(),
        max_n_atoms=pbt.max_n_atoms,
        chain_ind_for_block=np.array([[0, 1], [0, 0]], dtype=np.int64),
        block_types=np.array([[bt0, bt0], [bt0, bt0]], dtype=np.int64),
        coords=np.zeros((2, n0 + n0, 3), dtype=np.float32),
        block_coord_offset=np.array([[0, n0], [0, n0]], dtype=np.int64),
        residue_labels=np.array([[1, 2], [1, 1]], dtype=np.int64),
        residue_insertion_codes=np.array([["", ""], ["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"], ["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((2, n0 + n0), dtype=np.float32),
        atom_b_factor=np.full((2, n0 + n0), 30.0, dtype=np.float32),
        split_block_mapping=pose1_only_mapping,
    )
    pose0_batch = batch_recs[batch_recs["modeli"] == 0]
    assert np.array_equal(pose0_batch, two_chain_alone)
    pose1_batch = batch_recs[batch_recs["modeli"] == 1]
    assert (pose1_batch["chaini"][:n0] == 0).all()
    assert (pose1_batch["chain"][n0:] == "AB").all()
    assert (pose1_batch["chaini"][n0:] == 1).all()

    # Item 5: >4-char fragment chain labels survive atom_array_from_pose_stack & CIF export.
    long_mapping = SplitBlockMapping(
        entries=(
            SplitBlockEntry(
                pose_ind=0,
                block_ind=1,
                group_ind=0,
                orig_block_type_ind=mid_bt,
                orig_residue_label=10,
                orig_chain_label="LONG1",
                orig_ins_code="",
                split_to_orig_atom_inds=tuple(range(mid_n)),
            ),
            SplitBlockEntry(
                pose_ind=0,
                block_ind=2,
                group_ind=1,
                orig_block_type_ind=mid_bt,
                orig_residue_label=20,
                orig_chain_label="LONG2",
                orig_ins_code="",
                split_to_orig_atom_inds=tuple(range(mid_n)),
            ),
        )
    )
    long_frag_pose = quad.replace(split_block_mapping=long_mapping)
    long_arr = tmol.atom_array_from_pose_stack(long_frag_pose)
    assert int((long_arr.chain_id == "LONG1").sum()) == int(b1_mask.sum())
    assert int((long_arr.chain_id == "LONG2").sum()) == int(b1_mask.sum())
    cif_text = tmol.file_from_pose_stack(long_frag_pose, file_format="cif")
    assert "LONG1" in cif_text and "LONG2" in cif_text
