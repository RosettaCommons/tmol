"""Regression tests for pose PDB label and range queries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.io.pdb_info import PDBInfo
from tmol_core.pose.query import (
    _block_for_residue_label,
    _selection_range,
    atom_for_residue_label,
    block_for_residue_label,
    constraint_atoms_for_labels,
    select_blocks_from_pose_stack,
)


def _dummy_pose_stack(labels, ins_codes=None, chains=None):
    labels_arr = np.asarray([labels], dtype=np.int32)
    n = labels_arr.shape[1]
    ins_arr = np.asarray(
        [ins_codes if ins_codes is not None else [""] * n], dtype=object
    )
    chains_arr = np.asarray([chains if chains is not None else ["A"] * n], dtype=object)
    pdb_info = PDBInfo(
        residue_labels=labels_arr,
        residue_insertion_codes=ins_arr,
        chain_labels=chains_arr,
        atom_occupancy=np.ones((1, n), dtype=np.float32),
        atom_b_factor=np.zeros((1, n), dtype=np.float32),
    )
    return SimpleNamespace(pdb_info=pdb_info)


@pytest.mark.parametrize(
    ("residue_id", "expected"),
    [
        ("-5", 0),
        ("-5A", 1),
        ("-4", 2),
        ("-3", 3),
        ("0", 4),
        ("1", 5),
    ],
)
def test_negative_residue_id_resolution(residue_id, expected):
    pose = _dummy_pose_stack([-5, -5, -4, -3, 0, 1], ["", "A", "", "", "", ""])
    bti_row = np.arange(6, dtype=np.int32)
    assert (
        _block_for_residue_label(pose, 0, "A", residue_id, bti_row=bti_row) == expected
    )


@pytest.mark.parametrize("bad_id", ["-", "--5", "2-3", "-5-", "A", "", "5-"])
def test_malformed_residue_id_rejected(bad_id):
    pose = _dummy_pose_stack([-5, -4, 0, 1])
    bti_row = np.arange(4, dtype=np.int32)
    with pytest.raises(ValueError, match="invalid residue id"):
        _block_for_residue_label(pose, 0, "A", bad_id, bti_row=bti_row)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("-5", [True, False, False, False, False, False]),
        ("-5A", [False, True, False, False, False, False]),
        ("-5--5A", [True, True, False, False, False, False]),
        ("-5--3", [True, True, True, True, False, False]),
        ("-4-0", [False, False, True, True, True, False]),
        ("~-5--4", [False, False, False, True, True, True]),
    ],
)
def test_negative_residue_selection_ranges(spec, expected):
    numbers = np.array([[-5, -5, -4, -3, 0, 1]], dtype=np.int32)
    codes = np.array([["", "A", "", "", "", ""]], dtype=object)
    mask = _selection_range(spec, numbers, codes)
    np.testing.assert_array_equal(mask, np.array([expected], dtype=bool))


@pytest.mark.parametrize("bad_range", ["-", "--5", "-5-", "1-2-3", "A-B"])
def test_malformed_residue_selection_ranges_rejected(bad_range):
    numbers = np.array([[-5, -4, 0, 1]], dtype=np.int32)
    codes = np.array([["", "", "", ""]], dtype=object)
    with pytest.raises(ValueError, match="invalid residues field"):
        _selection_range(bad_range, numbers, codes)


def test_negative_residue_ids_end_to_end():
    torch = pytest.importorskip("torch")
    import attr
    import tmol

    ps = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch.device("cpu"))
    labels = ps.pdb_info.residue_labels.copy()
    labels[0, :4] = [-5, -4, -3, 0]
    ps_neg = attr.evolve(ps, pdb_info=attr.evolve(ps.pdb_info, residue_labels=labels))

    assert block_for_residue_label(ps_neg, 0, "A", "-5") == 0
    assert block_for_residue_label(ps_neg, 0, "A", "-4") == 1
    assert block_for_residue_label(ps_neg, 0, "A", "-3") == 2
    assert block_for_residue_label(ps_neg, 0, "A", "0") == 3

    ca = atom_for_residue_label(ps_neg, 0, "A", "-5", "CA")
    assert ca.tolist()[:2] == [0, 0]
    pair = constraint_atoms_for_labels(
        ps_neg, [(0, "A", "-5", "CA"), (0, "A", "-3", "CA")]
    )
    assert pair[:, 1].tolist() == [0, 2]

    mask_single = select_blocks_from_pose_stack(ps_neg, "[0,A,-5]")
    assert mask_single.tolist() == [[True, False, False, False]]
    mask_neg_range = select_blocks_from_pose_stack(ps_neg, "[0,A,-5--3]")
    assert mask_neg_range.tolist() == [[True, True, True, False]]
    mask_cross_zero = select_blocks_from_pose_stack(ps_neg, "[0,A,-4-0]")
    assert mask_cross_zero.tolist() == [[False, True, True, True]]


def test_mutable_palette_no_stale_cache_and_query_helpers():
    """Mutations to PackedBlockTypes residue names/torsions are visible immediately; helpers exist."""
    torch = pytest.importorskip("torch")
    import attr
    from tmol_core.chemical import ChemicalDatabase
    from tmol_core.chemical.patching import PatchedChemicalDatabase
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.pose import query
    from tmol_core.pose.builder import PoseStackBuilder
    from tmol_core.pose.packed_block_types import PackedBlockTypes

    assert hasattr(query, "torsion_names_for_block")
    assert hasattr(query, "format_named_torsions")
    assert hasattr(query, "named_torsions_from_pose")

    patched = PatchedChemicalDatabase.from_chem_db(ChemicalDatabase.get_default())
    rts = ResidueTypeSet.from_database(patched)
    ala = next(r for r in rts.residue_types if r.name == "ALA")
    leu = next(r for r in rts.residue_types if r.name == "LEU")
    pbt = PackedBlockTypes.from_restype_list(patched, rts, [ala, leu])

    PoseStackBuilder.from_block_type_names(pbt, [["ALA"]], [[1]])
    ala.name = "XXX"
    ps_xxx = PoseStackBuilder.from_block_type_names(pbt, [["XXX"]], [[1]])
    assert int(ps_xxx.block_type_ind[0, 0]) == 0
    with pytest.raises(ValueError, match="ALA"):
        PoseStackBuilder.from_block_type_names(pbt, [["ALA"]], [[1]])

    ps_leu = PoseStackBuilder.from_block_type_names(pbt, [["LEU"]], [[1]])
    coords = torch.zeros_like(ps_leu.coords)
    coords[0, : leu.n_atoms] = torch.as_tensor(
        leu.ideal_coords[: leu.n_atoms], dtype=coords.dtype
    )
    ps_leu = attr.evolve(ps_leu, coords=coords)
    chi1_idx = next(i for i, t in enumerate(leu.torsions) if t.name == "chi1")
    v1 = query.get_named_torsions(ps_leu, 0, 0, "chi1")
    orig = leu.ordered_torsions[chi1_idx].copy()
    leu.ordered_torsions[chi1_idx] = orig[[0, 1, 3, 2]]
    v2 = query.get_named_torsions(ps_leu, 0, 0, "chi1")
    assert not np.isclose(v1, v2)
    leu.ordered_torsions[chi1_idx] = orig

    # Clearing torsion_to_tidx after a warm query must take effect immediately.
    lys = next(r for r in rts.residue_types if r.name == "LYS")
    pbt_lys = PackedBlockTypes.from_restype_list(patched, rts, [lys])
    ps_lys = PoseStackBuilder.from_block_type_names(pbt_lys, [["LYS"]], [[1]])
    lys_coords = torch.zeros_like(ps_lys.coords)
    lys_coords[0, : lys.n_atoms] = torch.as_tensor(
        lys.ideal_coords[: lys.n_atoms], dtype=lys_coords.dtype
    )
    ps_lys = attr.evolve(ps_lys, coords=lys_coords)
    assert "chi1" in query.get_named_torsions(ps_lys, 0, 0)
    lys.torsion_to_tidx = {t.name: i for i, t in enumerate(lys.torsions)}
    assert np.isfinite(query.get_named_torsions(ps_lys, 0, 0, "chi1"))
    lys.torsion_to_tidx.clear()
    assert query.get_named_torsions(ps_lys, 0, 0) == {}
    with pytest.raises(ValueError, match="chi1"):
        query.get_named_torsions(ps_lys, 0, 0, "chi1")

    # PackedBlockTypes.default preserves already-refined ResidueType instances verbatim.
    rts_ref = ResidueTypeSet.from_database(patched)
    ref_lys = next(r for r in rts_ref.residue_types if r.name == "LYS")
    ref_lys.custom_note = "preserve"
    edited_row = ref_lys.ordered_torsions[0][::-1].copy()
    ref_lys.ordered_torsions[0] = edited_row
    refined_db = attr.evolve(patched, residues=tuple(rts_ref.residue_types))
    pbt_def = PackedBlockTypes.default(refined_db, device=torch.device("cpu"))
    got_lys = next(r for r in pbt_def.active_block_types if r.name == "LYS")
    assert got_lys is ref_lys
    assert getattr(got_lys, "custom_note", None) == "preserve"
    np.testing.assert_array_equal(got_lys.ordered_torsions[0], edited_row)

    # Single-block torsion_requests on a huge block_type_ind table must not materialize the whole table.
    import tracemalloc

    big_bti = np.zeros((4096, 1024), dtype=np.int32)
    tracemalloc.start()
    reqs_one = query.torsion_requests(
        [ala, leu], big_bti, poses=0, blocks=0, names="phi"
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert reqs_one == [(0, 0, 0, "phi")]
    assert peak < 100_000
