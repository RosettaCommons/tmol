"""CPU contracts for tmol_core.pose.query and tmol_core.io.structure_io."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch

import tmol
from tmol_core.io.structure_io import (
    _format_from_contents,
    _infer_format,
    atom_array_from_file,
    file_from_atom_array,
    load_sliced_atom_array,
)
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.pose.query import (
    atom_for_residue_label,
    atom_label,
    block_for_residue_label,
    blocks_for_residue_labels,
    constraint_atoms_for_labels,
    get_ligand_mask,
    get_named_torsions,
    get_polymer_type_mask,
    get_sequence,
    get_torsion_names,
    metal_blocks,
    residue_label,
    select_blocks_from_pose_stack,
)


def test_pose_query_selections_labels_masks_and_torsions(ubq_pdb):
    device = torch.device("cpu")
    p1 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=3, optimize_hydrogens=False
    )
    p2 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=4, optimize_hydrogens=False
    )
    stacked = PoseStackBuilder.from_poses([p1, p2], device=device)

    # Sequence, masks, metal blocks, and PDB labels.
    assert get_sequence(stacked, 0) == "MQI"
    assert get_sequence(stacked, 1) == "MQIF"
    assert not bool(get_ligand_mask(stacked).any())
    assert int(get_polymer_type_mask(stacked, "amino_acid").sum()) == 7
    assert metal_blocks(stacked, 0) == []
    assert residue_label(stacked, 0, 1) == "A 2 GLN"
    assert atom_label(stacked, 0, 0) == "A 1 MET N"

    # Block and atom lookups by author labels + error guards.
    assert block_for_residue_label(stacked, 0, "A", "2") == 1
    with pytest.raises(ValueError, match="invalid residue id"):
        block_for_residue_label(stacked, 0, "A", "bad")
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(stacked, 0, "Z", "99")

    batch_blocks = blocks_for_residue_labels(
        stacked, 0, "A", torch.tensor([1, 3, 99], dtype=torch.int64)
    )
    assert batch_blocks.tolist() == [0, 2, -1]

    triple = atom_for_residue_label(stacked, 0, "A", "2", "CA")
    assert triple.dtype == torch.int32 and triple[:2].tolist() == [0, 1]
    with pytest.raises(ValueError, match="has no atom"):
        atom_for_residue_label(stacked, 0, "A", "2", "NO_SUCH_ATOM")

    pair = constraint_atoms_for_labels(
        stacked, [(0, "A", "1", "CA"), (0, "A", "2", "CA")]
    )
    assert pair.shape == (2, 3) and pair.dtype == torch.int32
    with pytest.raises(ValueError, match="1 to 4 atoms"):
        constraint_atoms_for_labels(stacked, [])

    # Selection string DSL: wildcards, negation, ranges, multi-clause union, padding exclusion,
    # and insertion-code ordering.
    stacked.pdb_info.residue_insertion_codes[1, 1] = "A"
    stacked.pdb_info.residue_labels[1, 1] = 1
    assert select_blocks_from_pose_stack(stacked, "[*, *, *]").sum().item() == 7
    assert select_blocks_from_pose_stack(stacked, "[0, A, 1-2]").tolist()[0] == [
        True,
        True,
        False,
        False,
    ]
    assert select_blocks_from_pose_stack(stacked, "[1, ~B, 1-1A]").tolist()[1] == [
        True,
        True,
        False,
        False,
    ]
    assert select_blocks_from_pose_stack(
        stacked, "[0, A, 1], [1, AB, 3-4]"
    ).tolist() == [
        [True, False, False, False],
        [False, False, True, True],
    ]
    assert select_blocks_from_pose_stack(stacked, "[9, *, *]").sum().item() == 0

    for bad_sel, msg in [
        ("0,A,1", "invalid selection string"),
        ("[0,A]", "3 comma-separated fields"),
        ("[abc,A,1]", "invalid poses field"),
        ("[0,A!,1]", "invalid chains field"),
        ("[0,A,bad]", "invalid residues field"),
    ]:
        with pytest.raises(ValueError, match=msg):
            select_blocks_from_pose_stack(stacked, bad_sel)

    # Named torsions: scalar, dict, nested list, paired poses/blocks, and validation errors.
    t_names = get_torsion_names(stacked, 0, 1)
    assert "phi" in t_names and "chi1" in t_names
    with pytest.raises(ValueError, match="not a real block"):
        get_torsion_names(stacked, 0, 3)

    phi_deg = get_named_torsions(stacked, 0, 1, "phi", degrees=True)
    phi_rad = get_named_torsions(stacked, 0, 1, "phi", degrees=False)
    assert isinstance(phi_deg, float)
    assert phi_deg == pytest.approx(np.degrees(phi_rad), rel=1e-5, abs=1e-5)

    res_dict = get_named_torsions(stacked, 0, 1, ["phi", "psi"])
    assert set(res_dict) == {"phi", "psi"}

    nested = get_named_torsions(stacked, [0, 1], [1, 2], ["chi1", "chi1"])
    assert "chi1" in nested[0][1] and "chi1" in nested[1][2]

    all_nested = get_named_torsions(stacked)
    assert len(all_nested) == 2 and all_nested[0][3] == {}

    with pytest.raises(ValueError, match="same length"):
        get_named_torsions(stacked, [0, 1], [1])
    with pytest.raises(ValueError, match="not a real block"):
        get_named_torsions(stacked, 0, 3, "phi")
    with pytest.raises(ValueError, match="has no torsion"):
        get_named_torsions(stacked, 0, 1, "not_a_torsion")


def test_structure_io_format_inference_and_cif_pdb_roundtrips(ubq_pdb, tmp_path):
    # Extension and content format inference.
    assert _infer_format("model.cif.gz") == "cif"
    assert _infer_format("model.pdb.zst") == "pdb"
    assert _format_from_contents("@<TRIPOS>MOLECULE\n") == "mol2"
    assert _format_from_contents("data_1abc\n_atom_site.id 1\n") == "cif"
    assert _format_from_contents("mol\n  0  0  0  0  0  0 V2000\nM  END\n") == "sdf"
    assert _format_from_contents("ATOM      1  N   ALA A   1\n") == "pdb"
    assert _format_from_contents("   \n") is None
    assert _infer_format(io.BytesIO(b"\x80\x81\x82binary")) == "cif"

    with pytest.raises(ValueError, match="Cannot infer the structure format"):
        _infer_format(io.StringIO("not a molecular file"))

    # Read from stream + write PDB and CIF text/path roundtrips.
    small_lines = [ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:30]
    pdb_text = "\n".join(small_lines) + "\nEND\n"
    arr_stream = atom_array_from_file(io.StringIO(pdb_text))
    assert len(arr_stream) > 0

    with pytest.raises(ValueError, match="Pass file_format="):
        file_from_atom_array(arr_stream)
    with pytest.raises(ValueError, match="file_format must be one of"):
        file_from_atom_array(arr_stream, file_format="mol2")  # type: ignore[arg-type]

    # Exercise _number_label_seq_ids with insertion codes and CIF/PDB roundtrips.
    arr_ins = arr_stream.copy()
    arr_ins.ins_code[arr_ins.res_id == arr_ins.res_id[0]] = "A"
    cif_path = tmp_path / "roundtrip.cif"
    assert file_from_atom_array(arr_ins, path=cif_path) == cif_path
    assert "data_tmol" in cif_path.read_text()
    arr_ins_back = atom_array_from_file(cif_path)
    assert len(arr_ins_back) == len(arr_ins)
    np.testing.assert_allclose(arr_ins_back.coord, arr_ins.coord, atol=1e-4)
    first_res = arr_ins_back.res_id == arr_ins.res_id[0]
    assert set(arr_ins_back.ins_code[first_res].tolist()) == {"A"}

    pdb_out = file_from_atom_array(arr_stream, file_format="pdb")
    assert isinstance(pdb_out, str) and "ATOM  " in pdb_out
    arr_pdb_back = atom_array_from_file(io.StringIO(pdb_out), file_format="pdb")
    assert len(arr_pdb_back) == len(arr_stream)
    np.testing.assert_allclose(arr_pdb_back.coord, arr_stream.coord, atol=1e-3)

    # Exercise _declare_links_without_valence on nucleic acid (phosphorus links) and verify readback.
    dna_cif = Path(__file__).parents[1] / "data" / "cif" / "1BNA.cif"
    dna_arr = load_sliced_atom_array(dna_cif, residue_start=0, residue_end=3)
    dna_cif_text = file_from_atom_array(dna_arr, file_format="cif")
    assert "_struct_conn.conn_type_id" in dna_cif_text

    dna_back = atom_array_from_file(io.StringIO(dna_cif_text), file_format="cif")

    def _inter_residue_p_links(arr):
        links = set()
        for i, j, _ in arr.bonds.as_array():
            if arr.res_id[i] == arr.res_id[j]:
                continue
            if arr.element[i] == "P" or arr.element[j] == "P":
                end_i = (
                    str(arr.chain_id[i]),
                    int(arr.res_id[i]),
                    str(arr.atom_name[i]),
                )
                end_j = (
                    str(arr.chain_id[j]),
                    int(arr.res_id[j]),
                    str(arr.atom_name[j]),
                )
                links.add(tuple(sorted((end_i, end_j))))
        return links

    expected_p_links = _inter_residue_p_links(dna_arr)
    assert len(expected_p_links) == 2
    assert _inter_residue_p_links(dna_back) == expected_p_links


def test_cif_roundtrip_preserves_duplicate_res_ids_with_insertion_codes(
    tmp_path, torch_device
):
    import biotite.structure as struc
    import tmol

    ps = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    aa = tmol.atom_array_from_pose_stack(ps)
    rs = struc.get_residue_starts(aa, add_exclusive_stop=True)
    for i, (s, e) in enumerate(zip(rs[:-1], rs[1:])):
        aa.chain_id[s:e] = "A"
        aa.res_id[s:e] = [10, 10, 10, 11][i]
        aa.ins_code[s:e] = ["", "A", "B", ""][i]
    ps_ins = tmol.pose_stack_from_atom_array(aa, device=torch_device)

    cif_path = tmp_path / "ins_codes.cif"
    tmol.file_from_pose_stack(ps_ins, cif_path)
    ps_back = tmol.pose_stack_from_file(cif_path, device=torch_device)
    np.testing.assert_array_equal(ps_back.pdb_info.residue_labels[0], [10, 10, 10, 11])
    np.testing.assert_array_equal(
        ps_back.pdb_info.residue_insertion_codes[0], ["", "A", "B", ""]
    )


def test_export_cache_tracks_virtual_atoms_and_connection_bond_orders():
    import copy
    from tmol.io._canonical import _default_canonical_ordering
    from tmol_core.chemical.restypes import BondType

    ps = tmol.extended_pose_stack_from_sequences(["AAA"], device="cpu")
    co = copy.deepcopy(_default_canonical_ordering())
    before = tmol.atom_array_from_pose_stack(ps, canonical_ordering=co)
    assert int((before.atom_name == "CB").sum()) == 3

    co.restypes_virtual_atoms["ALA"] = co.restypes_virtual_atoms.get(
        "ALA", frozenset()
    ) | {"CB"}
    after_virt = tmol.atom_array_from_pose_stack(ps, canonical_ordering=co)
    assert int((after_virt.atom_name == "CB").sum()) == 0

    bt = ps.packed_block_types.active_block_types[int(ps.block_type_ind64[0, 1])]
    up = bt.connection_to_cidx["up"]
    cold_before = tmol.atom_array_from_pose_stack(ps)
    res_ids = np.unique(cold_before.res_id)
    c_idx = int(
        np.flatnonzero(
            (cold_before.res_id == res_ids[1]) & (cold_before.atom_name == "C")
        )[0]
    )
    assert int(cold_before.charge[c_idx]) == 0

    orders = bt.connection_bond_types.copy()
    orders[up] = int(BondType.DOUBLE)
    bt.connection_bond_types = orders
    warm_after = tmol.atom_array_from_pose_stack(ps)
    assert int(warm_after.charge[c_idx]) == 1


def test_protonation_cache_tracks_residue_property_mutation():
    import copy
    import attr
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.io.canonical_ordering import CanonicalOrdering, ordered_set
    from tmol_core.io.protonation import select_protonation_variants_host

    oset = ordered_set(["b", "a", "b"])
    oset.add("c")
    assert oset.ordered_vals == ["b", "a", "c"]

    base = default_patched_chemical_database()
    ref = copy.copy(next(r for r in base.residues if r.name == "TYR"))
    dep = copy.copy(next(r for r in base.residues if r.name == "TYR_DEP"))
    db = attr.evolve(base, residues=(ref, dep))
    co = CanonicalOrdering.from_chemdb(db)
    amap = co.restypes_atom_index_mapping["TYR"]
    rt = np.array([[co.restype_index("TYR")]])
    present = np.zeros((1, 1, co.max_n_canonical_atoms), dtype=bool)
    present[0, 0, [amap[a.name] for a in ref.atoms if a.name != "HH"]] = True

    before = int(
        select_protonation_variants_host(co, db, rt, np.zeros_like(rt), present).item()
    )
    assert before == 4

    dep.properties = attr.evolve(dep.properties, protonation=ref.properties.protonation)
    warm_after = int(
        select_protonation_variants_host(co, db, rt, np.zeros_like(rt), present).item()
    )
    assert warm_after == 0


def test_canonical_mapping_rejects_duplicate_atom_at_numpy_int64_slot_64():
    import copy
    import attr
    import biotite.structure as struc
    from tmol.io._canonical import _default_canonical_ordering
    from tmol.io._pose_stack_from_biotite import canonical_form_from_biotite

    ps = tmol.extended_pose_stack_from_sequences(["AA"], device="cpu")
    aa = tmol.atom_array_from_pose_stack(ps)
    co = copy.deepcopy(_default_canonical_ordering())
    names = co.restypes_ordered_atom_names["ALA"]
    tab = co.restypes_atom_index_mapping["ALA"]
    old = tab["CB"]
    names.extend(f"CUSTOM{i}" for i in range(len(names), 65))
    names[64], names[old] = names[old], names[64]
    tab.update({n: np.int64(i) for i, n in enumerate(names)})
    co = attr.evolve(co, max_n_canonical_atoms=max(65, co.max_n_canonical_atoms))

    cb_idx = int(np.flatnonzero(aa.atom_name == "CB")[0])
    dup = struc.concatenate(
        [aa[: cb_idx + 1], aa[cb_idx : cb_idx + 1], aa[cb_idx + 1 :]]
    )
    dup.coord[cb_idx + 1] += 1.0
    with pytest.raises(
        ValueError, match="Multiple input atoms map to canonical atom 64"
    ):
        canonical_form_from_biotite(dup, canonical_ordering=co, device="cpu")
