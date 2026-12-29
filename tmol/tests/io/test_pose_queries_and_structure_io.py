"""CPU contracts for tmol_core.pose.query and tmol_core.io.structure_io."""

from __future__ import annotations

import copy
import io
from pathlib import Path

import attr
import biotite.structure as struc
import numpy as np
import pytest
import torch

import tmol
from tmol.io._canonical import _default_canonical_ordering
from tmol.io._pose_stack_from_biotite import canonical_form_from_biotite
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import BondType
from tmol_core.io.canonical_ordering import CanonicalOrdering, ordered_set
from tmol_core.io.protonation import select_protonation_variants_host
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
    stacked = PoseStackBuilder.from_poses(
        [
            tmol.pose_stack_from_file(
                ubq_pdb, device=device, residue_end=n, optimize_hydrogens=False
            )
            for n in (3, 4)
        ],
        device=device,
    )
    assert get_sequence(stacked, 0) == "MQI" and get_sequence(stacked, 1) == "MQIF"
    assert not bool(get_ligand_mask(stacked).any())
    assert int(get_polymer_type_mask(stacked, "amino_acid").sum()) == 7
    assert metal_blocks(stacked, 0) == []
    assert residue_label(stacked, 0, 1) == "A 2 GLN"
    assert atom_label(stacked, 0, 0) == "A 1 MET N"

    assert block_for_residue_label(stacked, 0, "A", "2") == 1
    for chain, res_id, msg in (
        ("A", "bad", "invalid residue id"),
        ("Z", "99", "no block found"),
    ):
        with pytest.raises(ValueError, match=msg):
            block_for_residue_label(stacked, 0, chain, res_id)
    assert blocks_for_residue_labels(
        stacked, 0, "A", torch.tensor([1, 3, 99], dtype=torch.int64)
    ).tolist() == [0, 2, -1]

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
    ).tolist() == [[True, False, False, False], [False, False, True, True]]
    assert select_blocks_from_pose_stack(stacked, "[9, *, *]").sum().item() == 0
    for bad_sel, msg in (
        ("0,A,1", "invalid selection string"),
        ("[0,A]", "3 comma-separated fields"),
        ("[abc,A,1]", "invalid poses field"),
        ("[0,A!,1]", "invalid chains field"),
        ("[0,A,bad]", "invalid residues field"),
    ):
        with pytest.raises(ValueError, match=msg):
            select_blocks_from_pose_stack(stacked, bad_sel)

    assert {"phi", "chi1"} <= set(get_torsion_names(stacked, 0, 1))
    with pytest.raises(ValueError, match="not a real block"):
        get_torsion_names(stacked, 0, 3)

    phi_deg = get_named_torsions(stacked, 0, 1, "phi", degrees=True)
    phi_rad = get_named_torsions(stacked, 0, 1, "phi", degrees=False)
    assert isinstance(phi_deg, float)
    assert phi_deg == pytest.approx(np.degrees(phi_rad), rel=1e-5, abs=1e-5)
    assert set(get_named_torsions(stacked, 0, 1, ["phi", "psi"])) == {"phi", "psi"}
    nested = get_named_torsions(stacked, [0, 1], [1, 2], ["chi1", "chi1"])
    assert "chi1" in nested[0][1] and "chi1" in nested[1][2]
    all_nested = get_named_torsions(stacked)
    assert len(all_nested) == 2 and all_nested[0][3] == {}
    for args, msg in (
        (([0, 1], [1]), "same length"),
        ((0, 3, "phi"), "not a real block"),
        ((0, 1, "not_a_torsion"), "has no torsion"),
    ):
        with pytest.raises(ValueError, match=msg):
            get_named_torsions(stacked, *args)


def test_structure_io_format_inference_and_cif_pdb_roundtrips(ubq_pdb, tmp_path):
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

    small_lines = [ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:30]
    arr_stream = atom_array_from_file(io.StringIO("\n".join(small_lines) + "\nEND\n"))
    assert len(arr_stream) > 0
    with pytest.raises(ValueError, match="Pass file_format="):
        file_from_atom_array(arr_stream)
    with pytest.raises(ValueError, match="file_format must be one of"):
        file_from_atom_array(arr_stream, file_format="mol2")  # type: ignore[arg-type]

    arr_ins = arr_stream.copy()
    arr_ins.ins_code[arr_ins.res_id == arr_ins.res_id[0]] = "A"
    cif_path = tmp_path / "roundtrip.cif"
    assert file_from_atom_array(arr_ins, path=cif_path) == cif_path
    assert "data_tmol" in cif_path.read_text()
    arr_ins_back = atom_array_from_file(cif_path)
    assert len(arr_ins_back) == len(arr_ins)
    np.testing.assert_allclose(arr_ins_back.coord, arr_ins.coord, atol=1e-4)
    assert set(
        arr_ins_back.ins_code[arr_ins_back.res_id == arr_ins.res_id[0]].tolist()
    ) == {"A"}

    pdb_out = file_from_atom_array(arr_stream, file_format="pdb")
    assert isinstance(pdb_out, str) and "ATOM  " in pdb_out
    arr_pdb_back = atom_array_from_file(io.StringIO(pdb_out), file_format="pdb")
    assert len(arr_pdb_back) == len(arr_stream)
    np.testing.assert_allclose(arr_pdb_back.coord, arr_stream.coord, atol=1e-3)

    dna_arr = load_sliced_atom_array(
        Path(__file__).parents[1] / "data" / "cif" / "1BNA.cif",
        residue_start=0,
        residue_end=3,
    )
    dna_cif_text = file_from_atom_array(dna_arr, file_format="cif")
    assert "_struct_conn.conn_type_id" in dna_cif_text
    dna_back = atom_array_from_file(io.StringIO(dna_cif_text), file_format="cif")

    def _p_links(arr):
        return {
            tuple(
                sorted(
                    (
                        (
                            str(arr.chain_id[i]),
                            int(arr.res_id[i]),
                            str(arr.atom_name[i]),
                        ),
                        (
                            str(arr.chain_id[j]),
                            int(arr.res_id[j]),
                            str(arr.atom_name[j]),
                        ),
                    )
                )
            )
            for i, j, _ in arr.bonds.as_array()
            if arr.res_id[i] != arr.res_id[j]
            and "P" in (arr.element[i], arr.element[j])
        }

    expected_links = _p_links(dna_arr)
    assert len(expected_links) == 2 and _p_links(dna_back) == expected_links


def test_cif_roundtrip_preserves_duplicate_res_ids_with_insertion_codes(
    tmp_path, torch_device
):
    ps = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    aa = tmol.atom_array_from_pose_stack(ps)
    rs = struc.get_residue_starts(aa, add_exclusive_stop=True)
    for i, (s, e) in enumerate(zip(rs[:-1], rs[1:])):
        aa.chain_id[s:e] = "A"
        aa.res_id[s:e] = [10, 10, 10, 11][i]
        aa.ins_code[s:e] = ["", "A", "B", ""][i]
    cif_path = tmp_path / "ins_codes.cif"
    tmol.file_from_pose_stack(
        tmol.pose_stack_from_atom_array(aa, device=torch_device), cif_path
    )
    ps_back = tmol.pose_stack_from_file(cif_path, device=torch_device)
    np.testing.assert_array_equal(ps_back.pdb_info.residue_labels[0], [10, 10, 10, 11])
    np.testing.assert_array_equal(
        ps_back.pdb_info.residue_insertion_codes[0], ["", "A", "B", ""]
    )


def test_export_cache_tracks_virtual_atoms_and_connection_bond_orders():
    ps = tmol.extended_pose_stack_from_sequences(["AAA"], device="cpu")
    co = copy.deepcopy(_default_canonical_ordering())
    assert (
        int(
            (
                tmol.atom_array_from_pose_stack(ps, canonical_ordering=co).atom_name
                == "CB"
            ).sum()
        )
        == 3
    )
    co.restypes_virtual_atoms["ALA"] = co.restypes_virtual_atoms.get(
        "ALA", frozenset()
    ) | {"CB"}
    assert (
        int(
            (
                tmol.atom_array_from_pose_stack(ps, canonical_ordering=co).atom_name
                == "CB"
            ).sum()
        )
        == 0
    )

    bt = ps.packed_block_types.active_block_types[int(ps.block_type_ind64[0, 1])]
    cold = tmol.atom_array_from_pose_stack(ps)
    c_idx = int(
        np.flatnonzero(
            (cold.res_id == np.unique(cold.res_id)[1]) & (cold.atom_name == "C")
        )[0]
    )
    assert int(cold.charge[c_idx]) == 0
    orders = bt.connection_bond_types.copy()
    orders[bt.connection_to_cidx["up"]] = int(BondType.DOUBLE)
    bt.connection_bond_types = orders
    assert int(tmol.atom_array_from_pose_stack(ps).charge[c_idx]) == 1


def test_protonation_cache_tracks_residue_property_mutation():
    oset = ordered_set(["b", "a", "b"])
    oset.add("c")
    assert oset.ordered_vals == ["b", "a", "c"]
    base = default_patched_chemical_database()
    ref = copy.copy(next(r for r in base.residues if r.name == "TYR"))
    dep = copy.copy(next(r for r in base.residues if r.name == "TYR_DEP"))
    db = attr.evolve(base, residues=(ref, dep))
    co_tyr = CanonicalOrdering.from_chemdb(db)
    amap = co_tyr.restypes_atom_index_mapping["TYR"]
    rt = np.array([[co_tyr.restype_index("TYR")]])
    present = np.zeros((1, 1, co_tyr.max_n_canonical_atoms), dtype=bool)
    present[0, 0, [amap[a.name] for a in ref.atoms if a.name != "HH"]] = True
    assert (
        int(
            select_protonation_variants_host(
                co_tyr, db, rt, np.zeros_like(rt), present
            ).item()
        )
        == 4
    )
    dep.properties = attr.evolve(dep.properties, protonation=ref.properties.protonation)
    assert (
        int(
            select_protonation_variants_host(
                co_tyr, db, rt, np.zeros_like(rt), present
            ).item()
        )
        == 0
    )


def test_canonical_mapping_rejects_duplicate_atom_at_numpy_int64_slot_64():
    aa = tmol.atom_array_from_pose_stack(
        tmol.extended_pose_stack_from_sequences(["AA"], device="cpu")
    )
    co64 = copy.deepcopy(_default_canonical_ordering())
    names = co64.restypes_ordered_atom_names["ALA"]
    tab = co64.restypes_atom_index_mapping["ALA"]
    old = tab["CB"]
    names.extend(f"CUSTOM{i}" for i in range(len(names), 65))
    names[64], names[old] = names[old], names[64]
    tab.update({n: np.int64(i) for i, n in enumerate(names)})
    co64 = attr.evolve(co64, max_n_canonical_atoms=max(65, co64.max_n_canonical_atoms))
    cb_idx = int(np.flatnonzero(aa.atom_name == "CB")[0])
    dup = struc.concatenate(
        [aa[: cb_idx + 1], aa[cb_idx : cb_idx + 1], aa[cb_idx + 1 :]]
    )
    dup.coord[cb_idx + 1] += 1.0
    with pytest.raises(
        ValueError, match="Multiple input atoms map to canonical atom 64"
    ):
        canonical_form_from_biotite(dup, canonical_ordering=co64, device="cpu")
