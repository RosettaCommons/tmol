"""Roundtrip and edge-case tests for PDB writing/parsing and residue block preparation."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tmol
from tmol_core.io.pdb_parsing import parse_pdb
from tmol_core.io.pdb_writing import (
    default_chain_labels,
    dict_atom_records,
    format_atom_line,
    format_atom_name,
    pdb_string_from_records,
    structured_atom_records,
    write_dict_pdb,
)
from tmol_core.io.residue_blocks import prepare_residue_block_coordinates
from tmol_core.pose.builder import PoseStackBuilder


def _structured(stacked, *, with_labels: bool):
    pbt, info = stacked.packed_block_types, stacked.pdb_info
    return structured_atom_records(
        pbt.active_block_types,
        pbt.n_atoms.numpy(),
        pbt.max_n_atoms,
        stacked.chain_id.numpy(),
        stacked.block_type_ind.numpy(),
        stacked.coords.numpy(),
        stacked.block_coord_offset.numpy(),
        info.residue_labels if with_labels else None,
        info.residue_insertion_codes if with_labels else None,
        info.chain_labels if with_labels else None,
        info.atom_occupancy,
        info.atom_b_factor,
    )


def _block(residue_type, atom_names, coords):
    return SimpleNamespace(
        residue_type=residue_type, atom_names=atom_names, coords=coords
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "    "),
        ("   ", "    "),
        ("CA", " CA "),
        ("N", " N  "),
        ("HG11", "HG11"),
        ("FE", "FE  "),
        ("ZN", "ZN  "),
    ],
)
def test_format_atom_name_and_default_chain_labels(raw, expected):
    assert format_atom_name(raw) == expected
    labels_26 = default_chain_labels(26)
    assert labels_26.tolist() == [chr(ord("A") + i) for i in range(26)]
    labels_30 = default_chain_labels(30)
    assert len(labels_30) == 30 and len(set(labels_30.tolist())) == 30


def test_pdb_writing_and_parsing_roundtrip_single_and_multi_model(ubq_pdb, tmp_path):
    device = torch.device("cpu")
    p1 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=4, optimize_hydrogens=False
    )
    p2 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=3, optimize_hydrogens=False
    )
    stacked = PoseStackBuilder.from_poses([p1, p2], device=device)

    with_labels = _structured(stacked, with_labels=True)
    without_labels = _structured(stacked, with_labels=False)
    assert len(with_labels) == len(without_labels) > 0
    assert set(with_labels["modeli"].tolist()) == {0, 1}
    assert set(without_labels["chain"].tolist()) == {"A"}
    # Atom indices restart at 1 for each model even when virtual atoms are stripped.
    for model_idx in (0, 1):
        model_atoms = with_labels[with_labels["modeli"] == model_idx]["atomi"]
        np.testing.assert_array_equal(model_atoms, np.arange(1, len(model_atoms) + 1))

    # Multi-model PDB via StringIO and single-model PDB via Path.
    multi_buf = StringIO()
    write_dict_pdb(stacked, multi_buf, pose_index=None)
    multi_text = multi_buf.getvalue()
    assert "MODEL        1\n" in multi_text and "MODEL        2\n" in multi_text
    assert multi_text.count("ENDMDL\n") == 2 and multi_text.endswith("END\n")

    single_path = tmp_path / "single.pdb"
    write_dict_pdb(stacked, single_path, pose_index=0)
    single_text = single_path.read_text()
    assert "MODEL" not in single_text and single_text.endswith("END\n")

    # Multi-chain TER insertion and HETATM formatting.
    recs = dict_atom_records(stacked, pose_index=0)
    recs[-1].update(chain="B", chaini=1, record_name="HETATM")
    assert "\nTER\nHETATM" in pdb_string_from_records(recs, multi_model=False)
    assert format_atom_line(recs[-1]).startswith("HETATM")

    # parse_pdb accepts Path, str file path, raw PDB string, and iterable of lines.
    expected_xyz = np.array(
        [[r["x"], r["y"], r["z"]] for r in dict_atom_records(stacked, pose_index=0)]
    )
    parsed_results = [
        parse_pdb(src)
        for src in (
            single_path,
            str(single_path),
            single_text,
            single_text.splitlines(),
        )
    ]
    for parsed in parsed_results:
        assert len(parsed["atom_name"]) == len(expected_xyz)
        np.testing.assert_allclose(parsed["coords"], expected_xyz, atol=2e-3)
        assert "_atom_array" in parsed


def test_prepare_residue_block_coordinates_reordering_completion_and_errors(ubq_pdb):
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch.device("cpu"), residue_end=3, optimize_hydrogens=False
    )
    pbt = pose.packed_block_types
    active = pbt.active_block_types
    bt_idx = int(pose.block_type_ind[0, 1])
    bt = active[bt_idx]
    start = int(pose.block_coord_offset[0, 1])
    orig_coords = pose.coords[0, start : start + int(pbt.n_atoms[bt_idx])].numpy()
    orig_names = [a.name for a in bt.atoms]

    # Reversed atom order is canonicalized back to block-type atom order.
    rows, coords, avail = prepare_residue_block_coordinates(
        [[_block(bt.name, list(reversed(orig_names)), orig_coords[::-1].copy())]],
        active,
    )
    assert rows == [[bt_idx]] and avail == [[]]
    np.testing.assert_allclose(coords[0], orig_coords)

    # complete_missing=True allows omitting buildable leaf hydrogens.
    heavy_indices = [i for i, a in enumerate(bt.atoms) if not a.name.startswith("H")]
    heavy_block = _block(
        bt.name, [orig_names[i] for i in heavy_indices], orig_coords[heavy_indices]
    )
    rows_m, coords_m, avail_m = prepare_residue_block_coordinates(
        [[heavy_block]], active, complete_missing=True
    )
    assert rows_m == [[bt_idx]] and avail_m[0][0].sum() == len(heavy_indices)
    np.testing.assert_allclose(coords_m[0][avail_m[0][0]], orig_coords[heavy_indices])

    bad_coords = orig_coords.copy()
    bad_coords[0, 0] = np.nan
    no_ca = [i for i, n in enumerate(orig_names) if n != "CA"]
    for block, kwargs, match in (
        (_block("NO_SUCH_RES", [], np.zeros((0, 3))), {}, "absent from context"),
        (heavy_block, {"complete_missing": False}, "atoms must match"),
        (
            _block(bt.name, orig_names + ["BOGUS"], np.zeros((len(orig_names) + 1, 3))),
            {},
            "atoms must match",
        ),
        (
            _block(bt.name, [orig_names[0]] + orig_names[:-1], orig_coords),
            {},
            "atoms must match",
        ),
        (_block(bt.name, orig_names, bad_coords), {}, "finite with shape"),
        (_block(bt.name, orig_names, orig_coords[:, :2]), {}, "finite with shape"),
        (
            _block(bt.name, [orig_names[i] for i in no_ca], orig_coords[no_ca]),
            {"complete_missing": True, "build_missing_context": False},
            "missing non-leaf atoms",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            prepare_residue_block_coordinates([[block]], active, **kwargs)
