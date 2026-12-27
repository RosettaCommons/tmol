"""Roundtrip and edge-case tests for PDB writing/parsing and residue block preparation."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tmol
from tmol_core.pose.builder import PoseStackBuilder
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
    assert len(labels_30) == 30
    assert len(set(labels_30.tolist())) == 30


def test_pdb_writing_and_parsing_roundtrip_single_and_multi_model(ubq_pdb, tmp_path):
    device = torch.device("cpu")
    p1 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=4, optimize_hydrogens=False
    )
    p2 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=3, optimize_hydrogens=False
    )
    stacked = PoseStackBuilder.from_poses([p1, p2], device=device)

    # Structured atom records with and without explicit labels / insertion codes.
    pbt = stacked.packed_block_types
    with_labels = structured_atom_records(
        pbt.active_block_types,
        pbt.n_atoms.numpy(),
        pbt.max_n_atoms,
        stacked.chain_id.numpy(),
        stacked.block_type_ind.numpy(),
        stacked.coords.numpy(),
        stacked.block_coord_offset.numpy(),
        stacked.pdb_info.residue_labels,
        stacked.pdb_info.residue_insertion_codes,
        stacked.pdb_info.chain_labels,
        stacked.pdb_info.atom_occupancy,
        stacked.pdb_info.atom_b_factor,
    )
    without_labels = structured_atom_records(
        pbt.active_block_types,
        pbt.n_atoms.numpy(),
        pbt.max_n_atoms,
        stacked.chain_id.numpy(),
        stacked.block_type_ind.numpy(),
        stacked.coords.numpy(),
        stacked.block_coord_offset.numpy(),
        None,
        None,
        None,
        stacked.pdb_info.atom_occupancy,
        stacked.pdb_info.atom_b_factor,
    )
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
    assert "MODEL        1\n" in multi_text
    assert "MODEL        2\n" in multi_text
    assert multi_text.count("ENDMDL\n") == 2
    assert multi_text.endswith("END\n")

    single_path = tmp_path / "single.pdb"
    write_dict_pdb(stacked, single_path, pose_index=0)
    single_text = single_path.read_text()
    assert "MODEL" not in single_text
    assert single_text.endswith("END\n")

    # Multi-chain TER insertion and HETATM formatting.
    recs = dict_atom_records(stacked, pose_index=0)
    recs[-1]["chain"] = "B"
    recs[-1]["chaini"] = 1
    recs[-1]["record_name"] = "HETATM"
    ter_text = pdb_string_from_records(recs, multi_model=False)
    assert "\nTER\nHETATM" in ter_text
    assert format_atom_line(recs[-1]).startswith("HETATM")

    # parse_pdb accepts Path, str file path, raw PDB string, and iterable of lines.
    by_path = parse_pdb(single_path)
    by_str_path = parse_pdb(str(single_path))
    by_text = parse_pdb(single_text)
    by_lines = parse_pdb(single_text.splitlines())

    expected_xyz = np.array(
        [[r["x"], r["y"], r["z"]] for r in dict_atom_records(stacked, pose_index=0)]
    )
    for parsed in (by_path, by_str_path, by_text, by_lines):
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
    end = start + int(pbt.n_atoms[bt_idx])
    orig_coords = pose.coords[0, start:end].numpy()
    orig_names = [a.name for a in bt.atoms]

    # Reversed atom order is canonicalized back to block-type atom order.
    reversed_block = SimpleNamespace(
        residue_type=bt.name,
        atom_names=list(reversed(orig_names)),
        coords=orig_coords[::-1].copy(),
    )
    rows, coords, avail = prepare_residue_block_coordinates([[reversed_block]], active)
    assert rows == [[bt_idx]]
    assert avail == [[]]
    np.testing.assert_allclose(coords[0], orig_coords)

    # complete_missing=True allows omitting buildable leaf hydrogens.
    heavy_indices = [i for i, a in enumerate(bt.atoms) if not a.name.startswith("H")]
    heavy_block = SimpleNamespace(
        residue_type=bt.name,
        atom_names=[orig_names[i] for i in heavy_indices],
        coords=orig_coords[heavy_indices],
    )
    rows_m, coords_m, avail_m = prepare_residue_block_coordinates(
        [[heavy_block]], active, complete_missing=True
    )
    assert rows_m == [[bt_idx]]
    assert avail_m[0][0].sum() == len(heavy_indices)
    np.testing.assert_allclose(coords_m[0][avail_m[0][0]], orig_coords[heavy_indices])

    # Unknown residue type.
    with pytest.raises(ValueError, match="absent from context"):
        prepare_residue_block_coordinates(
            [
                [
                    SimpleNamespace(
                        residue_type="NO_SUCH_RES",
                        atom_names=[],
                        coords=np.zeros((0, 3)),
                    )
                ]
            ],
            active,
        )

    # Missing atoms rejected when complete_missing=False; extra and duplicate atoms always rejected.
    with pytest.raises(ValueError, match="atoms must match"):
        prepare_residue_block_coordinates(
            [[heavy_block]], active, complete_missing=False
        )
    with pytest.raises(ValueError, match="atoms must match"):
        prepare_residue_block_coordinates(
            [
                [
                    SimpleNamespace(
                        residue_type=bt.name,
                        atom_names=orig_names + ["BOGUS"],
                        coords=np.zeros((len(orig_names) + 1, 3)),
                    )
                ]
            ],
            active,
        )
    with pytest.raises(ValueError, match="atoms must match"):
        prepare_residue_block_coordinates(
            [
                [
                    SimpleNamespace(
                        residue_type=bt.name,
                        atom_names=[orig_names[0]] + orig_names[:-1],
                        coords=orig_coords,
                    )
                ]
            ],
            active,
        )

    # Non-finite or wrong-shape coordinates rejected.
    bad_coords = orig_coords.copy()
    bad_coords[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite with shape"):
        prepare_residue_block_coordinates(
            [
                [
                    SimpleNamespace(
                        residue_type=bt.name, atom_names=orig_names, coords=bad_coords
                    )
                ]
            ],
            active,
        )
    with pytest.raises(ValueError, match="finite with shape"):
        prepare_residue_block_coordinates(
            [
                [
                    SimpleNamespace(
                        residue_type=bt.name,
                        atom_names=orig_names,
                        coords=orig_coords[:, :2],
                    )
                ]
            ],
            active,
        )

    # Missing non-leaf backbone atom rejected unless build_missing_context=True.
    no_ca = [i for i, n in enumerate(orig_names) if n != "CA"]
    no_ca_block = SimpleNamespace(
        residue_type=bt.name,
        atom_names=[orig_names[i] for i in no_ca],
        coords=orig_coords[no_ca],
    )
    with pytest.raises(ValueError, match="missing non-leaf atoms"):
        prepare_residue_block_coordinates(
            [[no_ca_block]], active, complete_missing=True, build_missing_context=False
        )
