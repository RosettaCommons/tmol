"""Tests for the dataset-driven parity manifest loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.core.ligand import (
    LigandParityEntry,
    default_dataset_manifest,
    load_parity_manifest,
)
from tests.data import data_path

_GROUND_TRUTH = data_path("ligand_ground_truth")


def _write_manifest(tmp_path, records: list, *, wrap: bool = True) -> Path:
    params = tmp_path / "m.params"
    params.write_text("NAME m\nATOM C1 CT X 0.0\n")
    for rec in records:
        rec.setdefault("params", "m.params")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"molecules": records} if wrap else records))
    return manifest


def test_seed_entries_are_smiles_only() -> None:
    seed_entries = load_parity_manifest()
    assert len(seed_entries) >= 2 and {"ref1", "ref2"} <= {e.name for e in seed_entries}
    for entry in seed_entries:
        assert entry.mol2 is None and not entry.has_mol2
        assert entry.input_smiles and entry.expected_prot_smiles
        assert entry.params.exists() and entry.charge_mode == "auto"


def test_manifest_load_resolves_relative_paths(tmp_path) -> None:
    (tmp_path / "lig.mol2").write_text("@<TRIPOS>MOLECULE\nx\n")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "x",
                "input_smiles": "C",
                "expected_prot_smiles": "C",
                "mol2": "lig.mol2",
                "charge_mode": "auto",
                "expected_unsupported_fields": ["CUT_BOND"],
            }
        ],
    )
    entries = load_parity_manifest(manifest)
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, LigandParityEntry) and entry.has_mol2
    assert entry.mol2 == tmp_path / "lig.mol2" and entry.params == tmp_path / "m.params"
    assert entry.expected_unsupported_fields == ("CUT_BOND",)


def test_manifest_accepts_bare_list(tmp_path) -> None:
    bare = _write_manifest(
        tmp_path,
        [{"name": "x", "input_smiles": "C", "expected_prot_smiles": "C"}],
        wrap=False,
    )
    assert len(load_parity_manifest(bare)) == 1


def test_entry_count_grows_with_manifest(tmp_path) -> None:
    one = _write_manifest(
        tmp_path, [{"name": "a", "input_smiles": "C", "expected_prot_smiles": "C"}]
    )
    assert len(load_parity_manifest(one)) == 1
    two_dir = tmp_path / "two"
    two_dir.mkdir()
    two = _write_manifest(
        two_dir,
        [
            {"name": "a", "input_smiles": "C", "expected_prot_smiles": "C"},
            {"name": "b", "input_smiles": "N", "expected_prot_smiles": "N"},
        ],
    )
    assert len(load_parity_manifest(two)) == 2


@pytest.mark.parametrize(
    "case, exc, match",
    [
        ("missing_prot", ValueError, "expected_prot_smiles"),
        ("missing_params", FileNotFoundError, None),
        ("missing_mol2", FileNotFoundError, None),
        ("missing_manifest", FileNotFoundError, None),
    ],
)
def test_manifest_rejection_cases(tmp_path, case, exc, match) -> None:
    if case == "missing_manifest":
        path = _GROUND_TRUTH / "no_such_manifest.json"
    elif case == "missing_params":
        path = tmp_path / "manifest.json"
        path.write_text(
            json.dumps(
                {
                    "molecules": [
                        {
                            "name": "x",
                            "input_smiles": "C",
                            "expected_prot_smiles": "C",
                            "params": "does_not_exist.params",
                        }
                    ]
                }
            )
        )
    elif case == "missing_prot":
        path = _write_manifest(tmp_path, [{"name": "x", "input_smiles": "C"}])
    else:
        path = _write_manifest(
            tmp_path,
            [
                {
                    "name": "x",
                    "input_smiles": "C",
                    "expected_prot_smiles": "C",
                    "mol2": "ghost.mol2",
                }
            ],
        )
    with pytest.raises(exc, match=match):
        load_parity_manifest(path)


@pytest.mark.skipif(
    not default_dataset_manifest().exists(),
    reason="DUD80 dataset manifest not present (git-ignored)",
)
def test_dud80_manifest_loads_all_paired_entries() -> None:
    entries = load_parity_manifest(default_dataset_manifest())
    assert len(entries) == 80
    for entry in entries:
        assert entry.has_mol2 and entry.mol2.exists() and entry.params.exists()
        assert entry.charge_mode == "auto"
