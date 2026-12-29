import errno
import json
from collections import OrderedDict
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest

from tmol_core.ligand import _prep_cache as cache
from tmol_core.ligand import _preparation as preparation
from tmol_core.ligand import _rdkit_backend as backend


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TMOL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TMOL_DISABLE_LIGAND_CACHE", raising=False)
    monkeypatch.setattr(cache, "_VERSION", "test")
    monkeypatch.setattr(backend, "_SEEDED_COORDINATES_GENERATION", 0)
    monkeypatch.setattr(preparation, "_LAST_SEEDED_COORD_GEN", 0)
    monkeypatch.setattr(preparation, "_LIGAND_PREP_CACHE", OrderedDict())


def test_seeded_preparation_disk_cache(tmp_path, monkeypatch):
    def prepare():
        return preparation._prepare_smiles("CCO", "LIG", 7.4, False, 42, None)

    expected = prepare()
    (entry,) = (tmp_path / "ligand").iterdir()
    with patch.object(preparation, "_store", wraps=cache._store) as store:
        assert prepare() == expected
        store.assert_not_called()

        data = entry.read_bytes()
        entry.write_bytes(b"0" * 64 + data[64:])
        assert prepare() == expected
        store.assert_called_once()
        assert cache._load(entry) == expected

    monkeypatch.setenv("TMOL_DISABLE_LIGAND_CACHE", "yes")
    with patch.object(cache, "_checksum", side_effect=AssertionError):
        assert prepare() == expected

    monkeypatch.delenv("TMOL_DISABLE_LIGAND_CACHE")
    entry.unlink()
    with patch.object(
        cache, "NamedTemporaryFile", side_effect=OSError(errno.EROFS, "read-only")
    ) as create:
        assert prepare() == expected
        create.assert_called_once()
    assert not entry.exists()

    with patch.object(
        Path, "mkdir", side_effect=OSError(errno.EROFS, "read-only")
    ) as mkdir:
        assert prepare() == expected
        mkdir.assert_called_once()
    assert not entry.exists()


@pytest.mark.parametrize("from_structure", [False, True])
def test_charged_ring_roundtrip_and_clear(from_structure):
    smiles = "C[NH+]1CCC[C@H]1CO"
    if from_structure:
        ligand = preparation.nonstandard_residue_info_from_smiles_via_mol2(
            smiles, res_name="LIG", ph=7.4, protonate=True, seed=42
        )

    def prepare():
        if from_structure:
            return preparation._prepare_ligand_via_smiles(
                ligand, ph=7.4, protonate=True, seed=42
            )
        return preparation._prepare_smiles(smiles, "LIG", 7.4, True, 42, None)

    expected = prepare()
    assert sum(expected.partial_charges.values()) == pytest.approx(1)
    preparation._LIGAND_PREP_CACHE.clear()
    with patch.object(preparation, "_store", side_effect=AssertionError):
        assert prepare() == expected

    backend._seeded_coordinates.cache_clear()
    with patch.object(preparation, "_load", side_effect=AssertionError):
        regenerated = prepare()
    assert regenerated == expected
    assert regenerated is not expected
    assert backend._seeded_coordinates.cache_info().misses > 0


@pytest.mark.parametrize(
    "target",
    [
        "_generated_geometry._restore_input_geometry",
        "_preparation._prepare_smiles",
        "_rdkit_backend._conformer",
        "_rdkit_backend._seeded_coordinates_cached",
        "_atom_typing._sanitize_tolerant",
        "_detect._nonstandard_residue_info_from_mol2_block",
        "_detect._normalize_radical_oxygens_in_smiles",
        "_preparation._ligand_atom_array_to_rdkit_mol",
        "_preparation._authoritative_charges_by_index",
        "_detect._dimorphite_protonate_smiles",
        "_detect.protonate_at_ph",
        "_detect.smiles_to_charged_mol2",
        "_generated_geometry._correct_generated_geometry",
        "_registry._build_cartbonded_params",
        "_preparation._build_cartbonded_params",
        "_numpy_conformer.planar_refine",
        "_numpy_conformer.chiral_anneal",
        "_numpy_conformer.stress_refine",
        "_atom_typing._assign_tmol_atom_types",
        "_residue_builder._build_residue_type",
    ],
)
def test_monkeypatch_bypasses_cache(target):
    module_name, name = target.split(".")
    module = import_module(f"tmol_core.ligand.{module_name}")
    ligand = preparation.nonstandard_residue_info_from_smiles_via_mol2(
        "CCO", res_name="LIG", ph=7.4, protonate=True, seed=42
    )

    def prepare():
        if name == "_restore_input_geometry":
            return preparation._prepare_ligand_via_smiles(
                ligand, ph=7.4, seed=42, geometry="keep"
            )
        return preparation._prepare_smiles("CCO", "LIG", 7.4, True, 42, None)

    expected = prepare()
    with (
        patch.object(module, name, wraps=getattr(module, name)),
        patch.object(preparation, "_cache_path", side_effect=AssertionError),
    ):
        actual = prepare()
        assert actual is not expected
        assert actual == expected


@pytest.mark.parametrize("seed", [1.5, "2"])
@pytest.mark.parametrize("from_structure", [False, True])
def test_invalid_seed_preserves_cold_error(seed, from_structure):
    if from_structure:
        ligand = preparation.nonstandard_residue_info_from_smiles_via_mol2(
            "CCO", res_name="LIG", ph=7.4, protonate=False, seed=42
        )

    def prepare(value):
        if from_structure:
            return preparation._prepare_ligand_via_smiles(
                ligand, ph=7.4, protonate=False, seed=value
            )
        return preparation._prepare_smiles("CCO", "LIG", 7.4, False, value, None)

    with pytest.raises(ValueError) as cold:
        prepare(seed)
    prepare(int(seed))
    with pytest.raises(ValueError) as warm:
        prepare(seed)
    assert warm.value.args == cold.value.args


@pytest.mark.parametrize(
    "value", ["NaN", "Infinity", "-Infinity", "1e400", '"NaN"', '"nan rad"']
)
def test_nonfinite_payload_is_rejected(tmp_path, value):
    preparation._prepare_smiles("CCO", "LIG", 7.4, False, 42, None)
    (entry,) = (tmp_path / "ligand").iterdir()
    data = json.loads(entry.read_bytes().split(b"\n", 1)[1])
    charges = data["partial_charges"]
    if value == '"nan rad"':
        data["residue_type"]["icoors"][0]["phi"] = "marker"
    else:
        charges[next(iter(charges))] = "marker"
    payload = json.dumps(data).replace('"marker"', value).encode()
    entry.write_bytes(cache._checksum(entry, payload) + b"\n" + payload)
    assert cache._load(entry) is None


def test_unseeded_and_patched_preparations_bypass_disk(tmp_path):
    with patch.object(preparation, "_cache_path", side_effect=AssertionError):
        prep = preparation._prepare_smiles("CCO", "LIG", 7.4, False, None, None)
    path = tmp_path / "entry"
    cache._store(path, replace(prep, adds_patches=(object(),)))
    assert not path.exists()


def test_cache_identity_tracks_sources_and_dependencies(tmp_path, monkeypatch):
    ligand = tmp_path / "ligand"
    chemical = tmp_path / "chemical"
    ligand.mkdir()
    chemical.mkdir()
    monkeypatch.setattr(cache, "chemical_directory", lambda: chemical)
    monkeypatch.setattr(cache, "__file__", str(ligand / "_prep_cache.py"))
    monkeypatch.setattr(
        cache, "_source_fingerprint", cache._source_fingerprint.__wrapped__
    )
    key = ("CCO", 42)
    paths = [cache._cache_path(key)]
    for source in (
        ligand / "source.py",
        tmp_path / "units.py",
        chemical / "chemical.yaml",
    ):
        for text in ("a", "b"):
            source.write_text(text)
            paths.append(cache._cache_path(key))
    for module in (
        cache.atomworks,
        cache.networkx,
        cache.numpy,
        cache.scipy,
        cache.biotite,
        cache.rdkit,
    ):
        monkeypatch.setattr(module, "__version__", "changed")
        paths.append(cache._cache_path(key))
    assert len(set(paths)) == len(paths)
