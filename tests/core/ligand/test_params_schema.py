"""Malformed optional YAML sections must not silently erase chemistry."""

import pytest
import yaml

from tmol_core.ligand import TMOL_FORMAT_VERSION, load_params_file
from tests.data import data_path


@pytest.mark.parametrize(
    "field",
    [
        "chemical",
        "elec",
        "cartbonded",
        "chemical.replacement_baselines",
        "elec.replacement_baseline_charges",
        "cartbonded.replacement_baseline_params",
        "cartbonded.residue_params",
        "chemical.residues",
        "chemical.adds_patches",
        "elec.atom_charge_parameters",
        "cartbonded.connection_params",
    ],
)
@pytest.mark.parametrize("value", [False, 0, ""])
def test_malformed_sections_are_rejected(tmp_path, field, value):
    raw = {"version": TMOL_FORMAT_VERSION}
    section = raw
    parts = field.split(".")
    for part in parts[:-1]:
        section = section.setdefault(part, {})
    section[parts[-1]] = value
    path = tmp_path / "malformed.tmol"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=field):
        load_params_file(path)


@pytest.mark.parametrize("value", [{}, [False], [0], [""]])
def test_record_sections_require_mapping_entries(tmp_path, value):
    path = tmp_path / "records.tmol"
    path.write_text(
        yaml.safe_dump(
            {
                "version": TMOL_FORMAT_VERSION,
                "chemical": {"residues": value},
            }
        )
    )
    with pytest.raises(
        ValueError, match="chemical.residues must be a list of mappings"
    ):
        load_params_file(path)


@pytest.mark.parametrize("section", [None, {}])
def test_null_and_empty_sections_are_supported(tmp_path, section):
    path = tmp_path / "empty.tmol"
    path.write_text(
        yaml.safe_dump(
            {
                "version": TMOL_FORMAT_VERSION,
                "chemical": section,
                "elec": section,
                "cartbonded": section,
            }
        )
    )
    assert load_params_file(path) == []


@pytest.mark.parametrize("field", ["polymer", "protonation"])
@pytest.mark.parametrize("value", [False, 0, "", []])
def test_malformed_properties_are_rejected(tmp_path, field, value):
    raw = yaml.safe_load(
        data_path("ligand_params", "noncanonical_alpha_aa.tmol").read_text()
    )
    raw["chemical"]["residues"][0]["properties"][field] = value
    path = tmp_path / "properties.tmol"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"properties.{field}"):
        load_params_file(path)


def test_explicit_false_zero_and_empty_properties_are_preserved(tmp_path):
    raw = yaml.safe_load(
        data_path("ligand_params", "noncanonical_alpha_aa.tmol").read_text()
    )
    properties = raw["chemical"]["residues"][0]["properties"]
    properties["polymer"].update(
        is_polymer=False, sidechain_chirality="", termini_variants=[]
    )
    properties["protonation"] = {
        "pH": 0,
        "protonated_atoms": [],
        "protonation_state": "",
    }
    path = tmp_path / "explicit.tmol"
    path.write_text(yaml.safe_dump(raw))
    result = load_params_file(path)[0].residue_type.properties
    assert result.polymer.is_polymer is False
    assert result.polymer.sidechain_chirality == ""
    assert not result.polymer.termini_variants
    assert result.protonation.pH == 0
    assert result.protonation.method is None
    assert not result.protonation.protonated_atoms
    assert result.protonation.protonation_state == ""


@pytest.mark.parametrize("section", ["patches", "charges", "connections", "bonded"])
def test_shared_metadata_without_residue_is_not_silently_dropped(tmp_path, section):
    import cattr
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.database.cartbonded import ConnectionCartRes

    payload = {"version": "1.0", "chemical": {"residues": []}}
    if section == "patches":
        payload["chemical"]["adds_patches"] = [
            cattr.unstructure(default_patched_chemical_database().variants[0])
        ]
    elif section == "charges":
        payload["elec"] = {
            "atom_charge_parameters": [
                {"res": "ASN:conj_ND2", "atom": "ND2", "charge": -0.2}
            ]
        }
    elif section == "connections":
        payload["cartbonded"] = {
            "connection_params": [
                cattr.unstructure(ConnectionCartRes("A", "up", "B", "down", (), ()))
            ]
        }
    else:
        from tmol_core.ligand._params_file import _empty_cartres

        payload["cartbonded"] = {
            "residue_params": {"LYS:conj_NZ": cattr.unstructure(_empty_cartres())}
        }
    path = tmp_path / "empty.tmol"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="must define a residue"):
        load_params_file(path)


def test_cached_params_isolate_residues_and_charges():
    path = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    (first,) = load_params_file(path)
    (original,) = load_params_file(path)
    first.residue_type.name = "changed"
    first.partial_charges.clear()
    (again,) = load_params_file(path)
    assert again == original
    assert again.residue_type.name != "changed"
    assert again.partial_charges
