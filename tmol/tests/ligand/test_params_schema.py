"""Malformed optional YAML sections must not silently erase chemistry."""

import pytest
import yaml

from tmol.ligand import TMOL_FORMAT_VERSION, load_params_file
from tmol.tests.data import data_path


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
    assert not result.protonation.protonated_atoms
    assert result.protonation.protonation_state == ""
