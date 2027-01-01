"""Tests for the shared Rosetta ``.params`` reference parser and charge sidecar."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.core.ligand import (
    GeneratedFields,
    ReferenceParams,
    _element_from_atom_type,
    as_legacy_dict,
    compare_charges,
    compare_params_strict,
    compare_semantic,
    parse_reference_params,
    reference_bond_keys,
    reference_charges,
)
from tests.data import data_path

_GROUND_TRUTH = data_path("ligand_ground_truth")
_REF1 = _GROUND_TRUTH / "ref1.params"
_REF2 = _GROUND_TRUTH / "ref2.params"


def _matching_generated_fields(ref: ReferenceParams) -> GeneratedFields:
    return GeneratedFields(
        atom_types=dict(ref.atom_types),
        bond_keys=frozenset(reference_bond_keys(ref)),
        icoor_topology=dict(ref.icoor_topology),
        nbr_atom=ref.nbr_atom,
        charges=dict(ref.charges),
    )


def _atom_record_count(path: Path) -> int:
    return sum(1 for line in path.open() if line.split()[:1] == ["ATOM"])


def _linear_c3(names) -> SimpleNamespace:
    a, b, c = names
    atoms = [SimpleNamespace(name=n, atom_type="CR") for n in names]
    bonds = [(a, b, "SINGLE", False), (b, c, "SINGLE", False)]
    cartbonded = SimpleNamespace(
        length_parameters=(), angle_parameters=(), improper_parameters=()
    )
    return SimpleNamespace(
        residue_type=SimpleNamespace(atoms=atoms, bonds=bonds),
        partial_charges={a: 0.0, b: 0.0, c: 0.0},
        cartbonded_params=cartbonded,
    )


def test_charge_sidecar_length_matches_atom_records() -> None:
    ref1 = parse_reference_params(_REF1)
    assert len(ref1.charges) == _atom_record_count(_REF1) == 31
    assert len(ref1.heavy_atom_names()) == 17


def test_parse_captures_name_and_nbr_and_charges_are_floats() -> None:
    ref1 = parse_reference_params(_REF1)
    assert isinstance(ref1, ReferenceParams)
    assert ref1.name == "ref1" and ref1.nbr_atom and ref1.has_hydrogen
    assert all(isinstance(q, float) for q in ref1.charges.values())
    assert ref1.heavy_atom_names() == {
        name for name, _t, _q in ref1.atoms if not name.startswith("H")
    }


def test_reference_charges_accepts_path_and_object() -> None:
    ref2 = parse_reference_params(_REF2)
    assert reference_charges(_REF2) == reference_charges(ref2) == ref2.charges


def test_all_bond_pairs_are_hydrogen_inclusive() -> None:
    ref1 = parse_reference_params(_REF1)
    assert any(any(n.startswith("H") for n in pair) for pair in ref1.all_bond_pairs())


def test_legacy_dict_shape_is_preserved() -> None:
    ref1 = parse_reference_params(_REF1)
    legacy = as_legacy_dict(ref1)
    assert set(legacy) == {
        "atoms",
        "bond_types",
        "cut_bonds",
        "chis",
        "proton_chis",
        "nbr_atom",
        "icoor_topology",
    }
    assert legacy["atoms"] == list(ref1.atoms)
    assert legacy["bond_types"] == set(ref1.bond_types)


def test_reference_params_is_frozen() -> None:
    ref1 = parse_reference_params(_REF1)
    assert isinstance(ref1, ReferenceParams)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ref1.name = "mutated"  # type: ignore[misc]


def test_compare_charges_identical_passes() -> None:
    charges = reference_charges(_REF1)
    identical = compare_charges(charges, dict(charges), tolerance=0.01)
    assert identical.ok
    assert identical.mismatches == []
    assert identical.missing_in_generated == []
    assert identical.extra_in_generated == []


def test_compare_charges_perturbation_fails_beyond_tolerance() -> None:
    charges = reference_charges(_REF1)
    perturbed = dict(charges)
    victim = next(iter(perturbed))
    perturbed[victim] += 0.2
    bad_val = compare_charges(perturbed, charges, tolerance=0.05)
    assert not bad_val.ok and any(name == victim for name, *_ in bad_val.mismatches)


def test_compare_charges_no_shared_atoms_is_not_ok() -> None:
    disjoint = compare_charges({"X1": 0.1}, {"Y1": 0.1}, tolerance=0.05)
    assert (
        not disjoint.ok
        and disjoint.mismatches == []
        and disjoint.missing_in_generated == ["Y1"]
        and disjoint.extra_in_generated == ["X1"]
    )


def test_compare_charges_missing_key_fails_by_default() -> None:
    charges = reference_charges(_REF1)
    missing = dict(charges)
    dropped = missing.popitem()[0]
    res_missing = compare_charges(missing, charges, tolerance=0.01)
    assert not res_missing.ok and dropped in res_missing.missing_in_generated


def test_compare_charges_subset_mode_allows_missing_keys() -> None:
    charges = reference_charges(_REF1)
    missing = dict(charges)
    missing.popitem()
    assert compare_charges(missing, charges, tolerance=0.01, require_same_keys=False).ok


def test_compare_charges_extra_key_fails_by_default() -> None:
    charges = reference_charges(_REF1)
    extra = dict(charges, ZZ99=0.0)
    res_extra = compare_charges(extra, charges, tolerance=0.01)
    assert not res_extra.ok and "ZZ99" in res_extra.extra_in_generated


@pytest.mark.parametrize(
    "failed_check",
    [None, "atom_types", "bonds", "icoor_topology", "nbr_atom", "charges"],
)
def test_strict_comparator(failed_check: str | None) -> None:
    ref = parse_reference_params(_REF1)
    gen = _matching_generated_fields(ref)
    kwargs: dict[str, float] = {}
    if failed_check == "atom_types":
        gen.atom_types[next(iter(gen.atom_types))] = "BOGUS"
    elif failed_check == "bonds":
        pruned = set(gen.bond_keys)
        pruned.pop()
        gen = GeneratedFields(
            gen.atom_types,
            frozenset(pruned),
            gen.icoor_topology,
            gen.nbr_atom,
            gen.charges,
        )
    elif failed_check == "icoor_topology":
        gen.icoor_topology[next(iter(gen.icoor_topology))] = ("X", "Y", "Z")
    elif failed_check == "nbr_atom":
        gen = GeneratedFields(
            gen.atom_types, gen.bond_keys, gen.icoor_topology, "NOPE", gen.charges
        )
    elif failed_check == "charges":
        gen.charges[next(iter(gen.charges))] += 0.2
        kwargs["charge_tolerance"] = 0.01

    result = compare_params_strict(gen, ref, **kwargs)
    if failed_check is None:
        assert result.ok and all(result.checks.values())
    else:
        assert not result.ok and result.checks[failed_check] is False


def test_semantic_comparator_equates_renamed_copy() -> None:
    assert compare_semantic(
        _linear_c3(["C1", "C2", "C3"]), _linear_c3(["C7", "C8", "C9"])
    ).is_equivalent


def test_semantic_comparator_handles_pdb_carbon_name_collision() -> None:
    assert compare_semantic(
        _linear_c3(["CA", "CB", "CG"]), _linear_c3(["C1", "C2", "C3"])
    ).is_equivalent


def test_semantic_comparator_flags_type_change() -> None:
    broken = _linear_c3(["C7", "C8", "C9"])
    broken.residue_type.atoms[1].atom_type = "Nad"
    assert not compare_semantic(_linear_c3(["C1", "C2", "C3"]), broken).is_equivalent


def test_element_from_atom_type_prefixes() -> None:
    cases = {
        "CS1": "C",
        "CR": "C",
        "CDp": "C",
        "Oat": "O",
        "Nad": "N",
        "Sth": "S",
        "Cl": "Cl",
        "ClR": "Cl",
        "Br": "Br",
        "BrR": "Br",
        "F": "F",
        "I": "I",
    }
    for atom_type, element in cases.items():
        assert _element_from_atom_type(atom_type) == element, atom_type
    assert _element_from_atom_type("") is None
