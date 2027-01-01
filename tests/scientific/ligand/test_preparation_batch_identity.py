"""Multiple parameter sources must agree on each named chemical identity."""

from dataclasses import replace

import attr
import pytest
import yaml

from tmol_core.ligand import inject_params_files, load_params_file, write_params_file
from tmol_core.ligand._registry import (
    _inject_ligand_preparations,
    _rebuild_canonical_ordering,
)

_inj = _inject_ligand_preparations


def _assert_same(actual, expected):
    assert actual.chemical == expected.chemical
    assert actual.scoring.cartbonded == expected.scoring.cartbonded
    left = actual.scoring.elec.atom_charge_parameters
    right = expected.scoring.elec.atom_charge_parameters
    assert len(left) == len(right)
    assert {(p.res, p.atom): p.charge for p in left} == {
        (p.res, p.atom): p.charge for p in right
    }
    assert len({r.name for r in actual.chemical.residues}) == len(
        actual.chemical.residues
    )
    _rebuild_canonical_ordering(actual)


def _bump_charge(prep):
    q = dict(prep.partial_charges)
    q[next(iter(q))] += 0.125
    return q


def _bump_bonded(bonded):
    r0 = bonded.length_parameters[0]
    rows = (attr.evolve(r0, K=r0.K + 1), *bonded.length_parameters[1:])
    return attr.evolve(bonded, length_parameters=rows)


def _retype_c(prep, new_type):
    a0 = next(a for a in prep.residue_type.atoms if a.atom_type.startswith("C"))
    atoms = tuple(
        attr.evolve(a, atom_type=new_type) if a.name == a0.name else a
        for a in prep.residue_type.atoms
    )
    return attr.evolve(prep.residue_type, atoms=atoms)


def _assert_conflict(base, a, b, match):
    for order in ([a, b], [b, a]):
        with pytest.raises(ValueError, match=match):
            _inj(base, order)


@pytest.mark.parametrize("copies", [2, 20])
def test_repeated_new_preparation_has_one_identity(default_database, prep, copies):
    expected = _inj(default_database, [prep])
    actual = _inj(default_database, [replace(prep) for _ in range(copies)])
    _assert_same(actual, expected)
    assert _inj(actual, [prep] * copies) is actual


def test_repeated_files_and_repeated_export_have_one_identity(
    default_database, prep, tmp_path
):
    one, many = tmp_path / "one.tmol", tmp_path / "many.tmol"
    write_params_file(prep, one)
    write_params_file([prep, replace(prep)], many)
    assert len(load_params_file(many)) == 1
    expected = inject_params_files(default_database, [one])
    actual = inject_params_files(default_database, [one, many, one])
    _assert_same(actual, expected)
    assert inject_params_files(actual, [one, many]) is actual


@pytest.mark.parametrize("field", ["residue", "charges", "bonded"])
@pytest.mark.parametrize("preinstalled", [False, True])
def test_conflicting_batch_definitions_fail_before_injection(
    default_database, prep, field, preinstalled
):
    if field == "residue":
        a0 = prep.residue_type.atoms[0]
        nt = "CH3" if a0.atom_type != "CH3" else "CH2"
        atoms = (attr.evolve(a0, atom_type=nt), *prep.residue_type.atoms[1:])
        changed = replace(
            prep, residue_type=attr.evolve(prep.residue_type, atoms=atoms)
        )
    elif field == "charges":
        changed = replace(prep, partial_charges=_bump_charge(prep))
    else:
        changed = replace(prep, cartbonded_params=_bump_bonded(prep.cartbonded_params))
    base = _inj(default_database, [prep]) if preinstalled else default_database
    snapshot = base.chemical
    _assert_conflict(base, prep, changed, "Conflicting residue preparations")
    assert base.chemical is snapshot


def test_disjoint_shared_charges_on_duplicate_preps_are_preserved(
    default_database, prep, tmp_path
):
    first = replace(prep, variant_partial_charges={"ALA": {"CA": 0.125}})
    second = replace(prep, variant_partial_charges={"ALA": {"N": -0.25}})
    merged = replace(prep, variant_partial_charges={"ALA": {"CA": 0.125, "N": -0.25}})
    expected = _inj(default_database, [merged])
    for order in ([first, second], [second, first]):
        _assert_same(_inj(default_database, order), expected)
        path = tmp_path / "shared.tmol"
        write_params_file(order, path)
        _assert_same(inject_params_files(default_database, [path]), expected)


@pytest.mark.parametrize("metadata", ["charges", "bonded"])
def test_installed_replacement_cannot_hide_conflicting_batch_metadata(
    default_database, prep, metadata
):
    from tmol_core.ligand._parameter_replacements import _local_identity

    base = _inj(default_database, [prep])
    name = prep.residue_type.name
    rt = next(r for r in base.chemical.residues if r.name == name)
    charges = _bump_charge(prep)
    sha = _local_identity(rt, prep.partial_charges, prep.cartbonded_params)
    corr = replace(prep, partial_charges=charges, baseline_sha256=sha)
    corrected = _inj(base, [corr])
    if metadata == "charges":
        first = replace(prep, variant_partial_charges={name: prep.partial_charges})
        second = replace(prep, variant_partial_charges={name: charges})
        err = "Conflicting partial charges"
    else:
        old = prep.cartbonded_params
        first = replace(prep, additional_cartbonded_params={name: old})
        second = replace(prep, additional_cartbonded_params={name: _bump_bonded(old)})
        err = "Conflicting bonded parameters"
    for db in (base, corrected):
        with pytest.raises(ValueError, match=err):
            _inj(db, [first, second, corr])


@pytest.mark.parametrize("preinstalled", [False, True])
def test_conflicting_shared_charges_fail_even_when_one_matches_database(
    default_database, prep, preinstalled
):
    base = _inj(default_database, [prep]) if preinstalled else default_database
    old = {(p.res, p.atom): p.charge for p in base.scoring.elec.atom_charge_parameters}
    q = old["ALA", "CA"]
    first = replace(prep, variant_partial_charges={"ALA": {"CA": q}})
    second = replace(prep, variant_partial_charges={"ALA": {"CA": q + 0.125}})
    _assert_conflict(base, first, second, "Conflicting partial charges")


def test_duplicate_yaml_charge_rows_cannot_hide_a_conflict(prep, tmp_path):
    path = tmp_path / "charges.tmol"
    write_params_file(prep, path)
    raw = yaml.safe_load(path.read_text())
    qs = raw["elec"]["atom_charge_parameters"]
    qs.append({**qs[0], "charge": qs[0]["charge"] + 0.125})
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Conflicting partial charges"):
        load_params_file(path)


def test_element_maps_merge_across_duplicate_sources(default_database, prep):
    first = replace(
        prep, residue_type=_retype_c(prep, "BatchCarbon"), atom_type_elements=None
    )
    second = replace(first, atom_type_elements={"BatchCarbon": "C"})
    expected = _inj(default_database, [second], strict_atom_types=True)
    for order in ([first, second], [second, first]):
        _assert_same(_inj(default_database, order, strict_atom_types=True), expected)


def test_conflicting_atom_type_elements_are_rejected(default_database, prep):
    first = replace(
        prep,
        residue_type=_retype_c(prep, "BatchType"),
        atom_type_elements={"BatchType": "C"},
    )
    second = replace(first, atom_type_elements={"BatchType": "N"})
    _assert_conflict(default_database, first, second, "Conflicting atom type elements")


def test_merging_shared_charges_does_not_mutate_reusable_preparations(
    default_database, prep
):
    from copy import deepcopy

    first = replace(prep, variant_partial_charges={"ALA": {"CA": 0.125}})
    second = replace(prep, variant_partial_charges={"ALA": {"N": -0.25}})
    expected = deepcopy([first, second])
    _inj(default_database, [first, second])
    assert [first, second] == expected


def test_each_path_is_read_once_per_batch(
    default_database, prep, tmp_path, monkeypatch
):
    from tmol_core.ligand import _params_file

    path = tmp_path / "one.tmol"
    write_params_file(prep, path)
    orig, calls = _params_file.load_params_file, []

    def counted(path):
        calls.append(path)
        return orig(path)

    monkeypatch.setattr(_params_file, "load_params_file", counted)
    inject_params_files(default_database, [str(path), path, str(path)])
    assert calls == [path]
    # Each batch still calls the reader; its metadata cache owns parse reuse.
    inject_params_files(default_database, [path])
    assert calls == [path, path]

    # Cached prototypes must not leak mutable charge edits to a later caller.
    loaded = orig(path)
    atom = next(iter(loaded[0].partial_charges))
    charge = loaded[0].partial_charges[atom]
    loaded[0].partial_charges[atom] += 1.0
    assert orig(path)[0].partial_charges[atom] == charge
