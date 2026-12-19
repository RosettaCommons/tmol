"""Metal binding changes net charge by one per lost proton, including coupled donors."""

from dataclasses import replace
from types import SimpleNamespace

import attr
import numpy as np
import pytest

from tests.scientific.ligand.preparation import bound_thiol, prepare_thiol
from tmol_core.chemical.metal_donors import _metal_donor_patch
from tmol_core.ligand import _metal_deprotonation as metal
from tmol_core.ligand._registry import _inject_ligand_preparations

_MULTI_DONOR = ("SCCS", "SCS", "SCCC(S)CCS")


@pytest.fixture(params=("CS", *_MULTI_DONOR))
def thiol_preparation(api, request):
    return prepare_thiol(api, request.param)


@pytest.fixture(params=_MULTI_DONOR)
def joint_state(api, request, default_database):
    prep, db, donors, bound = bound_thiol(
        default_database, prepare_thiol(api, request.param)
    )
    assert len(donors) >= 2
    return prep, db, donors, bound


@pytest.mark.parametrize("offset", [0.0, 0.25, -0.25])
@pytest.mark.parametrize("n_metals", [1, 2])
def test_bound_charge_conserves_supplied_charge(
    backend, default_database, thiol_preparation, offset, n_metals
):
    prep, db, donors, bound = bound_thiol(
        default_database, thiol_preparation, offset, n_metals
    )
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    actual = charges(bound)
    assert np.isfinite(actual).all()
    assert actual.sum() == pytest.approx(
        sum(prep.partial_charges.values()) - len(donors), abs=2e-6
    )
    reversed_bound = SimpleNamespace(
        name=":".join([prep.residue_type.name, *reversed(bound.name.split(":")[1:])]),
        atoms=bound.atoms,
    )
    np.testing.assert_array_equal(actual, charges(reversed_bound))
    # A bridge to two metals still loses only one H per donor.
    for row in metal._metal_deprotonation_charges(
        prep.residue_type, db.chemical.atom_types, prep.partial_charges
    ).values():
        assert all(np.isfinite(q) for q in row.values())


def test_joint_state_uses_reported_eem_when_mmff_is_invalid(
    api, backend, default_database, caplog
):
    _, db, _, bound = bound_thiol(default_database, prepare_thiol(api, "SCS"), 0.25)
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    assert charges(bound).sum() == pytest.approx(-2, abs=2e-6)
    assert "using EEM for both deprotonation states" in caplog.text


def test_eem_deprotonation_is_invariant_to_atom_order(api, default_database, caplog):
    """Atom storage order must not change the named reference geometry or charges."""
    prep = prepare_thiol(api, "SCS")
    restype = prep.residue_type
    atom_types = default_database.chemical.atom_types
    donors = metal._deprotonating_donors(restype, atom_types)
    original = metal._deprotonated_charges(
        restype, atom_types, prep.partial_charges, donors
    )
    reordered = metal._deprotonated_charges(
        attr.evolve(restype, atoms=tuple(reversed(restype.atoms))),
        atom_types,
        prep.partial_charges,
        donors,
    )
    assert "using EEM for both deprotonation states" in caplog.text
    assert original.keys() == reordered.keys()
    np.testing.assert_allclose(
        list(original.values()), [reordered[name] for name in original], atol=1e-10
    )


def test_explicit_joint_charges_win(
    backend, default_database, joint_state, monkeypatch
):
    prep, _, _, bound = joint_state
    exact = {a.name: -2.0 / len(bound.atoms) for a in bound.atoms}
    prep = replace(prep, variant_partial_charges={bound.name: exact})
    db = _inject_ligand_preparations(default_database, [prep])
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    monkeypatch.setattr(
        metal,
        "_deprotonated_charges",
        lambda *args: pytest.fail("explicit compound charges must win"),
    )
    np.testing.assert_allclose(charges(bound), list(exact.values()))


def test_custom_single_donor_charges_require_explicit_joint_state(
    backend, default_database, joint_state
):
    prep, _, donors, bound = joint_state
    donor = next(iter(donors))
    prep = replace(prep, variant_partial_charges={f"THL:metal_{donor}": {donor: -7.0}})
    db = _inject_ligand_preparations(default_database, [prep])
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    with pytest.raises(ValueError, match="customized single-donor charges"):
        charges(bound)


def _disable_charge_models(monkeypatch):
    monkeypatch.setattr(metal, "mmff94_charges", lambda mol: None)
    monkeypatch.setattr(
        metal, "_eem_partial_charges", lambda mol: [0.0] * mol.GetNumAtoms()
    )


def test_invalid_models_do_not_emit_bound_charges(
    default_database, thiol_preparation, monkeypatch
):
    types = default_database.chemical.atom_types
    donors = metal._deprotonating_donors(thiol_preparation.residue_type, types)
    _disable_charge_models(monkeypatch)
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        metal._deprotonated_charges(
            thiol_preparation.residue_type,
            types,
            thiol_preparation.partial_charges,
            donors,
        )


def test_failed_single_donor_models_cannot_reuse_neutral_charges(
    api, backend, default_database, monkeypatch
):
    prep = prepare_thiol(api, "CS")
    _disable_charge_models(monkeypatch)
    # The unbound ligand remains valid. Its neutral table cannot supply bound charges.
    _, db, _, bound = bound_thiol(default_database, prep)
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        charges(bound)
    exact = {atom.name: -1.0 / len(bound.atoms) for atom in bound.atoms}
    prep = replace(prep, variant_partial_charges={bound.name: exact})
    _, db, _, bound = bound_thiol(default_database, prep)
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    np.testing.assert_allclose(charges(bound), list(exact.values()))


def test_neutral_coordination_does_not_require_dynamic_reference_chemistry(
    api, backend, default_database
):
    db = default_database
    neutral = next(v for v in db.chemical.variants if v.display_name == "nterm_neutral")
    neutral = attr.evolve(
        neutral,
        name="NeutralGlyChargeTest",
        applies_to=attr.evolve(neutral.applies_to, base_names=("GLY",)),
    )
    chemical = db.chemical.with_variants_applied(
        (neutral, _metal_donor_patch("GLY", "N"), _metal_donor_patch("GLY", "O"))
    )
    blocks = api.chemical.ResidueTypeSet.from_database(chemical).residue_types
    bound = next(
        b
        for b in blocks
        if b.base_name == "GLY"
        and set(b.name.split(":")[1:]) == {"nterm_neutral", "metal_N", "metal_O"}
    )
    reference = next(b for b in blocks if b.name == "GLY:nterm_neutral")
    assert reference.name not in {r.name for r in db.chemical.residues}
    charges = backend.charge_lookup(db.scoring.elec, db.chemical)
    np.testing.assert_array_equal(charges(bound), charges(reference))


def test_compound_resolver_requires_chemical_context(backend, joint_state):
    _, db, _, bound = joint_state
    charges = backend.charge_lookup(db.scoring.elec)
    with pytest.raises(ValueError, match="require chem_db"):
        charges(bound)
