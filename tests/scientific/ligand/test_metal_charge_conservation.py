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


def _charges(backend, db, prep=None):
    if prep is not None:
        db = _inject_ligand_preparations(db, [prep])
    return backend.charge_lookup(db.scoring.elec, db.chemical)


def _disable_models(monkeypatch):
    monkeypatch.setattr(metal, "mmff94_charges", lambda mol: None)
    monkeypatch.setattr(
        metal, "_eem_partial_charges", lambda m: [0.0] * m.GetNumAtoms()
    )


@pytest.fixture(params=("CS", *_MULTI_DONOR))
def thiol_preparation(api, request):
    return prepare_thiol(api, request.param)


@pytest.fixture(params=_MULTI_DONOR)
def joint_state(api, request, default_database):
    res = bound_thiol(default_database, prepare_thiol(api, request.param))
    assert len(res[2]) >= 2
    return res


@pytest.mark.parametrize("offset", [0.0, 0.25, -0.25])
@pytest.mark.parametrize("n_metals", [1, 2])
def test_bound_charge_conserves_supplied_charge(
    backend, default_database, thiol_preparation, offset, n_metals
):
    prep, db, donors, bound = bound_thiol(
        default_database, thiol_preparation, offset, n_metals
    )
    charges = _charges(backend, db)
    actual = charges(bound)
    assert np.isfinite(actual).all()
    assert actual.sum() == pytest.approx(
        sum(prep.partial_charges.values()) - len(donors), abs=2e-6
    )
    rev_name = ":".join([prep.residue_type.name, *reversed(bound.name.split(":")[1:])])
    np.testing.assert_array_equal(
        actual, charges(SimpleNamespace(name=rev_name, atoms=bound.atoms))
    )
    rows = metal._metal_deprotonation_charges(
        prep.residue_type, db.chemical.atom_types, prep.partial_charges
    )
    for row in rows.values():
        assert all(np.isfinite(q) for q in row.values())


def test_joint_state_uses_reported_eem_when_mmff_is_invalid(
    api, backend, default_database, caplog
):
    _, db, _, bound = bound_thiol(default_database, prepare_thiol(api, "SCS"), 0.25)
    assert _charges(backend, db)(bound).sum() == pytest.approx(-2, abs=2e-6)
    assert "using EEM for both deprotonation states" in caplog.text


def test_eem_deprotonation_is_invariant_to_atom_order(api, default_database, caplog):
    """Atom storage order must not change the named reference geometry or charges."""
    prep = prepare_thiol(api, "SCS")
    rt, types, q = (
        prep.residue_type,
        default_database.chemical.atom_types,
        prep.partial_charges,
    )
    donors = metal._deprotonating_donors(rt, types)
    orig = metal._deprotonated_charges(rt, types, q, donors)
    rev = attr.evolve(rt, atoms=tuple(reversed(rt.atoms)))
    reord = metal._deprotonated_charges(rev, types, q, donors)
    assert "using EEM for both deprotonation states" in caplog.text
    assert orig.keys() == reord.keys()
    np.testing.assert_allclose(
        list(orig.values()), [reord[n] for n in orig], atol=1e-10
    )


def test_explicit_joint_charges_win(
    backend, default_database, joint_state, monkeypatch
):
    prep, _, _, bound = joint_state
    exact = {a.name: -2.0 / len(bound.atoms) for a in bound.atoms}
    expected = tuple(exact.values())
    p2 = replace(prep, variant_partial_charges={bound.name: exact})
    charges = _charges(backend, default_database, p2)
    monkeypatch.setattr(
        metal,
        "_deprotonated_charges",
        lambda *args: pytest.fail("explicit compound charges must win"),
    )
    np.testing.assert_allclose(charges(bound), expected)


def test_custom_single_donor_charges_require_explicit_joint_state(
    backend, default_database, joint_state
):
    prep, _, donors, bound = joint_state
    donor = next(iter(donors))
    p2 = replace(prep, variant_partial_charges={f"THL:metal_{donor}": {donor: -7.0}})
    charges = _charges(backend, default_database, p2)
    with pytest.raises(ValueError, match="customized single-donor charges"):
        charges(bound)


def test_invalid_models_do_not_emit_bound_charges(
    default_database, thiol_preparation, monkeypatch
):
    rt, types = thiol_preparation.residue_type, default_database.chemical.atom_types
    donors = metal._deprotonating_donors(rt, types)
    _disable_models(monkeypatch)
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        metal._deprotonated_charges(
            rt, types, thiol_preparation.partial_charges, donors
        )


def test_failed_single_donor_models_cannot_reuse_neutral_charges(
    api, backend, default_database, monkeypatch
):
    prep = prepare_thiol(api, "CS")
    _disable_models(monkeypatch)
    _, db, _, bound = bound_thiol(default_database, prep)
    charges = _charges(backend, db)
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        charges(bound)
    exact = {a.name: -1.0 / len(bound.atoms) for a in bound.atoms}
    expected = tuple(exact.values())
    _, db, _, bound = bound_thiol(
        default_database, replace(prep, variant_partial_charges={bound.name: exact})
    )
    np.testing.assert_allclose(_charges(backend, db)(bound), expected)


def test_neutral_coordination_does_not_require_dynamic_reference_chemistry(
    api, backend, default_database
):
    db = default_database
    v0 = next(v for v in db.chemical.variants if v.display_name == "nterm_neutral")
    neutral = attr.evolve(
        v0,
        name="NeutralGlyChargeTest",
        applies_to=attr.evolve(v0.applies_to, base_names=("GLY",)),
    )
    chem = db.chemical.with_variants_applied(
        (neutral, _metal_donor_patch("GLY", "N"), _metal_donor_patch("GLY", "O"))
    )
    blocks = api.chemical.ResidueTypeSet.from_database(chem).residue_types
    target = {"nterm_neutral", "metal_N", "metal_O"}
    bound = next(
        b
        for b in blocks
        if b.base_name == "GLY" and set(b.name.split(":")[1:]) == target
    )
    ref = next(b for b in blocks if b.name == "GLY:nterm_neutral")
    assert ref.name not in {r.name for r in db.chemical.residues}
    charges = _charges(backend, db)
    np.testing.assert_array_equal(charges(bound), charges(ref))


def test_compound_resolver_requires_chemical_context(backend, joint_state):
    _, db, _, bound = joint_state
    charges = backend.charge_lookup(db.scoring.elec)
    with pytest.raises(ValueError, match="require chem_db"):
        charges(bound)
