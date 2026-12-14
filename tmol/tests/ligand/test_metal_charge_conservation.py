"""Metal binding changes net charge by one per lost proton, including coupled donors."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from tmol import ParameterDatabase
from tmol.ligand import (
    nonstandard_residue_info_from_smiles_via_mol2,
    prepare_single_ligand,
)
from tmol_core.ligand._metal_deprotonation import (
    _deprotonating_donors,
    _deprotonated_charges,
    _metal_deprotonation_charges,
)
from tmol_core.ligand._registry import _inject_ligand_preparations
from tmol.score.elec._params import ElecParamResolver


@pytest.fixture(scope="module", params=["CS", "SCCS", "SCS", "SCCC(S)CCS"])
def thiol_preparation(request):
    info = nonstandard_residue_info_from_smiles_via_mol2(
        request.param, res_name="THL", protonate=False, seed=41
    )
    return prepare_single_ligand(info)


def _case(prep, offset, n_metals):
    base = ParameterDatabase.get_default()
    donors = _deprotonating_donors(prep.residue_type, base.chemical.atom_types)
    charges = dict(prep.partial_charges)
    hydrogen = next(iter(donors.values()))
    other = next(
        name for name in charges if name not in donors and name not in donors.values()
    )
    charges[hydrogen] += offset
    charges[other] -= offset
    prep = replace(prep, partial_charges=charges)
    db = _inject_ligand_preparations(base, [prep])
    prefix = "metal" if n_metals == 1 else f"metal{n_metals}"
    tags = [f"{prefix}_{donor}" for donor in donors]
    bound = SimpleNamespace(
        name=":".join([prep.residue_type.name, *tags]),
        atoms=tuple(
            atom for atom in prep.residue_type.atoms if atom.name not in donors.values()
        ),
    )
    resolver = ElecParamResolver.from_database(
        db.scoring.elec, device=torch.device("cpu"), chem_db=db.chemical
    )
    return prep, db, donors, bound, resolver


@pytest.mark.parametrize("offset", [0.0, 0.25, -0.25])
@pytest.mark.parametrize("n_metals", [1, 2])
def test_bound_charge_conserves_supplied_charge(thiol_preparation, offset, n_metals):
    prep, db, donors, bound, resolver = _case(thiol_preparation, offset, n_metals)
    actual = resolver.get_partial_charges_for_block(bound)
    assert np.isfinite(actual).all()
    assert actual.sum() == pytest.approx(
        sum(prep.partial_charges.values()) - len(donors), abs=2e-6
    )
    reversed_bound = SimpleNamespace(
        name=":".join([prep.residue_type.name, *reversed(bound.name.split(":")[1:])]),
        atoms=bound.atoms,
    )
    np.testing.assert_array_equal(
        actual, resolver.get_partial_charges_for_block(reversed_bound)
    )
    # A bridge to two metals still loses only one H per donor.
    for row in _metal_deprotonation_charges(
        prep.residue_type, db.chemical.atom_types, prep.partial_charges
    ).values():
        assert all(np.isfinite(q) for q in row.values())


def test_mmff_rejects_incorrect_formal_charge():
    from tmol_core.ligand._rdkit_backend import mmff94_charges

    # RDKit MMFF gives this dianion total charge -1. It must trigger the existing
    # EEM fallback, not silently charge a doubly deprotonated molecule as -1.
    mol = Chem.AddHs(Chem.MolFromSmiles("[S-]C[S-]"))
    assert Chem.GetFormalCharge(mol) == -2
    assert mmff94_charges(mol) is None


def test_joint_state_uses_reported_eem_when_mmff_is_invalid(caplog):
    prep = prepare_single_ligand(
        nonstandard_residue_info_from_smiles_via_mol2(
            "SCS", res_name="THL", protonate=False, seed=41
        )
    )
    _, _, _, bound, resolver = _case(prep, 0.25, 1)
    charges = resolver.get_partial_charges_for_block(bound)
    assert charges.sum() == pytest.approx(-2, abs=2e-6)
    assert "using EEM for both deprotonation states" in caplog.text


def test_eem_deprotonation_is_invariant_to_atom_order(caplog):
    """Atom storage order must not change the named reference geometry or charges."""
    import attr

    prep = prepare_single_ligand(
        nonstandard_residue_info_from_smiles_via_mol2(
            "SCS", res_name="THL", protonate=False, seed=41
        )
    )
    restype = prep.residue_type
    atom_types = ParameterDatabase.get_default().chemical.atom_types
    donors = _deprotonating_donors(restype, atom_types)
    original = _deprotonated_charges(restype, atom_types, prep.partial_charges, donors)
    reordered = _deprotonated_charges(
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


def test_explicit_joint_charges_win(thiol_preparation, monkeypatch):
    prep, _, donors, bound, _ = _case(thiol_preparation, 0, 1)
    if len(donors) < 2:
        return
    exact = {a.name: -2.0 / len(bound.atoms) for a in bound.atoms}
    prep = replace(prep, variant_partial_charges={bound.name: exact})
    db = _inject_ligand_preparations(ParameterDatabase.get_default(), [prep])
    resolver = ElecParamResolver.from_database(
        db.scoring.elec, device=torch.device("cpu"), chem_db=db.chemical
    )
    import tmol_core.ligand._metal_deprotonation as metal

    monkeypatch.setattr(
        metal,
        "_deprotonated_charges",
        lambda *args: pytest.fail("explicit compound charges must win"),
    )
    np.testing.assert_allclose(
        resolver.get_partial_charges_for_block(bound), list(exact.values())
    )


def test_custom_single_donor_charges_require_explicit_joint_state(thiol_preparation):
    prep, _, donors, bound, _ = _case(thiol_preparation, 0, 1)
    if len(donors) < 2:
        return
    donor = next(iter(donors))
    prep = replace(prep, variant_partial_charges={f"THL:metal_{donor}": {donor: -7.0}})
    db = _inject_ligand_preparations(ParameterDatabase.get_default(), [prep])
    resolver = ElecParamResolver.from_database(
        db.scoring.elec, device=torch.device("cpu"), chem_db=db.chemical
    )
    with pytest.raises(ValueError, match="customized single-donor charges"):
        resolver.get_partial_charges_for_block(bound)


def test_invalid_models_do_not_emit_bound_charges(thiol_preparation, monkeypatch):
    import tmol_core.ligand._metal_deprotonation as metal

    types = ParameterDatabase.get_default().chemical.atom_types
    donors = _deprotonating_donors(thiol_preparation.residue_type, types)
    monkeypatch.setattr(metal, "mmff94_charges", lambda mol: None)
    monkeypatch.setattr(
        metal, "_eem_partial_charges", lambda mol: [0.0] * mol.GetNumAtoms()
    )
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        _deprotonated_charges(
            thiol_preparation.residue_type,
            types,
            thiol_preparation.partial_charges,
            donors,
        )


def test_failed_single_donor_models_cannot_reuse_neutral_charges(monkeypatch):
    import tmol_core.ligand._metal_deprotonation as metal

    prep = prepare_single_ligand(
        nonstandard_residue_info_from_smiles_via_mol2(
            "CS", res_name="THL", protonate=False, seed=41
        )
    )
    monkeypatch.setattr(metal, "mmff94_charges", lambda mol: None)
    monkeypatch.setattr(
        metal, "_eem_partial_charges", lambda mol: [0.0] * mol.GetNumAtoms()
    )
    # Preparing an unbound ligand remains possible, but scoring its bound state
    # must not silently use the neutral table after automatic charging failed.
    _, _, _, bound, resolver = _case(prep, 0, 1)
    with pytest.raises(ValueError, match="no valid joint deprotonation charges"):
        resolver.get_partial_charges_for_block(bound)
    exact = {atom.name: -1.0 / len(bound.atoms) for atom in bound.atoms}
    prep = replace(prep, variant_partial_charges={bound.name: exact})
    _, _, _, bound, resolver = _case(prep, 0, 1)
    np.testing.assert_allclose(
        resolver.get_partial_charges_for_block(bound), list(exact.values())
    )


def test_neutral_coordination_does_not_require_dynamic_reference_chemistry():
    import attr
    from tmol.chemical import ResidueTypeSet
    from tmol.io.details._canonical_details import _metal_donor_patch

    db = ParameterDatabase.get_default()
    neutral = next(v for v in db.chemical.variants if v.display_name == "nterm_neutral")
    neutral = attr.evolve(
        neutral,
        name="NeutralGlyChargeTest",
        applies_to=attr.evolve(neutral.applies_to, base_names=("GLY",)),
    )
    chemical = db.chemical.with_variants_applied(
        (neutral, _metal_donor_patch("GLY", "N"), _metal_donor_patch("GLY", "O"))
    )
    blocks = ResidueTypeSet.from_database(chemical).residue_types
    bound = next(
        b
        for b in blocks
        if b.base_name == "GLY"
        and set(b.name.split(":")[1:]) == {"nterm_neutral", "metal_N", "metal_O"}
    )
    reference = next(b for b in blocks if b.name == "GLY:nterm_neutral")
    assert reference.name not in {r.name for r in db.chemical.residues}
    resolver = ElecParamResolver.from_database(
        db.scoring.elec, device=torch.device("cpu"), chem_db=db.chemical
    )
    np.testing.assert_array_equal(
        resolver.get_partial_charges_for_block(bound),
        resolver.get_partial_charges_for_block(reference),
    )


def test_compound_resolver_requires_chemical_context(thiol_preparation):
    _, db, donors, bound, _ = _case(thiol_preparation, 0, 1)
    if len(donors) < 2:
        return
    resolver = ElecParamResolver.from_database(
        db.scoring.elec, device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="require chem_db"):
        resolver.get_partial_charges_for_block(bound)


def test_scoring_annotations_track_reference_chemistry():
    import attr
    from tmol.chemical import ResidueTypeSet
    from tmol.io.details._canonical_details import _metal_donor_patch
    from tmol_core.ligand._metal_deprotonation import _metal_bound_type
    from tmol.score._standard_terms import ElecEnergyTerm

    prep = prepare_single_ligand(
        nonstandard_residue_info_from_smiles_via_mol2(
            "SCS", res_name="THL", protonate=False, seed=41
        )
    )
    _, db, donors, bound, _ = _case(prep, 0.25, 1)
    patches = [
        _metal_donor_patch(
            "THL",
            donor,
            leaving=hydrogen,
            bound_type=_metal_bound_type(
                prep.residue_type, db.chemical.atom_types, donor, hydrogen
            ),
        )
        for donor, hydrogen in donors.items()
    ]
    chemical = db.chemical.with_variants_applied(patches)
    block = next(
        bt
        for bt in ResidueTypeSet.from_database(chemical).residue_types
        if bt.name == bound.name
    )
    first_term = ElecEnergyTerm(db, device=torch.device("cpu"))
    first = first_term.setup_block_type(block)
    assert first.charges.sum() == pytest.approx(-2, abs=2e-6)
    assert first_term.setup_block_type(block) is first
    # The same scoring DB with different reference geometry must not inherit
    # EEM charges cached from the old chemical DB.
    base = next(r for r in db.chemical.residues if r.name == "THL")
    hydrogen = next(iter(donors.values()))
    changed = attr.evolve(
        base,
        icoors=tuple(
            attr.evolve(ic, d=ic.d + 0.2) if ic.name == hydrogen else ic
            for ic in base.icoors
        ),
    )
    chemical = attr.evolve(
        db.chemical,
        residues=tuple(changed if r is base else r for r in db.chemical.residues),
    )
    second_db = attr.evolve(db, chemical=chemical)
    second = ElecEnergyTerm(second_db, device=torch.device("cpu")).setup_block_type(
        block
    )
    assert second is not first
    assert second.charges.sum() == pytest.approx(-2, abs=2e-6)
    assert not np.allclose(first.charges, second.charges)
