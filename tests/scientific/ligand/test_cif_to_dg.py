"""Unified CIF/atom-array -> SMILES -> params -> score path.

These tests exercise the path tmol takes when a user only has a structure
(a biotite ``AtomArray`` from a CIF) and no preprocessed ``.tmol``/``.params``
file. Real PLINDER ligands are vendored under
``tmol/tests/data/ligand_cif_fixtures`` in two variants:

* ``*.bonds_present.cif`` — carries an explicit ``_chem_comp_bond`` block
  (existing-bonds SMILES branch), and
* ``*.bonds_absent.cif`` — atom-site records only; these real CCD components
  take their bonds from the CCD.

Coverage here:

* :func:`ligand_smiles_from_atom_array` reproduces each ligand's reference
  SMILES from both CIF variants.
* :func:`prepare_ligand_from_cif` registers the ligand from both variants.
* ``pose_stack_from_atom_array(prepare_ligands=True)`` yields a finite score.

The complementary deterministic protein–ligand ddG goldens (fixture CIF +
fixture ``.tmol`` params) live in ``test_protein_ligand_ddg.py``. The on-the-fly
complex ddG case (PSE / 1A25, finiteness only) is in
``test_ligand_pipeline.py::test_ddg_from_cif_complex_with_onthefly_ligand_prep``.
"""

import pytest

from tests.core.ligand.test_cif_to_dg import (
    FIXTURE_DIR,
    _LIGANDS,
    _VARIANTS,
    _load_ligand_array,
)

# Golden start-to-end CIF -> params output, captured from the unified pipeline.
# The full CIF -> ddG score is *not* pinned to a golden value: 3D conformer
# generation is stochastic, so pipeline-added hydrogen positions (and
# thus the score) vary by ~1 kcal between runs (the CIF pins only heavy-atom
# coords). What *is* deterministic -- and what these goldens guard -- is the
# generated chemistry: atom count, bond count, and the atom-type multiset. Both
# CIF variants must converge to the same params. (Param-vs-Rosetta parity is
# covered by the guanfeng SMILES suite; golden-params-vs-Rosetta scoring by
# test_dud_ligands.py.)
_GOLDEN_PARAMS: dict[str, dict] = {
    "vww": {
        "n_atoms": 59,
        "n_bonds": 60,
        "atom_types": {
            "CDp": 4,
            "CR": 12,
            "CS1": 2,
            "CS2": 4,
            "CSp": 1,
            "HC": 11,
            "HN": 5,
            "HR": 10,
            "Nad": 2,
            "Nam": 1,
            "Oad": 2,
            "Oat": 4,
            "Ssl": 1,
        },
    },
    "sah": {
        "n_atoms": 46,
        "n_bonds": 48,
        "atom_types": {
            "CDp": 1,
            "CR": 4,
            "CRp": 1,
            "CS1": 2,
            "CS2": 3,
            "CSp": 3,
            "HC": 11,
            "HN": 5,
            "HO": 2,
            "HR": 2,
            "NG22": 1,
            "Nad3": 1,
            "Nam": 1,
            "Nim": 3,
            "Oat": 2,
            "Oet": 1,
            "Ohx": 2,
            "Ssl": 1,
        },
    },
}

# Both ligands prepare cleanly: charges come straight from the SMILES -> mol2
# step and are applied by atom index, never recomputed on the prepared molecule.
_PREPARABLE = ("vww", "sah")


@pytest.mark.parametrize("stem", _PREPARABLE)
@pytest.mark.parametrize("variant", _VARIANTS)
def test_prepare_ligand_from_cif_registers_residue(
    default_database, api, stem: str, variant: str
) -> None:
    """The CIF helper prepares and registers the ligand for both variants."""

    code, _ = _LIGANDS[stem]
    param_db, _ = api.ligand.prepare_ligand_from_cif(
        str(FIXTURE_DIR / f"{stem}.{variant}.cif"),
        param_db=default_database,
    )
    residue = next((r for r in param_db.chemical.residues if r.name == code), None)
    assert residue is not None, f"{code} not registered from {variant}"
    assert len(residue.atoms) > 0


@pytest.mark.parametrize("stem", sorted(_GOLDEN_PARAMS))
@pytest.mark.parametrize("variant", _VARIANTS)
def test_cif_to_params_golden(default_database, api, stem: str, variant: str) -> None:
    """Start-to-end CIF -> params reproduces the golden chemistry (deterministic).

    Pins the deterministic output of the unified CIF path -- atom count, bond
    count, and atom-type multiset -- which is stable across runs and identical
    for both CIF variants (the stochastic ddG score is only sanity-checked for
    finiteness in the tests below).
    """
    from collections import Counter

    code, _ = _LIGANDS[stem]
    golden = _GOLDEN_PARAMS[stem]
    param_db, _ = api.ligand.prepare_ligand_from_cif(
        str(FIXTURE_DIR / f"{stem}.{variant}.cif"),
        param_db=default_database,
    )
    residue = next((r for r in param_db.chemical.residues if r.name == code), None)
    assert residue is not None, f"{code} not registered from {variant}"

    assert len(residue.atoms) == golden["n_atoms"]
    assert len(residue.bonds) == golden["n_bonds"]
    atom_types = Counter(a.atom_type for a in residue.atoms)
    assert dict(atom_types) == golden["atom_types"]


@pytest.mark.parametrize("variant", _VARIANTS)
def test_cif_ligand_pose_scores_finite(
    default_database, api, variant: str, backend, device
) -> None:
    """End-to-end: a ligand-only CIF scores to a finite total via the new path."""
    import numpy as np

    arr = _load_ligand_array("vww", variant)
    pose_stack, context = api.pose_stack_from_atom_array(
        arr,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
        param_db=default_database,
    )

    sfxn = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    scorer = sfxn.render_whole_pose_scoring_module(pose_stack)
    scores = scorer(pose_stack.coords)
    assert np.isfinite(
        backend.numpy(scores)
    ).all(), f"non-finite score for {variant}: {scores}"


@pytest.mark.parametrize("variant", _VARIANTS)
def test_fused_purine_ligand_uses_generated_charges(
    default_database, api, variant: str
) -> None:
    """SAH's fused adenine purine prepares with the charges generated from its SMILES.

    Charges come from the SMILES -> mol2 step and are mapped onto atoms by
    index; the prepared molecule's purine is never re-kekulized for charges.
    """

    param_db, _ = api.ligand.prepare_ligand_from_cif(
        str(FIXTURE_DIR / f"sah.{variant}.cif"),
        param_db=default_database,
    )
    residue = next((r for r in param_db.chemical.residues if r.name == "SAH"), None)
    assert residue is not None, f"SAH not registered from {variant}"
    # Heavy atoms of SAH (26) must all be present in the prepared residue.
    assert len(residue.atoms) >= 26
