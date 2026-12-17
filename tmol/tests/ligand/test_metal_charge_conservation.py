"""Torch charge annotations must be keyed by the reference chemistry."""

import attr
import numpy as np
import pytest
import torch

import tmol
from tests.scientific.ligand.preparation import bound_thiol, prepare_thiol
from tmol.chemical import ResidueTypeSet
from tmol.score import ElecEnergyTerm
from tmol_core.chemical.metal_donors import _metal_donor_patch
from tmol_core.ligand._metal_deprotonation import _metal_bound_type


def test_scoring_annotations_track_reference_chemistry(default_database):
    prep = prepare_thiol(tmol, "SCS")
    _, db, donors, bound = bound_thiol(default_database, prep, 0.25)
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
