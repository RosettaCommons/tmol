"""Charge and count-pair tables shipped by both scoring frontends."""

from tmol_core.scoring.elec import count_pair_table, representative_mapping_for_block


def test_default_count_pair_rows_have_unique_charged_atoms(backend):
    elec = backend.api().ParameterDatabase.get_default().scoring.elec
    charges = {(r.res, r.atom) for r in elec.atom_charge_parameters}
    outer = {(r.res, r.atm_outer) for r in elec.atom_cp_reps_parameters}
    assert len(charges) == len(elec.atom_charge_parameters)
    assert len(outer) == len(elec.atom_cp_reps_parameters)
    # A tautomer or terminal proton must exist in the same charge table.
    assert outer <= charges


def test_protonated_histidine_count_pair_representatives(backend):
    db = backend.api().ParameterDatabase.get_default()
    reps = count_pair_table(db.scoring.elec)
    for rt in db.chemical.residues:
        if rt.base_name not in ("HIS_POS", "DHIS_POS"):
            continue
        atoms = [a.name for a in rt.atoms]
        mapping = representative_mapping_for_block(rt, reps)
        # Both ring protons are present. Terminal patches change the available
        # backbone representatives, with ties resolved in atom order.
        for inner, candidates in (
            ("ND1", {"HD1"}),
            ("NE2", {"HE2"}),
            ("N", {"H", "H1", "H2", "H3"}),
            ("C", {"O", "OXT"}),
        ):
            expected = max(i for i, name in enumerate(atoms) if name in candidates)
            assert mapping[atoms.index(inner)] == expected, (rt.name, inner)
