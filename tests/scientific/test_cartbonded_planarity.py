"""Side-chain and nucleobase planarity in the default cartbonded tables."""

import numpy as np

from .molecules import MolecularCase


def test_planarity_impropers_resist_both_displacements(backend):
    db = backend.api().ParameterDatabase.get_default()
    residues = {r.name: r for r in db.chemical.residues}
    params = db.scoring.cartbonded.residue_params
    names = "ASN ASP GLN GLU DASN DASP DGLN DGLU DA DC DG DT RA RC RG RU".split()
    rows = []
    for name in names:
        # A proper torsion follows a path. An improper is centred on atom 3.
        bonds = {frozenset(b[:2]) for b in residues[name].bonds}
        for p in params[name].torsion_parameters:
            atoms = (p.atm1, p.atm2, p.atm3, p.atm4)
            for pair in zip(atoms, atoms[1:]):
                assert frozenset(pair) in bonds, (name, p)
        for p in params[name].improper_parameters:
            for neighbour in (p.atm1, p.atm2, p.atm4):
                assert frozenset((p.atm3, neighbour)) in bonds, (name, p)
            if p.atm3 != "CA":  # exclude backbone chirality
                rows.append((name, p))
    assert len(rows) == 8 + 40

    # One single-residue pose per restraint. Only the fourth atom moves.
    case = MolecularCase((), tuple((n,) for n, _ in rows), ((1,),) * len(rows))
    backend.molecule(case, terms=("cart_impropers",))
    xyz = backend.coords().copy()
    moved = []
    for i, (name, p) in enumerate(rows):
        atoms = [a.name for a in residues[name].atoms]
        indices = [atoms.index(a) for a in (p.atm1, p.atm2, p.atm3, p.atm4)]
        xyz[i, indices] = [(-1, 1, 0), (1, 0, 0), (0, 0, 0), (-1, -1, 0)]
        moved.append(indices[-1])

    planar, _ = backend.value_and_grad(xyz)
    z = (np.arange(len(rows)), moved, 2)
    for displacement in (-0.3, 0.3):
        xyz[z] = displacement
        energy, gradient = backend.value_and_grad(xyz)
        for i, row in enumerate(rows):
            assert energy[i] > planar[i], row
            assert gradient[i, moved[i], 2] * displacement > 0, row
