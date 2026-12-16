"""Reusable ligand and conjugate inputs for parameter file tests."""

from dataclasses import replace
from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import COMT_MOL2, data_path
from tests.scientific.pack.groups import FIXTURES
from tmol_core.backend import get_backend
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import LigandPreparation
from tmol_core.ligand._metal_deprotonation import _deprotonating_donors
from tmol_core.ligand._registry import _inject_ligand_preparations


def single_prep():
    ligand = get_backend().ligand
    info = ligand.nonstandard_residue_info_from_mol2(COMT_MOL2, res_name="LG1")
    return ligand.prepare_single_ligand(info)


def conjugate_array(name):
    return atom_array_from_file(data_path("covalent_fixtures", FIXTURES[name] + ".cif"))


def prepare_uncorrected_conjugate(prepare_ligands, array, **kwargs):
    """Retain the disconnected baseline for explicit parameter-source comparisons."""
    from tmol_core.ligand import _preparation

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            _preparation,
            "_prepare_conjugate_params",
            lambda array, db, ph, strict_ligands=True: (db, (), ()),
        )
        return prepare_ligands(array, **kwargs)


def conjugate_corrections(result):
    """Attach the connection records once across the serialized residue bundle."""
    return [
        LigandPreparation(
            residue_type=row.residue_type,
            partial_charges=row.partial_charges,
            cartbonded_params=row.cartbonded_params,
            baseline_sha256=row.baseline_sha256,
            connection_params=result.connections if i == 0 else (),
        )
        for i, row in enumerate(result.residues)
    ]


def residue_charges(database, rt):
    # Read exact/patch/base precedence independently of the generator.
    rows = {
        (p.res, p.atom): p.charge for p in database.scoring.elec.atom_charge_parameters
    }
    base, *patches = rt.name.split(":")
    names = list(dict.fromkeys([rt.name, *(base + ":" + p for p in patches), base]))
    return {
        a.name: next(rows[name, a.name] for name in names if (name, a.name) in rows)
        for a in rt.atoms
    }


def transformed_copy(original, residue_offset):
    """Rename and move a second instance without changing stereochemistry."""
    second = original.copy()
    second.chain_id[:] = "ZZ"
    second.res_id += residue_offset
    second.coord[:] = original.coord[:, [1, 2, 0]] * 2 + [50, -30, 17]
    return second


def reverse_atoms(array):
    """Reverse atom order independently within each residue."""
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    return array[
        np.concatenate([np.arange(a, b)[::-1] for a, b in zip(starts, starts[1:])])
    ]


def prepare_thiol(api, smiles):
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        smiles, res_name="THL", protonate=False, seed=41
    )
    return api.ligand.prepare_single_ligand(info)


def bound_thiol(base, prep, offset=0, n_metals=1):
    """Redistribute charge without changing the total, then remove donor hydrogens."""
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
    return prep, db, donors, bound
