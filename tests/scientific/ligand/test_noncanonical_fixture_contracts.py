"""Contracts every noncanonical fixture must satisfy."""

import biotite.structure as struc
import numpy as np
import pytest
from biotite.structure.io import pdb

from tests.data import data_path
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.io.structure_io import atom_array_from_file

SEED = 20260915


def _fixtures(directory):
    return sorted(f"{directory}/{p.name}" for p in data_path(directory).glob("*.cif*"))


RESIDUE_FIXTURES = _fixtures("ncaa_fixtures")
FIXTURES = sorted(RESIDUE_FIXTURES + _fixtures("covalent_fixtures"))


def _described_from_an_unplaced_copy(array, names):
    """Whether a renamed component would be described from an incomplete copy."""
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    for name in names:
        copies = [
            array[s:e]
            for s, e in zip(starts[:-1], starts[1:])
            if str(array.res_name[s]) == name
        ]
        declared = [int((~np.isin(c.element, ("H", "D"))).sum()) for c in copies]
        if copies and not any(
            np.isfinite(c.coord).all()
            for c, n in zip(copies, declared)
            if n == max(declared)
        ):
            return True
    return False


def _unresolved_atom_names(array):
    absent = ~np.isfinite(array.coord).all(axis=-1)
    return sorted({str(name) for name in array.atom_name[absent]})


def _noncanonical_names(array, database):
    known = set(
        CanonicalOrdering.from_chemdb(database.chemical).restype_io_equiv_classes
    )
    return sorted({str(n) for n in np.unique(array.res_name)} - known)


def _pose_atom_composition(pose):
    types = pose.packed_block_types.active_block_types
    return [
        tuple(a.name for a in types[int(i)].atoms)
        for i in pose.block_type_ind[0]
        if int(i) >= 0
    ]


def _heavy_coords(pose, backend):
    pbt = pose.packed_block_types
    heavy = backend.numpy(pose.real_atoms).copy()
    hydrogen = backend.numpy(pbt.atom_is_hydrogen).astype(bool)
    for p, row in enumerate(backend.numpy(pose.block_type_ind)):
        for b, idx in enumerate(row):
            if idx >= 0:
                start, n = int(pose.block_coord_offset[p, b]), int(pbt.n_atoms[idx])
                heavy[p, start : start + n] &= ~hydrogen[idx, :n]
    return backend.numpy(pose.coords)[heavy]


def _assert_finite(pose, backend):
    assert np.isfinite(backend.numpy(pose.coords)[backend.numpy(pose.real_atoms)]).all()


@pytest.mark.parametrize("fixture", RESIDUE_FIXTURES)
def test_prepared_parameters_make_coordinate_only_pdb_complete(
    fixture, tmp_path, api, backend
):
    """Parameters prepared from the CIF load a bare PDB of the same structure."""
    cif = data_path(*fixture.split("/"))
    prepared, context = api.pose_stack_from_file(
        cif,
        prepare_ligands=True,
        ligand_seed=SEED,
        optimize_hydrogens=False,
        return_context=True,
    )
    _assert_finite(prepared, backend)

    source = atom_array_from_file(cif)
    unresolved = _unresolved_atom_names(source)
    source.bonds = None
    written = pdb.PDBFile()
    if unresolved:
        with pytest.raises(struc.BadStructureError):
            written.set_structure(source)
        return
    pdb_path = tmp_path / "coordinates.pdb"
    written.set_structure(source)
    written.write(pdb_path)

    reloaded = api.pose_stack_from_file(
        pdb_path, param_db=context.parameter_database, optimize_hydrogens=False
    )
    _assert_finite(reloaded, backend)
    assert reloaded.n_poses == prepared.n_poses
    assert _pose_atom_composition(reloaded) == _pose_atom_composition(prepared)
    assert int(reloaded.real_atoms.sum()) == int(prepared.real_atoms.sum())


@pytest.mark.parametrize("fixture", FIXTURES)
def test_renamed_components_process_identically(
    fixture, api, backend, default_database
):
    """Unknown names preserve chemistry and known inputs need no ligand setup."""
    array = atom_array_from_file(data_path(*fixture.split("/")))
    noncanonical = _noncanonical_names(array, default_database)

    def build(atoms, *, prepare=True):
        return api.pose_stack_from_atom_array(
            atoms, prepare_ligands=prepare, ligand_seed=SEED, optimize_hydrogens=False
        )

    named = build(array)
    renamed_array = array.copy()
    aliases = {name: f"_{i:02d}" for i, name in enumerate(noncanonical)}
    for original, alias in aliases.items():
        renamed_array.res_name[renamed_array.res_name == original] = alias

    if _described_from_an_unplaced_copy(array, aliases):
        from tmol_core.ligand import LigandPreparationError

        with pytest.raises(LigandPreparationError, match="declared but unresolved"):
            build(renamed_array)
        return

    renamed = build(renamed_array) if aliases else build(array, prepare=False)
    _assert_finite(renamed, backend)
    assert renamed.n_poses == named.n_poses
    assert int(renamed.real_atoms.sum()) == int(named.real_atoms.sum())
    assert _pose_atom_composition(renamed) == _pose_atom_composition(named)
    np.testing.assert_allclose(
        _heavy_coords(renamed, backend),
        _heavy_coords(named, backend),
        rtol=1.3e-6,
        atol=1e-5,
    )
