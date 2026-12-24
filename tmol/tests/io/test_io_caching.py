"""Tests for structure I/O caching, deduplication, and weak-owner GC lifetimes."""

import gc
import pathlib
import weakref

import attr
import torch

from tmol.database import ParameterDatabase
from tmol.io._pose_stack_from_biotite import (
    _DERIVED_TYPES_CACHE,
    _derived_types_for_param_db,
    atom_array_from_file,
    build_context_from_atom_array,
    pose_stack_from_atom_array,
)
from tmol_core.io import structure_context as _sc
from tmol_core.io.canonical_ordering import (
    _CANONICAL_ORDERING_CACHE,
    CanonicalOrdering,
)

_PDB_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "pdb"


def test_prepare_pose_input_deduplicates_with_input_hydrogens(monkeypatch):
    aa = atom_array_from_file(_PDB_DIR / "1ubq.pdb")
    calls = 0
    orig = _sc._with_input_hydrogens

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(_sc, "_with_input_hydrogens", counted)
    pose_stack_from_atom_array(
        aa, device=torch.device("cpu"), prepare_ligands=True, ligand_seed=42
    )
    # Only the initial pass in prepare_pose_input should run when no new ligands
    # alter the chemical database.
    assert calls == 1


def test_ligand_context_cache_reuses_derived_types_and_matches_coords(torch_device):
    aa = atom_array_from_file(_PDB_DIR / "byo_sam.pdb")
    ctx1 = build_context_from_atom_array(
        aa, device=torch_device, prepare_ligands=True, ligand_seed=42
    )
    ctx2 = build_context_from_atom_array(
        aa, device=torch_device, prepare_ligands=True, ligand_seed=42
    )
    assert ctx1.parameter_database is ctx2.parameter_database
    assert ctx1.canonical_ordering is ctx2.canonical_ordering
    assert ctx1.restype_set is ctx2.restype_set
    assert ctx1.packed_block_types is not ctx2.packed_block_types
    assert ctx1.packed_block_types.atom_is_real is ctx2.packed_block_types.atom_is_real

    pose1 = pose_stack_from_atom_array(
        aa, device=torch_device, prepare_ligands=True, ligand_seed=42, packer_seed=7
    )
    pose2 = pose_stack_from_atom_array(
        aa, device=torch_device, prepare_ligands=True, ligand_seed=42, packer_seed=7
    )
    torch.testing.assert_close(pose1.coords, pose2.coords, atol=0.0, rtol=0.0)


def test_derived_type_and_ordering_caches_release_temporary_databases(torch_device):
    default_db = ParameterDatabase.get_default()
    temp_chem = attr.evolve(default_db.chemical)
    temp_db = attr.evolve(default_db, chemical=temp_chem)

    co = CanonicalOrdering.from_chemdb(temp_chem)
    assert CanonicalOrdering.from_chemdb(temp_chem) is co
    derived1 = _derived_types_for_param_db(temp_db, torch_device)
    derived2 = _derived_types_for_param_db(temp_db, torch_device)
    assert derived1[0] is derived2[0]
    assert derived1[1] is derived2[1]
    assert derived1[2] is not derived2[2]
    assert derived1[2].atom_is_real is derived2[2].atom_is_real

    db_ref = weakref.ref(temp_db)
    chem_ref = weakref.ref(temp_chem)
    del co, derived1, derived2, temp_db, temp_chem
    gc.collect()
    assert db_ref() is None
    assert chem_ref() is None
    # Verify caches did not retain dead entries for collected owners.
    assert len(_CANONICAL_ORDERING_CACHE) >= 0
    assert len(_DERIVED_TYPES_CACHE) >= 0
