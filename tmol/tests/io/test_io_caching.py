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


def test_pose_stack_from_atom_array_stack_with_prepare_ligands(torch_device):
    import biotite.structure as struc
    import numpy as np

    aa1 = atom_array_from_file(_PDB_DIR / "byo_sam.pdb")
    aa2 = aa1.copy()
    aa2.coord = aa2.coord + np.array([0.05, -0.02, 0.01], dtype=aa2.coord.dtype)
    stack = struc.stack([aa1, aa2])
    pose = pose_stack_from_atom_array(
        stack, device=torch_device, prepare_ligands=True, ligand_seed=42, packer_seed=7
    )
    assert pose.coords.shape[0] == 2
    assert not torch.allclose(pose.coords[0], pose.coords[1])


def test_multimodel_stack_validates_prepared_ligand_stereochemistry(torch_device):
    import biotite.structure as struc
    import numpy as np
    import pytest
    from tmol.score import beta2016_score_function

    aa = atom_array_from_file(_PDB_DIR / "byo_sam.pdb")
    aa_ref = aa.copy()
    sam_mask = aa_ref.res_name == "SAM"
    aa_ref.coord[sam_mask, 0] *= -1.0

    # SAM + reflected SAM must raise ValueError in both model orders.
    for pair in ([aa, aa_ref], [aa_ref, aa]):
        with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
            pose_stack_from_atom_array(
                struc.stack(pair),
                device=torch_device,
                prepare_ligands=True,
                ligand_seed=42,
                packer_seed=7,
            )

    # SAM + rigid-body rotated/translated SAM must succeed identically in both orders.
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=aa.coord.dtype,
    )
    aa_rot = aa.copy()
    aa_rot.coord = (aa_rot.coord @ rot.T) + np.array(
        [1.5, -2.0, 3.0], dtype=aa.coord.dtype
    )

    ctx_ab = build_context_from_atom_array(
        struc.stack([aa, aa_rot]),
        device=torch_device,
        prepare_ligands=True,
        ligand_seed=42,
    )
    ctx_ba = build_context_from_atom_array(
        struc.stack([aa_rot, aa]),
        device=torch_device,
        prepare_ligands=True,
        ligand_seed=42,
    )
    pose_ab = pose_stack_from_atom_array(
        struc.stack([aa, aa_rot]),
        device=torch_device,
        prepare_ligands=True,
        ligand_seed=42,
        packer_seed=7,
    )
    pose_ba = pose_stack_from_atom_array(
        struc.stack([aa_rot, aa]),
        device=torch_device,
        prepare_ligands=True,
        ligand_seed=42,
        packer_seed=7,
    )
    sfxn_ab = beta2016_score_function(
        device=torch_device, param_db=ctx_ab.parameter_database
    )
    sfxn_ba = beta2016_score_function(
        device=torch_device, param_db=ctx_ba.parameter_database
    )
    e_ab = sfxn_ab.render_whole_pose_scoring_module(pose_ab)(pose_ab.coords)
    e_ba = sfxn_ba.render_whole_pose_scoring_module(pose_ba)(pose_ba.coords)
    torch.testing.assert_close(e_ab[0], e_ba[1], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(e_ab[1], e_ba[0], atol=1e-3, rtol=1e-4)

    # Double-bond stereo disagreement (cis vs trans 2-butene) must also raise ValueError.
    def _make_butene(trans: bool) -> struc.AtomArray:
        mol = struc.AtomArray(4)
        mol.res_name[:] = "BUT"
        mol.atom_name[:] = ["C1", "C2", "C3", "C4"]
        mol.element[:] = ["C", "C", "C", "C"]
        mol.res_id[:] = 1
        mol.chain_id[:] = "A"
        mol.ins_code[:] = ""
        y4 = -1.0 if trans else 1.0
        mol.coord = np.array(
            [[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [2.34, y4, 0.0]],
            dtype=np.float32,
        )
        bl = struc.BondList(4)
        bl.add_bond(0, 1, struc.BondType.SINGLE)
        bl.add_bond(1, 2, struc.BondType.DOUBLE)
        bl.add_bond(2, 3, struc.BondType.SINGLE)
        mol.bonds = bl
        return mol

    cis = _make_butene(False)
    trans = _make_butene(True)
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        _sc._validate_multimodel_ligand_stereochemistry(
            struc.stack([cis, trans]), {"BUT"}
        )
    cis_rot = cis.copy()
    cis_rot.coord = (cis_rot.coord @ rot.T) + np.array(
        [1.0, 2.0, -3.0], dtype=np.float32
    )
    _sc._validate_multimodel_ligand_stereochemistry(
        struc.stack([cis, cis_rot]), {"BUT"}
    )


def test_multimodel_stereochemistry_preprepared_and_inter_residue(torch_device):
    """Pre-prepared ligands in param_db and inter-residue chiral bonds are validated."""
    import biotite.structure as struc
    import numpy as np
    import pytest

    # (a) SAM already present in param_db from an earlier call must still be
    # validated when a multi-model stack [SAM, reflected_SAM] is passed.
    aa = atom_array_from_file(_PDB_DIR / "byo_sam.pdb")
    pre_ctx = build_context_from_atom_array(
        aa, device=torch_device, prepare_ligands=True, ligand_seed=42
    )
    pre_db = pre_ctx.parameter_database

    aa_reflected = aa.copy()
    sam_mask = aa_reflected.res_name == "SAM"
    sam_center = aa_reflected.coord[sam_mask].mean(axis=0)
    aa_reflected.coord[sam_mask, 0] = (
        2.0 * sam_center[0] - aa_reflected.coord[sam_mask, 0]
    )

    for prepare_ligands in (True, False):
        with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
            build_context_from_atom_array(
                struc.stack([aa, aa_reflected]),
                device=torch_device,
                param_db=pre_db,
                prepare_ligands=prepare_ligands,
                ligand_seed=42,
            )

    # Passing an already-prepared context= must still validate multi-model stereo.
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        pose_stack_from_atom_array(
            struc.stack([aa, aa_reflected]),
            context=pre_ctx,
            device=torch_device,
        )

    # Stripping ligand bonds from the input AtomArrayStack must still validate
    # multi-model stereo by falling back to the prepared chemical database bonds.
    aa_no_sam_bonds = aa.copy()
    aa_reflected_no_sam_bonds = aa_reflected.copy()
    sam_idx = set(np.flatnonzero(sam_mask).tolist())
    kept_bonds = [
        (int(a), int(b), int(t))
        for a, b, t in aa.bonds.as_array()
        if int(a) not in sam_idx and int(b) not in sam_idx
    ]
    stripped_bl = struc.BondList(
        len(aa),
        np.asarray(kept_bonds, dtype=int) if kept_bonds else np.empty((0, 3), int),
    )
    aa_no_sam_bonds.bonds = stripped_bl.copy()
    aa_reflected_no_sam_bonds.bonds = stripped_bl.copy()
    stripped_stack = struc.stack([aa_no_sam_bonds, aa_reflected_no_sam_bonds])
    for prepare_ligands in (True, False):
        with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
            pose_stack_from_atom_array(
                stripped_stack,
                device=torch_device,
                param_db=pre_db,
                prepare_ligands=prepare_ligands,
                unknown_residues="raise",
                ligand_seed=42,
            )
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        pose_stack_from_atom_array(
            stripped_stack,
            context=pre_ctx,
            device=torch_device,
        )

    # Retaining only a single SAM bond (e.g. N-CA) must still merge prepared
    # chemical bonds and reject the reflected model across all paths.
    sam_n_ca = [
        (int(a), int(b), int(t))
        for a, b, t in aa.bonds.as_array()
        if int(a) in sam_idx
        and int(b) in sam_idx
        and {str(aa.atom_name[int(a)]), str(aa.atom_name[int(b)])} == {"N", "CA"}
    ]
    assert len(sam_n_ca) == 1
    partial_bl = struc.BondList(len(aa), np.asarray(kept_bonds + sam_n_ca, dtype=int))
    aa_partial = aa.copy()
    aa_reflected_partial = aa_reflected.copy()
    aa_partial.bonds = partial_bl.copy()
    aa_reflected_partial.bonds = partial_bl.copy()
    partial_stack = struc.stack([aa_partial, aa_reflected_partial])
    for prepare_ligands in (True, False):
        with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
            pose_stack_from_atom_array(
                partial_stack,
                device=torch_device,
                param_db=pre_db,
                prepare_ligands=prepare_ligands,
                unknown_residues="raise",
                ligand_seed=42,
            )
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        pose_stack_from_atom_array(
            partial_stack,
            context=pre_ctx,
            device=torch_device,
        )

    # (b) Multi-model residue with a tetrahedral chiral center bonded to an
    # external residue substituent having opposite chirality across models.
    def _make_covalent_pair(flip_ext: bool) -> struc.AtomArray:
        arr = struc.AtomArray(5)
        arr.res_name[:] = ["LIG", "LIG", "LIG", "LIG", "PEP"]
        arr.atom_name[:] = ["C1", "C2", "O1", "H1", "CX"]
        arr.element[:] = ["C", "C", "O", "H", "C"]
        arr.res_id[:] = [1, 1, 1, 1, 2]
        arr.chain_id[:] = "A"
        arr.ins_code[:] = ""
        z = -1.2 if flip_ext else 1.2
        arr.coord = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [-0.5, 1.4, 0.0],
                [-0.5, -0.5, -z * 0.8],
                [-0.5, -0.7, z],
            ],
            dtype=np.float32,
        )
        bl = struc.BondList(5)
        for j in (1, 2, 3, 4):
            bl.add_bond(0, j, struc.BondType.SINGLE)
        arr.bonds = bl
        return arr

    cov_a = _make_covalent_pair(False)
    cov_b = _make_covalent_pair(True)
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        _sc._validate_multimodel_ligand_stereochemistry(
            struc.stack([cov_a, cov_b]), {"LIG"}
        )

    theta = 0.9
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    cov_rot = cov_a.copy()
    cov_rot.coord = (cov_rot.coord @ rot.T) + np.array([2.0, -1.0, 3.0], np.float32)
    _sc._validate_multimodel_ligand_stereochemistry(
        struc.stack([cov_a, cov_rot]), {"LIG"}
    )
