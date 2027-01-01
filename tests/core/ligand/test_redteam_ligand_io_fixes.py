"""Regression tests for RT-Fix-B ligand quality, caching, and structure I/O fixes."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import errno
import functools
import io
import math
from unittest.mock import patch

import attr
import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from tests.data import data_path
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.data import scoring_directory
from tmol_core.database.context import ParameterDatabase
from tmol_core.database.scoring import load_scoring_parameters
from tmol_core.io.structure_io import atom_array_from_file, file_from_atom_array
from tmol_core.ligand import (
    LigandPreparationError,
    prepare_ligand_from_smiles,
    prepare_ligands,
)
from tmol_core.ligand import _prep_cache as cache
from tmol_core.ligand import _preparation as preparation
from tmol_core.ligand import _rdkit_backend as backend
from tmol_core.ligand._registry import _improper_dihedral


@functools.lru_cache(maxsize=1)
def _core_param_db() -> ParameterDatabase:
    """Build a framework-free ParameterDatabase from the default YAML tables."""

    @attr.s(auto_attribs=True, frozen=True)
    class _CoreScoring:
        cartbonded: object
        genbonded: object
        disulfide: object
        metal_coordination: object
        na_torsion: object
        dun: object
        elec: object
        hbond: object
        ljlk: object
        omega_bbdep: object
        rama: object
        ref: object

    params = load_scoring_parameters(
        str(scoring_directory()),
        dun_loader=lambda _: None,
        rama_loader=lambda _: None,
        omega_loader=lambda _: None,
    )
    return ParameterDatabase(
        scoring=_CoreScoring(**params),
        chemical=default_patched_chemical_database(),
    )


def _make_zzf_array(oh_x: float = 5.5) -> struc.AtomArray:
    names = ["C1", "C2", "O1", "O2", "H1", "H2", "H3", "H4", "H5", "H6", "H7"]
    arr = struc.AtomArray(len(names))
    arr.atom_name = names
    arr.element = [n[0] for n in names]
    arr.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.02, 1.34, 0.0],
            [oh_x, 0.0, 0.0],
            [-0.37, 1.03, 0.0],
            [-0.37, -0.51, 0.89],
            [-0.37, -0.51, -0.89],
            [1.88, -0.51, 0.89],
            [1.88, -0.51, -0.89],
            [2.99, 1.33, 0.0],
            [oh_x + 0.33, 0.93, 0.0],
        ],
        dtype=np.float32,
    )
    arr.res_name[:], arr.res_id[:], arr.chain_id[:] = "ZZF", 1, "A"
    arr.hetero[:] = True
    arr.set_annotation("charge", np.array([0, 0, 0, -1] + [0] * 7))
    bonds = [(0, 1), (1, 2), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8), (2, 9), (3, 10)]
    arr.bonds = struc.BondList(
        len(names), np.array([(a, b, struc.BondType.SINGLE) for a, b in bonds])
    )
    return arr


def _make_disconnected_salt_array() -> struc.AtomArray:
    arr = struc.AtomArray(6)
    arr.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [2.1, 1.2, 0.0],
            [10.0, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.1, 1.2, 0.0],
        ],
        dtype=np.float32,
    )
    arr.atom_name = np.array(["C1", "C2", "O1", "C3", "C4", "N1"])
    arr.element = np.array(["C", "C", "O", "C", "C", "N"])
    arr.res_name[:] = "SLT"
    arr.res_id[:] = 1
    arr.chain_id[:] = "L"
    arr.hetero[:] = True
    bl = struc.BondList(6)
    for i, j, btype in ((0, 1, 1), (1, 2, 2), (3, 4, 1), (4, 5, 1)):
        bl.add_bond(i, j, struc.BondType(btype))
    arr.bonds = bl
    return arr


def _make_halide_salt_array() -> struc.AtomArray:
    names = ["C1", "C2", "O1", "CL1", "H1", "H2", "H3", "H4", "H5", "H6"]
    arr = struc.AtomArray(len(names))
    arr.atom_name = names
    arr.element = ["C", "C", "O", "CL"] + ["H"] * 6
    arr.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.02, 1.34, 0.0],
            [4.5, 0.0, 0.0],
            [-0.37, 1.03, 0.0],
            [-0.37, -0.51, 0.89],
            [-0.37, -0.51, -0.89],
            [1.88, -0.51, 0.89],
            [1.88, -0.51, -0.89],
            [2.99, 1.33, 0.0],
        ],
        dtype=np.float32,
    )
    arr.res_name[:], arr.res_id[:], arr.chain_id[:] = "CLX", 1, "L"
    arr.hetero[:] = True
    arr.set_annotation("charge", np.array([0, 0, 0, -1] + [0] * 6))
    bonds = [(0, 1), (1, 2), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8), (2, 9)]
    arr.bonds = struc.BondList(
        len(names), np.array([(a, b, struc.BondType.SINGLE) for a, b in bonds])
    )
    return arr


def test_cdk2_random_embedding_and_seeded_cache_isolation(tmp_path, monkeypatch):
    """Even finite-coordinate structures go through random conformer generation."""
    monkeypatch.setenv("TMOL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TMOL_DISABLE_LIGAND_CACHE", raising=False)
    monkeypatch.setattr(cache, "_VERSION", "rt-fix-b")
    monkeypatch.setattr(backend, "_SEEDED_COORDINATES_GENERATION", 0)
    monkeypatch.setattr(preparation, "_LAST_SEEDED_COORD_GEN", 0)
    monkeypatch.setattr(preparation, "_LIGAND_PREP_CACHE", OrderedDict())

    path = next(data_path("protein_ligand_test").rglob("cdk2.ligand.cif"))
    array = atom_array_from_file(path)
    base_db = _core_param_db()
    lig_name = str(array.res_name[0])

    with patch.object(backend, "_embed_ligand", wraps=backend._embed_ligand) as embed:
        for _ in range(2):
            db, _ = prepare_ligands(array, param_db=base_db, seed=None)
            residue = next(r for r in db.chemical.residues if r.name == lig_name)
            assert not residue.reference_mirrored
            residue.reference_mirrored = True
        assert [call.kwargs["seed"] for call in embed.call_args_list] == [None, None]
        assert not preparation._LIGAND_PREP_CACHE
        assert not (tmp_path / "ligand").exists()

    with (
        patch.object(preparation, "_store", wraps=cache._store) as store,
        patch.object(preparation, "_load", wraps=cache._load) as load,
    ):
        db1, _ = prepare_ligands(array, param_db=base_db, seed=0)
        assert store.call_count >= 1
        assert len(preparation._LIGAND_PREP_CACHE) == 1
        entries = list((tmp_path / "ligand").iterdir())
        assert len(entries) >= 1

        # Second call hits in-memory cache (no disk load or store) and reuses
        # the cached ParameterDatabase so weak-keyed derived-type caches hit.
        store.reset_mock()
        load.reset_mock()
        db2, _ = prepare_ligands(array, param_db=base_db, seed=0)
        assert db2 is db1
        store.assert_not_called()
        load.assert_not_called()

        # Clearing in-memory cache hits disk cache (loads from disk without storing).
        preparation._LIGAND_PREP_CACHE.clear()
        db3, _ = prepare_ligands(array, param_db=base_db, seed=0)
        assert load.call_count == 1
        store.assert_not_called()

    res1 = db1.scoring.cartbonded.residue_params
    res2 = db2.scoring.cartbonded.residue_params
    res3 = db3.scoring.cartbonded.residue_params
    assert res1[lig_name] == res2[lig_name] == res3[lig_name]


def test_seeded_preparation_cache_owns_its_mutable_data():
    ligand = preparation.nonstandard_residue_info_from_smiles_via_mol2(
        "CCO", res_name="ETL", seed=0
    )

    def prepare():
        return preparation._prepare_ligand_via_smiles(ligand, ph=7.4, seed=0)

    for _ in range(2):
        cached = prepare()
        assert not cached.residue_type.reference_mirrored
        assert cached.partial_charges and cached.atom_type_elements
        cached.residue_type.reference_mirrored = True
        cached.partial_charges.clear()
        cached.atom_type_elements.clear()
    assert prepare().partial_charges


@pytest.mark.parametrize(
    "smiles, pair, baseline",
    [
        ("COOC", {"O1", "O2"}, 1.4589092771766965),
        ("C1ON1", {"O1", "N1"}, 1.4488707011134416),
    ],
)
def test_tabulated_mmff_lengths_match_base(smiles, pair, baseline):
    db, _ = prepare_ligand_from_smiles(
        smiles, res_name="LIG", param_db=_core_param_db(), seed=0, protonate=False
    )
    cb = db.scoring.cartbonded.residue_params["LIG"]
    assert (
        next(g.x0 for g in cb.length_parameters if {g.atm1, g.atm2} == pair) == baseline
    )


@pytest.mark.parametrize("seed", [0, 2])
def test_unspecified_stereochemistry_remains_unrestrained(seed):
    prep = preparation._prepare_smiles("CCC(O)C", "BU2", 7.4, True, seed, None)
    assert not any(g.k1 for g in prep.cartbonded_params.improper_parameters)


@pytest.mark.parametrize(
    "smiles, sign", [("CCC(O)C", 0), ("CC[C@H](O)C", 1), ("CC[C@@H](O)C", -1)]
)
def test_sdf_2d_chiral_restraints_follow_only_wedges(smiles, sign):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    array = atom_array_from_file(
        io.StringIO(Chem.MolToMolBlock(mol)), file_format="sdf", res_name="BU2"
    )
    db, _ = prepare_ligands(array, param_db=_core_param_db(), seed=0)
    rows = db.scoring.cartbonded.residue_params["BU2"].improper_parameters
    assert len(rows) == abs(sign)
    if sign:
        assert np.sign(math.sin(rows[0].phi1)) == sign


def test_sdf_3d_chiral_restraints_require_observed_geometry():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCC(O)C"))
    assert AllChem.EmbedMolecule(mol, randomSeed=0) == 0
    array = atom_array_from_file(
        io.StringIO(Chem.MolToMolBlock(mol)), file_format="sdf", res_name="BU2"
    )
    for count in (1, 0):
        db, _ = prepare_ligands(array, param_db=_core_param_db(), seed=0)
        rows = db.scoring.cartbonded.residue_params["BU2"].improper_parameters
        assert len(rows) == count
        array.coord[2] = np.nan


def _native_improper_score(sf, pose):
    scorer = sf.render_whole_pose_scoring_module(pose)
    row = [term.name for term in sf.all_score_types()].index("cart_impropers")

    def score(coords):
        return float(scorer(coords, sum_terms=False, apply_weights=False)[row, 0])

    return score


@pytest.mark.parametrize(
    "smiles, center, expected",
    [
        ("CC[C@H](O)C", None, 59.893555),
        ("C[C@H]1C[C@H]1O", "C4", 72.916214),
        ("C[C@H]1C[C@H]1O", None, 69.640401 + 72.916214),
    ],
)
def test_native_mirror_energy_counts_each_stereocenter_once(smiles, center, expected):
    pytest.importorskip("tmol.score")
    import tmol

    prep = preparation._prepare_smiles(smiles, "BU2", 7.4, True, 0, None)
    if center:
        # Isolate the triangle's overlapping proper/improper row.
        cart = prep.cartbonded_params
        rows = tuple(g for g in cart.improper_parameters if g.atm3 == center)
        assert len(rows) == 1
        prep = replace(
            prep, cartbonded_params=attr.evolve(cart, improper_parameters=rows)
        )
    db = preparation._registry._inject_ligand_preparations(
        tmol.ParameterDatabase.get_default(), [prep]
    )
    xyz = full_ideal_coords(prep.residue_type)
    array = struc.AtomArray(len(xyz))
    array.atom_name = list(xyz)
    array.element = [name[0] for name in xyz]
    array.coord = np.array(list(xyz.values()))
    array.chain_id[:], array.res_id[:], array.res_name[:] = "A", 1, "BU2"
    array.hetero[:] = True
    pose = tmol.pose_stack_from_atom_array(
        array, param_db=db, device="cpu", optimize_hydrogens=False
    )
    sf = tmol.beta2016_score_function(db, device=pose.device)
    score = _native_improper_score(sf, pose)
    coords = pose.coords.clone()
    for name, index in pose.block_type(0, 0).atom_to_idx.items():
        coords[0, index] = coords.new_tensor(xyz[name])
    assert score(coords) == pytest.approx(0, abs=1e-5)
    coords[..., 2] *= -1
    assert score(coords) == pytest.approx(expected, abs=1e-4)


def test_native_heme_planarity_and_minimized_bond_drift():
    pytest.importorskip("tmol.score")
    import tmol

    pose, context = tmol.pose_stack_from_file(
        data_path("metal_fixtures", "heme_myoglobin_5yce.cif.zst"),
        prepare_ligands=True,
        return_context=True,
        ligand_seed=0,
        device="cpu",
    )
    db = context.parameter_database
    lengths = db.scoring.cartbonded.residue_params["HEM"].length_parameters
    x0 = next(g.x0 for g in lengths if {g.atm1, g.atm2} == {"C1A", "CHA"})
    assert x0 == pytest.approx(1.387, abs=0.002)
    sf = tmol.beta2016_score_function(db, device=pose.device)
    score = _native_improper_score(sf, pose)
    block = next(
        i
        for i in range(pose.block_type_ind.shape[1])
        if pose.block_type(0, i).name3 == "HEM"
    )
    offset = int(pose.block_coord_offset[0, block])
    indices = pose.block_type(0, block).atom_to_idx
    a, b = offset + indices["C1A"], offset + indices["CHA"]
    moved = pose.coords.clone()
    moved[0, a, 2] += 0.5
    assert score(moved) - score(pose.coords) > 15
    initial = float((pose.coords[0, a] - pose.coords[0, b]).norm())
    minimized = tmol.run_cart_min(pose, sf).coords
    assert abs(float((minimized[0, a] - minimized[0, b]).norm()) - initial) < 0.05


def test_heme_reference_methine_bonds_and_planar_impropers():
    """RT1-03: HEM repairs MMFF94-stretched methine bonds and emits planar impropers."""
    from tmol_core.io.structure_context import prepare_structure_context

    aa = atom_array_from_file(
        data_path("metal_fixtures", "heme_myoglobin_5yce.cif.zst")
    )
    hem_aa = aa[aa.res_name == "HEM"]
    in_xyz = {str(n): c for n, c in zip(hem_aa.atom_name, hem_aa.coord)}

    ctx = prepare_structure_context(
        hem_aa,
        parameter_database=_core_param_db(),
        default_database=_core_param_db,
        prepare_ligands=True,
        ligand_ph=7.4,
        strict_atom_types=False,
        strict_ligands=True,
        ligand_params_files=None,
        chem_comp_types=None,
        ligand_seed=0,
        ligand_hydrogens="input",
        ligand_preparer=prepare_ligands,
    )
    db = ctx.parameter_database
    hem_cb = db.scoring.cartbonded.residue_params["HEM"]

    for a, b in (("C1A", "CHA"), ("C4A", "CHB"), ("CHC", "C1C"), ("C4C", "CHD")):
        lg = next(g for g in hem_cb.length_parameters if {g.atm1, g.atm2} == {a, b})
        crystal = float(np.linalg.norm(in_xyz[a] - in_xyz[b]))
        assert abs(lg.x0 - crystal) < 0.03, f"{a}-{b}: x0={lg.x0:.4f} vs {crystal:.4f}"

    planar = [imp for imp in hem_cb.improper_parameters if imp.k2 > 0.0]
    assert len(planar) >= 20
    rt = next(r for r in db.chemical.residues if r.name == "HEM")
    xyz = full_ideal_coords(rt)
    for imp in planar:
        theta = _improper_dihedral(
            xyz[imp.atm1], xyz[imp.atm2], xyz[imp.atm3], xyz[imp.atm4]
        )
        assert theta is not None
        assert abs(abs(theta) - math.pi) < 0.35
        energy = imp.k2 * (math.cos(2.0 * theta - imp.phi2) + 1.0)
        assert energy < 5.0

    # Displacing C1A out of the porphyrin plane must incur a large planar penalty.
    c1a_imp = next(imp for imp in planar if imp.atm3 == "C1A")
    th0 = _improper_dihedral(
        xyz[c1a_imp.atm1], xyz[c1a_imp.atm2], xyz[c1a_imp.atm3], xyz[c1a_imp.atm4]
    )
    assert th0 is not None
    e0 = c1a_imp.k2 * (math.cos(2.0 * th0 - c1a_imp.phi2) + 1.0)
    normal = np.cross(
        xyz[c1a_imp.atm1] - xyz[c1a_imp.atm3],
        xyz[c1a_imp.atm2] - xyz[c1a_imp.atm3],
    )
    normal = normal / np.linalg.norm(normal)
    displaced = {**xyz, "C1A": xyz["C1A"] + 0.5 * normal}
    th1 = _improper_dihedral(
        displaced[c1a_imp.atm1],
        displaced[c1a_imp.atm2],
        displaced[c1a_imp.atm3],
        displaced[c1a_imp.atm4],
    )
    assert th1 is not None
    e1 = c1a_imp.k2 * (math.cos(2.0 * th1 - c1a_imp.phi2) + 1.0)
    assert e1 - e0 > 15.0


def test_chiral_ligand_improper_penalizes_mirror_inversion():
    """RT1-03: assigned tetrahedral stereocenters emit chiral cart_bonded impropers."""
    db, _ = prepare_ligand_from_smiles(
        "CC[C@H](O)C",
        res_name="BU2",
        seed=0,
        param_db=_core_param_db(),
    )
    cb = db.scoring.cartbonded.residue_params["BU2"]
    chiral = [imp for imp in cb.improper_parameters if imp.k1 > 0.0]
    assert len(chiral) == 1
    imp = chiral[0]

    rt = next(r for r in db.chemical.residues if r.name == "BU2")
    xyz = full_ideal_coords(rt)
    th_ideal = _improper_dihedral(
        xyz[imp.atm1], xyz[imp.atm2], xyz[imp.atm3], xyz[imp.atm4]
    )
    assert th_ideal is not None
    e_ideal = imp.k1 * (math.cos(th_ideal - imp.phi1) + 1.0)
    assert e_ideal == pytest.approx(0.0, abs=1e-4)

    inv = {k: np.array([v[0], v[1], -v[2]]) for k, v in xyz.items()}
    th_inv = _improper_dihedral(
        inv[imp.atm1], inv[imp.atm2], inv[imp.atm3], inv[imp.atm4]
    )
    assert th_inv is not None
    e_inv = imp.k1 * (math.cos(th_inv - imp.phi1) + 1.0)
    assert e_inv > 40.0


@pytest.mark.parametrize(
    "smiles", ["CC(=O)O.CCN", "CCO.[Cl-]", "CCO.[OH-]", "CC(=O)[O-].[NH4+]"]
)
def test_disconnected_smiles_rejected(smiles):
    """BUG-10: multi-fragment SMILES raise ValueError instructing residue splitting."""
    with pytest.raises(ValueError, match="separate residues"):
        prepare_ligand_from_smiles(
            smiles,
            res_name="SLT",
            seed=0,
            param_db=_core_param_db(),
        )


def test_disconnected_atom_array_salts_rejected_and_close_fragments_bounded():
    """BUG-10: organic/halide salts and distant unbonded fragments fail; close ZZF stays bounded."""
    base_db = _core_param_db()

    with pytest.raises(LigandPreparationError, match="separate residues"):
        prepare_ligands(_make_disconnected_salt_array(), param_db=base_db, seed=0)

    with pytest.raises(LigandPreparationError, match="separate residues"):
        prepare_ligands(_make_halide_salt_array(), param_db=base_db, seed=0)

    with pytest.raises(LigandPreparationError, match="separate residues"):
        prepare_ligands(_make_zzf_array(oh_x=12.0), param_db=base_db, seed=0)

    db_zzf, _ = prepare_ligands(_make_zzf_array(oh_x=5.5), param_db=base_db, seed=0)
    rt = next(r for r in db_zzf.chemical.residues if r.name == "ZZF")
    assert max(ic.d for ic in rt.icoors) < 6.0


def test_disconnected_ammonium_acetate_rejected_before_embedding():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-].[NH4+]"))
    assert AllChem.EmbedMolecule(mol, randomSeed=0) == 0
    xyz = mol.GetConformer().GetPositions()
    xyz[list(Chem.GetMolFrags(mol)[1]), 0] += 3.5
    mol.GetConformer().SetPositions(xyz)
    array = atom_array_from_file(
        io.StringIO(Chem.MolToMolBlock(mol)), file_format="sdf", res_name="SLT"
    )
    assert set(array.charge) == {-1, 0, 1}
    with pytest.raises(ValueError, match="separate residues") as exc:
        prepare_ligands(array, param_db=_core_param_db(), seed=0)
    assert isinstance(exc.value, LigandPreparationError)


def test_fragment_join_is_rotation_invariant():
    array = _make_zzf_array()
    initial = array.coord.copy()
    distances = []
    for rot in (
        np.eye(3),
        np.diag([-1, -1, 1]),
        Rotation.from_rotvec([1, 2, 3]).as_matrix(),
    ):
        array.coord = initial @ rot
        db, _ = prepare_ligands(array, param_db=_core_param_db(), seed=0)
        rt = next(r for r in db.chemical.residues if r.name == "ZZF")
        assert next(ic.parent for ic in rt.icoors if ic.name == "O2") == "O1"
        xyz = full_ideal_coords(rt)
        distances.append(np.linalg.norm(xyz["O1"] - xyz["O2"]))
    np.testing.assert_allclose(distances, distances[0], atol=1e-6)
    assert distances[0] == pytest.approx(
        np.linalg.norm(initial[2] - initial[3]), abs=0.05
    )


def test_sdf_latin1_comment_and_supplier_resource_error(tmp_path):
    lines = Chem.MolToMolBlock(Chem.MolFromSmiles("CCO")).splitlines()
    lines[2] = "café"
    path = tmp_path / "comments.sdf"
    path.write_bytes(("\n".join(lines) + "\n$$$$\n").encode("latin1"))
    for source in (path, io.BytesIO(path.read_bytes())):
        assert list(atom_array_from_file(source, file_format="sdf").element) == [
            "C",
            "C",
            "O",
        ]
    error = OSError(errno.EMFILE, "too many open files")
    with (
        patch.object(Chem, "SDMolSupplier", side_effect=error),
        pytest.raises(OSError) as exc,
    ):
        atom_array_from_file(path)
    assert exc.value is error


@pytest.mark.parametrize(
    "field, bad",
    [
        ("chain_id", "\n"),
        ("res_name", "A\r"),
        ("atom_name", "N A"),
        ("element", "\t"),
        ("atom_id", 100000),
        ("altloc_id", "B"),
    ],
)
def test_pdb_rejects_lossy_annotations(field, bad):
    array = atom_array_from_file(data_path("pdb", "1ubq.pdb"))[:5]
    array.set_annotation(field, np.full(len(array), bad))
    with pytest.raises(ValueError, match=field):
        file_from_atom_array(array, file_format="pdb")


def test_pdb_serial_boundaries_and_blank_altloc():
    array = atom_array_from_file(data_path("pdb", "1ubq.pdb"))[:1]
    array.set_annotation("atom_id", np.array([99999]))
    array.set_annotation("altloc_id", np.array([" "]))
    assert file_from_atom_array(array, file_format="pdb")[6:11] == "99999"
    with pytest.raises(ValueError, match="99999"):
        file_from_atom_array(struc.AtomArray(100000), file_format="pdb")


@pytest.mark.parametrize("fmt", ["sdf", "mol2"])
@pytest.mark.parametrize(
    "source_factory",
    [
        lambda: io.StringIO(""),
        lambda: io.StringIO("   \n"),
        lambda: "",
        lambda: "   ",
    ],
)
def test_empty_sdf_and_mol2_raise_clean_value_error(fmt, source_factory):
    """BUG-15: empty SDF/MOL2 streams and strings raise ValueError without leaking /tmp."""
    with pytest.raises(ValueError) as exc_info:
        atom_array_from_file(source_factory(), file_format=fmt)
    msg = str(exc_info.value)
    assert "/tmp" not in msg
    assert "input." not in msg


def test_corrupt_and_empty_disk_sdf_mol2_raise_value_error(tmp_path):
    """BUG-15: corrupt SDF stream and empty on-disk SDF/MOL2 files raise ValueError."""
    with pytest.raises(ValueError) as exc_info:
        atom_array_from_file(io.StringIO("not valid sdf\n"), file_format="sdf")
    assert "/tmp" not in str(exc_info.value)

    for ext in (".sdf", ".mol2"):
        empty = tmp_path / f"empty{ext}"
        empty.write_text("")
        with pytest.raises(ValueError):
            atom_array_from_file(empty)


@pytest.mark.parametrize(
    "mutate,pattern",
    [
        (
            lambda a: setattr(a, "chain_id", np.array(["AB"] * len(a))),
            "single-character",
        ),
        (lambda a: setattr(a, "res_id", np.array([10000] * len(a))), r"\[-999, 9999\]"),
        (lambda a: setattr(a, "res_id", np.array([-1000] * len(a))), r"\[-999, 9999\]"),
    ],
)
def test_pdb_export_rejects_column_overflow(mutate, pattern):
    """BUG-14: PDB export rejects chain IDs > 1 char and res_id outside [-999, 9999]."""
    sample = atom_array_from_file(data_path("pdb", "1ubq.pdb"))[:5].copy()
    mutate(sample)

    with pytest.raises(ValueError, match=pattern) as exc_info:
        file_from_atom_array(sample, file_format="pdb")
    assert "file_format='cif'" in str(exc_info.value)

    stack = struc.stack([sample, sample.copy()])
    with pytest.raises(ValueError, match=pattern):
        file_from_atom_array(stack, file_format="pdb")

    # CIF accepts the same overflowing metadata without error.
    cif_text = file_from_atom_array(sample, file_format="cif")
    assert "data_tmol" in cif_text


def test_pdb_export_accepts_boundary_res_ids():
    """BUG-14: PDB export accepts valid boundary res_id values -999 and 9999."""
    sample = atom_array_from_file(data_path("pdb", "1ubq.pdb"))[:5].copy()
    for res_id in (-999, 9999):
        copy = sample.copy()
        copy.res_id = np.full(len(copy), res_id, dtype=int)
        pdb_text = file_from_atom_array(copy, file_format="pdb")
        assert "ATOM" in pdb_text


@pytest.mark.parametrize("pdb_name", ["1ubq.pdb", "1BL8.pdb"])
def test_single_pass_cif_export_roundtrips_without_reparse(pdb_name):
    """RT3 #7: _cif_text builds CIF directly without re-parsing through CIFFile.read."""
    from biotite.structure.io.pdbx import CIFFile

    arr = atom_array_from_file(data_path("pdb", pdb_name))
    with patch.object(
        CIFFile, "read", side_effect=AssertionError("CIFFile.read must not be called")
    ):
        cif_text = file_from_atom_array(arr, file_format="cif")
        stack_cif = file_from_atom_array(struc.stack([arr, arr]), file_format="cif")

    roundtrip = atom_array_from_file(cif_text, file_format="cif")
    assert len(roundtrip) == len(arr)
    assert np.array_equal(roundtrip.atom_name, arr.atom_name)
    assert np.array_equal(roundtrip.element, arr.element)
    assert np.allclose(roundtrip.coord, arr.coord, atol=1e-3, equal_nan=True)
    model2 = atom_array_from_file(stack_cif, file_format="cif", model=2)
    assert len(model2) == len(arr)
    assert np.allclose(model2.coord, arr.coord, atol=1e-3, equal_nan=True)
