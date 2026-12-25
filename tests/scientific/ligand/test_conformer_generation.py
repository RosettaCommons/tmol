"""Conformer refinement, charge models and concurrent generation."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
from rdkit import Chem

from tests.data import DATA
from tmol_core.ligand import _rdkit_backend as rdkit

pytestmark = pytest.mark.usefixtures("conformer_execution")

SMILES = ("CC(=O)C", "CCC=O", "Oc1ccccc1", "[NH3+]CC(=O)[O-]", "OB(O)c1ccccc1")


def test_concurrent_generation_matches_serial(conformer_execution):
    generate = partial(
        rdkit.smiles_to_charged_mol2, seed=3, conformer_execution=conformer_execution
    )
    rdkit._seeded_coordinates.cache_clear()
    serial = [generate(s) for s in SMILES]
    rdkit._seeded_coordinates.cache_clear()
    with ThreadPoolExecutor(max_workers=len(SMILES)) as executor:
        assert list(executor.map(generate, SMILES)) == serial


@pytest.mark.parametrize(
    "smiles, charge_type",
    [
        ("CC(=O)[O-]", "MMFF94_CHARGES"),
        ("OB(O)c1ccccc1", "USER_CHARGES"),
        ("OP(O)(O)(O)O", "USER_CHARGES"),
        ("C[SH+](C)=O", "USER_CHARGES"),
    ],
    ids=["mmff94", "boron-eem", "phosphorane-eem", "sulfonium-eem"],
)
def test_generated_charge_model(smiles, charge_type) -> None:

    mol = rdkit._conformer(smiles, seed=0)
    chosen, charges = rdkit._partial_charges(mol, smiles)
    assert chosen == charge_type
    assert sum(charges) == pytest.approx(Chem.GetFormalCharge(mol), abs=1e-3)


def test_an_atom_no_force_field_types_keeps_its_built_geometry() -> None:
    """The octahedral S of SF5 has no MMFF94 or UFF type."""

    mol = rdkit._conformer("FS(F)(F)(F)(F)c1ccccc1", seed=0)
    xyz = mol.GetConformer().GetPositions()
    sulfur = mol.GetAtomWithIdx(1)
    bonds = [xyz[n.GetIdx()] - xyz[1] for n in sulfur.GetNeighbors()]
    units = [b / np.linalg.norm(b) for b in bonds]
    angles = [
        np.degrees(np.arccos(np.clip(np.dot(u, v), -1, 1)))
        for k, u in enumerate(units)
        for v in units[k + 1 :]
    ]
    assert all(1.5 < np.linalg.norm(b) < 2.0 for b in bonds)
    assert sorted(round(a / 90) for a in angles) == [1] * 12 + [2] * 3


def test_prepare_single_ligand_requires_protonation_and_charges(api) -> None:
    from tmol_core.ligand._preparation import _ligand_info_from_cif

    cif = DATA / "ligand_cif_fixtures" / "vww.bonds_present.cif"
    info = _ligand_info_from_cif(
        str(cif), None, atom_array_reader=api.atom_array_from_file
    )
    # Raw CIF info has no explicit-H / authoritative charges -> rejected.
    with pytest.raises(ValueError, match="requires a ligand that already"):
        api.ligand.prepare_single_ligand(info)


def test_a_generated_mol2_keeps_every_generated_atom(api):
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "C[SH+](C)=O", protonate=False, seed=0
    )
    assert len(info.atom_array) == 11


@pytest.mark.parametrize(
    "smiles",
    [
        "N->1CCN->[Pt+4]1(<-[Cl-])(<-[Cl-])(<-[Cl-])<-[Cl-]",
        "[Cl-]->[Pt+4]1(<-[Cl-])(<-[Cl-])(<-[Cl-])<-NCCN->1",
    ],
    ids=["donor-first", "chloride-first"],
)
def test_octahedral_chelate_places_short_bridge_donors_cis(smiles) -> None:
    mol = rdkit._conformer(smiles, seed=0)
    xyz = mol.GetConformer().GetPositions()
    pt = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 78)
    ns = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
    cs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    v1, v2 = xyz[ns[0]] - xyz[pt], xyz[ns[1]] - xyz[pt]
    angle = np.degrees(
        np.arccos(
            np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)
        )
    )
    cc_dist = float(np.linalg.norm(xyz[cs[0]] - xyz[cs[1]]))
    assert 70.0 < angle < 105.0
    assert 1.45 < cc_dist < 1.60


@pytest.mark.parametrize("permutation", [1, 2, 3])
def test_mmff_typed_octahedral_center_preserves_geometry_and_stereo(
    permutation,
) -> None:
    smiles = f"F[Si@OH{permutation}-2](Cl)(Br)(I)(C)N"
    mol = rdkit._conformer(smiles, seed=7)
    si = next(a for a in mol.GetAtoms() if a.GetAtomicNum() == 14)
    c_idx = si.GetIdx()
    nbs = [n.GetIdx() for n in si.GetNeighbors()]
    xyz = mol.GetConformer().GetPositions()
    vecs = xyz[nbs] - xyz[c_idx]
    units = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    angles = np.sort(
        np.degrees(np.arccos(np.clip((units @ units.T)[np.triu_indices(6, 1)], -1, 1)))
    )
    assert np.max(np.abs(angles[:12] - 90.0)) < 5.0
    assert np.max(np.abs(angles[12:] - 180.0)) < 5.0
    # RDKit's 3D octahedral tag perception skips Si; re-type center to S on identical 3D coords.
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(c_idx).SetAtomicNum(16)
    rw.GetAtomWithIdx(c_idx).SetFormalCharge(0)
    probe = rw.GetMol()
    Chem.AssignAtomChiralTagsFromStructure(probe, replaceExistingTags=True)
    atom = probe.GetAtomWithIdx(c_idx)
    assert atom.GetChiralTag() == Chem.ChiralType.CHI_OCTAHEDRAL
    assert atom.GetIntProp("_chiralPermutation") == permutation


def test_ff_minimization_fingerprint_invalidates_on_bond_mutation(api) -> None:
    import attr
    import biotite.structure as struc
    from tmol_core.chemical.ideal_coords import full_ideal_coords

    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "CCC", protonate=False, seed=0
    )
    assert info._ff_minimized_fingerprint is not None
    arr = info.atom_array.copy()
    bonds = arr.bonds.as_array().copy()
    c0_h = next(
        int(b if a == 0 else a)
        for a, b, _ in bonds
        if (a == 0 or b == 0) and arr.element[b if a == 0 else a] == "H"
    )
    c2_h = next(
        int(b if a == 2 else a)
        for a, b, _ in bonds
        if (a == 2 or b == 2) and arr.element[b if a == 2 else a] == "H"
    )
    for idx, (a, b, t) in enumerate(bonds):
        if {a, b} == {0, c0_h}:
            bonds[idx] = [2, c0_h, t]
        elif {a, b} == {2, c2_h}:
            bonds[idx] = [0, c2_h, t]
    arr.bonds = struc.BondList(len(arr), bonds)
    mutated = attr.evolve(info, atom_array=arr)
    object.__setattr__(
        mutated, "_ff_minimized_fingerprint", info._ff_minimized_fingerprint
    )
    prep = api.ligand.prepare_single_ligand(mutated, geometry="optimize")
    coords_map = full_ideal_coords(prep.residue_type)
    max_bond = max(
        float(np.linalg.norm(coords_map[a] - coords_map[b]))
        for a, b, *_ in prep.residue_type.bonds
    )
    assert max_bond < 1.8


def test_long_chain_ff_minimization_converges_and_unconverged_does_not_skip(
    api, monkeypatch
) -> None:
    generated = rdkit.smiles_to_charged_mol2("C" * 20, seed=0)
    assert generated.ff_converged is True

    # Simulate an unconverged FF cleanup: _ff_minimized_fingerprint must stay None.
    monkeypatch.setattr(rdkit, "_forcefield_minimize", lambda *a, **kw: False)
    rdkit._seeded_coordinates.cache_clear()
    try:
        info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
            "CCC", protonate=False, seed=1
        )
        assert info._ff_minimized_fingerprint is None
    finally:
        rdkit._seeded_coordinates.cache_clear()


def test_partial_charges_cache_respects_atom_order_and_concurrent_clear() -> None:
    smiles = "CC(=O)O"
    mol = rdkit._conformer(smiles, seed=0)
    _, q_orig = rdkit._partial_charges(mol, smiles)
    mol_rev = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    _, q_rev = rdkit._partial_charges(mol_rev, smiles)
    np.testing.assert_allclose(q_rev, list(reversed(q_orig)), atol=1e-12)

    # Clearing the cache concurrently must never raise KeyError.
    rdkit._MMFF94_CHARGES_CACHE.clear()
    _, q_after_clear = rdkit._partial_charges(mol, smiles)
    np.testing.assert_allclose(q_after_clear, q_orig, atol=1e-12)


def test_ff_minimization_fingerprint_tolerates_fp32_noise_and_tracks_source_subtype(
    api,
) -> None:
    from tmol_core.ligand._detect import _ff_minimization_fingerprint

    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "CCC", protonate=False, seed=0
    )
    base_fp = info._ff_minimized_fingerprint
    assert base_fp is not None

    # FP32 / MOL2 rounding noise (~1.19e-7 A) must not spuriously invalidate the fingerprint.
    noisy = info.atom_array.copy()
    noisy.coord = noisy.coord.astype(np.float64) + 1.19e-7
    assert _ff_minimization_fingerprint(noisy) == base_fp

    # Meaningful coordinate movement must invalidate the fingerprint.
    moved = info.atom_array.copy()
    moved.coord = moved.coord.astype(np.float64) + 1e-2
    assert _ff_minimization_fingerprint(moved) != base_fp

    # Mutating tmol_source_subtype must invalidate the fingerprint.
    retyped = info.atom_array.copy()
    subtypes = retyped.get_annotation("tmol_source_subtype").copy()
    subtypes[0] = "ar" if subtypes[0] != "ar" else "3"
    retyped.set_annotation("tmol_source_subtype", subtypes)
    assert _ff_minimization_fingerprint(retyped) != base_fp


def test_mmff94_charges_cache_lru_eviction_and_thread_safety(monkeypatch) -> None:
    rdkit._seeded_coordinates.cache_clear()
    try:
        monkeypatch.setattr(rdkit, "_MMFF94_CHARGES_CACHE_MAXSIZE", 2)
        mol_co = rdkit._conformer("CO", seed=0)
        mol_cc = rdkit._conformer("CC", seed=0)
        key_co = rdkit._mmff94_charge_cache_key("CO", mol_co)
        key_cc = rdkit._mmff94_charge_cache_key("CC", mol_cc)
        assert key_co in rdkit._MMFF94_CHARGES_CACHE
        assert key_cc in rdkit._MMFF94_CHARGES_CACHE

        # Reading CO promotes it to MRU so inserting CN evicts CC, keeping CO and CN.
        rdkit._partial_charges(mol_co, "CO")
        mol_cn = rdkit._conformer("CN", seed=0)
        key_cn = rdkit._mmff94_charge_cache_key("CN", mol_cn)
        assert key_co in rdkit._MMFF94_CHARGES_CACHE
        assert key_cn in rdkit._MMFF94_CHARGES_CACHE
        assert key_cc not in rdkit._MMFF94_CHARGES_CACHE

        # Real concurrent threads exercising LRU insert, read, eviction, and clear.
        monkeypatch.setattr(rdkit, "_MMFF94_CHARGES_CACHE_MAXSIZE", 4)
        rdkit._seeded_coordinates.cache_clear()
        smiles_list = [
            "CO",
            "CC",
            "CN",
            "CCO",
            "CCC",
            "CCN",
            "CC=O",
            "CC(=O)O",
            "COC",
            "CS",
        ]
        mols = {s: rdkit._conformer(s, seed=0) for s in smiles_list}
        expected = {s: rdkit._partial_charges(mols[s], s) for s in smiles_list}

        def _worker(idx: int) -> None:
            s = smiles_list[idx % len(smiles_list)]
            mol = mols[s]
            props = rdkit.AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
            rdkit._cache_mmff94_charges(s, mol, props)
            if idx % 7 == 0:
                rdkit._seeded_coordinates.cache_clear()
            got_type, got_q = rdkit._partial_charges(mol, s)
            want_type, want_q = expected[s]
            assert got_type == want_type
            np.testing.assert_allclose(got_q, want_q, atol=1e-12)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(64)))
    finally:
        rdkit._seeded_coordinates.cache_clear()


def test_nonfinite_refinement_raises_floating_point_error(conformer_execution) -> None:
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        conformer_execution.planar_refine(
            np.array([[0.0, 0.0], [1e200, 0.0]], dtype=np.float64),
            [(0, 1, 1.5)],
            20,
        )
    overflow_coords = np.array([[1e39, 0.0, 0.0]], dtype=np.float64)
    zero_bounds = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        conformer_execution.stress_refine(
            overflow_coords, zero_bounds, zero_bounds, zero_bounds, zero_bounds, [], []
        )
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        conformer_execution.chiral_anneal(
            overflow_coords,
            zero_bounds,
            zero_bounds,
            zero_bounds,
            zero_bounds,
            [],
            [],
            0,
        )
    nan_plane = np.array(
        [[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    l4 = np.zeros((4, 4), dtype=np.float64)
    u4 = np.full((4, 4), 1e5, dtype=np.float64)
    np.fill_diagonal(u4, 0.0)
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        conformer_execution.stress_refine(nan_plane, l4, u4, l4, u4, [[0, 1, 2, 3]], [])

    # Large finite planar covariance (e.g. s=2e38 -> eig ~1.6e77) must fall back
    # cleanly to eigh without OverflowError; s=1e39 must raise FloatingPointError.
    for scale in (2e38, 1e39):
        planar_pts = np.array(
            [
                [-scale, -scale, 0.0],
                [-scale, scale, 0.0],
                [scale, -scale, 0.0],
                [scale, scale, 0.0],
            ],
            dtype=np.float64,
        )
        if scale == 2e38:
            out_s = conformer_execution.stress_refine(
                planar_pts, l4, u4, l4, u4, [[0, 1, 2, 3]], []
            )
            out_c = conformer_execution.chiral_anneal(
                planar_pts, l4, u4, l4, u4, [[0, 1, 2, 3]], [], 0
            )
            np.testing.assert_allclose(out_s, planar_pts.astype(np.float32))
            np.testing.assert_allclose(out_c, planar_pts.astype(np.float32))
        else:
            with pytest.raises(
                FloatingPointError,
                match="ligand refinement produced nonfinite coordinates",
            ):
                conformer_execution.stress_refine(
                    planar_pts, l4, u4, l4, u4, [[0, 1, 2, 3]], []
                )
            with pytest.raises(
                FloatingPointError,
                match="ligand refinement produced nonfinite coordinates",
            ):
                conformer_execution.chiral_anneal(
                    planar_pts, l4, u4, l4, u4, [[0, 1, 2, 3]], [], 0
                )
