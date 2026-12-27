"""Regression tests for analytical NumPy ligand conformer refinement."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from tmol_core.ligand import _conformer_generation as core_cg
from tmol_core.ligand import _numpy_conformer as cg
from tmol_core.optimization.strong_wolfe import two_loop_direction


def _torch_refinement_loss(
    coords: torch.Tensor,
    initial_lower: np.ndarray,
    initial_upper: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    components: list[list[int]],
    chirals: list[tuple[int, int, int, int, float]],
    *,
    fourth_dimension: float | None = None,
) -> torch.Tensor:
    tri = np.triu(np.ones_like(initial_lower, dtype=bool), 1)
    exact = tri & np.isclose(initial_lower, initial_upper)
    nonexact = tri & ~exact
    finite_upper = nonexact & (upper < 1e4)

    def _pair_dist(mask: np.ndarray) -> torch.Tensor:
        pi, pj = np.nonzero(mask)
        delta = coords[torch.as_tensor(pi)] - coords[torch.as_tensor(pj)]
        return torch.sqrt(torch.clamp_min((delta * delta).sum(dim=1), 1e-12))

    d_exact = _pair_dist(exact)
    d_lower = _pair_dist(nonexact)
    d_upper = _pair_dist(finite_upper)
    loss = (
        core_cg.W_EXACT * ((d_exact - torch.as_tensor(initial_lower[exact])) ** 2).sum()
        + core_cg.W_BOUND
        * (torch.relu(torch.as_tensor(lower[nonexact]) - d_lower) ** 2).sum()
        + core_cg.W_BOUND
        * (torch.relu(d_upper - torch.as_tensor(upper[finite_upper])) ** 2).sum()
    )
    xyz = coords[:, :3]
    for comp in components:
        if len(comp) < 4:
            continue
        pts = xyz[torch.as_tensor(comp)]
        pts = pts - pts.mean(dim=0, keepdim=True)
        loss = loss + core_cg.W_PLANE * torch.linalg.eigvalsh(pts.T @ pts)[0]
    if chirals:
        ch = np.asarray(chirals, dtype=np.float64).reshape(-1, 5)
        origin = xyz[torch.as_tensor(ch[:, 0].astype(np.int64))]
        u = xyz[torch.as_tensor(ch[:, 1].astype(np.int64))] - origin
        v = xyz[torch.as_tensor(ch[:, 2].astype(np.int64))] - origin
        w = xyz[torch.as_tensor(ch[:, 3].astype(np.int64))] - origin
        vol = (u * torch.linalg.cross(v, w, dim=1)).sum(dim=1)
        sign = torch.as_tensor(ch[:, 4], dtype=torch.float64)
        loss = (
            loss
            + core_cg.W_CHIRAL
            * (torch.relu(core_cg.CHIRAL_MARGIN - sign * vol) ** 2).sum()
        )
    if fourth_dimension is not None and fourth_dimension > 0:
        loss = loss + float(fourth_dimension) * (coords[:, 3] ** 2).sum()
    return loss


@pytest.mark.parametrize(
    "dim, fourth_dimension, use_chirals, shift, n_components",
    [
        (3, None, True, 0.0, 2),
        (3, None, False, 0.0, 2),
        (4, 0.0, True, 0.0, 2),
        (4, 5.0, True, 0.0, 2),
        (3, None, True, 1000.0, 2),
        (3, None, True, 0.0, 5),
    ],
    ids=[
        "3d-chiral",
        "3d-no-chiral",
        "4d-zero",
        "4d-positive",
        "3d-shifted",
        "3d-many-planes",
    ],
)
def test_refinement_value_and_grad_matches_torch_float64_autograd(
    dim, fourth_dimension, use_chirals, shift, n_components
):
    rng = np.random.default_rng(42)
    n = 24
    l0 = rng.uniform(1.0, 2.5, (n, n))
    l0 = 0.5 * (l0 + l0.T)
    np.fill_diagonal(l0, 0.0)
    u0 = l0 + rng.uniform(0.5, 4.0, (n, n))
    u0 = 0.5 * (u0 + u0.T)
    for i in range(n - 1):
        l0[i, i + 1] = u0[i, i + 1] = 1.54
        l0[i + 1, i] = u0[i + 1, i] = 1.54
    lower = l0.copy()
    upper = u0.copy()
    upper[0, 10] = upper[10, 0] = 1e6
    all_components = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
        [17, 18, 19, 20],
    ]
    components = all_components[:n_components]
    chirals = (
        [(0, 1, 2, 3, 1.0), (4, 5, 6, 7, -1.0), (8, 9, 10, 11, 1.0)]
        if use_chirals
        else []
    )

    coords = rng.standard_normal((n, dim)) + shift
    params_np = cg._prepare_dense_parameters(l0, u0, lower, upper, components, chirals)
    scratch = cg._RefinementScratch(n)
    loss_np, grad_np = cg._refinement_value_and_grad(
        coords, params_np, fourth_dimension=fourth_dimension, scratch=scratch
    )

    coords_th = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    loss_th = _torch_refinement_loss(
        coords_th,
        l0,
        u0,
        lower,
        upper,
        components,
        chirals,
        fourth_dimension=fourth_dimension,
    )
    loss_th.backward()

    assert loss_np == pytest.approx(float(loss_th.detach()), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad_np, coords_th.grad.numpy(), rtol=1e-12, atol=1e-12)


def test_planar_value_and_grad_matches_torch_float64_autograd():
    rng = np.random.default_rng(7)
    y0 = rng.standard_normal((10, 2))
    pairs = [(0, 1, 1.4), (1, 2, 1.4), (2, 3, 1.4), (0, 3, 2.4), (5, 6, 1.5)]
    pi = np.asarray([p[0] for p in pairs], dtype=np.intp)
    pj = np.asarray([p[1] for p in pairs], dtype=np.intp)
    tg = np.asarray([p[2] for p in pairs], dtype=np.float64)

    loss_np, grad_np = cg._planar_value_and_grad(y0, pi, pj, tg)

    y_th = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
    delta = y_th[torch.as_tensor(pi)] - y_th[torch.as_tensor(pj)]
    dist = torch.sqrt(torch.clamp_min((delta * delta).sum(dim=1), 1e-12))
    loss_th = ((dist - torch.as_tensor(tg)) ** 2).sum()
    loss_th.backward()

    assert abs(loss_np - float(loss_th.detach())) < 1e-12
    assert np.max(np.abs(grad_np - y_th.grad.numpy())) < 1e-12


class _ReferenceTwoLoopExecution:
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)
    zero_coefficients = staticmethod(lambda rhos: [0.0] * len(rhos))

    @staticmethod
    def set_coefficient(coeffs, index, value):
        coeffs[index] = value
        return coeffs

    @staticmethod
    def fori_loop(lower, upper, body, state):
        for i in range(lower, upper):
            state = body(i, state)
        return state


def test_compact_two_loop_matches_reference_across_eviction_and_reset():
    rng = np.random.default_rng(99)
    n, m = 45, 7
    compact = cg._CompactTwoLoop(m, n)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for step in range(25):
        if step == 14:
            # Simulate a curvature reset (history cleared and restarted).
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
        else:
            s = rng.standard_normal(n)
            y = s + 0.25 * rng.standard_normal(n)
            sy = float(np.dot(s, y))
            assert sy > 0.0
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
            if len(s_hist) > m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)

        grad = rng.standard_normal(n)
        scale = (
            0.7
            if not s_hist
            else float(np.dot(s_hist[-1], y_hist[-1]) / np.dot(y_hist[-1], y_hist[-1]))
        )
        got = compact(grad, s_hist, y_hist, rho_hist, scale)
        want = two_loop_direction(
            grad,
            s_hist,
            y_hist,
            rho_hist,
            scale,
            len(s_hist),
            _ReferenceTwoLoopExecution,
        )
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


def test_refinement_entry_points_preserve_dtypes_under_meta_and_threads():
    rng = np.random.default_rng(11)
    n = 6
    l0 = np.full((n, n), 1.5)
    u0 = np.full((n, n), 3.0)
    np.fill_diagonal(l0, 0.0)
    np.fill_diagonal(u0, 0.0)
    for i in range(n - 1):
        l0[i, i + 1] = u0[i, i + 1] = 1.5
        l0[i + 1, i] = u0[i + 1, i] = 1.5
    coords3 = rng.standard_normal((n, 3))
    y0 = rng.standard_normal((n, 2))
    pairs = [(i, i + 1, 1.5) for i in range(n - 1)]

    def run_once():
        with torch.device("meta"):
            a = cg.chiral_anneal(coords3, l0, u0, l0, u0, [], [(0, 1, 2, 3, 1.0)], 7)
            s = cg.stress_refine(coords3, l0, u0, l0, u0, [], [])
            p = cg.planar_refine(y0, pairs, 20)
        return a, s, p

    a0, s0, p0 = run_once()
    assert a0.dtype == np.float32 and np.isfinite(a0).all()
    assert s0.dtype == np.float32 and np.isfinite(s0).all()
    assert p0.dtype == np.float64 and np.isfinite(p0).all()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: run_once(), range(4)))
    for a, s, p in results:
        np.testing.assert_array_equal(a, a0)
        np.testing.assert_array_equal(s, s0)
        np.testing.assert_array_equal(p, p0)


def test_octahedral_sf5_and_sf6_angles():
    pytest.importorskip("rdkit")
    from tmol_core.ligand._rdkit_backend import _conformer

    def _sulfur_angles(smiles: str) -> np.ndarray:
        mol = _conformer(smiles, seed=0)
        xyz = mol.GetConformer().GetPositions()
        s_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 16)
        nbs = [n.GetIdx() for n in mol.GetAtomWithIdx(s_idx).GetNeighbors()]
        vecs = xyz[nbs] - xyz[s_idx]
        units = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.sort(
            np.degrees(
                np.arccos(np.clip((units @ units.T)[np.triu_indices(6, 1)], -1, 1))
            )
        )

    expected = np.array([90.0] * 12 + [180.0] * 3)
    assert np.max(np.abs(_sulfur_angles("FS(F)(F)(F)(F)F") - expected)) < 0.1
    ph_sf5 = _sulfur_angles("FS(F)(F)(F)(F)c1ccccc1")
    # Steric repulsion from the phenyl ortho carbons produces ~1 deg umbrella tilt
    # of equatorial fluorines (~2.1 deg on trans F-S-F), vs ~11.6 deg without the fix.
    assert np.max(np.abs(ph_sf5[:12] - 90.0)) < 1.5
    assert np.max(np.abs(ph_sf5[12:] - 180.0)) < 2.5


@pytest.mark.parametrize("permutation", [1, 2, 15, 30])
def test_declared_octahedral_stereo_survives_conformer_generation(permutation):
    rdkit_chem = pytest.importorskip("rdkit.Chem")
    from tmol_core.ligand._rdkit_backend import _conformer

    smiles = f"F[S@OH{permutation}](Cl)(Br)(I)(C)N"
    mol = _conformer(smiles, seed=7)
    sulfur = next(a for a in mol.GetAtoms() if a.GetAtomicNum() == 16)
    rdkit_chem.AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=True)
    assert sulfur.GetChiralTag() == rdkit_chem.ChiralType.CHI_OCTAHEDRAL
    assert sulfur.GetIntProp("_chiralPermutation") == permutation


def test_medium_ring_unspecified_double_bond_is_planar_cis_and_explicit_trans_honored():
    rdkit_chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import rdMolTransforms
    from tmol_core.ligand._rdkit_backend import _conformer

    def _endocyclic_dihedral(smiles: str) -> float:
        mol = _conformer(smiles, seed=0)
        db = next(
            b for b in mol.GetBonds() if b.GetBondType() == rdkit_chem.BondType.DOUBLE
        )
        i, j = db.GetBeginAtomIdx(), db.GetEndAtomIdx()
        ri = next(
            n.GetIdx()
            for n in mol.GetAtomWithIdx(i).GetNeighbors()
            if n.GetIdx() != j and n.GetAtomicNum() == 6
        )
        rj = next(
            n.GetIdx()
            for n in mol.GetAtomWithIdx(j).GetNeighbors()
            if n.GetIdx() != i and n.GetAtomicNum() == 6
        )
        return abs(rdMolTransforms.GetDihedralDeg(mol.GetConformer(), ri, i, j, rj))

    assert _endocyclic_dihedral("C1=CCCCCCC1") < 5.0
    assert _endocyclic_dihedral("C1=CCCCCCCC1") < 5.0
    assert _endocyclic_dihedral("C1/C=C/CCCCC1") > 120.0
    for seed in range(4):
        mol = _conformer("[H]C1/C=C/CCCCC1", seed=seed)
        db = next(
            b for b in mol.GetBonds() if b.GetBondType() == rdkit_chem.BondType.DOUBLE
        )
        i, j = db.GetBeginAtomIdx(), db.GetEndAtomIdx()
        ri = next(
            n.GetIdx()
            for n in mol.GetAtomWithIdx(i).GetNeighbors()
            if n.GetIdx() != j and n.GetAtomicNum() == 6
        )
        rj = next(
            n.GetIdx()
            for n in mol.GetAtomWithIdx(j).GetNeighbors()
            if n.GetIdx() != i and n.GetAtomicNum() == 6
        )
        assert (
            abs(rdMolTransforms.GetDihedralDeg(mol.GetConformer(), ri, i, j, rj))
            > 120.0
        )


def test_planar_refinement_gradient_matches_torch_autograd_for_ill_conditioned_plane():
    a = np.sqrt(17.5 / 4.0)
    b = np.sqrt(0.022188 / 4.0)
    base_pts = np.array(
        [[a, b, 0.0], [a, -b, 0.0], [-a, b, 0.0], [-a, -b, 0.0]],
        dtype=np.float64,
    )
    l0 = np.zeros((4, 4), dtype=np.float64)
    u0 = np.full((4, 4), 1e5, dtype=np.float64)
    np.fill_diagonal(u0, 0.0)
    params = cg._prepare_dense_parameters(l0, u0, l0, u0, [[0, 1, 2, 3]], [])

    for seed in (*range(50), 123):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        pts = base_pts @ q.T
        loss_np, grad_np = cg._refinement_value_and_grad(pts, params)

        pts_t = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
        loss_t = _torch_refinement_loss(pts_t, l0, u0, l0, u0, [[0, 1, 2, 3]], [])
        loss_t.backward()

        assert abs(loss_np - float(loss_t.detach())) < 1e-13
        assert np.max(np.abs(grad_np - pts_t.grad.numpy())) < 1e-12


def test_planar_refine_raises_floating_point_error_on_nonfinite_coordinates():
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg.planar_refine(
            np.array([[0.0, 0.0], [1e200, 0.0]], dtype=np.float64),
            [(0, 1, 1.5)],
            20,
        )


def test_refinement_raises_floating_point_error_on_fp32_overflow_and_planar_nan():
    overflow_coords = np.array([[1e39, 0.0, 0.0]], dtype=np.float64)
    zero_bounds = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg.stress_refine(
            overflow_coords, zero_bounds, zero_bounds, zero_bounds, zero_bounds, [], []
        )
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg.chiral_anneal(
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
    params = cg._prepare_dense_parameters(l4, u4, l4, u4, [[0, 1, 2, 3]], [])
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg._refinement_value_and_grad(nan_plane, params)
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg.stress_refine(nan_plane, l4, u4, l4, u4, [[0, 1, 2, 3]], [])
    with pytest.raises(
        FloatingPointError, match="ligand refinement produced nonfinite coordinates"
    ):
        cg.chiral_anneal(nan_plane, l4, u4, l4, u4, [[0, 1, 2, 3]], [], 0)


@pytest.mark.parametrize(
    "smiles, expected_name",
    [
        ("[H]/C(F)=C(\\[H])Cl", "STEREOZ"),
        ("[H]/C1=C(\\CCCCCC1)[H]", "STEREOE"),
    ],
    ids=["explicit-h-fluoro-chloro-alkene-z", "explicit-h-trans-cyclooctene-e"],
)
def test_explicit_h_alkene_stereo_preserved_when_retaining_hydrogens(
    smiles, expected_name
):
    rdkit_chem = pytest.importorskip("rdkit.Chem")
    expected = getattr(rdkit_chem.BondStereo, expected_name)

    params = rdkit_chem.SmilesParserParams()
    params.removeHs = False
    mol = rdkit_chem.AddHs(rdkit_chem.MolFromSmiles(smiles, params))
    coords = core_cg._embed_ligand(mol, smiles, seed=0)
    conf = rdkit_chem.Conformer(mol.GetNumAtoms())
    conf.SetPositions(np.asarray(coords, dtype=np.float64))
    mol.AddConformer(conf, assignId=True)
    rdkit_chem.AssignStereochemistryFrom3D(mol)
    db = next(
        b for b in mol.GetBonds() if b.GetBondType() == rdkit_chem.BondType.DOUBLE
    )
    assert db.GetStereo() == expected

    # Also verify the default removeHs=True + AddHs path agrees.
    mol_stripped = rdkit_chem.AddHs(rdkit_chem.MolFromSmiles(smiles))
    coords_stripped = core_cg._embed_ligand(mol_stripped, smiles, seed=0)
    conf_stripped = rdkit_chem.Conformer(mol_stripped.GetNumAtoms())
    conf_stripped.SetPositions(np.asarray(coords_stripped, dtype=np.float64))
    mol_stripped.AddConformer(conf_stripped, assignId=True)
    rdkit_chem.AssignStereochemistryFrom3D(mol_stripped)
    db_stripped = next(
        b
        for b in mol_stripped.GetBonds()
        if b.GetBondType() == rdkit_chem.BondType.DOUBLE
    )
    assert db_stripped.GetStereo() == expected


def test_multimetal_chelate_bfs_excludes_other_metals_and_is_order_invariant():
    rdkit_chem = pytest.importorskip("rdkit.Chem")

    smiles_variants = (
        "[O-]12->[Pt+4]34(<-[Cl-]->[Na+]<-1(<-[O-]->4CC2)<-[Cl-]->3)(<-[Cl-])<-[Cl-]",
        "[Cl-]1->[Na+]23<-[O-]4CC[O-]->2->[Pt+4]<-1<-4(<-[Cl-])(<-[Cl-])<-[Cl-]->3",
        "[Pt+4]123(<-[Cl-])(<-[O-]4CC[O-]->3->[Na+]<-4(<-[Cl-]->2)<-[Cl-]->1)<-[Cl-]",
    )
    canonical_signatures = []
    for smiles in smiles_variants:
        mol = rdkit_chem.AddHs(rdkit_chem.MolFromSmiles(smiles))
        pt = next(a for a in mol.GetAtoms() if a.GetAtomicNum() == 78)
        neighbors = [n.GetIdx() for n in pt.GetNeighbors()]
        angles = core_cg._octahedral_angles(mol, pt, neighbors)
        oxygens = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8}
        o_pt_o = [ang for a, _, c, ang in angles if {a, c} == oxygens]
        assert o_pt_o == [90.0]

        ranks = rdkit_chem.CanonicalRankAtoms(mol, breakTies=False)
        sig = sorted(
            (min(ranks[a], ranks[c]), max(ranks[a], ranks[c]), ang)
            for a, _, c, ang in angles
        )
        canonical_signatures.append(sig)

    assert canonical_signatures[0] == canonical_signatures[1] == canonical_signatures[2]


def test_compact_two_loop_rollover_matches_reference():
    rng = np.random.default_rng(7)
    n_vars, cap = 90, 50
    compact = cg._CompactTwoLoop(cap, n_vars)
    steps, diffs, rhos = [], [], []
    for _ in range(cap + 25):
        s = rng.standard_normal(n_vars)
        y = s + 0.3 * rng.standard_normal(n_vars)
        g = rng.standard_normal(n_vars)
        steps.append(s)
        diffs.append(y)
        rhos.append(1.0 / float(np.dot(s, y)))
        if len(steps) > cap:
            steps.pop(0)
            diffs.pop(0)
            rhos.pop(0)
        got = compact(g, steps, diffs, rhos, 0.8)
        ref = two_loop_direction(
            g, steps, diffs, rhos, 0.8, len(steps), _ReferenceTwoLoopExecution
        )
        np.testing.assert_allclose(got, ref, atol=1e-11, rtol=1e-11)


def test_eem_partial_charges_returns_none_for_coincident_atoms():
    rdkit_chem = pytest.importorskip("rdkit.Chem")
    from tmol_core.ligand._rdkit_backend import _eem_partial_charges

    # Two coincident atoms in water.
    water = rdkit_chem.MolFromMolBlock(
        "\n  water\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 O   0  0\n"
        "    0.0000    0.0000    0.0000 H   0  0\n"
        "   -0.2400    0.9266    0.0000 H   0  0\n"
        "  1  2  1  0\n"
        "  1  3  1  0\n"
        "M  END\n",
        removeHs=False,
    )
    assert _eem_partial_charges(water) is None

    # All-zero coordinates for methane.
    ch4 = rdkit_chem.AddHs(rdkit_chem.MolFromSmiles("C"))
    conf = rdkit_chem.Conformer(ch4.GetNumAtoms())
    for idx in range(ch4.GetNumAtoms()):
        conf.SetAtomPosition(idx, (0.0, 0.0, 0.0))
    ch4.AddConformer(conf)
    assert _eem_partial_charges(ch4) is None
