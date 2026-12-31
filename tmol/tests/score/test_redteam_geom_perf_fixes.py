"""Regression tests for CPU multi-pose WholePosePlan sharding and
geometry / cartbonded / disulfide NaN guards.
"""

from __future__ import annotations

import io
from pathlib import Path

import attr
import numpy as np
import pytest
import torch
import zstandard

import tmol
from tests.native import ROOT, load_pybind
from tmol.database import ParameterDatabase
from tmol.pack.rotamer._conformer_compiled import chi_correction_derivatives
from tmol.pose import repeat_pose_stack
from tmol.score import ScoreType
from tmol_core.io.disulfides import find_disulfide_pairs
from tmol_core.pose.builder import PoseStackBuilder

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_DIR = _REPO_ROOT / "tmol" / "tests" / "data"


@pytest.fixture(scope="module")
def ubq_pose():
    return tmol.pose_stack_from_file(_DATA_DIR / "pdb" / "1ubq.pdb", device="cpu")


@pytest.fixture(scope="module")
def ubq8_pose():
    arr = tmol.atom_array_from_file(_DATA_DIR / "pdb" / "1ubq.pdb")
    return tmol.pose_stack_from_atom_array(arr[arr.res_id <= 8].copy(), device="cpu")


@pytest.fixture(scope="module")
def ubq1_pose():
    arr = tmol.atom_array_from_file(_DATA_DIR / "pdb" / "1ubq.pdb")
    return tmol.pose_stack_from_atom_array(arr[arr.res_id == 1].copy(), device="cpu")


@pytest.fixture(scope="module")
def single_atom_pose():
    na_pdb = (
        "HETATM    1 NA    NA A   1       0.000   0.000   0.000"
        "  1.00  0.00          NA  \nEND\n"
    )
    return tmol.pose_stack_from_file(
        io.StringIO(na_pdb), file_format="pdb", device="cpu"
    )


@pytest.fixture(scope="module")
def empty_block_pose(ubq8_pose):
    """Single-pose PoseStack whose blocks are all empty padding (-1)."""
    return attr.evolve(
        ubq8_pose,
        block_type_ind=torch.full_like(ubq8_pose.block_type_ind, -1),
        block_type_ind64=torch.full_like(ubq8_pose.block_type_ind64, -1),
        inter_residue_connections=torch.full_like(
            ubq8_pose.inter_residue_connections, -1
        ),
        inter_residue_connections64=torch.full_like(
            ubq8_pose.inter_residue_connections64, -1
        ),
    )


@pytest.fixture(scope="module")
def geom_ext(tmp_path_factory):
    build_dir = tmp_path_factory.mktemp("geom_rt_fix_a2")
    return load_pybind(
        build_dir,
        "_geom_rt_fix_a2",
        ROOT / "tmol/tests/score/common/geom/geom.pybind.cpp",
    )


# --- Fix #1: CPU multi-pose WholePosePlan sharding ---


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_multipose_plan_batch_parity_and_determinism(ubq8_pose, batch_size, dtype):
    sf = tmol.beta2016_score_function(device="cpu")
    ps_b = repeat_pose_stack(ubq8_pose, batch_size)
    mb = sf.render_whole_pose_scoring_module(ps_b)

    orig_threads = torch.get_num_threads()
    try:
        # Single-thread reference on the same batch and single pose.
        torch.set_num_threads(1)
        m1 = sf.render_whole_pose_scoring_module(ubq8_pose)
        c1 = ubq8_pose.coords.to(dtype=dtype).clone().requires_grad_(True)
        e1 = m1(c1)
        assert m1._whole_pose_plan is not None
        e1.sum().backward()
        with torch.no_grad():
            e1_ng = m1(ubq8_pose.coords.to(dtype=dtype))

        cb_st = ps_b.coords.to(dtype=dtype).clone().requires_grad_(True)
        eb_st = mb(cb_st)
        assert mb._whole_pose_plan is not None
        eb_st.sum().backward()

        # Multi-threaded sharded execution and repeatability.
        torch.set_num_threads(4)
        cb = ps_b.coords.to(dtype=dtype).clone().requires_grad_(True)
        eb = mb(cb)
        eb.sum().backward()
        with torch.no_grad():
            eb_ng = mb(ps_b.coords.to(dtype=dtype))

        cb_repeat = ps_b.coords.to(dtype=dtype).clone().requires_grad_(True)
        eb_repeat = mb(cb_repeat)
        eb_repeat.sum().backward()
    finally:
        torch.set_num_threads(orig_threads)

    assert torch.equal(eb, eb_repeat)
    assert torch.equal(cb.grad, cb_repeat.grad)
    atol = 1e-4 if dtype == torch.float32 else 1e-10
    assert torch.allclose(eb, eb_st, atol=atol, rtol=1e-5)
    assert torch.allclose(cb.grad, cb_st.grad, atol=atol, rtol=1e-5)
    for i in range(batch_size):
        assert torch.allclose(eb[i], e1[0], atol=atol, rtol=1e-5)
        assert torch.allclose(eb_ng[i], e1_ng[0], atol=atol, rtol=1e-5)
        assert torch.allclose(cb.grad[i], c1.grad[0], atol=atol, rtol=1e-5)


def test_cpu_multipose_plan_ragged_batch_parity(ubq_pose, ubq8_pose):
    sf = tmol.beta2016_score_function(device="cpu")
    poses = [ubq8_pose, ubq_pose, ubq8_pose, ubq_pose]
    ps_mix = PoseStackBuilder.from_poses(poses, device=torch.device("cpu"))
    m_mix = sf.render_whole_pose_scoring_module(ps_mix)

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        refs = []
        for ps in (ubq8_pose, ubq_pose):
            m = sf.render_whole_pose_scoring_module(ps)
            c = ps.coords.clone().requires_grad_(True)
            e = m(c)
            assert m._whole_pose_plan is not None
            e.sum().backward()
            with torch.no_grad():
                e_ng = m(ps.coords)
            refs.append((e_ng[0].item(), e[0].item(), c.grad[0].clone()))

        c_st = ps_mix.coords.clone().requires_grad_(True)
        e_st = m_mix(c_st)
        assert m_mix._whole_pose_plan is not None
        e_st.sum().backward()

        torch.set_num_threads(4)
        c_mix = ps_mix.coords.clone().requires_grad_(True)
        e_mix = m_mix(c_mix)
        e_mix.sum().backward()
        with torch.no_grad():
            e_mix_ng = m_mix(ps_mix.coords)
    finally:
        torch.set_num_threads(orig_threads)

    assert torch.allclose(e_mix, e_st, atol=1e-4, rtol=1e-5)
    assert torch.allclose(c_mix.grad, c_st.grad, atol=1e-4, rtol=1e-5)
    for idx, ref_idx in enumerate((0, 1, 0, 1)):
        r_ng, r_e, r_g = refs[ref_idx]
        na = r_g.shape[0]
        assert e_mix_ng[idx].item() == pytest.approx(r_ng, abs=1e-4, rel=1e-5)
        assert e_mix[idx].item() == pytest.approx(r_e, abs=1e-4, rel=1e-5)
        assert torch.allclose(c_mix.grad[idx, :na], r_g, atol=1e-4, rtol=1e-5)


def test_cpu_multipose_plan_empty_and_single_atom_poses(
    empty_block_pose, single_atom_pose, ubq8_pose
):
    sf = tmol.beta2016_score_function(device="cpu")
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        # Solo empty-block pose and solo single-atom pose.
        for solo in (empty_block_pose, single_atom_pose):
            m = sf.render_whole_pose_scoring_module(solo)
            c = solo.coords.clone().requires_grad_(True)
            e = m(c)
            assert m._whole_pose_plan is not None
            e.sum().backward()
            assert torch.equal(e, torch.zeros_like(e))
            assert torch.equal(c.grad, torch.zeros_like(c))

        # Batched single-atom poses.
        ps_na4 = repeat_pose_stack(single_atom_pose, 4)
        m_na4 = sf.render_whole_pose_scoring_module(ps_na4)
        c_na4 = ps_na4.coords.clone().requires_grad_(True)
        e_na4 = m_na4(c_na4)
        assert m_na4._whole_pose_plan is not None
        e_na4.sum().backward()
        assert torch.equal(e_na4, torch.zeros_like(e_na4))
        assert torch.equal(c_na4.grad, torch.zeros_like(c_na4))

        # Ragged mix of empty-block, single-atom, and full poses.
        ps_mix = PoseStackBuilder.from_poses(
            [empty_block_pose, single_atom_pose, ubq8_pose, empty_block_pose],
            device=torch.device("cpu"),
        )
        m_mix = sf.render_whole_pose_scoring_module(ps_mix)

        torch.set_num_threads(1)
        c_st = ps_mix.coords.clone().requires_grad_(True)
        e_st = m_mix(c_st)
        assert m_mix._whole_pose_plan is not None
        e_st.sum().backward()

        m_ref = sf.render_whole_pose_scoring_module(ubq8_pose)
        c_ref = ubq8_pose.coords.clone().requires_grad_(True)
        e_ref = m_ref(c_ref)
        assert m_ref._whole_pose_plan is not None
        e_ref.sum().backward()

        torch.set_num_threads(4)
        c_mt = ps_mix.coords.clone().requires_grad_(True)
        e_mt = m_mix(c_mt)
        e_mt.sum().backward()
    finally:
        torch.set_num_threads(orig_threads)

    assert torch.allclose(e_mt, e_st, atol=1e-4, rtol=1e-5)
    assert torch.allclose(c_mt.grad, c_st.grad, atol=1e-4, rtol=1e-5)
    assert e_mt[0].item() == 0.0 and e_mt[1].item() == 0.0 and e_mt[3].item() == 0.0
    assert torch.equal(c_mt.grad[0], torch.zeros_like(c_mt.grad[0]))
    assert torch.equal(c_mt.grad[1], torch.zeros_like(c_mt.grad[1]))
    assert torch.equal(c_mt.grad[3], torch.zeros_like(c_mt.grad[3]))
    na = c_ref.shape[1]
    assert torch.allclose(e_mt[2], e_ref[0], atol=1e-4, rtol=1e-5)
    assert torch.allclose(c_mt.grad[2, :na], c_ref.grad[0], atol=1e-4, rtol=1e-5)


def test_cpu_multipose_plan_single_block_skip_nb_parity(ubq1_pose):
    """Single-block poses with LJLK+elec + bonded must not drop LJLK on CPU."""
    sf = tmol.ScoreFunction(ParameterDatabase.get_default(), device="cpu")
    for st in (
        ScoreType.fa_ljatr,
        ScoreType.fa_ljrep,
        ScoreType.fa_lk,
        ScoreType.fa_elec,
        ScoreType.cart_lengths,
        ScoreType.cart_angles,
    ):
        sf.set_weight(st, 1.0)

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        m1 = sf.render_whole_pose_scoring_module(ubq1_pose)
        c1 = ubq1_pose.coords.clone().requires_grad_(True)
        e1 = m1(c1)
        assert m1._whole_pose_plan is not None
        e1.sum().backward()

        torch.set_num_threads(4)
        ps4 = repeat_pose_stack(ubq1_pose, 4)
        m4 = sf.render_whole_pose_scoring_module(ps4)
        c4 = ps4.coords.clone().requires_grad_(True)
        e4 = m4(c4)
        assert m4._whole_pose_plan is not None
        e4.sum().backward()
    finally:
        torch.set_num_threads(orig_threads)

    for i in range(4):
        assert torch.allclose(e4[i], e1[0], atol=1e-4, rtol=1e-5)
        assert torch.allclose(c4.grad[i], c1.grad[0], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize(
    "score_types",
    [
        (
            ScoreType.lk_ball,
            ScoreType.lk_ball_iso,
            ScoreType.lk_bridge,
            ScoreType.lk_bridge_uncpl,
        ),
        (ScoreType.hbond,),
    ],
)
def test_cpu_multipose_plan_single_nonbonded_term_parity(ubq8_pose, score_types):
    sf = tmol.ScoreFunction(ParameterDatabase.get_default(), device="cpu")
    for st in score_types:
        sf.set_weight(st, 1.0)

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        m1 = sf.render_whole_pose_scoring_module(ubq8_pose)
        c1 = ubq8_pose.coords.clone().requires_grad_(True)
        e1 = m1(c1)
        assert m1._whole_pose_plan is not None
        e1.sum().backward()
        with torch.no_grad():
            e1_ng = m1(ubq8_pose.coords)

        torch.set_num_threads(4)
        ps4 = repeat_pose_stack(ubq8_pose, 4)
        m4 = sf.render_whole_pose_scoring_module(ps4)
        c4 = ps4.coords.clone().requires_grad_(True)
        e4 = m4(c4)
        assert m4._whole_pose_plan is not None
        e4.sum().backward()
        with torch.no_grad():
            e4_ng = m4(ps4.coords)
    finally:
        torch.set_num_threads(orig_threads)

    for i in range(4):
        assert torch.allclose(e4[i], e1[0], atol=1e-4, rtol=1e-5)
        assert torch.allclose(e4_ng[i], e1_ng[0], atol=1e-4, rtol=1e-5)
        assert torch.allclose(c4.grad[i], c1.grad[0], atol=1e-4, rtol=1e-5)


def test_cpu_multipose_plan_movable_blocks_parity(ubq8_pose):
    sf = tmol.beta2016_score_function(device="cpu")
    n_res = ubq8_pose.block_type_ind.shape[1]
    mov1 = torch.zeros((1, n_res), dtype=torch.bool)
    mov1[0, :4] = True
    mov2 = mov1.repeat(2, 1)

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        m1 = sf.render_whole_pose_scoring_module(ubq8_pose, movable_blocks=mov1)
        c1 = ubq8_pose.coords.clone().requires_grad_(True)
        e1 = m1(c1)
        assert m1._whole_pose_plan is not None
        e1.sum().backward()

        torch.set_num_threads(4)
        ps2 = repeat_pose_stack(ubq8_pose, 2)
        m2 = sf.render_whole_pose_scoring_module(ps2, movable_blocks=mov2)
        c2 = ps2.coords.clone().requires_grad_(True)
        e2 = m2(c2)
        assert m2._whole_pose_plan is not None
        e2.sum().backward()
    finally:
        torch.set_num_threads(orig_threads)

    for i in range(2):
        assert torch.allclose(e2[i], e1[0], atol=1e-4, rtol=1e-5)
        assert torch.allclose(c2.grad[i], c1.grad[0], atol=1e-4, rtol=1e-5)


# --- Fix #2: geom.hh, cartbonded_pair.hh, and disulfides.py NaN guards ---


def test_1gtv_regression_finite_score_and_grads():
    cif_path = _DATA_DIR / "sweep_regressions" / "alternate_polymer_chains_1gtv.cif.zst"
    raw = zstandard.ZstdDecompressor().decompress(cif_path.read_bytes()).decode("utf-8")
    ps, ctx = tmol.pose_stack_from_file(
        io.StringIO(raw),
        file_format="cif",
        prepare_ligands=True,
        strict_ligands=False,
        return_context=True,
        device="cpu",
    )
    sfxn = tmol.beta2016_score_function(
        param_db=ctx.parameter_database,
        device="cpu",
    )
    scorer = sfxn.render_whole_pose_scoring_module(ps)
    coords = ps.coords.clone().detach().requires_grad_(True)
    score = scorer(coords)
    assert scorer._whole_pose_plan is not None
    score.sum().backward()
    assert torch.isfinite(score).all()
    assert torch.isfinite(coords.grad).all()


@pytest.mark.parametrize(
    "score_type",
    [
        ScoreType.cart_lengths,
        ScoreType.cart_angles,
        ScoreType.cart_torsions,
        ScoreType.cart_impropers,
        ScoreType.cart_hxltorsions,
        ScoreType.disulfide,
        ScoreType.hbond,
        ScoreType.omega,
        ScoreType.rama,
        ScoreType.fa_ljatr,
        ScoreType.fa_ljrep,
        ScoreType.fa_lk,
        ScoreType.fa_elec,
        ScoreType.lk_ball,
        ScoreType.lk_ball_iso,
    ],
)
def test_coincident_and_collinear_finite_atoms_produce_zero_nans(ubq8_pose, score_type):
    sf = tmol.ScoreFunction(ParameterDatabase.get_default(), device="cpu")
    sf.set_weight(score_type, 1.0)
    scorer = sf.render_whole_pose_scoring_module(ubq8_pose)

    # Coincident atoms (N == CA on residue 1).
    coords_coinc = ubq8_pose.coords.clone()
    coords_coinc[0, 0] = coords_coinc[0, 1]
    coords_coinc.requires_grad_(True)
    score_coinc = scorer(coords_coinc)
    score_coinc.sum().backward()
    assert torch.isfinite(score_coinc).all()
    assert torch.isfinite(coords_coinc.grad).all()

    # Collinear backbone triplet (N, CA, C on residue 1 along x-axis).
    coords_col = ubq8_pose.coords.clone()
    coords_col[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    coords_col[0, 1] = torch.tensor([1.5, 0.0, 0.0])
    coords_col[0, 2] = torch.tensor([3.0, 0.0, 0.0])
    coords_col.requires_grad_(True)
    score_col = scorer(coords_col)
    score_col.sum().backward()
    assert torch.isfinite(score_col).all()
    assert torch.isfinite(coords_col.grad).all()


@pytest.mark.parametrize("x", [0.0, -0.005])
def test_dihedral_subnormal_squared_normal_fp32(geom_ext, x):
    """The quotients are representable even though 1 / |F x G|² overflows."""
    xyz = np.array(
        [[x, 1e-18, 0], [0, 0, 0], [0.01, 0, 0], [0.01, 0, 1]], dtype=np.float32
    )
    geom = geom_ext.single
    _, dI, dJ, dK, dL = geom.dihedral_angle_V_dV(*xyz)
    assert np.isfinite([dI, dJ, dK, dL]).all()
    assert dI[2] == np.float32(-1.0000054e18)
    assert dK[2] == pytest.approx(-x / 0.01 * dI[2], rel=2e-7)
    delta = np.zeros_like(xyz)
    delta[0, 2] = 1e-20
    diff = geom.dihedral_angle_V(*(xyz + delta)) - geom.dihedral_angle_V(*(xyz - delta))
    assert dI[2] == pytest.approx(diff / (2 * delta[0, 2]), rel=5e-5)


@pytest.mark.parametrize("length", [0.1, 2e19])
def test_interior_angle_overflow_fp32(geom_ext, length):
    a, b = [2e19, 0, 0], [0, length, 0]
    angle, da, db = geom_ext.single.interior_angle_V_dV(a, b)
    assert angle == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(da, [0, -5e-20, 0], rtol=1e-7, atol=0)
    np.testing.assert_allclose(db, [-1 / length, 0, 0], rtol=1e-7, atol=0)


@pytest.mark.parametrize(
    "i,l,atom,expected_z",
    [
        ([-1, 0, 0], [1, 0, 1], 3, [0, 0, 1, -1]),
        ([0, 0, 1], [2, 0, 0], 0, [1, -1, 0, 0]),
    ],
)
def test_chi_correction_hvp_collinear_endpoint(i, l, atom, expected_z):
    coords = torch.tensor([i, [0, 0, 0], [1, 0, 0], l], dtype=torch.float64)
    direction = torch.zeros_like(coords)
    direction[atom, 1] = 1
    indices = torch.tensor([[0], [0], [1], [2], [3]])
    weights = torch.ones((1, 9), dtype=coords.dtype)

    def gradient(step):
        return chi_correction_derivatives(
            indices, coords + step * direction, weights, direction, second=False
        )[0]

    hvp, _ = chi_correction_derivatives(
        indices, coords, weights, direction, second=True
    )
    expected = torch.zeros_like(coords)
    expected[:, 2] = torch.tensor(expected_z)
    torch.testing.assert_close(hvp, expected, rtol=0, atol=0)
    h = 1e-5
    torch.testing.assert_close(
        hvp, (gradient(h) - gradient(-h)) / (2 * h), rtol=2e-10, atol=0
    )


@pytest.mark.parametrize("nan_input", ["coords", "direction"])
def test_chi_correction_hvp_nan_propagation(nan_input):
    coords = torch.tensor(
        [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]], dtype=torch.float64
    )
    direction = torch.zeros_like(coords)
    target = coords if nan_input == "coords" else direction
    target[0, 0] = torch.nan
    hvp, _ = chi_correction_derivatives(
        torch.tensor([[0], [0], [1], [2], [3]]),
        coords,
        torch.ones((1, 9), dtype=coords.dtype),
        direction,
        second=True,
    )
    assert torch.isnan(hvp[:3]).all()
    assert torch.equal(hvp[3], torch.zeros_like(hvp[3]))


def test_dihedral_one_sided_collinear_preserves_nondegenerate_endpoint_fp32(geom_ext):
    """Keep dV/dL_y == -1.0 when only I-J-K is degenerate."""
    V, dI, dJ, dK, dL = geom_ext.single.dihedral_angle_V_dV(
        [-1.0, 1e-20, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
    )
    assert np.isfinite(V)
    assert all(np.all(np.isfinite(g)) for g in (dI, dJ, dK, dL))
    assert np.allclose(dI, [0.0, 0.0, 0.0], atol=0.0, rtol=0.0)
    assert dL[1] == pytest.approx(-1.0, abs=1e-7, rel=0.0)
    assert np.allclose(dL, [0.0, -1.0, 0.0], atol=1e-7, rtol=0.0)
    assert np.allclose(dK, [0.0, 1.0, 0.0], atol=1e-7, rtol=0.0)

    # Symmetric case: J-K-L degenerate, I-J-K non-degenerate.
    Vs, dIs, dJs, dKs, dLs = geom_ext.single.dihedral_angle_V_dV(
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 1e-20, 0.0],
    )
    assert np.isfinite(Vs)
    assert all(np.all(np.isfinite(g)) for g in (dIs, dJs, dKs, dLs))
    assert np.allclose(dLs, [0.0, 0.0, 0.0], atol=0.0, rtol=0.0)
    assert dIs[1] == pytest.approx(1.0, abs=1e-7, rel=0.0)


@pytest.mark.parametrize("ns_attr", ["single", None])
def test_geom_nan_inputs_propagate_nan(geom_ext, ns_attr):
    ns = geom_ext if ns_attr is None else getattr(geom_ext, ns_attr)

    # Exact dihedral repro: I=(NaN, 0, 0), J=K=(0, 0, 0), L=(0, 1, 0).
    _, dI, dJ, dK, dL = ns.dihedral_angle_V_dV(
        [float("nan"), 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )
    assert any(np.isnan(x) for g in (dI, dJ, dK, dL) for x in g)
    assert np.all(np.isnan(dI))

    # Interior angle NaN propagation even when the other vector is zero.
    Va, dA, dB = ns.interior_angle_V_dV([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.isnan(Va)
    assert any(np.isnan(x) for g in (dA, dB) for x in g)


@pytest.mark.parametrize("ns_attr", ["single", None])
def test_geom_finite_degenerate_inputs_produce_zero_nans(geom_ext, ns_attr):
    ns = geom_ext if ns_attr is None else getattr(geom_ext, ns_attr)

    # Coincident central bond J == K.
    V, dI, dJ, dK, dL = ns.dihedral_angle_V_dV(
        [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    )
    assert np.isfinite(V)
    for g in (dI, dJ, dK, dL):
        assert np.all(np.isfinite(g)) and np.allclose(g, [0.0, 0.0, 0.0])

    # Collinear interior angle.
    Va, dA, dB = ns.interior_angle_V_dV([1.0, 0.0, 0.0], [-2.0, 0.0, 0.0])
    assert np.isfinite(Va)
    for g in (dA, dB):
        assert np.all(np.isfinite(g)) and np.allclose(g, [0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("sg_distance", "expected_pairs"),
    [
        (0.0, 0),
        (0.49, 0),
        (0.50, 1),
        (2.03, 1),
        (3.01, 0),
    ],
)
def test_find_disulfide_pairs_enforces_min_and_max_distance(
    sg_distance, expected_pairs
):
    coords = np.zeros((1, 2, 1, 3), dtype=np.float64)
    coords[0, 0, 0] = [1.0, 2.0, 3.0]
    coords[0, 1, 0] = [1.0, 2.0, 3.0 + sg_distance]
    found = np.zeros((2, 3), dtype=np.int32)
    variants = np.zeros((1, 2), dtype=np.int32)
    pairs = find_disulfide_pairs(
        coords,
        0,
        found,
        np.array([0, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        0,
        3.0,
        variants,
    )
    assert len(pairs) == expected_pairs
