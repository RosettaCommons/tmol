from __future__ import annotations

import math
import subprocess
import sys

import attr
import numpy as np
import pytest
import torch
from torch.testing import assert_close

from tests.scientific.ligand.interface import GOLDEN_PER_TERM, LIGAND_RES_NAME
from tmol.score import ElecEnergyTerm
from tmol.score._standard_terms import LJLKEnergyTerm
from tmol.score.gridscore import (
    GridScorer,
    GridSet,
    build_grid,
    grid as gm,
    scorer as scorer_mod,
)
from tmol.score.gridscore._common import build_cell_list, cell_grid
from tmol.score.gridscore._movable import resolve_ligand_block
from tmol.score.gridscore.live_hbond import build_live_hbond_data
from tmol.score.gridscore.live_lk_ball import (
    _live_lk_ball_energy_op,
    _live_lk_ball_op,
    build_live_lk_ball_data,
)
from tmol.score.gridscore.potentials import compiled as gc_op
from tmol.score.ljlk._params import LJLKParamResolver
from tmol.tests.ligand.complexes import ligand_scoring_inputs, load_target_pose

_BASE_FIELDS = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
_ALL_FIELDS = (*_BASE_FIELDS, "lk_ball", "lk_ball_water", "lk_bridge")
_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
_F32, _F64, _I64 = torch.float32, torch.float64, torch.int64


def _float32_tensor(v, dev=None):
    return torch.tensor(v, dtype=_F32, device=dev)


def _float64_tensor(v, dev=None):
    return torch.tensor(v, dtype=_F64, device=dev)


def _int64_tensor(v, dev=None):
    return torch.tensor(v, dtype=_I64, device=dev)


def _zeros(sh, dt=_F32, dev=None):
    return torch.zeros(sh, dtype=dt, device=dev)


def _close(a, e, tol=1e-12):
    assert_close(a, e, atol=tol, rtol=tol)


def _build_target(pose, db, **kw):
    probes = gm.probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    return build_grid(pose, probes, db, ligand_name3=LIGAND_RES_NAME, **kw)


def _grid_geometry(
    dims=(2, 2, 2), sp=0.5, *, origin=(0.0,) * 3, com=(0.0,) * 3, r=1.0, dt=_F64
):
    return gm.GridGeometry(
        origin=torch.tensor(origin, dtype=dt),
        dims=dims,
        voxel_spacing=sp,
        ligand_com=torch.tensor(com, dtype=dt),
        max_radius=r,
    )


def _assert_tuples_close(act, exp, tol=1e-12, *, cpu=False, n=None):
    assert len(act) == n if n is not None else len(act) > 0
    for a, e in zip(act, exp, strict=True):
        assert_close(a.cpu() if cpu else a, e, atol=tol, rtol=tol)


def _assert_fields_close(act, exp, fields, *, coeffs=False, cpu=False, **tol):
    for f in fields:
        for k in (f, f"{f}_coeffs") if coeffs else (f,):
            a = getattr(act, k)
            assert_close(a.cpu() if cpu else a, getattr(exp, k), **tol)


def _cdk2_params(dt=_F64, *, pose_db=None, setup_pose=True):
    pose, db = load_target_pose("cdk2") if pose_db is None else pose_db
    cpu = torch.device("cpu")
    terms = (
        gm._setup_scoring_parameters(pose, db)
        if setup_pose
        else (LJLKEnergyTerm(db, device=cpu), ElecEnergyTerm(db, device=cpu))
    )
    return (
        pose,
        db,
        tuple(t.to(dt).contiguous() for t in gm._pack_parameter_tensors(*terms)),
    )


def _cdk2_setup(*, lk=False, sp=0.5, dev="cpu", pose_db=None):
    pose, db = load_target_pose("cdk2") if pose_db is None else pose_db
    gm._setup_scoring_parameters(pose, db)
    lc, lt, lq = ligand_scoring_inputs(pose)
    lb = resolve_ligand_block(pose, LIGAND_RES_NAME)
    probes = gm.probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    g = build_grid(pose, probes, db, build_lk_ball=lk, voxel_spacing=sp, device=dev)
    return pose, db, lc, lt, lq, lb, g


def _finite(ts):
    assert all(torch.isfinite(t).all() for t in ts)


def _valid_types(pose):
    ts = torch.unique(pose.packed_block_types.atom_types.long())
    return ts[ts >= 0]


def _compute_grids(c, ts, q, pr, dims, sp, ps, *, origin=None, **kw):
    orig = c.new_zeros(3) if origin is None else origin
    return gm.compute_receptor_grids(c, ts, q, pr, orig, dims, sp, *ps, **kw)


def _compute_grids_match_cuda(args, opts, tol, *, check_fin=False):
    cpu_out = _compute_grids(*args, **opts, device="cpu")
    if check_fin:
        _finite(cpu_out)
    if torch.cuda.is_available():
        cu_out = _compute_grids(*args, **opts, device="cuda")
        if check_fin:
            _finite(cu_out)
        _assert_tuples_close(cu_out, cpu_out, tol, cpu=True)


def _f32_args(**kw):
    return _native_build_grid_args(dtype=_F32, build_lk_ball=False, **kw)


@pytest.mark.parametrize(
    "dims, message",
    [
        ((1, 2), "dims must contain 3"),
        ((1 << 32, 1 << 32, 1), "overflows"),
        ((1 << 20, 1 << 12, 1), "32-bit work indices"),
        ((1, 1, 1), "receptor_waters"),
    ],
)
def test_native_grid_checks_shapes_before_allocation(dims, message):
    e = torch.empty(0)
    with pytest.raises((RuntimeError, OverflowError), match=message):
        gc_op.build_grid(
            _zeros((1, 3)),
            e,
            e,
            e,
            _zeros(1, _I64),
            *([e] * 9),
            _int64_tensor(dims),
            0.5,
            True,
        )


def test_grid_geometry_index_conventions():
    g = gm.compute_grid_geometry(_float64_tensor([[-8.0, 1.0, 2.0], [8.0, 1.0, 2.0]]))
    assert g.max_radius == 8.0 and g.dims == (96, 96, 96)
    assert_close(g.ligand_com, _float64_tensor([0.0, 1.0, 2.0]))
    assert_close(g.origin, _float64_tensor([-12.0, -11.0, -10.0]))
    cart = g.cartesian_from_zero_based_index((3, 4, 5))
    assert_close(cart, _float64_tensor([-11.25, -10.0, -8.75]))
    assert_close(
        g.zero_based_index_from_cartesian(cart), _float64_tensor([3.0, 4.0, 5.0])
    )
    fl = gm.compute_grid_geometry(_zeros((2, 3), _F64))
    assert fl.max_radius == 6.0 and fl.dims == (80, 80, 80)
    assert_close(fl.origin, torch.full((3,), -10.0, dtype=_F64))


def test_grid_serialization_round_trip(tmp_path):
    g = _grid_geometry(
        (2, 3, 4), 0.5, origin=(1.0, 2.0, 3.0), com=(2.0, 3.0, 4.0), r=7.5
    )
    typed = torch.arange(48, dtype=_F64).reshape(2, 2, 3, 4)
    tf = ("fa_atr", "fa_rep", "fa_sol", "lk_ball", "lk_ball_water", "lk_bridge")
    grids = GridSet(
        geometry=g,
        atom_type_names=("CH1", "OOC"),
        atom_type_indices=_int64_tensor([1, 2]),
        fa_elec=torch.arange(24, dtype=_F64).reshape(2, 3, 4),
        lk_ball_enabled=True,
        lk_bridge_enabled=True,
        **{k: typed + i for i, k in enumerate(tf)},
    )
    path = tmp_path / "receptor_grids.pt"
    grids.save(path)
    ld = GridSet.load(path)
    assert ld.atom_type_names == grids.atom_type_names
    assert ld.atom_type_to_grid == {"CH1": 0, "OOC": 1}
    assert ld.geometry.dims == grids.geometry.dims
    assert ld.lk_ball_enabled and ld.lk_bridge_enabled
    assert_close(ld.geometry.origin, grids.geometry.origin)
    assert_close(ld.atom_type_indices, grids.atom_type_indices)
    assert_close(ld.fa_lk, grids.fa_sol)
    _assert_fields_close(ld, grids, _ALL_FIELDS, coeffs=True)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(_F32)
        cc = grids.on(device="cpu")
        assert cc.fa_atr_coeffs.dtype == _F32
        assert cc is grids.on(device="cpu")
        assert cc.atom_type_indices.dtype == _I64
        with torch.device("meta"):
            assert grids.on().fa_atr_coeffs.device.type == "meta"
            assert GridSet.load(path).fa_atr.device.type == "meta"
            assert GridSet.load(path, device="cpu").fa_atr.device.type == "cpu"
        assert grids.on(dtype=_F64, device="cpu").fa_atr_coeffs.dtype == _F64
    finally:
        torch.set_default_dtype(old)


def test_cubic_bspline_round_trip_at_every_node():
    vals = torch.randn(
        (2, 5, 6, 7), dtype=_F64, generator=torch.Generator().manual_seed(1977)
    )
    coeffs = gm.compute_cubic_bspline_coefficients(vals)
    nodes = torch.cartesian_prod(*(torch.arange(n, dtype=_F64) for n in (5, 6, 7)))
    gidx = torch.arange(2, dtype=_I64).repeat_interleave(nodes.shape[0])
    interp = scorer_mod.interpolate_grid(coeffs, nodes.repeat(2, 1), gidx)
    err = torch.max(torch.abs(interp - vals.reshape(-1)))
    print(f"cubic B-spline all-node round-trip max-abs error: {float(err):.3e}")
    assert_close(interp, vals.reshape(-1), rtol=0.0, atol=1.0e-9)
    assert_close(interp[0], vals[0, 0, 0, 0])


def _extract_receptor(pose):
    pbt = pose.packed_block_types
    cs, nms, qs, lcs = [], [], [], []
    for bi, bti in enumerate(pose.block_type_ind[0].tolist()):
        if bti < 0:
            continue
        bt, n = pbt.active_block_types[bti], int(pbt.n_atoms[bti])
        off = int(pose.block_coord_offset64[0, bi])
        bc = pose.coords[0, off : off + n]
        if bt.name3 == LIGAND_RES_NAME:
            lcs.append(bc)
            continue
        cs.append(bc)
        nms.extend(a.atom_type for a in bt.atoms[:n])
        qs.append(pbt.elec_partial_charge[bti, :n])
    c, q, lc = (torch.cat(xs).to(_F64).contiguous() for xs in (cs, qs, lcs))
    return c, tuple(nms), q, lc


def _sample_voxels(geom, rec_c):
    dims = _int64_tensor(geom.dims)
    out = {(0, 0, 0), tuple((dims // 2).tolist()), tuple((dims - 1).tolist())}
    for idx in torch.round(geom.zero_based_index_from_cartesian(rec_c)).to(_I64):
        if bool(torch.all(idx >= 0) and torch.all(idx < dims)):
            out.add(tuple(idx.tolist()))
        if len(out) >= 12:
            break
    return sorted(out)


def test_cdk2_grid_matches_independent_pair_sums(tmp_path):
    from tmol.tests.score.ljlk.potentials._compiled import (
        elec_V,
        lj_score_V,
        lk_isotropic_score_V,
    )

    pose, db = load_target_pose()
    grids = _build_target(pose, db)
    rc, rnms, rq, lc = _extract_receptor(pose)
    eg0 = gm.compute_grid_geometry(lc)
    assert grids.geometry.dims == eg0.dims and grids.geometry.voxel_spacing == 0.25
    assert_close(grids.geometry.origin, eg0.origin)
    cpu = torch.device("cpu")
    ljlk = LJLKParamResolver.from_database(db.chemical, db.scoring.ljlk, cpu)
    eg = ElecEnergyTerm(db, device=cpu).global_params
    ek = "sigmoidal_die_D sigmoidal_die_D0 sigmoidal_die_S min_dis max_dis".split()
    etail = tuple(float(getattr(eg, f"elec_{k}")) for k in ek)
    rp_all = [ljlk.type_params[ljlk.atom_type_index.get_loc(n)] for n in rnms]
    merr = dict.fromkeys(_BASE_FIELDS, 0.0)
    for idx in _sample_voxels(grids.geometry, rc):
        dists = torch.linalg.vector_norm(
            rc - grids.geometry.cartesian_from_zero_based_index(idx), dim=1
        )
        rel = sum(
            elec_V(float(d), 1.0, float(q), 5.0, *etail) for d, q in zip(dists, rq)
        )
        for pi, pn in enumerate(grids.atom_type_names):
            pp = ljlk.type_params[ljlk.atom_type_index.get_loc(pn)]
            ra = rr = rs = 0.0
            for d, rp in zip(dists, rp_all):
                pair = (float(d), 5.0, pp, rp, ljlk.global_params)
                a, r = lj_score_V(*pair)
                ra, rr, rs = ra + a, rr + r, rs + lk_isotropic_score_V(*pair)
            ref, rg = _float64_tensor([ra, rr, rs, rel]), grids.fa_rep[pi][idx]
            act = torch.stack(
                [
                    grids.fa_atr[pi][idx],
                    gm.ixform_rep(rg),
                    grids.fa_sol[pi][idx],
                    grids.fa_elec[idx],
                ]
            )
            _close(rg, gm.xform_rep(ref[1]), 1e-6)
            for k, e in zip(merr, torch.abs(act - ref)):
                merr[k] = max(merr[k], float(e))
            _close(act, ref, 1e-6)
    print(
        "cdk2 grid max-abs errors: "
        + ", ".join(f"{t}={e:.3e}" for t, e in merr.items())
    )
    _finite(getattr(grids, n) for n in _BASE_FIELDS)
    assert (
        float(grids.fa_atr.min()) < 0 and float(gm.ixform_rep(grids.fa_rep).max()) > 10
    )
    assert float(grids.fa_elec.min()) < 0 < float(grids.fa_elec.max())
    ser = tmp_path / "cdk2_grid.pt"
    grids.save(ser)
    rel_g = GridSet.load(ser)
    assert rel_g.atom_type_to_grid == grids.atom_type_to_grid
    _assert_fields_close(rel_g, grids, _BASE_FIELDS)
    assert math.isfinite(max(merr.values()))


@pytest.mark.slow
@pytest.mark.parametrize("target", ("cdk2", "ache"))
def test_grid_interface_characterization_against_t1(target):
    pose, db = load_target_pose(target)
    grids = _build_target(pose, db)
    c, ts, q = ligand_scoring_inputs(pose)
    gs = GridScorer(grids, ts, q, device=c.device, dtype=c.dtype).grid_channels(
        c[None]
    )[0]
    exact = _float64_tensor(GOLDEN_PER_TERM[target]["interface"][:4])
    ae = torch.abs(gs - exact)
    re = ae / torch.clamp(torch.abs(exact), min=1.0e-12)
    print(
        f"{target} grid-vs-T1: "
        + ", ".join(
            f"{n} abs={float(a):.6g} rel={float(r):.6g}"
            for n, a, r in zip(_BASE_FIELDS, ae, re)
        )
    )
    _finite((gs, ae, re))
    bnd = _float64_tensor([0.05, 0.50, 0.05, 0.10])
    assert torch.all(
        ae <= bnd
    ), f"{target} grid-vs-T1 per-term abs error {ae.tolist()} exceeds bound {bnd.tolist()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grids_built_on_cuda_match_cpu():
    pose, db = load_target_pose()
    kw = dict(build_lk_ball=True, voxel_spacing=0.5)
    cpu, cuda = _build_target(pose, db, **kw), _build_target(
        pose, db, device="cuda", **kw
    )
    _assert_fields_close(
        cuda, cpu, _ALL_FIELDS, coeffs=True, cpu=True, rtol=1e-10, atol=1e-10
    )


def test_quantize_grid_coefficients_and_validation_guards():
    """Grid quantization covers FP32/64/BF16/FP16/FP8 scaling and rejects invalid inputs."""
    cpu = torch.device("cpu")

    def quant(t, s, dt):
        return gm._quantize_grid_coefficients(t, s, device=cpu, target_dtype=dt)

    assert quant(None, None, _F32) == (None, None)
    g4 = torch.linspace(-10.0, 10.0, 16, dtype=_F32).reshape(2, 2, 2, 2)
    for dt in (_F32, _F64, torch.bfloat16, torch.float16):
        q, sc = quant(g4, None, dt)
        assert q.dtype == dt and sc is None
    huge = g4 * 1e4
    q16, sc16 = quant(huge, None, torch.float16)
    assert q16.dtype == torch.float16 and sc16 is not None and sc16.shape == (2,)
    q16s, sc16s = quant(q16, sc16, torch.float16)
    assert q16s.dtype == torch.float16 and torch.equal(sc16s, sc16)
    rest, scn = quant(q16, sc16, _F32)
    assert scn is None
    assert_close(rest, huge, rtol=2e-3, atol=10.0)
    for t, sh in ((g4, (2,)), (g4[0], (1,))):
        q8, sc8 = quant(t, None, torch.float8_e4m3fn)
        assert q8.dtype == torch.float8_e4m3fn and sc8.shape == sh
    with pytest.raises(ValueError, match="unsupported grid_dtype"):
        quant(g4, None, torch.int32)
    for sh, msg in (((2, 2), "at least three dimensions"), ((2, 0, 2), "positive")):
        with pytest.raises(ValueError, match=msg):
            gm.compute_cubic_bspline_coefficients(_zeros(sh))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dims,n_probes,with_waters", [((1, 1, 1), 1, False), ((3, 5, 7), 3, True)]
)
def test_partial_spatial_and_probe_tiles(dims, n_probes, with_waters):
    pose, _, ps = _cdk2_params(_F64)
    ts = _valid_types(pose)[:3]
    c = _float64_tensor([[0.2, 0.3, -1.0], [19.0, 0.0, 0.0], [2.8, 1.3, 0.1]])
    q = c.new_tensor([0.5, -0.4, 0.3])
    w = c.new_full((3, 4, 3), float("nan"))
    w[:, 0] = c + 1
    opts = dict(receptor_waters=w, lk_ball_weights=c.new_ones(4)) if with_waters else {}
    _compute_grids_match_cuda((c, ts, q, ts[:n_probes], dims, 0.5, ps), opts, 1e-12)


@pytest.mark.parametrize("dtype", [_F32, _F64])
@pytest.mark.parametrize("with_waters", [False, True])
@pytest.mark.parametrize("n_probes", [1, 5, 6, 8, 9])
def test_grid_build_tile_boundaries_zero_dist_and_zero_lk(dtype, with_waters, n_probes):
    pose, _, ps = _cdk2_params(dtype)
    tp, all_t = ps[0], _valid_types(pose)
    z_lk = int(torch.nonzero((tp[:, 2] == 0) & (tp[:, 4] == 0), as_tuple=False)[0, 0])
    rts = _int64_tensor([z_lk, int(all_t[0]), int(all_t[1])])
    c = torch.tensor([[0.0, 0.0, 0.0], [1.25, 0.5, 0.25], [2.4, 1.1, 0.7]], dtype=dtype)
    w = c.new_full((3, 4, 3), float("nan"))
    w[0, 0], w[1, 0], w[1, 2] = c[0] + 0.8, c[1] + 0.9, c[1] - 0.7
    opts = (
        dict(
            receptor_waters=w, lk_ball_weights=_float64_tensor([0.9, -0.4, -0.3, 0.25])
        )
        if with_waters
        else {}
    )
    args = (
        c,
        rts,
        c.new_tensor([0.2, -0.5, 0.3]),
        all_t[:n_probes],
        (3, 3, 3),
        0.5,
        ps,
    )
    _compute_grids_match_cuda(
        args, opts, 1e-4 if dtype == _F32 else 1e-12, check_fin=True
    )


def _native_build_grid_args(
    *,
    dtype=_F64,
    device="cpu",
    coords_xyz=(0.0, 0.0, 0.0),
    water_xyz=None,
    lj_max_dis=None,
    lk_weights=(1.0, 1.0, 1.0, 1.0),
    build_lk_ball=True,
    origin_xyz=(0.0, 0.0, 0.0),
    cell_origin_xyz=(-1.0, -1.0, -1.0),
    cell_dims=(1, 1, 1),
    dims=(1, 1, 1),
    voxel_spacing=0.5,
):
    from tmol_core.scoring.elec import native_elec_global_parameters
    from tmol_core.scoring.ljlk import LJLK_GRID_TYPE_FIELDS, ljlk_type_columns

    _, _, (tp, lj_g, el_g) = _cdk2_params(dtype)
    lj_g = lj_g.clone()
    if lj_max_dis is not None:
        lj_g[0, 0] = lj_max_dis
    fs = dict(zip(LJLK_GRID_TYPE_FIELDS, tp.unbind(1), strict=True))
    fs["is_hydrogen"] = torch.zeros_like(fs["lj_radius"])
    nt = torch.stack(ljlk_type_columns(fs, torch.sqrt), dim=1)
    polar = int(torch.nonzero((fs["is_donor"] > 0) | (fs["is_acceptor"] > 0))[0])
    np_dt = np.float32 if dtype == _F32 else np.float64
    el_nat = torch.from_numpy(native_elec_global_parameters(el_g.cpu(), dtype=np_dt))
    dev = torch.device(device)

    def ft(v):
        return torch.tensor(v, dtype=dtype, device=dev)

    w = torch.full((1, 4, 3), float("nan"), dtype=dtype, device=dev)
    if water_xyz is not None:
        w[0, 0] = ft(water_xyz)
    p = _int64_tensor([polar], dev)
    return [
        ft([coords_xyz]),
        p,
        ft([0.5]),
        w,
        p.clone(),
        nt.to(dev).contiguous(),
        lj_g.cpu().contiguous(),
        el_nat.cpu().contiguous(),
        _float64_tensor(lk_weights),
        _int64_tensor([0, 1], dev),
        _int64_tensor([0], dev),
        ft(cell_origin_xyz),
        _int64_tensor(cell_dims, dev),
        ft(origin_xyz),
        _int64_tensor(dims),
        voxel_spacing,
        build_lk_ball,
    ]


def test_build_grid_native_input_validation():
    base = _native_build_grid_args(dtype=_F64, device="cpu")
    ok = gc_op.build_grid(*base)
    assert len(ok) == 7
    _finite(ok)
    tiny = list(base)
    tiny[15] = 1e-309
    to = gc_op.build_grid(*tiny)
    _finite(to)
    _assert_tuples_close(to, ok, 0)
    for idx, val, msg in (
        (15, 0.0, "voxel_spacing"),
        (15, -0.5, "voxel_spacing"),
        (15, float("nan"), "voxel_spacing"),
        (15, float("inf"), "voxel_spacing"),
        (14, _int64_tensor([2, 0, 2]), "grid dimensions must be positive"),
        (3, torch.empty((0, 4, 3), dtype=_F64), "receptor_waters"),
    ):
        bad = list(base)
        bad[idx] = val
        with pytest.raises(RuntimeError, match=msg):
            gc_op.build_grid(*bad)


@pytest.mark.parametrize(
    "bad_spacing", [0.0, -0.5, float("nan"), float("inf"), float("-inf")]
)
def test_grid_geometry_rejects_nonfinite_or_nonpositive_spacing(bad_spacing):
    with pytest.raises(ValueError, match="voxel_spacing"):
        _grid_geometry((4, 4, 4), bad_spacing, dt=None)


@pytest.mark.parametrize(
    ("dtype", "cutoff"),
    [(_F32, 3.000159502029419), (_F64, 3.0000440002200013)],
)
def test_build_grid_exact_cutoff_boundary_and_overflow(dtype, cutoff):
    def run(dev, **kw):
        return gc_op.build_grid(*_native_build_grid_args(dtype=dtype, device=dev, **kw))

    def match_cuda(tol, **kw):
        out = run("cpu", **kw)
        if torch.cuda.is_available():
            _assert_tuples_close(run("cuda", **kw), out, tol, cpu=True)
        return out

    def cut_kw(c, **kw):
        return dict(
            coords_xyz=(c, 0.0, 0.0),
            water_xyz=(0.0, 0.0, 0.0),
            lj_max_dis=c,
            lk_weights=(1.0, 1.0, 0.0, 1.0),
            **kw,
        )

    tol64 = 1e-12
    co = match_cuda(
        1e-5 if dtype == _F32 else tol64, **cut_kw(cutoff, build_lk_ball=True)
    )
    assert float(co[6].item()) == pytest.approx(1.0)
    huge = 1e20 if dtype == _F32 else 1e155
    for dev in _DEVICES:
        out = run(
            dev, coords_xyz=(1.1 * huge, 0.0, 0.0), lj_max_dis=huge, build_lk_ball=False
        )
        _finite(out)
        assert float(out[0].item()) == 0.0 and float(out[2].item()) == 0.0
        assert float(out[1].item()) == pytest.approx(1.0)
    sc = match_cuda(
        1e-4 if dtype == _F32 else tol64,
        coords_xyz=(0.25, 0.0, 0.0),
        lj_max_dis=1.2,
        build_lk_ball=False,
    )
    assert abs(float(sc[2].item())) > 1.0
    exp_rep, tol = (1.0 + 0.55**2) ** (-0.25), (1e-6 if dtype == _F32 else tol64)
    ep_row = [[1.85, 0.55, 10.0, 0.2, 0.08, 8.0]]
    for ep_c in (0.407, 1.2, 1.5000009536743164):
        for blk in (False, True):
            for dev in _DEVICES:
                ea = _native_build_grid_args(
                    dtype=dtype, device=dev, **cut_kw(ep_c, build_lk_ball=blk)
                )
                ea[1] = ea[4] = _int64_tensor([0], dev)
                ea[5] = torch.tensor(ep_row, dtype=dtype, device=dev)
                eo = gc_op.build_grid(*ea)
                checks = ((1, exp_rep), (0, -(0.55**2)), (2, 0.0)) + (
                    ((6, 1.0),) if blk else ()
                )
                for idx, want in checks:
                    assert float(eo[idx].item()) == pytest.approx(want, abs=tol)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires at least 2 CUDA devices",
)
def test_build_grid_on_non_default_cuda_device():
    pose, db = load_target_pose("cdk2")
    torch.cuda.set_device(0)
    kw = dict(voxel_spacing=1.0, build_lk_ball=True)
    g0, g1 = (
        build_grid(pose, ["CR", "HC"], db, device=torch.device(d), **kw)
        for d in ("cuda:0", "cuda:1")
    )
    for name in _ALL_FIELDS:
        t0, t1 = getattr(g0, name), getattr(g1, name)
        assert t1.device == torch.device("cuda:1")
        _close(t1.cpu(), t0.cpu())
    assert torch.cuda.current_device() == 0
    with pytest.raises(RuntimeError, match="grid scale tensor"):
        gc_op.interpolate_with_derivatives_scaled(
            _zeros((2, 4, 4, 4), torch.float16, "cuda:1"),
            torch.ones((2,), dtype=_F32, device="cuda:0"),
            _zeros((0, 3), dev="cuda:1"),
            _zeros((0,), _I64, "cuda:1"),
            1.0,
        )
    code = """
import torch
from tmol.score.gridscore.potentials.compiled import build_grid as op
from tmol.tests.score.gridscore.test_gridscore import _native_build_grid_args
kw = dict(dtype=torch.float64, coords_xyz=(2.0, 0.0, 0.0), build_lk_ball=False)
out1 = op(*_native_build_grid_args(device='cuda:1', **kw))
assert torch.cuda.current_device() == 0, torch.cuda.current_device()
for a, b in zip(out1, op(*_native_build_grid_args(device='cpu', **kw)), strict=True):
    torch.testing.assert_close(a.cpu(), b, atol=1e-12, rtol=1e-12)
assert abs(float(out1[0].item())) > 1e-3
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("empty", [False, True])
def test_cell_list_preserves_site_order_across_empty_bins(torch_device, empty):
    sites = torch.zeros((4, 6), device=torch_device)[:, ::2]
    sites[:, 0] = torch.tensor([2.5, -0.5, 2.0, 0.25], device=torch_device)
    src = torch.tensor([11, 19, 3, 7], device=torch_device)
    if empty:
        sites, src = sites[:0], src[:0]
    orig, dims = cell_grid(sites, 1.0)
    off, idx = build_cell_list(sites, orig, dims, 1.0, src)
    assert off.tolist() == ([0, 0] if empty else [0, 1, 2, 2, 4])
    assert idx.tolist() == ([] if empty else [19, 7, 11, 3])


def test_grid_scorer_cpu_bf16_autocast_and_live_elec_set():
    pose, db, lc, lt, lq, lb, grids = _cdk2_setup()
    skw = dict(
        live_lk_ball=build_live_lk_ball_data(pose, lb, db),
        lk_ball_grid=False,
        device="cpu",
        dtype=_F32,
    )
    sc = GridScorer(grids, lt, lq, **skw)
    c = lc.to(_F32).unsqueeze(0).contiguous()
    ref_e, ref_g = sc.value_and_grad(c)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _assert_tuples_close(sc.value_and_grad(c), (ref_e, ref_g), 0, n=2)
    sc.grids.fa_elec_coeffs.set_(torch.zeros_like(sc.grids.fa_elec_coeffs))
    e_mut, _ = sc.value_and_grad(c)
    e_fresh, _ = GridScorer(sc.grids, lt, lq, **skw).value_and_grad(c)
    assert_close(e_mut, e_fresh, atol=0, rtol=0)


@pytest.mark.parametrize("missing", list(_BASE_FIELDS))
def test_grid_set_rejects_none_base_grid_and_keeps_scorer_helpers_private(missing):
    assert not hasattr(scorer_mod, "validate_ligand_coords")
    fs = {
        k: _zeros((2, 2, 2) if k == "fa_elec" else (1, 2, 2, 2), _F64)
        for k in _BASE_FIELDS
    }
    fs[missing] = None
    with pytest.raises(ValueError, match=missing):
        GridSet(
            geometry=_grid_geometry(),
            atom_type_names=("C",),
            atom_type_indices=_zeros((1,), _I64),
            **fs,
        )


def _check_f32_cuda(want=None, *, all_ch=True, **kw):
    args = _f32_args(device="cpu", **kw)
    out = gc_op.build_grid(*args)
    if want is not None:
        assert abs(float(out[0][want])) > 1e-3
    if torch.cuda.is_available():
        cu_a = [
            a.cuda() if isinstance(a, torch.Tensor) and i not in (6, 7, 8, 14) else a
            for i, a in enumerate(args)
        ]
        cu = gc_op.build_grid(*cu_a)
        (
            _assert_tuples_close(cu, out, 1e-5, cpu=True)
            if all_ch
            else _close(cu[0].cpu(), out[0], 1e-5)
        )


def _atoms_dummy(c, atoms=None, ts=None, q=None, *, rep=None, dev=None):
    gd, n = _zeros((2, 2, 2, 2), dev=dev), c.shape[1] if atoms is None else len(atoms)
    atoms = _zeros((n,), _I64, dev) if atoms is None else atoms
    ts = _zeros((1, n), _I64, dev) if ts is None else ts
    q = _zeros((1, n), dev=dev) if q is None else q
    gs = (gd, gd if rep is None else rep, gd, gd[:1], gd[:0])
    return gc_op.grid_score_atoms_energy(
        c, atoms, ts, q, *gs, _zeros(3, dev=dev), 0.5, gd.new_ones(5), 100.0
    )


def _waters_dummy(c, e_buf, *, wn=None, wa=None, pt=None, dev=None):
    gd = _zeros((2, 2, 2, 2), dev=dev)
    wargs = (
        _zeros((1, 1), _I64, dev),
        _zeros((1, 1, 4), _I64, dev) if wn is None else wn,
        _zeros((1, 1, 4, 3), _I64, dev) if wa is None else wa,
        _zeros((1, 1, 4, 3), dev=dev),
        _zeros((1, 1, 4), _I64, dev),
        _zeros((1, 1), _I64, dev) if pt is None else pt,
    )
    gc_op.grid_score_waters_energy(
        c, *wargs, gd, gd, _zeros(3, dev=dev), 0.5, 2.65, 0.1, True, e_buf
    )


def test_gridscore_review_regressions():
    """Cover in-place version guards, variant polar updates, validation, and cull edges."""
    x = _float64_tensor([[[[0.0, 1.0]]]]).requires_grad_()
    loss = (x * x).sum()
    with torch.no_grad():
        gc_op.bspline_prefilter_3d_inplace(x)
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()

    pose, db, p32 = _cdk2_params(_F32, setup_pose=False)
    ljt, ljg, elg = p32
    ov = float(2**25)
    _check_f32_cuda(
        (0, 3),
        coords_xyz=(ov + 8.0, 0.0, 0.0),
        lj_max_dis=5.0,
        cell_origin_xyz=(ov + 7.0, -1.0, -1.0),
        origin_xyz=(ov, 0.0, 0.0),
        dims=(4, 1, 1),
        voxel_spacing=0.75,
    )
    if torch.cuda.is_available():
        mo = _compute_grids(
            _float32_tensor([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]], "cuda"),
            _int64_tensor([0, 0], "cpu"),
            _float32_tensor([0.2, 0.2], "cpu"),
            _int64_tensor([0], "cpu"),
            (2, 2, 2),
            0.5,
            p32,
            origin=_zeros(3, dev="cpu"),
            device="cuda",
        )
        assert all(t.is_cuda for t in mo)
        _finite(mo)

    with pytest.raises(RuntimeError, match="incompatible channel counts"):
        _atoms_dummy(_zeros((1, 1, 3)), rep=_zeros((1, 2, 2, 2)))
    with pytest.raises(RuntimeError, match="energy must be"):
        _waters_dummy(_zeros((2, 1, 3)), _zeros((1,)))

    _, _, lc, lt, lq, lb, grids = _cdk2_setup(lk=True, pose_db=(pose, db))
    lk_full = build_live_lk_ball_data(pose, lb, db)
    assert lk_full.ligand_polar_atoms.numel() > 0
    lk_empty = build_live_lk_ball_data(pose, lb, db)
    lk_empty._set_pose_tables(
        tuple(
            (
                getattr(lk_empty, n)[:, :0]
                if n in lk_empty._water_fields
                else getattr(lk_empty, n)
            ).clone()
            for n in lk_empty._variant_fields
        ),
        None,
    )
    skw = dict(lk_ball_grid=True, device="cpu", dtype=_F64)
    sc = GridScorer(grids, lt, lq, live_lk_ball=lk_empty, **skw)
    fr = GridScorer(grids, lt, lq, live_lk_ball=lk_full, **skw)
    ftabs = tuple(getattr(lk_full, n).clone() for n in lk_full._variant_fields)
    sc.live_lk_ball._set_pose_tables(ftabs, sc._grid_slot_of)
    sc.set_pose_atom_state(None)
    c = lc.to(_F64).unsqueeze(0).contiguous()
    with torch.inference_mode():
        _close(sc(c), fr(c))
        _assert_tuples_close(sc.value_and_grad(c), fr.value_and_grad(c), n=2)

    bsp = gm.compute_cubic_bspline_coefficients
    samp = torch.randn((2, 4, 5, 6), dtype=_F32)
    exp_c = bsp(samp)
    ffn, cfn = torch.func.functionalize(bsp), torch.compile(
        bsp, backend="aot_eager", fullgraph=True
    )
    for fn in (ffn, cfn):
        _close(fn(samp), exp_c, 1e-5)
    for dev in _DEVICES:
        f_in = torch.arange(8, dtype=_F64, device=dev).reshape(2, 2, 2)
        f_ref, f_eag = f_in.clone(), bsp(f_in)
        assert torch.equal(f_in, f_ref) and f_eag.data_ptr() != f_in.data_ptr()
        chks = [(bsp, torch.nn.Parameter(f_ref.clone()), True)]
        if dev == "cpu":
            chks += [(ffn, f_ref.clone(), False), (cfn, f_ref.clone(), True)]
        for fn, inp, ck in chks:
            out = fn(inp)
            assert torch.equal(inp.data, f_ref)
            assert not ck or out.data_ptr() != inp.data_ptr()
            assert_close(out, f_eag)

    sc.live_lk_ball._set_pose_tables(
        tuple(torch.cat((t, t), dim=0).contiguous() for t in ftabs), sc._grid_slot_of
    )
    t2 = sc._grid_index[None].expand(2, -1).contiguous()
    sc.set_pose_atom_state(
        t2,
        sc._charges[None].expand(2, -1).contiguous(),
        torch.ones_like(t2, dtype=torch.bool),
    )
    sc.set_pose_atom_state(None)
    with torch.inference_mode():
        _close(sc(c.expand(2, -1, -1).contiguous()), fr(c).expand(2))

    with pytest.raises(RuntimeError, match="kernel integer range"):
        _atoms_dummy(torch.empty((0, 2**32 + 5, 3), dtype=_F32), _zeros((0,), _I64))
    for dev in _DEVICES:
        eb = _zeros((1,), dev=dev)
        _waters_dummy(
            _zeros((1, 3, 3), dev=dev),
            eb,
            wn=_int64_tensor([[[1, 0, 0, 0]]], dev),
            wa=_int64_tensor([[[[0, 1, 2]] * 4]], dev),
            pt=_int64_tensor([[-1]], dev),
            dev=dev,
        )
        assert float(eb.item()) == 0.0

    for xyz, dims, sp, want in (
        ((0.0, 0.0, 0.0), (2, 1, 2), 1e21, (0, 0)),
        ((5.656854, 2.0, -0.0001), (1, 1, 1), 0.5, None),
    ):
        _check_f32_cuda(
            want,
            all_ch=False,
            coords_xyz=xyz,
            lj_max_dis=6.0,
            dims=dims,
            voxel_spacing=sp,
        )

    if torch.cuda.is_available():
        fc, ft, fq = (
            _float32_tensor([[8.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]], "cuda"),
            _int64_tensor([0, 0], "cuda"),
            _float32_tensor([0.2, 0.0], "cuda"),
        )
        fkw = dict(
            origin=_float32_tensor([-300000064.0, 0.0, 0.0], "cuda"), device="cuda"
        )
        ftl = (_int64_tensor([0], "cuda"), (4, 1, 1), 100000024.0, p32)
        _assert_tuples_close(
            _compute_grids(fc, ft, fq, *ftl, **fkw),
            _compute_grids(fc[:1], ft[:1], fq[:1], *ftl, **fkw),
            1e-5,
        )

    lj8 = ljg.clone()
    lj8[0, 0] = 8.0
    p8 = (ljt, lj8, elg)
    for dev in _DEVICES:
        oa = _f32_args(
            device=dev,
            coords_xyz=(0.0, 0.0, 0.0),
            lj_max_dis=6.0,
            dims=(1, 1, 3),
            voxel_spacing=3e38,
        )
        assert abs(float(gc_op.build_grid(*oa)[3][0].item())) > 1.0
        for dv, cw, xyz, os_, ox, mv in (
            ((1 << 24) + 1, 6.0, (-4.5, 0.0, 0.0), (1 << 24), 0.0, 0.1),
            ((1 << 24) + 3, 8.0, (23.0, 0.0, 0.0), (1 << 24) + 3, 25.0, 1.0),
        ):
            cl = _f32_args(
                device=dev,
                coords_xyz=xyz,
                lj_max_dis=cw,
                cell_origin_xyz=(-cw * float(1 << 24), 0.0, 0.0),
                cell_dims=(dv, 1, 1),
                origin_xyz=(ox, 0.0, 0.0),
            )
            cl[9] = _zeros((dv + 1,), _I64, dev)
            cl[9][os_:] = 1
            assert abs(float(gc_op.build_grid(*cl)[3][0].item())) > mv
        ec = _float32_tensor([[-float(1 << 28), 0.0, 0.0], [16.0, 0.0, 0.0]], dev)
        et, eq, ep = (
            _int64_tensor([0, 0], dev),
            _float32_tensor([0.0, 0.5], dev),
            _int64_tensor([0], dev),
        )

        def e2e(s, dims, sp, ox):
            return _compute_grids(
                ec[s],
                et[s],
                eq[s],
                ep,
                dims,
                sp,
                p8,
                origin=_float32_tensor([ox, 0.0, 0.0], dev),
                device=dev,
            )

        eo = e2e(slice(None), (5, 1, 1), float(1 << 26), -float(1 << 28) + 16.0)
        er = e2e(slice(1, None), (1, 1, 1), 0.5, 16.0)
        _close(eo[3][4, 0, 0], er[3][0, 0, 0], 1e-5)
        rt = _f32_args(device=dev, coords_xyz=(3.5, 0.0, 0.0), lj_max_dis=6.0)
        rt[1] = rt[1] + (1 << 32)
        assert float(gc_op.build_grid(*rt)[0][0, 0].item()) == 0.0
        cc = _float32_tensor([[0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]], dev)
        cq, ctl = _float32_tensor([0.0, 0.0], dev), (
            _int64_tensor([0], dev),
            (2, 2, 2),
            0.5,
            p32,
        )
        wkw = dict(
            receptor_waters=_float32_tensor(0.0, dev),
            lk_ball_weights=torch.ones(4, dtype=_F32),
        )
        for bt, msg, kw in (
            (_int64_tensor([0], dev), "receptor_atom_types", {}),
            (_int64_tensor([0, 0], dev), "receptor_waters", wkw),
        ):
            with pytest.raises(RuntimeError, match=msg):
                _compute_grids(cc, bt, cq, *ctl, device=dev, **kw)
        oob = _atoms_dummy(
            _zeros((1, 2, 3), dev=dev),
            _int64_tensor([99, -5], dev),
            _int64_tensor([[0, -1]], dev),
            dev=dev,
        )
        assert torch.isnan(oob[0, 0]) and float(oob[0, 1]) == 0.0


def test_live_data_to_rebuilds_cell_lists_on_dtype_change():
    pose, db = load_target_pose("cdk2")
    gm._setup_scoring_parameters(pose, db)
    sh = attr.evolve(
        pose, coords=pose.coords.to(_F64) + _float64_tensor([float(1 << 28), 0.0, 0.0])
    )
    lb, (lc, _, _) = resolve_ligand_block(sh, LIGAND_RES_NAME), ligand_scoring_inputs(
        sh
    )
    lk64, hb64 = build_live_lk_ball_data(sh, lb, db), build_live_hbond_data(sh, lb, db)
    hks = (
        "cell_origin cell_dims receptor_donor_cell_offsets receptor_donor_cell_indices "
        "receptor_acceptor_cell_offsets receptor_acceptor_cell_indices"
    ).split()
    for dev in _DEVICES:
        lk32, c = lk64.to(dev, _F32), lc.to(device=dev, dtype=_F32).unsqueeze(0)
        _close(
            _live_lk_ball_energy_op(lk32, c, use_cell_list=True),
            _live_lk_ball_energy_op(lk32, c, use_cell_list=False),
            1e-4,
        )
        _assert_tuples_close(
            _live_lk_ball_op(lk32, c, use_cell_list=True),
            _live_lk_ball_op(lk32, c, use_cell_list=False),
            1e-4,
            n=2,
        )
        hb32 = hb64.to(dev, _F32)
        mha = float(hb32.global_params[0, 5])
        dp, ap = hb32.receptor_donors[:, 1], hb32.receptor_acceptors[:, 0]
        ro, rd = cell_grid(torch.cat((dp, ap)), mha)
        ref = (
            ro,
            rd,
            *build_cell_list(dp, ro, rd, mha),
            *build_cell_list(ap, ro, rd, mha),
        )
        _assert_tuples_close(tuple(getattr(hb32, k) for k in hks), ref, 0)
