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
from tmol.score.gridscore import GridScorer, GridSet, build_grid
from tmol.score.gridscore import scorer as scorer_mod
from tmol.score.gridscore._common import build_cell_list, cell_grid
from tmol.score.gridscore._movable import resolve_ligand_block
from tmol.score.gridscore.grid import (
    GridGeometry,
    _pack_parameter_tensors,
    _quantize_grid_coefficients,
    _setup_scoring_parameters,
    compute_cubic_bspline_coefficients,
    compute_grid_geometry,
    compute_receptor_grids,
    ixform_rep,
    probe_atom_types_from_name3,
    xform_rep,
)
from tmol.score.gridscore.live_hbond import build_live_hbond_data
from tmol.score.gridscore.live_lk_ball import (
    _live_lk_ball_energy_op,
    _live_lk_ball_op,
    build_live_lk_ball_data,
)
from tmol.score.gridscore.potentials.compiled import (
    bspline_prefilter_3d_inplace,
    build_grid as build_grid_op,
    grid_score_atoms_energy,
    grid_score_waters_energy,
    interpolate_with_derivatives_scaled,
)
from tmol.score.gridscore.scorer import interpolate_grid
from tmol.score.ljlk._params import LJLKParamResolver
from tmol.tests.ligand.complexes import ligand_scoring_inputs, load_target_pose

_BASE_GRID_FIELDS = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
_ALL_GRID_FIELDS = (*_BASE_GRID_FIELDS, "lk_ball", "lk_ball_water", "lk_bridge")
_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _f32(val, dev=None):
    return torch.tensor(val, dtype=torch.float32, device=dev)


def _f64(val, dev=None):
    return torch.tensor(val, dtype=torch.float64, device=dev)


def _i64(val, dev=None):
    return torch.tensor(val, dtype=torch.int64, device=dev)


def _z(shape, dt=torch.float32, dev=None):
    return torch.zeros(shape, dtype=dt, device=dev)


def _close(actual, expected, tol=1e-12):
    assert_close(actual, expected, atol=tol, rtol=tol)


def _build_target_grid(pose_stack, param_db, **kwargs):
    return build_grid(
        pose_stack,
        probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME),
        param_db,
        ligand_name3=LIGAND_RES_NAME,
        **kwargs,
    )


def _grid_geom(
    dims=(2, 2, 2),
    spacing=0.5,
    *,
    origin=(0.0, 0.0, 0.0),
    com=(0.0, 0.0, 0.0),
    max_radius=1.0,
    dtype=torch.float64,
):
    return GridGeometry(
        origin=torch.tensor(origin, dtype=dtype),
        dims=dims,
        voxel_spacing=spacing,
        ligand_com=torch.tensor(com, dtype=dtype),
        max_radius=max_radius,
    )


def _tclose(actual, expected, tol=1e-12, *, cpu=False, n=None):
    assert len(actual) == n if n is not None else len(actual) > 0
    for a, e in zip(actual, expected, strict=True):
        assert_close(a.cpu() if cpu else a, e, atol=tol, rtol=tol)


def _fields_close(actual, expected, fields, *, coeffs=False, cpu=False, **tol):
    for name in fields:
        for k in (name, f"{name}_coeffs") if coeffs else (name,):
            a = getattr(actual, k)
            assert_close(a.cpu() if cpu else a, getattr(expected, k), **tol)


def _packed_cdk2_params(dtype=torch.float64, *, pose_db=None, setup_pose=True):
    pose, database = load_target_pose("cdk2") if pose_db is None else pose_db
    cpu = torch.device("cpu")
    terms = (
        _setup_scoring_parameters(pose, database)
        if setup_pose
        else (
            LJLKEnergyTerm(database, device=cpu),
            ElecEnergyTerm(database, device=cpu),
        )
    )
    params = tuple(t.to(dtype).contiguous() for t in _pack_parameter_tensors(*terms))
    return pose, database, params


def _cdk2_grid_setup(
    *, build_lk_ball=False, voxel_spacing=0.5, device="cpu", pose_db=None
):
    pose, database = load_target_pose("cdk2") if pose_db is None else pose_db
    _setup_scoring_parameters(pose, database)
    lig_coords, lig_types, lig_charges = ligand_scoring_inputs(pose)
    lig_block = resolve_ligand_block(pose, LIGAND_RES_NAME)
    grids = build_grid(
        pose,
        probe_atom_types_from_name3(pose, LIGAND_RES_NAME),
        database,
        build_lk_ball=build_lk_ball,
        voxel_spacing=voxel_spacing,
        device=device,
    )
    return pose, database, lig_coords, lig_types, lig_charges, lig_block, grids


def _assert_all_finite(tensors):
    assert all(torch.isfinite(t).all() for t in tensors)


def _valid_atom_types(pose):
    types = torch.unique(pose.packed_block_types.atom_types.long())
    return types[types >= 0]


def _compute_grids(
    coords, types, charges, probes, dims, spacing, params, *, origin=None, **kw
):
    orig = coords.new_zeros(3) if origin is None else origin
    return compute_receptor_grids(
        coords, types, charges, probes, orig, dims, spacing, *params, **kw
    )


def _compute_grids_match_cuda(args, options, tol, *, check_finite=False):
    cpu_out = _compute_grids(*args, **options, device="cpu")
    if check_finite:
        _assert_all_finite(cpu_out)
    if torch.cuda.is_available():
        cuda_out = _compute_grids(*args, **options, device="cuda")
        if check_finite:
            _assert_all_finite(cuda_out)
        _tclose(cuda_out, cpu_out, tol, cpu=True)


def _f32_build_args(**kwargs):
    return _native_build_grid_args(dtype=torch.float32, build_lk_ball=False, **kwargs)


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
    # These invalid inputs must fail before reading any scoring tables.
    e = torch.empty(0)
    with pytest.raises((RuntimeError, OverflowError), match=message):
        build_grid_op(
            _z((1, 3)), e, e, e, _z(1, torch.long), *([e] * 9), _i64(dims), 0.5, True
        )


def test_grid_geometry_index_conventions():
    geom = compute_grid_geometry(_f64([[-8.0, 1.0, 2.0], [8.0, 1.0, 2.0]]))
    assert geom.max_radius == 8.0 and geom.dims == (96, 96, 96)
    assert_close(geom.ligand_com, _f64([0.0, 1.0, 2.0]))
    assert_close(geom.origin, _f64([-12.0, -11.0, -10.0]))
    cart = geom.cartesian_from_zero_based_index((3, 4, 5))
    assert_close(cart, _f64([-11.25, -10.0, -8.75]))
    assert_close(geom.zero_based_index_from_cartesian(cart), _f64([3.0, 4.0, 5.0]))

    floored = compute_grid_geometry(_z((2, 3), torch.float64))
    assert floored.max_radius == 6.0 and floored.dims == (80, 80, 80)
    assert_close(floored.origin, torch.full((3,), -10.0, dtype=torch.float64))


def test_grid_serialization_round_trip(tmp_path):
    geom = _grid_geom(
        (2, 3, 4), 0.5, origin=(1.0, 2.0, 3.0), com=(2.0, 3.0, 4.0), max_radius=7.5
    )
    typed = torch.arange(48, dtype=torch.float64).reshape(2, 2, 3, 4)
    t_fields = ("fa_atr", "fa_rep", "fa_sol", "lk_ball", "lk_ball_water", "lk_bridge")
    grids = GridSet(
        geometry=geom,
        atom_type_names=("CH1", "OOC"),
        atom_type_indices=_i64([1, 2]),
        fa_elec=torch.arange(24, dtype=torch.float64).reshape(2, 3, 4),
        lk_ball_enabled=True,
        lk_bridge_enabled=True,
        **{k: typed + i for i, k in enumerate(t_fields)},
    )

    path = tmp_path / "receptor_grids.pt"
    grids.save(path)
    loaded = GridSet.load(path)

    assert loaded.atom_type_names == grids.atom_type_names
    assert loaded.atom_type_to_grid == {"CH1": 0, "OOC": 1}
    assert loaded.geometry.dims == grids.geometry.dims
    assert loaded.lk_ball_enabled and loaded.lk_bridge_enabled
    assert_close(loaded.geometry.origin, grids.geometry.origin)
    assert_close(loaded.atom_type_indices, grids.atom_type_indices)
    assert_close(loaded.fa_lk, grids.fa_sol)
    _fields_close(loaded, grids, _ALL_GRID_FIELDS, coeffs=True)

    # Reuse follows the caller's current PyTorch defaults and caches by both.
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        cpu_copy = grids.on(device="cpu")
        assert cpu_copy.fa_atr_coeffs.dtype == torch.float32
        assert cpu_copy is grids.on(device="cpu")
        assert cpu_copy.atom_type_indices.dtype == torch.int64
        with torch.device("meta"):
            assert grids.on().fa_atr_coeffs.device.type == "meta"
            assert GridSet.load(path).fa_atr.device.type == "meta"
            assert GridSet.load(path, device="cpu").fa_atr.device.type == "cpu"
        assert (
            grids.on(dtype=torch.float64, device="cpu").fa_atr_coeffs.dtype
            == torch.float64
        )
    finally:
        torch.set_default_dtype(old_dtype)


def test_cubic_bspline_round_trip_at_every_node():
    values = torch.randn(
        (2, 5, 6, 7), dtype=torch.float64, generator=torch.Generator().manual_seed(1977)
    )
    coeffs = compute_cubic_bspline_coefficients(values)
    nodes = torch.cartesian_prod(
        *(torch.arange(n, dtype=torch.float64) for n in (5, 6, 7))
    )
    grid_idx = torch.arange(2, dtype=torch.int64).repeat_interleave(nodes.shape[0])
    interp = interpolate_grid(coeffs, nodes.repeat(2, 1), grid_idx)
    err = torch.max(torch.abs(interp - values.reshape(-1)))

    print(f"cubic B-spline all-node round-trip max-abs error: {float(err):.3e}")
    assert_close(interp, values.reshape(-1), rtol=0.0, atol=1.0e-9)
    # The Rosetta origin sentinel is intentionally absent: this value is data.
    assert_close(interp[0], values[0, 0, 0, 0])


def _independent_receptor_extraction(pose_stack):
    pbt = pose_stack.packed_block_types
    coords, names, charges, lig_coords = [], [], [], []
    for block_idx, bt_idx in enumerate(pose_stack.block_type_ind[0].tolist()):
        if bt_idx < 0:
            continue
        bt, n = pbt.active_block_types[bt_idx], int(pbt.n_atoms[bt_idx])
        off = int(pose_stack.block_coord_offset64[0, block_idx])
        block_c = pose_stack.coords[0, off : off + n]
        if bt.name3 == LIGAND_RES_NAME:
            lig_coords.append(block_c)
            continue
        coords.append(block_c)
        names.extend(atom.atom_type for atom in bt.atoms[:n])
        charges.append(pbt.elec_partial_charge[bt_idx, :n])
    c, q, lig = (
        torch.cat(xs).to(torch.float64).contiguous()
        for xs in (coords, charges, lig_coords)
    )
    return c, tuple(names), q, lig


def _sample_voxel_indices(geometry, receptor_coords):
    dims = _i64(geometry.dims)
    indices = {(0, 0, 0), tuple((dims // 2).tolist()), tuple((dims - 1).tolist())}
    rounded = torch.round(geometry.zero_based_index_from_cartesian(receptor_coords))
    for idx in rounded.to(torch.int64):
        if bool(torch.all(idx >= 0) and torch.all(idx < dims)):
            indices.add(tuple(idx.tolist()))
        if len(indices) >= 12:
            break
    return sorted(indices)


def test_cdk2_grid_matches_independent_pair_sums(tmp_path):
    from tmol.tests.score.ljlk.potentials._compiled import (
        elec_V,
        lj_score_V,
        lk_isotropic_score_V,
    )

    pose_stack, param_db = load_target_pose()
    grids = _build_target_grid(pose_stack, param_db)
    rec_c, rec_names, rec_q, lig_c = _independent_receptor_extraction(pose_stack)
    exp_geom = compute_grid_geometry(lig_c)
    assert grids.geometry.dims == exp_geom.dims and grids.geometry.voxel_spacing == 0.25
    assert_close(grids.geometry.origin, exp_geom.origin)

    # Oracle resolves every atom type by name and calls pre-existing pair bindings.
    cpu = torch.device("cpu")
    ljlk = LJLKParamResolver.from_database(
        param_db.chemical, param_db.scoring.ljlk, cpu
    )
    eg = ElecEnergyTerm(param_db, device=cpu).global_params
    e_keys = "sigmoidal_die_D sigmoidal_die_D0 sigmoidal_die_S min_dis max_dis".split()
    elec_tail = tuple(float(getattr(eg, f"elec_{k}")) for k in e_keys)
    rec_p = [ljlk.type_params[ljlk.atom_type_index.get_loc(n)] for n in rec_names]

    max_err = dict.fromkeys(_BASE_GRID_FIELDS, 0.0)
    for idx in _sample_voxel_indices(grids.geometry, rec_c):
        pt = grids.geometry.cartesian_from_zero_based_index(idx)
        dists = torch.linalg.vector_norm(rec_c - pt, dim=1)
        ref_elec = sum(
            elec_V(float(d), 1.0, float(q), 5.0, *elec_tail)
            for d, q in zip(dists, rec_q)
        )
        for p_idx, p_name in enumerate(grids.atom_type_names):
            pp = ljlk.type_params[ljlk.atom_type_index.get_loc(p_name)]
            r_atr = r_rep = r_sol = 0.0
            for d, rp in zip(dists, rec_p):
                pair = (float(d), 5.0, pp, rp, ljlk.global_params)
                atr, rep = lj_score_V(*pair)
                r_atr, r_rep = r_atr + atr, r_rep + rep
                r_sol += lk_isotropic_score_V(*pair)
            ref, rep_g = _f64([r_atr, r_rep, r_sol, ref_elec]), grids.fa_rep[p_idx][idx]
            actual = torch.stack(
                [
                    grids.fa_atr[p_idx][idx],
                    ixform_rep(rep_g),
                    grids.fa_sol[p_idx][idx],
                    grids.fa_elec[idx],
                ]
            )
            _close(rep_g, xform_rep(ref[1]), 1e-6)
            for term, err in zip(max_err, torch.abs(actual - ref)):
                max_err[term] = max(max_err[term], float(err))
            _close(actual, ref, 1e-6)

    print(
        "cdk2 grid max-abs errors: "
        + ", ".join(f"{t}={e:.3e}" for t, e in max_err.items())
    )
    _assert_all_finite(getattr(grids, name) for name in _BASE_GRID_FIELDS)
    assert float(grids.fa_atr.min()) < 0 and float(ixform_rep(grids.fa_rep).max()) > 10
    assert float(grids.fa_elec.min()) < 0 < float(grids.fa_elec.max())

    serialized = tmp_path / "cdk2_grid.pt"
    grids.save(serialized)
    reloaded = GridSet.load(serialized)
    assert reloaded.atom_type_to_grid == grids.atom_type_to_grid
    _fields_close(reloaded, grids, _BASE_GRID_FIELDS)
    assert math.isfinite(max(max_err.values()))


@pytest.mark.slow
@pytest.mark.parametrize("target", ("cdk2", "ache"))
def test_grid_interface_characterization_against_t1(target):
    pose_stack, param_db = load_target_pose(target)
    grids = _build_target_grid(pose_stack, param_db)
    coords, types, charges = ligand_scoring_inputs(pose_stack)
    scorer = GridScorer(grids, types, charges, device=coords.device, dtype=coords.dtype)
    grid_score = scorer.grid_channels(coords[None])[0]
    exact = _f64(GOLDEN_PER_TERM[target]["interface"][:4])
    abs_err = torch.abs(grid_score - exact)
    rel_err = abs_err / torch.clamp(torch.abs(exact), min=1.0e-12)
    print(
        f"{target} grid-vs-T1: "
        + ", ".join(
            f"{n} abs={float(a):.6g} rel={float(r):.6g}"
            for n, a, r in zip(_BASE_GRID_FIELDS, abs_err, rel_err)
        )
    )
    _assert_all_finite((grid_score, abs_err, rel_err))
    bound = _f64([0.05, 0.50, 0.05, 0.10])
    assert torch.all(
        abs_err <= bound
    ), f"{target} grid-vs-T1 per-term abs error {abs_err.tolist()} exceeds bound {bound.tolist()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grids_built_on_cuda_match_cpu():
    pose_stack, param_db = load_target_pose()
    kw = dict(build_lk_ball=True, voxel_spacing=0.5)
    cpu = _build_target_grid(pose_stack, param_db, **kw)
    cuda = _build_target_grid(pose_stack, param_db, device="cuda", **kw)
    _fields_close(
        cuda, cpu, _ALL_GRID_FIELDS, coeffs=True, cpu=True, rtol=1e-10, atol=1e-10
    )


def test_quantize_grid_coefficients_and_validation_guards():
    """Grid quantization covers FP32/64/BF16/FP16/FP8 scaling and rejects invalid inputs."""
    cpu = torch.device("cpu")

    def quant(t, s, dt):
        return _quantize_grid_coefficients(t, s, device=cpu, target_dtype=dt)

    assert quant(None, None, torch.float32) == (None, None)
    grid4d = torch.linspace(-10.0, 10.0, 16, dtype=torch.float32).reshape(2, 2, 2, 2)

    for dt in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
        q, sc = quant(grid4d, None, dt)
        assert q.dtype == dt and sc is None

    # FP16 overflow triggers per-grid scaling; re-quantizing same dtype preserves scales.
    huge4d = grid4d * 1e4
    q16, sc16 = quant(huge4d, None, torch.float16)
    assert q16.dtype == torch.float16 and sc16 is not None and sc16.shape == (2,)
    q16_same, sc16_same = quant(q16, sc16, torch.float16)
    assert q16_same.dtype == torch.float16 and torch.equal(sc16_same, sc16)
    restored, sc_none = quant(q16, sc16, torch.float32)
    assert sc_none is None
    assert_close(restored, huge4d, rtol=2e-3, atol=10.0)

    # FP8 quantization on both 4D and 3D grids, plus unsupported dtype guard.
    for tensor, shape in ((grid4d, (2,)), (grid4d[0], (1,))):
        q8, sc8 = quant(tensor, None, torch.float8_e4m3fn)
        assert q8.dtype == torch.float8_e4m3fn and sc8.shape == shape
    with pytest.raises(ValueError, match="unsupported grid_dtype"):
        quant(grid4d, None, torch.int32)
    for shape, msg in (((2, 2), "at least three dimensions"), ((2, 0, 2), "positive")):
        with pytest.raises(ValueError, match=msg):
            compute_cubic_bspline_coefficients(_z(shape))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dims,n_probes,with_waters", [((1, 1, 1), 1, False), ((3, 5, 7), 3, True)]
)
def test_partial_spatial_and_probe_tiles(dims, n_probes, with_waters):
    # Include empty CSR rows, padded lanes in all three axes, and a final
    # probe tile with only one valid lane. Compare every voxel and channel.
    pose, _, params = _packed_cdk2_params(torch.float64)
    types = _valid_atom_types(pose)[:3]
    coords = _f64([[0.2, 0.3, -1.0], [19.0, 0.0, 0.0], [2.8, 1.3, 0.1]])
    charges = coords.new_tensor([0.5, -0.4, 0.3])
    waters = coords.new_full((3, 4, 3), float("nan"))
    waters[:, 0] = coords + 1
    opts = (
        dict(receptor_waters=waters, lk_ball_weights=coords.new_ones(4))
        if with_waters
        else {}
    )
    args = (coords, types, charges, types[:n_probes], dims, 0.5, params)
    _compute_grids_match_cuda(args, opts, 1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_waters", [False, True])
@pytest.mark.parametrize("n_probes", [1, 5, 6, 8, 9])
def test_grid_build_tile_boundaries_zero_dist_and_zero_lk(dtype, with_waters, n_probes):
    pose, _, params = _packed_cdk2_params(dtype)
    tp, all_types = params[0], _valid_atom_types(pose)
    zero_lk_type = int(
        torch.nonzero((tp[:, 2] == 0) & (tp[:, 4] == 0), as_tuple=False)[0, 0]
    )
    rec_types = _i64([zero_lk_type, int(all_types[0]), int(all_types[1])])
    # Include an atom at exact distance 0 from voxel (0, 0, 0).
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [1.25, 0.5, 0.25], [2.4, 1.1, 0.7]], dtype=dtype
    )
    waters = coords.new_full((3, 4, 3), float("nan"))
    waters[0, 0] = coords[0] + 0.8  # finite water on zero-LK atom
    waters[1, 0], waters[1, 2] = coords[1] + 0.9, coords[1] - 0.7
    opts = (
        dict(receptor_waters=waters, lk_ball_weights=_f64([0.9, -0.4, -0.3, 0.25]))
        if with_waters
        else {}
    )
    args = (
        coords,
        rec_types,
        coords.new_tensor([0.2, -0.5, 0.3]),
        all_types[:n_probes],
        (3, 3, 3),
        0.5,
        params,
    )
    _compute_grids_match_cuda(
        args, opts, 1e-4 if dtype == torch.float32 else 1e-12, check_finite=True
    )


def _native_build_grid_args(
    *,
    dtype=torch.float64,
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

    _, _, (type_params, lj_global, elec_global) = _packed_cdk2_params(dtype)
    lj_global = lj_global.clone()
    if lj_max_dis is not None:
        lj_global[0, 0] = lj_max_dis
    fields = dict(zip(LJLK_GRID_TYPE_FIELDS, type_params.unbind(1), strict=True))
    fields["is_hydrogen"] = torch.zeros_like(fields["lj_radius"])
    native_types = torch.stack(ljlk_type_columns(fields, torch.sqrt), dim=1)
    polar = int(
        torch.nonzero((fields["is_donor"] > 0) | (fields["is_acceptor"] > 0))[0]
    )
    np_dt = np.float32 if dtype == torch.float32 else np.float64
    elec_nat = torch.from_numpy(
        native_elec_global_parameters(elec_global.cpu(), dtype=np_dt)
    )
    dev = torch.device(device)

    def ft(v):
        return torch.tensor(v, dtype=dtype, device=dev)

    waters = torch.full((1, 4, 3), float("nan"), dtype=dtype, device=dev)
    if water_xyz is not None:
        waters[0, 0] = ft(water_xyz)
    p = _i64([polar], dev)
    atoms = (ft([coords_xyz]), p, ft([0.5]), waters, p.clone())
    tables = (
        native_types.to(dev).contiguous(),
        lj_global.cpu().contiguous(),
        elec_nat.cpu().contiguous(),
        _f64(lk_weights),
    )
    cells = (
        _i64([0, 1], dev),
        _i64([0], dev),
        ft(cell_origin_xyz),
        _i64(cell_dims, dev),
    )
    return [
        *atoms,
        *tables,
        *cells,
        ft(origin_xyz),
        _i64(dims),
        voxel_spacing,
        build_lk_ball,
    ]


def test_build_grid_native_input_validation():
    base_args = _native_build_grid_args(dtype=torch.float64, device="cpu")
    ok = build_grid_op(*base_args)
    assert len(ok) == 7
    _assert_all_finite(ok)

    # Subnormal positive spacing must match ordinary spacing on a 1x1x1 grid.
    tiny = list(base_args)
    tiny[15] = 1e-309
    tiny_out = build_grid_op(*tiny)
    _assert_all_finite(tiny_out)
    _tclose(tiny_out, ok, 0)

    for idx, val, msg in (
        (15, 0.0, "voxel_spacing"),
        (15, -0.5, "voxel_spacing"),
        (15, float("nan"), "voxel_spacing"),
        (15, float("inf"), "voxel_spacing"),
        (14, _i64([2, 0, 2]), "grid dimensions must be positive"),
        (3, torch.empty((0, 4, 3), dtype=torch.float64), "receptor_waters"),
    ):
        bad = list(base_args)
        bad[idx] = val
        with pytest.raises(RuntimeError, match=msg):
            build_grid_op(*bad)


@pytest.mark.parametrize(
    "bad_spacing", [0.0, -0.5, float("nan"), float("inf"), float("-inf")]
)
def test_grid_geometry_rejects_nonfinite_or_nonpositive_spacing(bad_spacing):
    with pytest.raises(ValueError, match="voxel_spacing"):
        _grid_geom((4, 4, 4), bad_spacing, dtype=None)


def _build_grid_kwargs(cutoff, **kw):
    return dict(
        coords_xyz=(cutoff, 0.0, 0.0),
        water_xyz=(0.0, 0.0, 0.0),
        lj_max_dis=cutoff,
        lk_weights=(1.0, 1.0, 0.0, 1.0),
        **kw,
    )


@pytest.mark.parametrize(
    ("dtype", "cutoff"),
    [(torch.float32, 3.000159502029419), (torch.float64, 3.0000440002200013)],
)
def test_build_grid_exact_cutoff_boundary_and_overflow(dtype, cutoff):
    def _run(dev, **kw):
        return build_grid_op(*_native_build_grid_args(dtype=dtype, device=dev, **kw))

    def _run_match_cuda(tol, **kw):
        cpu_out = _run("cpu", **kw)
        if torch.cuda.is_available():
            _tclose(_run("cuda", **kw), cpu_out, tol, cpu=True)
        return cpu_out

    # Axial distance == lj_max_dis must keep neighbor (including bridge and fa_atr).
    tol64 = 1e-12
    cpu_out = _run_match_cuda(
        1e-5 if dtype == torch.float32 else tol64,
        **_build_grid_kwargs(cutoff, build_lk_ball=True),
    )
    assert float(cpu_out[6].item()) == pytest.approx(1.0)

    # Overflowing dist2 with huge finite cutoff must not produce NaN outside cutoff.
    huge = 1e20 if dtype == torch.float32 else 1e155
    for dev in _DEVICES:
        out = _run(
            dev, coords_xyz=(1.1 * huge, 0.0, 0.0), lj_max_dis=huge, build_lk_ball=False
        )
        _assert_all_finite(out)
        assert float(out[0].item()) == 0.0 and float(out[2].item()) == 0.0
        assert float(out[1].item()) == pytest.approx(1.0)

    # Short positive cutoff (spline_start < 0) evaluates endpoint instead of zeroing.
    short_cpu = _run_match_cuda(
        1e-4 if dtype == torch.float32 else tol64,
        coords_xyz=(0.25, 0.0, 0.0),
        lj_max_dis=1.2,
        build_lk_ball=False,
    )
    assert abs(float(short_cpu[2].item())) > 1.0

    # Short positive cutoffs at exact endpoint (dist == max_dis < sigma): fades vanish, bridge stays.
    expected_rep, tol = (1.0 + 0.55**2) ** (-0.25), (
        1e-6 if dtype == torch.float32 else tol64
    )
    ep_row = [[1.85, 0.55, 10.0, 0.2, 0.08, 8.0]]
    for ep_cutoff in (0.407, 1.2, 1.5000009536743164):
        for build_lk in (False, True):
            for dev in _DEVICES:
                ep_args = _native_build_grid_args(
                    dtype=dtype,
                    device=dev,
                    **_build_grid_kwargs(ep_cutoff, build_lk_ball=build_lk),
                )
                ep_args[1] = ep_args[4] = _i64([0], dev)
                ep_args[5] = torch.tensor(ep_row, dtype=dtype, device=dev)
                ep_out = build_grid_op(*ep_args)
                checks = ((1, expected_rep), (0, -(0.55**2)), (2, 0.0)) + (
                    ((6, 1.0),) if build_lk else ()
                )
                for idx, want in checks:
                    assert float(ep_out[idx].item()) == pytest.approx(want, abs=tol)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires at least 2 CUDA devices",
)
def test_build_grid_on_non_default_cuda_device():
    pose, database = load_target_pose("cdk2")
    torch.cuda.set_device(0)
    g0, g1 = (
        build_grid(
            pose,
            ["CR", "HC"],
            database,
            voxel_spacing=1.0,
            build_lk_ball=True,
            device=torch.device(dev),
        )
        for dev in ("cuda:0", "cuda:1")
    )
    for name in _ALL_GRID_FIELDS:
        t0, t1 = getattr(g0, name), getattr(g1, name)
        assert t1.device == torch.device("cuda:1")
        assert_close(t1.cpu(), t0.cpu(), atol=1e-12, rtol=1e-12)
    assert torch.cuda.current_device() == 0

    # Cross-device scale tensor must be rejected cleanly even with zero points.
    with pytest.raises(RuntimeError, match="grid scale tensor"):
        interpolate_with_derivatives_scaled(
            _z((2, 4, 4, 4), torch.float16, "cuda:1"),
            torch.ones((2,), dtype=torch.float32, device="cuda:0"),
            _z((0, 3), dev="cuda:1"),
            _z((0,), torch.long, "cuda:1"),
            1.0,
        )

    # Cold first call on cuda:1 in a fresh process must match CPU and preserve current_device()==0.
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
    # The two sites in cell 3 are separated in source order. Cell 2 is empty.
    sites = torch.zeros((4, 6), device=torch_device)[:, ::2]
    sites[:, 0] = torch.tensor([2.5, -0.5, 2.0, 0.25], device=torch_device)
    source = torch.tensor([11, 19, 3, 7], device=torch_device)
    if empty:
        sites, source = sites[:0], source[:0]
    origin, dims = cell_grid(sites, 1.0)
    offsets, indices = build_cell_list(sites, origin, dims, 1.0, source)
    assert offsets.tolist() == ([0, 0] if empty else [0, 1, 2, 2, 4])
    assert indices.tolist() == ([] if empty else [19, 7, 11, 3])


def test_grid_scorer_cpu_bf16_autocast_and_live_elec_set():
    pose, database, lig_coords, lig_types, lig_charges, lig_block, grids = (
        _cdk2_grid_setup(build_lk_ball=False, voxel_spacing=0.5, device="cpu")
    )
    lk = build_live_lk_ball_data(pose, lig_block, database)
    scorer_kw = dict(
        live_lk_ball=lk, lk_ball_grid=False, device="cpu", dtype=torch.float32
    )
    scorer = GridScorer(grids, lig_types, lig_charges, **scorer_kw)
    coords = lig_coords.to(torch.float32).unsqueeze(0).contiguous()
    ref_e, ref_g = scorer.value_and_grad(coords)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _tclose(scorer.value_and_grad(coords), (ref_e, ref_g), 0, n=2)

    scorer.grids.fa_elec_coeffs.set_(torch.zeros_like(scorer.grids.fa_elec_coeffs))
    e_mut, _ = scorer.value_and_grad(coords)
    e_fresh, _ = GridScorer(
        scorer.grids, lig_types, lig_charges, **scorer_kw
    ).value_and_grad(coords)
    assert_close(e_mut, e_fresh, atol=0, rtol=0)


@pytest.mark.parametrize("missing", list(_BASE_GRID_FIELDS))
def test_grid_set_rejects_none_base_grid_and_keeps_scorer_helpers_private(missing):
    assert not hasattr(scorer_mod, "validate_ligand_coords")
    fields = {
        k: _z((2, 2, 2) if k == "fa_elec" else (1, 2, 2, 2), torch.float64)
        for k in _BASE_GRID_FIELDS
    }
    fields[missing] = None
    with pytest.raises(ValueError, match=missing):
        GridSet(
            geometry=_grid_geom(),
            atom_type_names=("C",),
            atom_type_indices=_z((1,), torch.long),
            **fields,
        )


def _check_f32_cuda(want_idx=None, *, all_channels=True, **kw):
    args = _f32_build_args(device="cpu", **kw)
    out = build_grid_op(*args)
    if want_idx is not None:
        assert abs(float(out[0][want_idx])) > 1e-3
    if torch.cuda.is_available():
        cu_args = [
            a.cuda() if isinstance(a, torch.Tensor) and i not in (6, 7, 8, 14) else a
            for i, a in enumerate(args)
        ]
        cu = build_grid_op(*cu_args)
        if all_channels:
            _tclose(cu, out, 1e-5, cpu=True)
        else:
            _close(cu[0].cpu(), out[0], 1e-5)


def _score_atoms_dummy(
    coords, atoms=None, types=None, charges=None, *, rep=None, dev=None
):
    gd, n = _z((2, 2, 2, 2), dev=dev), coords.shape[1] if atoms is None else len(atoms)
    atoms = _z((n,), torch.long, dev) if atoms is None else atoms
    types = _z((1, n), torch.long, dev) if types is None else types
    charges = _z((1, n), dev=dev) if charges is None else charges
    grids = (gd, gd if rep is None else rep, gd, gd[:1], gd[:0])
    return grid_score_atoms_energy(
        coords,
        atoms,
        types,
        charges,
        *grids,
        _z(3, dev=dev),
        0.5,
        gd.new_ones(5),
        100.0,
    )


def _score_waters_dummy(
    coords, e_buf, *, w_n=None, w_atoms=None, polar_types=None, dev=None
):
    gd, i64 = _z((2, 2, 2, 2), dev=dev), torch.long
    water_args = (
        _z((1, 1), i64, dev),
        _z((1, 1, 4), i64, dev) if w_n is None else w_n,
        _z((1, 1, 4, 3), i64, dev) if w_atoms is None else w_atoms,
        _z((1, 1, 4, 3), dev=dev),
        _z((1, 1, 4), i64, dev),
        _z((1, 1), i64, dev) if polar_types is None else polar_types,
    )
    grid_score_waters_energy(
        coords, *water_args, gd, gd, _z(3, dev=dev), 0.5, 2.65, 0.1, True, e_buf
    )


def test_gridscore_review_regressions():
    """Cover in-place version guards, variant polar updates, validation, and cull edges."""
    # 1. In-place prefilter must bump autograd version so stale saved tensors error.
    x = _f64([[[[0.0, 1.0]]]]).requires_grad_()
    loss = (x * x).sum()
    with torch.no_grad():
        bspline_prefilter_3d_inplace(x)
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()

    pose, database, params32 = _packed_cdk2_params(torch.float32, setup_pose=False)
    ljlk_t32, ljlk_g32, elec_g32 = params32

    # 2. Extreme FP32 origin rounding: CUDA broad phase must match CPU on voxel x=3.
    origin_val = float(2**25)
    _check_f32_cuda(
        (0, 3),
        coords_xyz=(origin_val + 8.0, 0.0, 0.0),
        lj_max_dis=5.0,
        cell_origin_xyz=(origin_val + 7.0, -1.0, -1.0),
        origin_xyz=(origin_val, 0.0, 0.0),
        dims=(4, 1, 1),
        voxel_spacing=0.75,
    )
    if torch.cuda.is_available():
        # 3. Mixed-device inputs with partial receptor culling in compute_receptor_grids.
        mixed_out = _compute_grids(
            _f32([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]], "cuda"),
            _i64([0, 0], "cpu"),
            _f32([0.2, 0.2], "cpu"),
            _i64([0], "cpu"),
            (2, 2, 2),
            0.5,
            params32,
            origin=_z(3, dev="cpu"),
            device="cuda",
        )
        assert all(t.is_cuda for t in mixed_out)
        _assert_all_finite(mixed_out)

    # 4. Native validation on malformed channel counts, water slots, and energy size.
    with pytest.raises(RuntimeError, match="incompatible channel counts"):
        _score_atoms_dummy(_z((1, 1, 3)), rep=_z((1, 2, 2, 2)))
    with pytest.raises(RuntimeError, match="energy must be"):
        _score_waters_dummy(_z((2, 1, 3)), _z((1,)))

    # 5. GridScorer updated from zero polar atoms to populated polar tables must
    # enable gridded waters for both energy_only and value_and_grad.
    _, _, lig_coords, lig_types, lig_charges, lig_block, grids = _cdk2_grid_setup(
        build_lk_ball=True, voxel_spacing=0.5, device="cpu", pose_db=(pose, database)
    )
    lk_full = build_live_lk_ball_data(pose, lig_block, database)
    assert lk_full.ligand_polar_atoms.numel() > 0
    lk_empty = build_live_lk_ball_data(pose, lig_block, database)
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
    scorer_kw = dict(lk_ball_grid=True, device="cpu", dtype=torch.float64)
    scorer = GridScorer(
        grids, lig_types, lig_charges, live_lk_ball=lk_empty, **scorer_kw
    )
    fresh = GridScorer(grids, lig_types, lig_charges, live_lk_ball=lk_full, **scorer_kw)
    full_tables = tuple(getattr(lk_full, n).clone() for n in lk_full._variant_fields)
    scorer.live_lk_ball._set_pose_tables(full_tables, scorer._grid_slot_of)
    scorer.set_pose_atom_state(None)
    coords = lig_coords.to(torch.float64).unsqueeze(0).contiguous()
    with torch.inference_mode():
        _close(scorer(coords), fresh(coords))
        _tclose(scorer.value_and_grad(coords), fresh.value_and_grad(coords), n=2)

    # 6. compute_cubic_bspline_coefficients stays compatible with functionalize & torch.compile.
    bspline = compute_cubic_bspline_coefficients
    sample = torch.randn((2, 4, 5, 6), dtype=torch.float32)
    expected_coeffs = bspline(sample)
    func_fn = torch.func.functionalize(bspline)
    comp_fn = torch.compile(bspline, backend="aot_eager", fullgraph=True)
    for fn in (func_fn, comp_fn):
        _close(fn(sample), expected_coeffs, 1e-5)

    for dev in _DEVICES:
        fp64_in = torch.arange(8, dtype=torch.float64, device=dev).reshape(2, 2, 2)
        fp64_ref, fp64_eager = fp64_in.clone(), bspline(fp64_in)
        assert (
            torch.equal(fp64_in, fp64_ref)
            and fp64_eager.data_ptr() != fp64_in.data_ptr()
        )
        checks = [(bspline, torch.nn.Parameter(fp64_ref.clone()), True)]
        if dev == "cpu":
            checks += [
                (func_fn, fp64_ref.clone(), False),
                (comp_fn, fp64_ref.clone(), True),
            ]
        for fn, inp, check_ptr in checks:
            out = fn(inp)
            assert torch.equal(inp.data, fp64_ref)
            assert not check_ptr or out.data_ptr() != inp.data_ptr()
            assert_close(out, fp64_eager)

    # 7. set_pose_atom_state(None) after multi-row LK-ball tables keeps water tables aligned.
    scorer.live_lk_ball._set_pose_tables(
        tuple(torch.cat((t, t), dim=0).contiguous() for t in full_tables),
        scorer._grid_slot_of,
    )
    two_types = scorer._grid_index[None].expand(2, -1).contiguous()
    scorer.set_pose_atom_state(
        two_types,
        scorer._charges[None].expand(2, -1).contiguous(),
        torch.ones_like(two_types, dtype=torch.bool),
    )
    scorer.set_pose_atom_state(None)
    with torch.inference_mode():
        _close(scorer(coords.expand(2, -1, -1).contiguous()), fresh(coords).expand(2))

    # 8. Oversized coords.size(1) rejected; masked polar_types (-1) skipped cleanly.
    with pytest.raises(RuntimeError, match="kernel integer range"):
        _score_atoms_dummy(
            torch.empty((0, 2**32 + 5, 3), dtype=torch.float32), _z((0,), torch.long)
        )
    for dev in _DEVICES:
        e_buf = _z((1,), dev=dev)
        _score_waters_dummy(
            _z((1, 3, 3), dev=dev),
            e_buf,
            w_n=_i64([[[1, 0, 0, 0]]], dev),
            w_atoms=_i64([[[[0, 1, 2]] * 4]], dev),
            polar_types=_i64([[-1]], dev),
            dev=dev,
        )
        assert float(e_buf.item()) == 0.0

    # 9. Extreme voxel spacing (1e21) and cutoff-edge CPU z-culling.
    for xyz, dims, spacing, want_idx in (
        ((0.0, 0.0, 0.0), (2, 1, 2), 1e21, (0, 0)),
        ((5.656854, 2.0, -0.0001), (1, 1, 1), 0.5, None),
    ):
        _check_f32_cuda(
            want_idx,
            all_channels=False,
            coords_xyz=xyz,
            lj_max_dis=6.0,
            dims=dims,
            voxel_spacing=spacing,
        )

    # 10. Python receptor box culling must account for FMA endpoint rounding.
    if torch.cuda.is_available():
        fma_c = _f32([[8.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]], "cuda")
        fma_t, fma_q = _i64([0, 0], "cuda"), _f32([0.2, 0.0], "cuda")
        fma_kw = dict(origin=_f32([-300000064.0, 0.0, 0.0], "cuda"), device="cuda")
        fma_tail = (_i64([0], "cuda"), (4, 1, 1), 100000024.0, params32)
        _tclose(
            _compute_grids(fma_c, fma_t, fma_q, *fma_tail, **fma_kw),
            _compute_grids(fma_c[:1], fma_t[:1], fma_q[:1], *fma_tail, **fma_kw),
            1e-5,
        )

    # 11. Overflowing far endpoint, FP32 dim=2^24+1 cell clamping, int64 types, OOB atoms.
    lj_g8 = ljlk_g32.clone()
    lj_g8[0, 0] = 8.0
    params8 = (ljlk_t32, lj_g8, elec_g32)
    for dev in _DEVICES:
        ov_args = _f32_build_args(
            device=dev,
            coords_xyz=(0.0, 0.0, 0.0),
            lj_max_dis=6.0,
            dims=(1, 1, 3),
            voxel_spacing=3e38,
        )
        assert abs(float(build_grid_op(*ov_args)[3][0].item())) > 1.0

        for dim_val, cell_w, xyz, off_start, orig_x, min_val in (
            ((1 << 24) + 1, 6.0, (-4.5, 0.0, 0.0), (1 << 24), 0.0, 0.1),
            ((1 << 24) + 3, 8.0, (23.0, 0.0, 0.0), (1 << 24) + 3, 25.0, 1.0),
        ):
            cl = _f32_build_args(
                device=dev,
                coords_xyz=xyz,
                lj_max_dis=cell_w,
                cell_origin_xyz=(-cell_w * float(1 << 24), 0.0, 0.0),
                cell_dims=(dim_val, 1, 1),
                origin_xyz=(orig_x, 0.0, 0.0),
            )
            cl[9] = _z((dim_val + 1,), torch.long, dev)
            cl[9][off_start:] = 1
            assert abs(float(build_grid_op(*cl)[3][0].item())) > min_val

        e2e_c = _f32([[-float(1 << 28), 0.0, 0.0], [16.0, 0.0, 0.0]], dev)
        e2e_t, e2e_q, e2e_p = _i64([0, 0], dev), _f32([0.0, 0.5], dev), _i64([0], dev)

        def _e2e(s, dims, spacing, orig_x):
            return _compute_grids(
                e2e_c[s],
                e2e_t[s],
                e2e_q[s],
                e2e_p,
                dims,
                spacing,
                params8,
                origin=_f32([orig_x, 0.0, 0.0], dev),
                device=dev,
            )

        e2e_out = _e2e(slice(None), (5, 1, 1), float(1 << 26), -float(1 << 28) + 16.0)
        e2e_ref = _e2e(slice(1, None), (1, 1, 1), 0.5, 16.0)
        _close(e2e_out[3][4, 0, 0], e2e_ref[3][0, 0, 0], 1e-5)

        rt = _f32_build_args(device=dev, coords_xyz=(3.5, 0.0, 0.0), lj_max_dis=6.0)
        rt[1] = rt[1] + (1 << 32)
        assert float(build_grid_op(*rt)[0][0, 0].item()) == 0.0

        cull_c = _f32([[0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]], dev)
        cull_q, cull_tail = _f32([0.0, 0.0], dev), (
            _i64([0], dev),
            (2, 2, 2),
            0.5,
            params32,
        )
        wat_kw = dict(
            receptor_waters=_f32(0.0, dev),
            lk_ball_weights=torch.ones(4, dtype=torch.float32),
        )
        for bad_t, msg, kw in (
            (_i64([0], dev), "receptor_atom_types", {}),
            (_i64([0, 0], dev), "receptor_waters", wat_kw),
        ):
            with pytest.raises(RuntimeError, match=msg):
                _compute_grids(cull_c, bad_t, cull_q, *cull_tail, device=dev, **kw)

        oob_e = _score_atoms_dummy(
            _z((1, 2, 3), dev=dev), _i64([99, -5], dev), _i64([[0, -1]], dev), dev=dev
        )
        assert torch.isnan(oob_e[0, 0]) and float(oob_e[0, 1]) == 0.0


def test_live_data_to_rebuilds_cell_lists_on_dtype_change():
    pose, database = load_target_pose("cdk2")
    _setup_scoring_parameters(pose, database)
    shifted = attr.evolve(
        pose, coords=pose.coords.to(torch.float64) + _f64([float(1 << 28), 0.0, 0.0])
    )
    lig_block, (lig_coords, _, _) = (
        resolve_ligand_block(shifted, LIGAND_RES_NAME),
        ligand_scoring_inputs(shifted),
    )
    lk64 = build_live_lk_ball_data(shifted, lig_block, database)
    hb64 = build_live_hbond_data(shifted, lig_block, database)
    hb_keys = (
        "cell_origin cell_dims receptor_donor_cell_offsets receptor_donor_cell_indices "
        "receptor_acceptor_cell_offsets receptor_acceptor_cell_indices"
    ).split()
    for dev in _DEVICES:
        lk32 = lk64.to(dev, torch.float32)
        coords = lig_coords.to(device=dev, dtype=torch.float32).unsqueeze(0)
        _close(
            _live_lk_ball_energy_op(lk32, coords, use_cell_list=True),
            _live_lk_ball_energy_op(lk32, coords, use_cell_list=False),
            1e-4,
        )
        _tclose(
            _live_lk_ball_op(lk32, coords, use_cell_list=True),
            _live_lk_ball_op(lk32, coords, use_cell_list=False),
            1e-4,
            n=2,
        )
        hb32 = hb64.to(dev, torch.float32)
        max_ha = float(hb32.global_params[0, 5])
        d_pos, a_pos = hb32.receptor_donors[:, 1], hb32.receptor_acceptors[:, 0]
        ref_o, ref_d = cell_grid(torch.cat((d_pos, a_pos)), max_ha)
        ref = (
            ref_o,
            ref_d,
            *build_cell_list(d_pos, ref_o, ref_d, max_ha),
            *build_cell_list(a_pos, ref_o, ref_d, max_ha),
        )
        _tclose(tuple(getattr(hb32, k) for k in hb_keys), ref, 0)
