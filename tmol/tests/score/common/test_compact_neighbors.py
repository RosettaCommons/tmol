import shutil
import subprocess
from pathlib import Path

import attr
import pytest
import torch

import tmol
from tests.data import data_path
from tmol import ScoreType, pose_stack_from_file
from tmol._load_ext import _load_bridge
from tmol.score import ScoreFunction
from tmol.score._energy_tensor_plan import (
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
)
from tmol.score._standard_terms import _hbond_reach_for_table
from tmol.tests.score.hbond.test_hbond_energy_term import _current_rotamers


def _int32_tensor(vals, device=None):
    return torch.tensor(vals, dtype=torch.int32, device=device)


def _pair_list(pairs):
    return list(zip(pairs[1].cpu().tolist(), pairs[2].cpu().tolist()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 180), (3, 17), (4, 127), (5, 128), (2, 129), (2, 256)]
)
def test_cpu_compact_neighbors_preserve_chunk_and_pose_boundaries(dtype, shape):
    n_poses, n_blocks = shape
    atom = torch.arange(n_blocks)
    one_pose = torch.stack(
        (2 * (atom % 17), 2 * ((atom // 17) % 5), atom % 3), dim=-1
    ).to(dtype)
    coords = one_pose.expand(n_poses, -1, -1).contiguous()
    types = torch.zeros(shape, dtype=torch.int32)
    types.reshape(-1)[::13] = -1
    base_args = (
        torch.arange(n_poses * n_blocks, dtype=torch.int32),
        types,
        torch.arange(n_blocks, dtype=torch.int32).repeat(n_poses),
        torch.arange(n_poses, dtype=torch.int32).repeat_interleave(n_blocks),
        torch.zeros(n_poses * n_blocks, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
    )
    left, right = torch.triu_indices(n_blocks, n_blocks)
    within_reach = (coords[:, left] - coords[:, right]).square().sum(-1) < 36
    valid = (types[:, left] >= 0) & (types[:, right] >= 0) & within_reach
    expected = torch.arange(valid.numel(), dtype=torch.int32)[valid.reshape(-1)]
    original_threads = torch.get_num_threads()
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            (neighbors,) = _load_bridge().build_compact_block_neighbors(
                coords.reshape(-1, 3),
                [*base_args, torch.empty((0, 0), dtype=torch.int32)],
                6.0,
            )
            assert int(neighbors[0]) == expected.numel()
            torch.testing.assert_close(
                neighbors[1 : expected.numel() + 1], expected, rtol=0, atol=0
            )
    finally:
        torch.set_num_threads(original_threads)


def test_compact_neighbors_use_block_mapping_and_radii(torch_device):
    # Centers 0, 4, 9 and radii 1 with reach 3: only (0, 1) overlaps off-diagonal.
    coords = torch.zeros((6, 3), device=torch_device)
    coords[:, 0] = coords.new_tensor([8, 10, -1, 1, 3, 5])
    args = [
        _int32_tensor(v, torch_device)
        for v in (
            [0, 2, 4],
            [[0, 0, 0]],
            [2, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [2],
            [[1, 1, 1]],
        )
    ]
    (neighbors,) = _load_bridge().build_compact_block_neighbors(coords, args, 3.0)
    count, *candidates = neighbors.cpu().tolist()
    assert sorted(candidates[:count]) == [0, 1, 3, 5]


def test_neighbor_ops_reject_missing_inputs():
    bridge, coords = _load_bridge(), torch.empty((0, 3))
    cases = [
        ("rotamer_spheres expects", lambda: bridge.rotamer_spheres(coords, [])),
        (
            "rotamer_dispatch_page expects",
            lambda: bridge.rotamer_dispatch_page(coords, [], 6.0, 0, 0),
        ),
        (
            "ljlk_elec_weighted_rotamer_scores expects",
            lambda: bridge.ljlk_elec_weighted_rotamer_scores(
                coords, [], 6.0, torch.ones(4), coords, coords
            ),
        ),
        ("hydrogen-bond base inputs", lambda: bridge.hbond_base_indices(0, [])),
    ]
    for match, fn in cases:
        with pytest.raises(RuntimeError, match=match):
            fn()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotamer_spheres_aabb_pruning_and_edge_cases(torch_device, dtype):
    bridge = _load_bridge()
    n_atoms, groups = _int32_tensor([2], torch_device), _int32_tensor(
        [[-1, -1]], torch_device
    )

    def _float_tensor(vals):
        return torch.tensor(vals, dtype=dtype, device=torch_device)

    def _build_two_block(xyz, counts_per_block=(1, 1)):
        n_rot = sum(counts_per_block)
        offsets = _int32_tensor([2 * k for k in range(n_rot)], torch_device)
        first_bt = _int32_tensor([[0, 0]], torch_device)
        rot_bt = _int32_tensor([0] * n_rot, torch_device)
        counts = _int32_tensor([list(counts_per_block)], torch_device)
        starts = _int32_tensor([[0, counts_per_block[0]]], torch_device)
        rs, bs = bridge.rotamer_spheres(
            xyz, [offsets, first_bt, rot_bt, counts, starts, n_atoms]
        )
        return rs, bs, [first_bt, counts, starts, rs, groups]

    # Rot 0 vs rot 1 overlaps spheres but AABB gap 5.66 > 3.0 (pruned); rot 2 gap 2.24 (kept).
    coords = _float_tensor(
        [[-5, 0, 0], [5, 0, 0], [9, 4, 0], [9, 14, 0], [7, 1, 0], [7, 11, 0]]
    )
    rot_spheres, block_spheres, dispatch_args = _build_two_block(coords, (1, 2))
    assert rot_spheres.shape == (3, 10) and block_spheres.shape == (1, 2, 10)
    assert _pair_list(
        bridge.rotamer_dispatch_page(block_spheres, dispatch_args, 3.0, 0, 3)
    ) == [(0, 0), (0, 2), (1, 1), (2, 2)]
    assert (
        bridge.rotamer_dispatch_page(block_spheres, dispatch_args, 0.0, 0, 3).shape[0]
        == 3
    )

    # Edge cases: tiny reach underflow, summation order, FP32 rounding, subnormal reach^2.
    edge_cases = [
        (
            [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]],
            1e-25,
            [(0, 0), (0, 1), (1, 1)],
            True,
        ),
        (
            [[-0.18388794, 0, 0], [0, 0, 0], [5.9999995, 0, 0], [10.95639, 0, 0]],
            6.0,
            [(0, 1)],
            False,
        ),
        (
            [[2.0**-24, 0, 0], [2.0**-24, 1, 0], [6, 0, 0], [6, 1, 0]],
            6.0,
            [(0, 1)],
            False,
        ),
        (
            [[0, 0, 0], [0, 1, 0], [3.8e-23, 0, 0], [3.8e-23, 1, 0]],
            4.0e-23,
            [(0, 1)],
            False,
        ),
    ]
    for pts, reach, expected, exact in edge_cases:
        _, bs, args = _build_two_block(_float_tensor(pts))
        got = _pair_list(bridge.rotamer_dispatch_page(bs, args, reach, 0, 3))
        if exact:
            assert got == expected
        else:
            for item in expected:
                assert item in got

    # Subnormal coords under CUDA FTZ stay conservative across 4/10-col combinations.
    t_first_bt = _int32_tensor([[0, 0]], torch_device)
    t_counts = _int32_tensor([[1, 1]], torch_device)
    t_starts = _int32_tensor([[0, 1]], torch_device)
    t_offsets = _int32_tensor([0, 2], torch_device)
    t_rot_bt = _int32_tensor([0, 0], torch_device)
    tiny = torch.finfo(dtype).tiny
    for sign in (1.0, -1.0):
        x0, x1 = sign * 0.75 * tiny, sign * 1.5 * tiny
        f_rs, f_bs = bridge.rotamer_spheres(
            _float_tensor([[x0, 0, 0], [x0, 1, 0], [x1, 0, 0], [x1, 1, 0]]),
            [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms],
        )
        for bs_in, rs_in in (
            (f_bs, f_rs),
            (f_bs[..., :4].contiguous(), f_rs),
            (f_bs, f_rs[:, :4].contiguous()),
            (f_bs[..., :4].contiguous(), f_rs[:, :4].contiguous()),
        ):
            ftz_pairs = bridge.rotamer_dispatch_page(
                bs_in,
                [t_first_bt, t_counts, t_starts, rs_in, groups],
                1.125 * tiny,
                1,
                2,
            )
            assert _pair_list(ftz_pairs) == [(0, 1)]

    # NaN coordinate in rotamer 1 must not drop valid rotamer 0 or crash.
    nan_coords = coords.clone()
    nan_coords[2, 0] = float("nan")
    _, nan_bs, nan_args = _build_two_block(nan_coords, (1, 2))
    assert (0, 0) in _pair_list(
        bridge.rotamer_dispatch_page(nan_bs, nan_args, 3.0, 0, 3)
    )


@pytest.mark.parametrize("xmax", [8.0, -8.0])
def test_custom_hbond_cutoff_matches_pose_rotamer_and_export(
    xmax, default_database, torch_device
):
    zero_coeffs = {f"c_{k}": 0.0 for k in range(1, 11)}
    new_polys = tuple(
        (
            attr.evolve(
                p,
                xmin=-20.0,
                xmax=xmax,
                min_val=-10.0,
                max_val=-10.0,
                c_0=-10.0,
                **zero_coeffs,
            )
            if p.dimension == "hbgd_AHdist"
            else p
        )
        for p in default_database.scoring.hbond.polynomial_parameters
    )
    hb_db = attr.evolve(default_database.scoring.hbond, polynomial_parameters=new_polys)
    custom_db = attr.evolve(
        default_database, scoring=attr.evolve(default_database.scoring, hbond=hb_db)
    )
    pose = pose_stack_from_file(
        data_path("pdb", "1ubq.pdb"),
        device=torch_device,
        residue_end=15,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose64, rotamers, term = _current_rotamers(
        attr.evolve(pose, coords=pose.coords.double()), custom_db
    )
    rotamers = attr.evolve(rotamers, coords=rotamers.coords.double())
    direct_pose = float(
        term.render_whole_pose_scoring_module(pose64)(pose64.coords).sum()
    )
    sfn = ScoreFunction(custom_db, device=torch_device)
    sfn.set_weight(ScoreType.hbond, 1.0)
    wp = sfn.render_whole_pose_scoring_module(pose64)
    wp_score = float(wp(pose64.coords).sum())
    rs = sfn.render_rotamer_scoring_module(pose64, rotamers)
    rot_score = float(rs(rotamers.coords).coalesce().values().sum())

    params = ScoringTensorParameters()
    exported_wp = _export_scorer(wp, pose64.coords.shape, params)
    exported_rs = _export_scorer(rs, rotamers.coords.shape, params)
    bound_params = params.to(torch_device)

    def _bind(exported, legacy=False):
        if legacy:
            exported = {
                **exported,
                "terms": [{**t, "cutoff": 5.5} for t in exported["terms"]],
            }
        rebound, _, _ = _bind_scorer(exported, bound_params, dtype=torch.float64)
        return rebound

    scores = [
        wp_score,
        rot_score,
        float(_bind(exported_wp)(pose64.coords).sum()),
        float(_bind(exported_rs)(rotamers.coords).coalesce().values().sum()),
        float(_bind(exported_wp, legacy=True)(pose64.coords).sum()),
    ]
    legacy_rot_table = _bind(exported_rs, legacy=True)(rotamers.coords).coalesce()
    assert (11, 14) in set(_pair_list(legacy_rot_table.indices()))
    scores.append(float(legacy_rot_table.values().sum()))
    for val in scores:
        assert val == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_hbond_inference_mode_and_zero_cuda_sync(
    dtype, default_database, torch_device
):
    pose = pose_stack_from_file(data_path("pdb/1ubq.pdb"), device=torch_device)
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.hbond, 1.0)
    score.pre_work_initialization(pose)
    term = next(iter(score.all_terms()))
    module = term.render_whole_pose_scoring_module(pose)
    coords = pose.coords.to(dtype)
    expected = module(coords)
    common = (coords.reshape(-1, 3), *module.common_parameters)
    call, nb = term.get_pose_score_term_function(), module._empty_block_neighbors
    pose_args = (pose, pose.packed_block_types.hbpbt_params)
    attr_args = term.get_score_term_attributes(pose)

    with torch.inference_mode():
        inf_attrs = term.get_score_term_attributes(pose)
        for attrs in (pose_args, attr_args, inf_attrs):
            scores, _ = call(*common, *attrs, False, nb)
            torch.testing.assert_close(scores, expected)
        # In-place cutoff edit inside inference_mode invalidates the reach cache.
        assert _hbond_reach_for_table(inf_attrs[20]) == pytest.approx(5.5)
        inf_attrs[20][0, 5] = 8.0
        assert _hbond_reach_for_table(inf_attrs[20]) == pytest.approx(8.0)
        raw_inf_glob = inf_attrs[20].clone()
        assert raw_inf_glob.is_inference()
        assert _hbond_reach_for_table(raw_inf_glob) == pytest.approx(8.0)
        raw_inf_glob[0, 5] = 9.5
        assert _hbond_reach_for_table(raw_inf_glob) == pytest.approx(9.5)

    if torch_device.type == "cuda":
        for ctx in (torch.no_grad, torch.inference_mode):
            with ctx():
                warm_attrs = term.get_score_term_attributes(pose)
                for attrs in (pose_args, warm_attrs):
                    call(*common, *attrs, False, nb)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    for attrs in (pose_args, warm_attrs):
                        for _ in range(5):
                            call(*common, *attrs, False, nb)
                finally:
                    torch.cuda.set_sync_debug_mode("default")


def _set_sphere_rows(rot_spheres, idxs, center, radius, aabb=None):
    c_t = torch.tensor(center, dtype=torch.float32)
    for idx in idxs:
        rot_spheres[idx, 0:3], rot_spheres[idx, 3] = c_t, radius
        if rot_spheres.shape[1] == 10:
            lo, hi = (c_t - radius, c_t + radius) if aabb is None else aabb
            rot_spheres[idx, 4:7], rot_spheres[idx, 7:10] = lo, hi


def _build_boundary_rot_spheres(
    nr1: int,
    nr2: int,
    sphere_cols: int,
    boundary_i: tuple[int, ...],
    boundary_j: tuple[int, ...],
    p1: list[float],
    p2: list[float],
    r1: float,
    r2: float,
    aabb1=(-100.0, 100.0),
    aabb2=(-100.0, 100.0),
) -> torch.Tensor:
    rot_spheres = torch.zeros((nr1 + nr2, sphere_cols), dtype=torch.float32)
    rot_spheres[:, 0], rot_spheres[:, 3] = 1000.0, 0.5
    if sphere_cols == 10:
        rot_spheres[:, 4:7] = rot_spheres[:, 0:3] - 0.5
        rot_spheres[:, 7:10] = rot_spheres[:, 0:3] + 0.5
    # Unconditional hit pair (0, nr1) ensures fill always runs.
    _set_sphere_rows(rot_spheres, (0, nr1), [-1000.0, 0.0, 0.0], 1.0)
    _set_sphere_rows(rot_spheres, boundary_i, p1, r1, aabb1)
    _set_sphere_rows(rot_spheres, [nr1 + j for j in boundary_j], p2, r2, aabb2)
    return rot_spheres


@pytest.mark.parametrize("nr2", [4, 32, 33, 40])
@pytest.mark.parametrize("sphere_cols", [4, 10])
def test_rotamer_dispatch_page_count_fill_boundary_consistency(
    torch_device, nr2, sphere_cols
):
    # Regression test for 1-ULP FMA-contraction divergence between count and fill.
    bridge, nr1, reach = _load_bridge(), 3, 6.0
    boundary_i, boundary_j = (1, 2), (1, 2, nr2 - 1)
    s1_xyz = (3.8424301147460938, -7.416165351867676, -23.752689361572266)
    s2_xyz = (10.334053039550781, 4.027215480804443, -18.333492279052734)
    s1_rad, s2_rad = 4.445690631866455, 3.7831478118896484
    aabb_gap = (2.5760629177093506, 1.9307255744934082, 5.06322717666626)

    def _expected_pairs(include_boundary: bool) -> torch.Tensor:
        pairs = [(0, nr1)]
        if include_boundary:
            pairs.extend((i, nr1 + j) for i in boundary_i for j in boundary_j)
        return _int32_tensor(
            [[0] * len(pairs), [p[0] for p in pairs], [p[1] for p in pairs]]
        )

    meta_cpu = [
        _int32_tensor(v) for v in ([[0, 0]], [[nr1, nr2]], [[0, nr1]], [[-1, -1]])
    ]
    meta_dev = [t.to(torch_device) for t in meta_cpu]

    def _run_case(rot_cpu, block_cpu, expected_cpu):
        cpu_pairs = bridge.rotamer_dispatch_page(
            block_cpu, [*meta_cpu[:3], rot_cpu, meta_cpu[3]], reach, 1, 2
        )
        dev_pairs = bridge.rotamer_dispatch_page(
            block_cpu.to(torch_device),
            [*meta_dev[:3], rot_cpu.to(torch_device), meta_dev[3]],
            reach,
            1,
            2,
        )
        torch.testing.assert_close(cpu_pairs, expected_cpu, rtol=0, atol=0)
        torch.testing.assert_close(dev_pairs.cpu(), expected_cpu, rtol=0, atol=0)

    block_spheres = torch.zeros((1, 2, sphere_cols), dtype=torch.float32)
    block_spheres[0, :, 3] = 5000.0
    if sphere_cols == 10:
        block_spheres[0, :, 4:7], block_spheres[0, :, 7:10] = -5000.0, 5000.0

    for perm, sphere_hit in (((0, 1, 2), False), ((1, 0, 2), False), ((2, 1, 0), True)):
        p1, p2 = [s1_xyz[k] for k in perm], [s2_xyz[k] for k in perm]
        rot = _build_boundary_rot_spheres(
            nr1, nr2, sphere_cols, boundary_i, boundary_j, p1, p2, s1_rad, s2_rad
        )
        _run_case(rot, block_spheres, _expected_pairs(sphere_hit))
        if sphere_cols == 10:
            gap = [aabb_gap[k] for k in perm]
            gap_t = torch.tensor(gap, dtype=torch.float32)
            aabb_rot = _build_boundary_rot_spheres(
                nr1,
                nr2,
                10,
                boundary_i,
                boundary_j,
                [0.0, 0.0, 0.0],
                gap,
                20.0,
                20.0,
                (-1.0, 0.0),
                (gap_t, gap_t + 1.0),
            )
            _run_case(aabb_rot, block_spheres, _expected_pairs(True))


def _bruteforce_block_neighbors(coords, types, radii, reach, movable=None):
    n_poses, n_blocks = types.shape
    left, right = torch.triu_indices(n_blocks, n_blocks)
    d2 = (coords[:, left] - coords[:, right]).square().sum(-1)
    thr = radii[:, left] + radii[:, right] + reach
    valid = (types[:, left] >= 0) & (types[:, right] >= 0) & ~(d2 >= thr * thr)
    if movable is not None and movable.numel() > 0:
        valid &= (movable[:, left] != 0) | (movable[:, right] != 0)
    return torch.arange(valid.numel(), dtype=torch.int32)[valid.reshape(-1)]


def _nb_args(types, movable=None):
    np_, nb_ = types.shape
    nr = np_ * nb_
    return [
        torch.arange(nr, dtype=torch.int32),
        types,
        torch.arange(nb_, dtype=torch.int32).repeat(np_),
        torch.arange(np_, dtype=torch.int32).repeat_interleave(nb_),
        types.reshape(-1).contiguous(),
        torch.ones(1, dtype=torch.int32),
        torch.empty((0, 0), dtype=torch.int32) if movable is None else movable,
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "mode", ["dense", "sparse_hash", "outlier", "frozen", "nan_inf", "empty"]
)
def test_cpu_batched_compact_neighbors_allocation_and_edge_cases(dtype, mode):
    bridge = _load_bridge()
    if mode == "empty":
        for shape in ((0, 0), (2, 0), (100_000, 0), (2, 60)):
            types = torch.full(shape, -1, dtype=torch.int32)
            (nb,) = bridge.build_compact_block_neighbors(
                torch.zeros((types.numel(), 3), dtype=dtype), _nb_args(types), 6.0
            )
            assert nb.tolist() == [0]
        return

    n_poses, n_blocks = (2, 240) if mode in ("sparse_hash", "outlier") else (4, 96)
    idx = torch.arange(n_blocks)
    if mode == "sparse_hash":
        one = torch.stack((idx * 80.0, (idx % 37) * 80.0, (idx // 37) * 80.0), dim=-1)
        one[10] = one[9] + torch.tensor([2.0, 0.0, 0.0])
    elif mode == "outlier":
        one = torch.stack(
            (idx * 20.0, torch.zeros_like(idx), torch.zeros_like(idx)), -1
        )
        one[10] = one[9] + torch.tensor([2.0, 0.0, 0.0])
    else:
        one = torch.stack(
            (2.5 * (idx % 11), 2.5 * ((idx // 11) % 5), 2.5 * (idx // 55)), dim=-1
        )
    coords = one.to(dtype).unsqueeze(0).repeat(n_poses, 1, 1)
    coords += torch.arange(n_poses, dtype=dtype)[:, None, None] * 0.25
    if mode == "outlier":
        coords[0, -1, 0] = 1e15
        coords[1, -1] = torch.tensor([0.0, 1e15, 0.0], dtype=dtype)
    types = torch.zeros((n_poses, n_blocks), dtype=torch.int32)
    types[:, ::19] = -1
    if mode == "nan_inf":
        coords[0, 5, 0], coords[1, 7, 1], coords[2, 9, 2] = (
            float("nan"),
            float("inf"),
            float("-inf"),
        )
    movable = (
        None
        if mode != "frozen"
        else ((idx[None, :] + torch.arange(n_poses)[:, None]) % 5 == 0).to(torch.int32)
    )
    expected = _bruteforce_block_neighbors(
        coords, types, torch.zeros_like(coords[..., 0]), 6.0, movable
    )
    (nb,) = bridge.build_compact_block_neighbors(
        coords.reshape(-1, 3), _nb_args(types, movable), 6.0
    )
    assert nb.numel() == expected.numel() + 1 and int(nb[0]) == expected.numel()
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


def test_compact_neighbors_rejects_bad_metadata_shapes():
    bridge = _load_bridge()
    z23 = torch.zeros((2, 3))
    ok = _nb_args(torch.zeros((1, 2), dtype=torch.int32))
    big = _nb_args(torch.zeros((1, 300), dtype=torch.int32))
    big[2] = torch.zeros((300,), dtype=torch.int32)
    big[2][-1] = 300
    for msg, xyz, args in (
        ("rot_coords must have shape", torch.zeros((2, 4)), ok),
        ("movable_blocks must have shape", z23, [*ok[:-1], torch.ones((1, 1)).int()]),
        ("rotamer metadata shapes must match", z23, [ok[0], ok[1], ok[2][:1], *ok[3:]]),
        ("rotamer metadata shapes must match", z23, [torch.tensor(0).int(), *ok[1:]]),
    ):
        with pytest.raises(RuntimeError, match=msg):
            bridge.build_compact_block_neighbors(xyz, args, 6.0)
    # The stable Torch dispatcher can surface std::invalid_argument as RuntimeError.
    invalid_argument = (ValueError, RuntimeError)
    for xyz, args in (
        (z23, [ok[0], ok[1], _int32_tensor([0, 2]), *ok[3:]]),
        (torch.zeros((300, 3)), big),
    ):
        with pytest.raises(invalid_argument, match="destination index out of range"):
            bridge.build_compact_block_neighbors(xyz, args, 6.0)
    for msg, xyz, args in (
        ("rotamer coordinate offset out of range", z23[:1], ok),
        (
            "block_type_ind_for_rot out of range",
            z23,
            [*ok[:4], _int32_tensor([0, 1]), *ok[5:]],
        ),
        (
            "block_type_ind_for_rot out of range",
            torch.tensor([[2.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
            [*ok[:4], _int32_tensor([0, -2]), *ok[5:]],
        ),
        (
            "block n_atoms must be non-negative",
            z23,
            [*ok[:5], _int32_tensor([-1]), ok[6]],
        ),
    ):
        with pytest.raises(invalid_argument, match=msg):
            bridge.build_compact_block_neighbors(xyz, args, 6.0)
    (pad_nb,) = bridge.build_compact_block_neighbors(
        torch.tensor([[2.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
        _nb_args(_int32_tensor([[0, -1]])),
        6.0,
    )
    assert pad_nb.tolist() == [1, 0]


def test_compact_neighbors_rejects_invalid_buffer_header_and_ids(default_database):
    from tmol import PoseStackBuilder

    cpu = torch.device("cpu")
    one = pose_stack_from_file(
        data_path("pdb", "1ubq.pdb"),
        device=cpu,
        residue_end=1,
        optimize_hydrogens=False,
    )
    pose = PoseStackBuilder.from_poses([one, one], device=cpu)
    sf = ScoreFunction(default_database, device=cpu)
    sf.set_weight(ScoreType.fa_ljatr, 1.0)
    sf.pre_work_initialization(pose)
    term = next(iter(sf.all_terms()))
    mod = term.render_whole_pose_scoring_module(pose)
    common = (pose.coords.reshape(-1, 3), *mod.common_parameters)
    attrs = term.get_score_term_attributes(pose)
    call = term.get_pose_score_term_function()
    for vals, msg in (
        ([1], "exceeds buffer capacity"),
        ([-1], "exceeds buffer capacity"),
        ([2, 0, 2], "candidate index out of range"),
        ([1, -1], "candidate index out of range"),
    ):
        with pytest.raises(RuntimeError, match=msg):
            call(*common, *attrs, False, _int32_tensor(vals))
    assert torch.all(call(*common, *attrs, False, _int32_tensor([0]))[0] == 0)
    asc, _ = call(*common, *attrs, False, _int32_tensor([2, 0, 1]))
    rev, _ = call(*common, *attrs, False, _int32_tensor([2, 1, 0]))
    torch.testing.assert_close(rev, asc, rtol=0, atol=0)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "periodic_stride,unused_shift", [(2, 0.0), (32, 0.0), (32, 1e18)]
)
def test_cpu_compact_neighbors_two_row_outlier_sweep_axis(
    axis, periodic_stride, unused_shift
):
    bridge = _load_bridge()
    n_blocks = 8032 if periodic_stride == 32 else 8000
    idx = torch.arange(n_blocks, dtype=torch.float32)
    coords = torch.zeros((n_blocks, 3), dtype=torch.float32)
    if periodic_stride == 32:
        on_sub = (idx % 32) == 0
        coords[:, axis] = torch.where(on_sub, 0.0, 20.0 * idx)
        coords[:, (axis + 1) % 3] = torch.where(on_sub, 20.0 * idx, 0.0)
        coords[:, (axis + 2) % 3] = unused_shift
    else:
        coords[:, axis] = 20.0 * idx
        coords[:, (axis + 1) % 3] = 1_000_000.0 * (idx % 2)
    coords[-1, axis] = 1e15
    types = torch.zeros((1, n_blocks), dtype=torch.int32)
    (nb,) = bridge.build_compact_block_neighbors(coords, _nb_args(types), 6.0)
    b = torch.arange(n_blocks, dtype=torch.int64)
    expected = (b * (2 * n_blocks + 1 - b) // 2).to(torch.int32)
    assert int(nb[0]) == n_blocks
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_compact_neighbors_negative_and_nan_reach_parity(dtype):
    bridge = _load_bridge()
    n_blocks = 151
    n_pairs = n_blocks * (n_blocks + 1) // 2
    coords = torch.zeros((n_blocks, 3), dtype=dtype)
    types = torch.zeros((1, n_blocks), dtype=torch.int32)
    args = _nb_args(types)
    (nb_neg,) = bridge.build_compact_block_neighbors(coords, args, -2.0)
    b = torch.arange(n_blocks, dtype=torch.int64)
    self_ids = (b * (2 * n_blocks + 1 - b) // 2).to(torch.int32)
    assert int(nb_neg[0]) == n_blocks
    torch.testing.assert_close(nb_neg[1:], self_ids, rtol=0, atol=0)

    nan_coords = coords.clone()
    nan_coords[0, 0] = float("nan")
    (nb_neg_nan,) = bridge.build_compact_block_neighbors(nan_coords, args, -2.0)
    assert int(nb_neg_nan[0]) == n_pairs
    torch.testing.assert_close(
        nb_neg_nan[1:], torch.arange(n_pairs, dtype=torch.int32), rtol=0, atol=0
    )

    (nb_two,) = bridge.build_compact_block_neighbors(
        torch.zeros((2, 3), dtype=dtype),
        _nb_args(torch.zeros((1, 2), dtype=torch.int32)),
        -2.0,
    )
    assert nb_two.tolist() == [3, 0, 1, 2]

    (nb_two_poses,) = bridge.build_compact_block_neighbors(
        torch.zeros((2 * n_blocks, 3), dtype=dtype),
        _nb_args(torch.zeros((2, n_blocks), dtype=torch.int32)),
        -2.0,
    )
    assert int(nb_two_poses[0]) == 2 * n_pairs
    torch.testing.assert_close(
        nb_two_poses[1:], torch.arange(2 * n_pairs, dtype=torch.int32), rtol=0, atol=0
    )

    (nb_zero,) = bridge.build_compact_block_neighbors(coords, args, 0.0)
    assert nb_zero.tolist() == [0]

    (nb_nan,) = bridge.build_compact_block_neighbors(coords, args, float("nan"))
    assert int(nb_nan[0]) == n_pairs
    torch.testing.assert_close(
        nb_nan[1:], torch.arange(n_pairs, dtype=torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize("huge_pos", [0, 4096, 8191])
def test_cpu_compact_neighbors_huge_radius_outlier_parity(huge_pos):
    bridge = _load_bridge()
    n_blocks = 8192
    # Two atoms per block so block `huge_pos` gets radius 2000 while all others get 0.
    coords = torch.zeros((2 * n_blocks, 3), dtype=torch.float32)
    xs = 20.0 * torch.arange(n_blocks, dtype=torch.float32)
    coords[0::2, 0] = xs
    coords[1::2, 0] = xs
    coords[2 * huge_pos, 0] = xs[huge_pos] - 2000.0
    coords[2 * huge_pos + 1, 0] = xs[huge_pos] + 2000.0
    types = torch.zeros((1, n_blocks), dtype=torch.int32)
    off = 2 * torch.arange(n_blocks, dtype=torch.int32)
    bi = torch.arange(n_blocks, dtype=torch.int32)
    pi = torch.zeros(n_blocks, dtype=torch.int32)
    bt = torch.zeros(n_blocks, dtype=torch.int32)
    na = torch.tensor([2], dtype=torch.int32)
    mov = torch.empty((0, 0), dtype=torch.int32)
    (nb,) = bridge.build_compact_block_neighbors(
        coords, (off, types, bi, pi, bt, na, mov), 6.0
    )
    b = torch.arange(n_blocks, dtype=torch.int64)
    self_ids = b * (2 * n_blocks + 1 - b) // 2
    lo_b = max(0, huge_pos - 100)
    hi_b = min(n_blocks - 1, huge_pos + 100)
    cross = []
    for k in range(lo_b, hi_b + 1):
        if k == huge_pos:
            continue
        i, j = (k, huge_pos) if k < huge_pos else (huge_pos, k)
        cross.append(i * (2 * n_blocks + 1 - i) // 2 + (j - i))
    expected = torch.sort(
        torch.cat([self_ids, torch.tensor(cross, dtype=torch.int64)])
    ).values.to(torch.int32)
    assert int(nb[0]) == expected.numel()
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


def test_cpu_compact_neighbors_many_single_block_poses():
    bridge = _load_bridge()
    n_poses = 100_000
    coords = torch.zeros((n_poses, 3), dtype=torch.float32)
    coords[7, 0] = float("nan")
    types = torch.zeros((n_poses, 1), dtype=torch.int32)
    types[3, 0] = -1
    movable = torch.ones((n_poses, 1), dtype=torch.int32)
    movable[5, 0] = 0
    (nb,) = bridge.build_compact_block_neighbors(
        coords, _nb_args(types, movable=movable), 6.0
    )
    expected = torch.arange(n_poses, dtype=torch.int32)
    expected = expected[(expected != 3) & (expected != 5)]
    assert int(nb[0]) == expected.numel()
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


def test_cpu_compact_neighbors_dense_overflow_twopass_parity():
    bridge = _load_bridge()
    gen = torch.Generator().manual_seed(0)
    coords = torch.rand((2, 360, 3), dtype=torch.float32, generator=gen) * 12.0
    types = torch.zeros((2, 360), dtype=torch.int32)
    expected = _bruteforce_block_neighbors(
        coords, types, torch.zeros((2, 360), dtype=torch.float32), 6.0
    )
    assert expected.numel() > 2 * 16384
    (nb,) = bridge.build_compact_block_neighbors(
        coords.reshape(-1, 3), _nb_args(types), 6.0
    )
    assert int(nb[0]) == expected.numel()
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


def test_negative_reach_fp32_span_tie_matches_base_sweep():
    """FP32 tie between X and Y spans selects X on the >=150-block base sweep."""
    bridge = _load_bridge()
    coords = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    for x in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        for y in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            for z in (0.0, 2.0, 4.0, 6.0, 8.0):
                if len(coords) == 149:
                    break
                if (x <= 2.0 and y == 0.0 and z == 0.0) or (
                    (x - 10.0) ** 2 + y**2 + z**2 < 9.0
                ):
                    continue
                coords.append([x, y, z])
    assert len(coords) == 149
    # Block 149 has center (10, -1e-7, 0) and radius 5; FP32 span_y == span_x == 10.
    coords.extend([[5.0, -1e-7, 0.0], [15.0, -1e-7, 0.0]])
    rot_coords = torch.tensor(coords, dtype=torch.float32)
    offsets = torch.arange(150, dtype=torch.int32)
    block_ind = torch.arange(150, dtype=torch.int32)
    pose_ind = torch.zeros(150, dtype=torch.int32)
    block_type = torch.zeros(150, dtype=torch.int32)
    block_type[149] = 1
    n_atoms = torch.tensor([1, 2], dtype=torch.int32)
    empty_mov = torch.empty((0, 0), dtype=torch.int32)
    (nb,) = bridge.build_compact_block_neighbors(
        rot_coords,
        [
            offsets,
            block_type.unsqueeze(0),
            block_ind,
            pose_ind,
            block_type,
            n_atoms,
            empty_mov,
        ],
        -2.0,
    )
    assert int(nb[0]) == 151
    assert nb[1:4].tolist() == [0, 1, 150]
    self_ids = [b * (301 - b) // 2 for b in range(150)]
    expected = torch.tensor(sorted([1, *self_ids]), dtype=torch.int32)
    torch.testing.assert_close(nb[1:], expected, rtol=0, atol=0)


def test_compute_pose_block_neighbors_strided_output_view(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires a host C++ compiler")
    root = Path(tmol.__file__).resolve().parents[1]
    src = tmp_path / "strided_nb.cpp"
    exe = tmp_path / "strided_nb"
    src.write_text("""
#include <array>
#include <cassert>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <tmol/backends/metal/score/common/mps_entry.hh>
#include <tmol/kernels/registry.hh>
struct FakeNb {
  int64_t sz;
  int32_t cnt;
  int64_t size(int) const { return sz; }
  int32_t operator[](int64_t i) const { return i == 0 ? cnt : int32_t(i); }
};
static void mps_cand(FakeNb const& nb, uint32_t cta, int& out) {
  out = -1;
  TMOL_MPS_BLOCK_NEIGHBOR_CANDIDATE(cand, nb, cta);
  out = cand;
}
int main() {
  using namespace tmol;
  using namespace tmol::kernels;
  using namespace tmol::score::common::sphere_overlap;
  using V3 = tmol::portable::Vec<float, 3>;
  ContextManager ctx;
  std::array<int32_t, 8> buf{77, 99, 77, 99, 77, 99, 77, 99};
  int64_t sz[1] = {4}, st[1] = {2};
  TView<int32_t, 1, Device::CPU> nb(buf.data(), sz, st);
  TView<V3, 1, Device::CPU> xyz;
  TView<int32_t, 1, Device::CPU> empty1;
  TView<int32_t, 2, Device::CPU> empty2;
  TView<float, 3, Device::CPU> empty3;
  compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
      ctx, xyz, empty1, empty1, empty1, empty1, empty1, empty2, empty3, nb,
      6.0f);
  std::array<int32_t, 8> exp_empty{0, 99, -1, 99, -1, 99, -1, 99};
  assert(buf == exp_empty);

  int32_t big_slot = 77;
  int64_t big_sz[1] = {int64_t(1) << 32}, big_st[1] = {1};
  check_writable_neighbor_view(
      TView<int32_t, 1, Device::CPU>(&big_slot, big_sz, big_st));
  assert(big_slot == 77);

  buf = {77, 99, 77, 99, 77, 99, 77, 99};
  V3 pts[2] = {{0.f, 0.f, 0.f}, {50.f, 0.f, 0.f}};
  int32_t off[2] = {0, 1}, bi[2] = {0, 1}, pi[2] = {0, 0}, bt[2] = {0, 0};
  int32_t na[1] = {1};
  float sph[8] = {};
  compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
      ctx,
      contiguous_view<V3, 1, Device::CPU>(pts, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(off, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(bi, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(pi, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(bt, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(na, {1}),
      contiguous_view<int32_t, 2, Device::CPU>(bt, {1, 2}),
      contiguous_view<float, 3, Device::CPU>(sph, {1, 2, 4}),
      nb,
      6.0f);
  std::array<int32_t, 8> exp_hits{2, 99, 0, 99, 2, 99, -1, 99};
  assert(buf == exp_hits);

  // Zero-capacity output view leaves sentinel untouched and throws runtime_error,
  // including when block_ind_for_rot is empty.
  int32_t sent = 77;
  int64_t zsz[1] = {0}, zst[1] = {1};
  bool threw_cap = false, threw_empty_cap = false;
  try {
    compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
        ctx, xyz, empty1, empty1, empty1, empty1, empty1, empty2, empty3,
        TView<int32_t, 1, Device::CPU>(&sent, zsz, zst), 6.0f);
  } catch (std::runtime_error const&) {
    threw_empty_cap = true;
  }
  assert(threw_empty_cap && sent == 77);
  try {
    compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
        ctx,
        contiguous_view<V3, 1, Device::CPU>(pts, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(off, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(bi, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(pi, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(bt, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(na, {1}),
        contiguous_view<int32_t, 2, Device::CPU>(bt, {1, 2}),
        contiguous_view<float, 3, Device::CPU>(sph, {1, 2, 4}),
        TView<int32_t, 1, Device::CPU>(&sent, zsz, zst),
        6.0f);
  } catch (std::runtime_error const&) {
    threw_cap = true;
  }
  assert(threw_cap && sent == 77);

  // Zero-stride multi-element view throws invalid_argument; negative stride works.
  int64_t bsz[1] = {4}, bst[1] = {0};
  bool threw_st0 = false;
  try {
    compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
        ctx,
        contiguous_view<V3, 1, Device::CPU>(pts, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(off, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(bi, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(pi, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(bt, {2}),
        contiguous_view<int32_t, 1, Device::CPU>(na, {1}),
        contiguous_view<int32_t, 2, Device::CPU>(bt, {1, 2}),
        contiguous_view<float, 3, Device::CPU>(sph, {1, 2, 4}),
        TView<int32_t, 1, Device::CPU>(&sent, bsz, bst),
        6.0f);
  } catch (std::invalid_argument const&) {
    threw_st0 = true;
  }
  assert(threw_st0 && sent == 77);

  std::array<int32_t, 10> rbuf{-9, -9, -9, -9, -9, -9, -9, -9, -9, -9};
  int64_t rsz[1] = {4}, rst[1] = {-2};
  compute_pose_block_neighbors<KernelOps, Device::CPU, float>(
      ctx,
      contiguous_view<V3, 1, Device::CPU>(pts, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(off, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(bi, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(pi, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(bt, {2}),
      contiguous_view<int32_t, 1, Device::CPU>(na, {1}),
      contiguous_view<int32_t, 2, Device::CPU>(bt, {1, 2}),
      contiguous_view<float, 3, Device::CPU>(sph, {1, 2, 4}),
      TView<int32_t, 1, Device::CPU>(rbuf.data() + 8, rsz, rst),
      6.0f);
  assert(rbuf[8] == 2 && rbuf[6] == 0 && rbuf[4] == 2 && rbuf[2] == -1);
  assert(rbuf[9] == -9 && rbuf[7] == -9 && rbuf[5] == -9 && rbuf[3] == -9 && rbuf[1] == -9 && rbuf[0] == -9);

  // Overlapping block_spheres storage falls back to serial writes cleanly.
  constexpr int B = 512;
  std::vector<V3> ac(B);
  std::vector<int32_t> ao(B), ab(B), ap(B, 0), abt(B, 0);
  for (int i = 0; i < B; ++i) {
    ac[i] = {float(i), float(i * 2), float(i * 3)};
    ao[i] = ab[i] = i;
  }
  std::vector<float> alias(515, -1.f), ref(515, -1.f);
  for (int i = 0; i < B; ++i) {
    ref[i] = float(i);
    ref[i + 1] = float(i * 2);
    ref[i + 2] = float(i * 3);
    ref[i + 3] = 0.f;
  }
  int64_t asz[3] = {1, B, 4}, ast[3] = {515, 1, 1};
  launch_block_spheres<KernelOps, Device::CPU, float, int32_t>(
      ctx,
      {contiguous_view<V3, 1, Device::CPU>(ac.data(), {B}),
       contiguous_view<int32_t, 1, Device::CPU>(ao.data(), {B}),
       contiguous_view<int32_t, 1, Device::CPU>(ab.data(), {B}),
       contiguous_view<int32_t, 1, Device::CPU>(ap.data(), {B}),
       contiguous_view<int32_t, 1, Device::CPU>(abt.data(), {B}),
       contiguous_view<int32_t, 1, Device::CPU>(na, {1}),
       TView<float, 3, Device::CPU>(alias.data(), asz, ast)});
  assert(alias == ref);

  // Huge broadcast block_spheres [2^32, 2^32, 4] and INT_MAX coord_offset + i
  // must not trigger signed overflow; bt = -2 must throw; block_pair_is_neighbor
  // matches base d2 < threshold * threshold for negative and NaN reach.
  V3 one_pt{1.f, 2.f, 3.f};
  int64_t huge_csz[1] = {int64_t(INT_MAX) + 2}, huge_cst[1] = {0};
  int64_t huge_ssz[3] = {int64_t(1) << 32, int64_t(1) << 32, 4};
  int64_t huge_sst[3] = {0, 0, 1};
  int32_t h_off[1] = {INT_MAX}, h_zero[1] = {0}, h_na[1] = {2}, h_bad[1] = {-2};
  float h_sph[4] = {};
  launch_block_spheres<KernelOps, Device::CPU, float, int32_t>(
      ctx,
      {TView<V3, 1, Device::CPU>(&one_pt, huge_csz, huge_cst),
       contiguous_view<int32_t, 1, Device::CPU>(h_off, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_na, {1}),
       TView<float, 3, Device::CPU>(h_sph, huge_ssz, huge_sst)});
  assert(h_sph[0] == 1.f && h_sph[1] == 2.f && h_sph[2] == 3.f && h_sph[3] == 0.f);
  // Broadcast view [3, 2^62, 4] strides [0, 0, 1] with pose_ind=2 must not
  // trigger signed int64 multiplication overflow in canonical check.
  int64_t ovf_ssz[3] = {3, int64_t(1) << 62, 4}, ovf_sst[3] = {0, 0, 1};
  int32_t h_p2[1] = {2};
  float ovf_sph[4] = {};
  launch_block_spheres<KernelOps, Device::CPU, float, int32_t>(
      ctx,
      {TView<V3, 1, Device::CPU>(&one_pt, huge_csz, huge_cst),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_p2, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
       contiguous_view<int32_t, 1, Device::CPU>(h_na, {1}),
       TView<float, 3, Device::CPU>(ovf_sph, ovf_ssz, ovf_sst)});
  assert(ovf_sph[0] == 1.f && ovf_sph[1] == 2.f && ovf_sph[2] == 3.f && ovf_sph[3] == 0.f);

  // Empty block dimension (10_000_000, 0) finalizes [0, -1] without per-pose alloc.
  int32_t emp_out[2] = {77, 88};
  int64_t emp_bt_sz[2] = {10000000, 0}, emp_bt_st[2] = {0, 1};
  int64_t emp_sp_sz[3] = {10000000, 0, 4}, emp_sp_st[3] = {0, 4, 1};
  detect_compact_block_neighbors<KernelOps, Device::CPU, float, int32_t>::f(
      ctx,
      TView<int32_t, 2, Device::CPU>(nullptr, emp_bt_sz, emp_bt_st),
      TView<float, 3, Device::CPU>(nullptr, emp_sp_sz, emp_sp_st),
      contiguous_view<int32_t, 1, Device::CPU>(emp_out, {2}),
      empty2,
      6.0f);
  assert(emp_out[0] == 0 && emp_out[1] == -1);

  // Single-block fixed-capacity fast path respects strides, frozen, NaN/Inf, AABB.
  int32_t sb_bt[5] = {0, -1, 0, 0, 0}, sb_mob[5] = {1, 1, 0, 1, 1};
  float sb_sph[5 * 10] = {};
  sb_sph[3 * 10 + 0] = std::numeric_limits<float>::quiet_NaN();
  sb_sph[4 * 10 + 4] = 100.f;  // inverted AABB [100, 0] exceeds reach=6
  std::array<int32_t, 12> sb_buf;
  sb_buf.fill(55);
  int64_t sb_sz[1] = {6}, sb_st[1] = {2};
  detect_compact_block_neighbors<KernelOps, Device::CPU, float, int32_t>::f(
      ctx,
      contiguous_view<int32_t, 2, Device::CPU>(sb_bt, {5, 1}),
      contiguous_view<float, 3, Device::CPU>(sb_sph, {5, 1, 10}),
      TView<int32_t, 1, Device::CPU>(sb_buf.data(), sb_sz, sb_st),
      contiguous_view<int32_t, 2, Device::CPU>(sb_mob, {5, 1}),
      6.0f);
  assert(sb_buf[0] == 2 && sb_buf[2] == 0 && sb_buf[4] == 3);
  assert(sb_buf[6] == -1 && sb_buf[8] == -1 && sb_buf[10] == -1);
  assert(sb_buf[1] == 55 && sb_buf[3] == 55 && sb_buf[5] == 55 && sb_buf[7] == 55);

  bool threw_bt = false;
  try {
    launch_block_spheres<KernelOps, Device::CPU, float, int32_t>(
        ctx,
        {TView<V3, 1, Device::CPU>(&one_pt, huge_csz, huge_cst),
         contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
         contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
         contiguous_view<int32_t, 1, Device::CPU>(h_zero, {1}),
         contiguous_view<int32_t, 1, Device::CPU>(h_bad, {1}),
         contiguous_view<int32_t, 1, Device::CPU>(h_na, {1}),
         TView<float, 3, Device::CPU>(h_sph, huge_ssz, huge_sst)});
  } catch (std::invalid_argument const&) {
    threw_bt = true;
  }
  assert(threw_bt);
  float coinc_sph[8] = {};
  int32_t coinc_bt[2] = {0, 0};
  BlockNeighborListCtxT<TViewBinder<Device::CPU>::template View, float, int32_t>
      neg_ctx{
          contiguous_view<int32_t, 2, Device::CPU>(coinc_bt, {1, 2}),
          contiguous_view<float, 3, Device::CPU>(coinc_sph, {1, 2, 4}),
          empty2, empty1, 2, 3, 3, -2.0f};
  assert((block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 0)));
  assert((block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 1)));
  assert((block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 2)));
  neg_ctx.reach = std::numeric_limits<float>::quiet_NaN();
  assert(!(block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 0)));
  assert(!(block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 1)));
  assert(!(block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 2)));

  // The ten-column Metal plan view can reject overlapping spheres whose
  // bounding boxes are farther apart than the scoring cutoff.
  float boxes[20] = {0, 0, 0, 3, 0, -3, 0, 0, 3, 0,
                     4, 0, 0, 3, 4, -3, 0, 4, 3, 0};
  neg_ctx.block_spheres = contiguous_view<float, 3, Device::CPU>(boxes, {1, 2, 10});
  neg_ctx.reach = 3.0f;
  assert(!(block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 1)));
  neg_ctx.reach = 4.0f;
  assert((block_pair_is_neighbor<Device::CPU, float, int32_t>(neg_ctx, 1)));

  // 32-bit boundary safety in PartitionedNeighborEvaluator and MPS candidate macro.
  int calls = 0, out_cand = 0;
  int32_t dummy[2] = {0, 0};
  auto eval = [&](int cand, int part, int parts) {
    assert(cand == INT_MAX - 1 && part == 0 && parts == 1);
    ++calls;
  };
  PartitionedNeighborEvaluator<int32_t, Device::CPU, decltype(eval)> work{
      contiguous_view<int32_t, 1, Device::CPU>(dummy, {2}), eval, INT_MAX, 16384,
      1, true};
  work(INT_MAX - 1);
  assert(calls == 1);
  FakeNb fnb{int64_t(INT_MAX) + 1, INT_MAX};
  mps_cand(fnb, uint32_t(INT_MAX) - 1u, out_cand);
  assert(out_cand == INT_MAX);
  mps_cand(fnb, uint32_t(INT_MAX), out_cand);
  assert(out_cand == -1);

  // 150 coincident negative-radius spheres (r=-10, reach=6) match base sweep:
  // suffix_r initializes from 0, so j!=i breaks and only 150 self-pairs emit.
  constexpr int Nneg = 150;
  std::vector<int32_t> neg_bt(Nneg, 0), neg_nb(1 + Nneg * (Nneg + 1) / 2, 77);
  std::vector<float> neg_sph(Nneg * 4, 0.f);
  for (int i = 0; i < Nneg; ++i) neg_sph[i * 4 + 3] = -10.f;
  detect_compact_block_neighbors<KernelOps, Device::CPU, float, int32_t>::f(
      ctx,
      contiguous_view<int32_t, 2, Device::CPU>(neg_bt.data(), {1, Nneg}),
      contiguous_view<float, 3, Device::CPU>(neg_sph.data(), {1, Nneg, 4}),
      contiguous_view<int32_t, 1, Device::CPU>(
          neg_nb.data(), {int64_t(neg_nb.size())}),
      empty2,
      6.0f);
  assert(neg_nb[0] == Nneg);
  for (int i = 0; i < Nneg; ++i)
    assert(neg_nb[i + 1] == i * (2 * Nneg + 1 - i) / 2);
  for (size_t k = Nneg + 1; k < neg_nb.size(); ++k) assert(neg_nb[k] == -1);
  return 0;
}
""".lstrip())
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{root}",
            f"-I{root / 'tmol/extern'}",
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
