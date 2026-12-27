import pytest
import torch
from tmol._load_ext import _load_bridge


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
    offsets = torch.arange(n_poses * n_blocks, dtype=torch.int32)
    block_ids = torch.arange(n_blocks, dtype=torch.int32).repeat(n_poses)
    pose_ids = torch.arange(n_poses, dtype=torch.int32).repeat_interleave(n_blocks)
    rotamer_types = torch.zeros(n_poses * n_blocks, dtype=torch.int32)
    atom_counts = torch.ones(1, dtype=torch.int32)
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
                [
                    offsets,
                    types,
                    block_ids,
                    pose_ids,
                    rotamer_types,
                    atom_counts,
                    torch.empty((0, 0), dtype=torch.int32),
                ],
                6.0,
            )
            assert int(neighbors[0]) == expected.numel()
            torch.testing.assert_close(
                neighbors[1 : expected.numel() + 1], expected, rtol=0, atol=0
            )
    finally:
        torch.set_num_threads(original_threads)


def test_compact_neighbors_use_block_mapping_and_radii(torch_device):
    # Block centers are 0, 4, 9 and radii are 1. With reach 3, only (0, 1)
    # overlaps off the diagonal. The distance for (1, 2) is exactly the cutoff.
    def indices(values):
        return torch.tensor(values, dtype=torch.int32, device=torch_device)

    coords = torch.zeros((6, 3), device=torch_device)
    coords[:, 0] = coords.new_tensor([8, 10, -1, 1, 3, 5])
    (neighbors,) = _load_bridge().build_compact_block_neighbors(
        coords,
        [
            indices([0, 2, 4]),
            indices([[0, 0, 0]]),
            indices([2, 0, 1]),
            indices([0, 0, 0]),
            indices([0, 0, 0]),
            indices([2]),
            indices([[1, 1, 1]]),
        ],
        3.0,
    )
    count, *candidates = neighbors.cpu().tolist()
    assert sorted(candidates[:count]) == [0, 1, 3, 5]


def test_neighbor_ops_reject_missing_inputs():
    bridge = _load_bridge()
    coords = torch.empty((0, 3))
    with pytest.raises(RuntimeError, match="rotamer_spheres expects"):
        bridge.rotamer_spheres(coords, [])
    with pytest.raises(RuntimeError, match="rotamer_dispatch_page expects"):
        bridge.rotamer_dispatch_page(coords, [], 6.0, 0, 0)
    with pytest.raises(RuntimeError, match="ljlk_elec_weighted_rotamer_scores expects"):
        bridge.ljlk_elec_weighted_rotamer_scores(
            coords, [], 6.0, torch.ones(4), coords, coords
        )
    with pytest.raises(RuntimeError, match="hydrogen-bond base inputs"):
        bridge.hbond_base_indices(0, [])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotamer_spheres_aabb_pruning_and_edge_cases(torch_device, dtype):
    bridge = _load_bridge()
    # Block 0 rot 0: [-5, 0, 0] and [5, 0, 0] -> sphere center (0, 0, 0) r=5, AABB x=[-5, 5], y=[0, 0].
    # Block 1 rot 1: [9, 4, 0] and [9, 14, 0] -> sphere center (9, 9, 0) r=5, dist=12.73 < 13 (spheres overlap),
    #   AABB x=[9, 9], y=[4, 14] -> gap to rot 0 is (4, 4, 0) -> dist 5.66 > 3.0 (AABB prunes).
    # Block 1 rot 2: [7, 1, 0] and [7, 11, 0] -> AABB gap to rot 0 is (2, 1, 0) -> dist 2.24 < 3.0 (kept).
    coords = torch.tensor(
        [
            [-5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [9.0, 4.0, 0.0],
            [9.0, 14.0, 0.0],
            [7.0, 1.0, 0.0],
            [7.0, 11.0, 0.0],
        ],
        dtype=dtype,
        device=torch_device,
    )

    def i32(vals):
        return torch.tensor(vals, dtype=torch.int32, device=torch_device)

    offsets = i32([0, 2, 4])
    first_bt = i32([[0, 0]])
    rot_bt = i32([0, 0, 0])
    counts = i32([[1, 2]])
    starts = i32([[0, 1]])
    n_atoms = i32([2])
    groups = i32([[-1, -1]])

    rot_spheres, block_spheres = bridge.rotamer_spheres(
        coords, [offsets, first_bt, rot_bt, counts, starts, n_atoms]
    )
    assert rot_spheres.shape == (3, 10)
    assert block_spheres.shape == (1, 2, 10)

    pairs = bridge.rotamer_dispatch_page(
        block_spheres, [first_bt, counts, starts, rot_spheres, groups], 3.0, 0, 3
    )
    pair_list = list(zip(pairs[1].cpu().tolist(), pairs[2].cpu().tolist()))
    assert pair_list == [(0, 0), (0, 2), (1, 1), (2, 2)]

    # Zero reach disables AABB gap pruning and stays finite-safe.
    zero_pairs = bridge.rotamer_dispatch_page(
        block_spheres, [first_bt, counts, starts, rot_spheres, groups], 0.0, 0, 3
    )
    assert zero_pairs.shape[0] == 3

    # Tiny positive reach whose square underflows to 0 must keep overlapping
    # boxes and self-pairs rather than rejecting 0 < 0.
    tiny_coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=torch_device,
    )
    t_offsets = i32([0, 2])
    t_first_bt = i32([[0, 0]])
    t_rot_bt = i32([0, 0])
    t_counts = i32([[1, 1]])
    t_starts = i32([[0, 1]])
    t_rs, t_bs = bridge.rotamer_spheres(
        tiny_coords, [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms]
    )
    tiny_pairs = bridge.rotamer_dispatch_page(
        t_bs, [t_first_bt, t_counts, t_starts, t_rs, groups], 1e-25, 0, 3
    )
    assert list(zip(tiny_pairs[1].cpu().tolist(), tiny_pairs[2].cpu().tolist())) == [
        (0, 0),
        (0, 1),
        (1, 1),
    ]

    # Exact (r1 + r2) + reach summation order must not drop pairs at 5.9999995 A.
    edge_coords = torch.tensor(
        [
            [-0.18388794, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [5.9999995, 0.0, 0.0],
            [10.95639, 0.0, 0.0],
        ],
        dtype=dtype,
        device=torch_device,
    )
    e_rs, e_bs = bridge.rotamer_spheres(
        edge_coords, [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms]
    )
    edge_pairs = bridge.rotamer_dispatch_page(
        e_bs, [t_first_bt, t_counts, t_starts, e_rs, groups], 6.0, 0, 3
    )
    assert (0, 1) in list(
        zip(edge_pairs[1].cpu().tolist(), edge_pairs[2].cpu().tolist())
    )

    # Strict-cutoff AABB rounding: exact gap 6 - 2^-24 < 6 rounds to 6.0 in FP32
    # and must not be dropped as a false negative.
    round_coords = torch.tensor(
        [
            [2.0**-24, 0.0, 0.0],
            [2.0**-24, 1.0, 0.0],
            [6.0, 0.0, 0.0],
            [6.0, 1.0, 0.0],
        ],
        dtype=dtype,
        device=torch_device,
    )
    r_rs, r_bs = bridge.rotamer_spheres(
        round_coords, [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms]
    )
    round_pairs = bridge.rotamer_dispatch_page(
        r_bs, [t_first_bt, t_counts, t_starts, r_rs, groups], 6.0, 0, 3
    )
    assert (0, 1) in list(
        zip(round_pairs[1].cpu().tolist(), round_pairs[2].cpu().tolist())
    )

    # Subnormal reach*reach must not drop a pair whose true gap < reach.
    sub_coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.8e-23, 0.0, 0.0],
            [3.8e-23, 1.0, 0.0],
        ],
        dtype=dtype,
        device=torch_device,
    )
    s_rs, s_bs = bridge.rotamer_spheres(
        sub_coords, [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms]
    )
    sub_pairs = bridge.rotamer_dispatch_page(
        s_bs, [t_first_bt, t_counts, t_starts, s_rs, groups], 4.0e-23, 0, 3
    )
    assert (0, 1) in list(zip(sub_pairs[1].cpu().tolist(), sub_pairs[2].cpu().tolist()))

    # Subnormal coordinates under CUDA --use_fast_math flush-to-zero must stay
    # conservative across 4-col and 10-col block/rotamer bound combinations.
    tiny = torch.finfo(dtype).tiny
    for sign in (1.0, -1.0):
        x0 = sign * 0.75 * tiny
        x1 = sign * 1.5 * tiny
        ftz_coords = torch.tensor(
            [[x0, 0.0, 0.0], [x0, 1.0, 0.0], [x1, 0.0, 0.0], [x1, 1.0, 0.0]],
            dtype=dtype,
            device=torch_device,
        )
        f_rs, f_bs = bridge.rotamer_spheres(
            ftz_coords, [t_offsets, t_first_bt, t_rot_bt, t_counts, t_starts, n_atoms]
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
            assert list(
                zip(ftz_pairs[1].cpu().tolist(), ftz_pairs[2].cpu().tolist())
            ) == [(0, 1)]

    # NaN coordinate in rotamer 1 must not drop valid rotamer 0 or crash.
    nan_coords = coords.clone()
    nan_coords[2, 0] = float("nan")
    nan_rs, nan_bs = bridge.rotamer_spheres(
        nan_coords, [offsets, first_bt, rot_bt, counts, starts, n_atoms]
    )
    nan_pairs = bridge.rotamer_dispatch_page(
        nan_bs, [first_bt, counts, starts, nan_rs, groups], 3.0, 0, 3
    )
    assert (0, 0) in list(zip(nan_pairs[1].cpu().tolist(), nan_pairs[2].cpu().tolist()))


@pytest.mark.parametrize("xmax", [8.0, -8.0])
def test_custom_hbond_cutoff_matches_pose_rotamer_and_export(
    xmax, default_database, torch_device
):
    import attr
    from tests.data import data_path
    from tmol import pose_stack_from_file, ScoreType
    from tmol.score import ScoreFunction
    from tmol.score._energy_tensor_plan import (
        ScoringTensorParameters,
        _bind_scorer,
        _export_scorer,
    )
    from tmol.tests.score.hbond.test_hbond_energy_term import _current_rotamers

    new_polys = []
    for p in default_database.scoring.hbond.polynomial_parameters:
        if p.dimension == "hbgd_AHdist":
            d = {f.name: getattr(p, f.name) for f in attr.fields(type(p))}
            d.update(xmin=-20.0, xmax=xmax, min_val=-10.0, max_val=-10.0, c_0=-10.0)
            for k in range(1, 11):
                d[f"c_{k}"] = 0.0
            new_polys.append(type(p)(**d))
        else:
            new_polys.append(p)
    hb_db = attr.evolve(
        default_database.scoring.hbond, polynomial_parameters=tuple(new_polys)
    )
    custom_db = attr.evolve(
        default_database,
        scoring=attr.evolve(default_database.scoring, hbond=hb_db),
    )

    pose = pose_stack_from_file(
        data_path("pdb", "1ubq.pdb"),
        device=torch_device,
        residue_end=15,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose64 = attr.evolve(pose, coords=pose.coords.double())
    pose64, rotamers, term = _current_rotamers(pose64, custom_db)
    rotamers = attr.evolve(rotamers, coords=rotamers.coords.double())

    direct_pose = float(
        term.render_whole_pose_scoring_module(pose64)(pose64.coords).sum()
    )

    sfn = ScoreFunction(custom_db, device=torch_device)
    sfn.set_weight(ScoreType.hbond, 1.0)
    wp = sfn.render_whole_pose_scoring_module(pose64)
    wp_score = float(wp(pose64.coords).sum())

    rs = sfn.render_rotamer_scoring_module(pose64, rotamers)
    rot_table = rs(rotamers.coords)
    rot_score = float(rot_table.coalesce().values().sum())

    params = ScoringTensorParameters()
    exported_wp = _export_scorer(wp, pose64.coords.shape, params)
    exported_rs = _export_scorer(rs, rotamers.coords.shape, params)
    bound_params = params.to(torch_device)
    rebound_wp, _, _ = _bind_scorer(exported_wp, bound_params, dtype=torch.float64)
    rebound_wp_score = float(rebound_wp(pose64.coords).sum())

    rebound_rs, _, _ = _bind_scorer(exported_rs, bound_params, dtype=torch.float64)
    rebound_rot_score = float(rebound_rs(rotamers.coords).coalesce().values().sum())

    # Legacy archives written before custom HBond cutoff widening stored 5.5 A.
    legacy_wp = {
        **exported_wp,
        "terms": [{**t, "cutoff": 5.5} for t in exported_wp["terms"]],
    }
    legacy_rs = {
        **exported_rs,
        "terms": [{**t, "cutoff": 5.5} for t in exported_rs["terms"]],
    }
    rebound_legacy_wp, _, _ = _bind_scorer(legacy_wp, bound_params, dtype=torch.float64)
    rebound_legacy_wp_score = float(rebound_legacy_wp(pose64.coords).sum())
    rebound_legacy_rs, _, _ = _bind_scorer(legacy_rs, bound_params, dtype=torch.float64)
    legacy_rot_table = rebound_legacy_rs(rotamers.coords).coalesce()
    rebound_legacy_rot_score = float(legacy_rot_table.values().sum())
    legacy_pairs = set(
        zip(
            legacy_rot_table.indices()[1].cpu().tolist(),
            legacy_rot_table.indices()[2].cpu().tolist(),
        )
    )

    assert (11, 14) in legacy_pairs
    assert wp_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)
    assert rot_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)
    assert rebound_wp_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)
    assert rebound_rot_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)
    assert rebound_legacy_wp_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)
    assert rebound_legacy_rot_score == pytest.approx(direct_pose, rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_hbond_inference_mode_and_zero_cuda_sync(
    dtype, default_database, torch_device
):
    from tests.data import data_path
    from tmol import pose_stack_from_file, ScoreType
    from tmol.score import ScoreFunction

    pose = pose_stack_from_file(data_path("pdb/1ubq.pdb"), device=torch_device)
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.hbond, 1.0)
    score.pre_work_initialization(pose)
    term = next(iter(score.all_terms()))
    module = term.render_whole_pose_scoring_module(pose)
    coords = pose.coords.to(dtype)
    expected = module(coords)
    common = (coords.reshape(-1, 3), *module.common_parameters)
    call = term.get_pose_score_term_function()
    pose_args = (pose, pose.packed_block_types.hbpbt_params)
    attr_args = term.get_score_term_attributes(pose)
    nb = module._empty_block_neighbors

    # Both direct call forms work inside torch.inference_mode() and match module.
    with torch.inference_mode():
        inf_attrs = term.get_score_term_attributes(pose)
        for attrs in (pose_args, attr_args, inf_attrs):
            scores, _ = call(*common, *attrs, False, nb)
            torch.testing.assert_close(scores, expected)

        # In-place cutoff edit inside inference_mode invalidates the reach cache.
        from tmol.score._standard_terms import _hbond_reach_for_table

        assert _hbond_reach_for_table(inf_attrs[20]) == pytest.approx(5.5)
        inf_attrs[20][0, 5] = 8.0
        assert _hbond_reach_for_table(inf_attrs[20]) == pytest.approx(8.0)

        # Even a caller-constructed inference tensor must not cache stale reach.
        raw_inf_glob = inf_attrs[20].clone()
        assert raw_inf_glob.is_inference()
        assert _hbond_reach_for_table(raw_inf_glob) == pytest.approx(8.0)
        raw_inf_glob[0, 5] = 9.5
        assert _hbond_reach_for_table(raw_inf_glob) == pytest.approx(9.5)

    # Warmed direct calls under no_grad and inference_mode perform zero CUDA syncs.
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


def _init_boundary_rot_spheres(nr1: int, nr2: int, sphere_cols: int) -> torch.Tensor:
    rot_spheres = torch.zeros((nr1 + nr2, sphere_cols), dtype=torch.float32)
    # Keep filler rotamers far away so only placed pairs can interact.
    rot_spheres[:, 0] = 1000.0
    rot_spheres[:, 3] = 0.5
    if sphere_cols == 10:
        rot_spheres[:, 4:7] = rot_spheres[:, 0:3] - 0.5
        rot_spheres[:, 7:10] = rot_spheres[:, 0:3] + 0.5
    # Place an unconditional hit pair at (r1=0, r2=nr1) well separated from
    # both filler and boundary rotamers so count >= 1 and fill always runs.
    for idx in (0, nr1):
        rot_spheres[idx, 0:3] = torch.tensor([-1000.0, 0.0, 0.0], dtype=torch.float32)
        rot_spheres[idx, 3] = 1.0
        if sphere_cols == 10:
            rot_spheres[idx, 4:7] = rot_spheres[idx, 0:3] - 1.0
            rot_spheres[idx, 7:10] = rot_spheres[idx, 0:3] + 1.0
    return rot_spheres


def _build_sphere_boundary_rot_spheres(
    nr1: int,
    nr2: int,
    sphere_cols: int,
    boundary_i: tuple[int, ...],
    boundary_j: tuple[int, ...],
    p1: list[float],
    p2: list[float],
    s1_rad: float,
    s2_rad: float,
) -> torch.Tensor:
    rot_spheres = _init_boundary_rot_spheres(nr1, nr2, sphere_cols)
    p1_t = torch.tensor(p1, dtype=torch.float32)
    p2_t = torch.tensor(p2, dtype=torch.float32)
    for i in boundary_i:
        rot_spheres[i, 0:3] = p1_t
        rot_spheres[i, 3] = s1_rad
        if sphere_cols == 10:
            rot_spheres[i, 4:7] = -100.0
            rot_spheres[i, 7:10] = 100.0
    for j in boundary_j:
        rot_spheres[nr1 + j, 0:3] = p2_t
        rot_spheres[nr1 + j, 3] = s2_rad
        if sphere_cols == 10:
            rot_spheres[nr1 + j, 4:7] = -100.0
            rot_spheres[nr1 + j, 7:10] = 100.0
    return rot_spheres


def _build_aabb_boundary_rot_spheres(
    nr1: int,
    nr2: int,
    boundary_i: tuple[int, ...],
    boundary_j: tuple[int, ...],
    gap: list[float],
) -> torch.Tensor:
    aabb_rot = _init_boundary_rot_spheres(nr1, nr2, 10)
    gap_t = torch.tensor(gap, dtype=torch.float32)
    for i in boundary_i:
        aabb_rot[i, 0:3] = 0.0
        aabb_rot[i, 3] = 20.0
        aabb_rot[i, 4:7] = -1.0
        aabb_rot[i, 7:10] = 0.0
    for j in boundary_j:
        aabb_rot[nr1 + j, 0:3] = gap_t
        aabb_rot[nr1 + j, 3] = 20.0
        aabb_rot[nr1 + j, 4:7] = gap_t
        aabb_rot[nr1 + j, 7:10] = gap_t + 1.0
    return aabb_rot


@pytest.mark.parametrize("nr2", [4, 32, 33, 40])
@pytest.mark.parametrize("sphere_cols", [4, 10])
def test_rotamer_dispatch_page_count_fill_boundary_consistency(
    torch_device, nr2, sphere_cols
):
    # Regression test for 1-ULP FMA-contraction divergence between the count
    # and fill passes of rot_pair_body (notably when nr2 > 32 inverts loop
    # nesting on CUDA). Every case includes an unconditional hit pair (0, nr1)
    # so fill always runs (never short-circuiting on count == 0), and asserts
    # the exact expected [3, N] pair list on torch_device as well as exact
    # agreement with CPU.
    bridge = _load_bridge()
    nr1 = 3
    reach = 6.0
    boundary_i = (1, 2)
    boundary_j = (1, 2, nr2 - 1)

    # Sphere boundary pair (from 6f8b B=32 fast_relax): in FP32, non-FMA
    # ((dx*dx + dy*dy) + dz*dz) equals thr^2 for perms (0, 1, 2) and (1, 0, 2)
    # (False) and is 1 ULP below thr^2 for perm (2, 1, 0) (True), while CUDA
    # --use_fast_math FMA contraction disagrees across count vs fill for
    # (0, 1, 2) and (1, 0, 2).
    s1_xyz = (3.8424301147460938, -7.416165351867676, -23.752689361572266)
    s2_xyz = (10.334053039550781, 4.027215480804443, -18.333492279052734)
    s1_rad, s2_rad = 4.445690631866455, 3.7831478118896484

    # AABB gap boundary pair: in FP32 with reach=6.0, non-FMA
    # ((gx*gx + gy*gy) + gz*gz) equals tol2 (True) across all three perms,
    # while FMA contraction diverges across count vs fill for (0, 1, 2) and
    # (1, 0, 2).
    aabb_gap = (2.5760629177093506, 1.9307255744934082, 5.06322717666626)

    def _expected_pairs(include_boundary: bool) -> torch.Tensor:
        pairs = [(0, nr1)]
        if include_boundary:
            pairs.extend((i, nr1 + j) for i in boundary_i for j in boundary_j)
        return torch.tensor(
            [[0] * len(pairs), [p[0] for p in pairs], [p[1] for p in pairs]],
            dtype=torch.int32,
        )

    def _run_case(rot_spheres_cpu, block_spheres_cpu, expected_cpu):
        first_bt_cpu = torch.tensor([[0, 0]], dtype=torch.int32)
        counts_cpu = torch.tensor([[nr1, nr2]], dtype=torch.int32)
        starts_cpu = torch.tensor([[0, nr1]], dtype=torch.int32)
        groups_cpu = torch.tensor([[-1, -1]], dtype=torch.int32)

        # Candidate 1 is the single off-diagonal block pair (0, 1).
        cpu_pairs = bridge.rotamer_dispatch_page(
            block_spheres_cpu,
            [first_bt_cpu, counts_cpu, starts_cpu, rot_spheres_cpu, groups_cpu],
            reach,
            1,
            2,
        )
        dev_pairs = bridge.rotamer_dispatch_page(
            block_spheres_cpu.to(torch_device),
            [
                first_bt_cpu.to(torch_device),
                counts_cpu.to(torch_device),
                starts_cpu.to(torch_device),
                rot_spheres_cpu.to(torch_device),
                groups_cpu.to(torch_device),
            ],
            reach,
            1,
            2,
        )
        torch.testing.assert_close(cpu_pairs, expected_cpu, rtol=0, atol=0)
        torch.testing.assert_close(dev_pairs.cpu(), expected_cpu, rtol=0, atol=0)

    block_spheres = torch.zeros((1, 2, sphere_cols), dtype=torch.float32)
    block_spheres[0, :, 3] = 5000.0
    if sphere_cols == 10:
        block_spheres[0, :, 4:7] = -5000.0
        block_spheres[0, :, 7:10] = 5000.0

    for perm, sphere_hit in (((0, 1, 2), False), ((1, 0, 2), False), ((2, 1, 0), True)):
        # 1. Sphere-overlap 1-ULP boundary (with generous AABBs when 10-col).
        rot_spheres = _build_sphere_boundary_rot_spheres(
            nr1,
            nr2,
            sphere_cols,
            boundary_i,
            boundary_j,
            [s1_xyz[k] for k in perm],
            [s2_xyz[k] for k in perm],
            s1_rad,
            s2_rad,
        )
        _run_case(rot_spheres, block_spheres, _expected_pairs(sphere_hit))

        # 2. AABB-gap 1-ULP boundary (overlapping spheres, AABB decides).
        if sphere_cols == 10:
            aabb_rot = _build_aabb_boundary_rot_spheres(
                nr1, nr2, boundary_i, boundary_j, [aabb_gap[k] for k in perm]
            )
            _run_case(aabb_rot, block_spheres, _expected_pairs(True))
