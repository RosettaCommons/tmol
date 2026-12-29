import contextlib
import copy
import gc
import weakref

import attrs
import numpy
import pytest
import torch
from torch.testing import assert_close

import tmol
import tmol.pack._pack_rotamers as pack_rotamers_module
import tmol.relax._fast_relax as fast_relax_module
import tmol_core.relax as shared_relax
from tests.scientific.execution import torch_pdb_pose
from tests.scientific.score import relax_protein, relax_score
from tmol import CartesianRelaxMinimizer, KinematicRelaxMinimizer
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import CartesianMinimizer, CartesianSfxnNetwork
from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler
from tmol.score.constraint._utility import constrain_all_ca

_MINIMIZERS = [CartesianRelaxMinimizer, KinematicRelaxMinimizer]


def _eq(a, b):
    assert_close(a, b, atol=0, rtol=0)


def _pose(pdb, device, residue_end=None, residue_start=0, *, opt_h=False, **kwargs):
    if not opt_h:
        kwargs.setdefault("optimize_hydrogens", False)
        kwargs.setdefault("missing_density_distance_threshold", 0.0)
    return tmol.pose_stack_from_file(
        pdb,
        device=device,
        residue_start=residue_start,
        residue_end=residue_end,
        **kwargs,
    )


def _sfxn(db, device, *, cst=None):
    sfxn = relax_score(tmol, db, device)
    if cst is not None:
        sfxn.set_weight(tmol.ScoreType.constraint, cst)
    return sfxn


def _pose_sfxn(pdb, db, device, residue_end=None, *, opt_h=False, cst=None):
    return _pose(pdb, device, residue_end, opt_h=opt_h), _sfxn(db, device, cst=cst)


def _relax_protein(pose_stack, sfxn, minimizer):
    relax_protein(
        tmol,
        pose_stack,
        sfxn,
        minimizer=minimizer,
        packer_palette=tmol.PackerPalette(),
        verbose=True,
    )


def _require_cuda_device(torch_device):
    if torch_device == torch.device("cpu"):
        pytest.skip("CUDA only test")


@contextlib.contextmanager
def _single_threaded():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_threads)


def _relax(pose, sfxn, *, num_repeats=1, seed=0, **kwargs):
    return tmol.fast_relax(pose, sfxn, num_repeats=num_repeats, seed=seed, **kwargs)


def _score_pose(sfxn, pose):
    return sfxn.render_whole_pose_scoring_module(pose)(pose.coords)


def _assert_kin_defaults_cached(km, *, cleared):
    for name in ("_default_topo_refs", "_default_move_map", "_default_fold_forest"):
        assert (getattr(km, name) is None) is cleared


def _count_calls(monkeypatch, obj, name, *, predicate=None):
    counts, orig = [0], getattr(obj, name)

    def wrapped(*args, **kwargs):
        if predicate is None:
            counts[0] += 1
            return orig(*args, **kwargs)
        res = orig(*args, **kwargs)
        if predicate(res):
            counts[0] += 1
        return res

    monkeypatch.setattr(obj, name, wrapped)
    return counts


class _HookedCartesianMinimizer(CartesianRelaxMinimizer):
    def __init__(self, *, before=None, after=None, **kwargs):
        super().__init__(**kwargs)
        self._before, self._after = before, after

    def __call__(self, current, stage_score, **kwargs):
        if self._before is not None:
            self._before(self, current, stage_score)
        result = super().__call__(current, stage_score, **kwargs)
        if self._after is not None:
            self._after(self, current, stage_score, result)
        return result


def _record_score_reuse(monkeypatch):
    cls = fast_relax_module._TorchRelaxExecution
    results, orig = [], cls.score_with_minimizer

    def recorded(*args, **kwargs):
        res = orig(*args, **kwargs)
        results.append(res)
        return res

    monkeypatch.setattr(cls, "score_with_minimizer", staticmethod(recorded))
    return results


def _run_reuse_vs_fresh(monkeypatch, run_once):
    reuse_results = _record_score_reuse(monkeypatch)
    reused = run_once()
    monkeypatch.setattr(
        fast_relax_module._TorchRelaxExecution,
        "score_with_minimizer",
        staticmethod(lambda *a, **kw: None),
    )
    return reuse_results, reused, run_once()


def _assert_reuse_coords_match(reuse_results, out_reused, out_fresh, device):
    assert sum(r is not None for r in reuse_results) == 1
    atol = 1e-5 if device.type == "cuda" else 0
    assert_close(out_reused.coords, out_fresh.coords, atol=atol, rtol=0)
    return atol


@pytest.mark.parametrize("n_poses", [1])
def test_cart_relax_ubq(default_database, ubq_pdb, torch_device, n_poses):
    _require_cuda_device(torch_device)
    p = _pose(ubq_pdb, torch_device, residue_end=76)
    pose_stack = tmol.PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    _relax_protein(
        pose_stack,
        _sfxn(default_database, torch_device),
        CartesianRelaxMinimizer(tmol.CartesianMoveMap(), cuda_graph=True),
    )


def test_fast_relax_releases_minimizer_state_between_packing_stages(
    default_database, ubq_pdb, dun_sampler, torch_device, monkeypatch
):
    pose = _pose(ubq_pdb, torch_device, 8)
    palette, schedule = tmol.PackerPalette(), [0.2, 1.0]
    opt_kw = dict(max_iter=1, fixed_iterations=True, gradtol=0.0, atol=0.0, rtol=0.0)
    is_cuda = torch_device.type == "cuda"

    def cuda_mem():
        torch.cuda.synchronize(torch_device)
        return torch.cuda.memory_allocated(torch_device)

    def task_op(task):
        task.restrict_to_repacking()
        for sampler in (dun_sampler, FixedAAChiSampler(), IncludeCurrentSampler()):
            task.add_conformer_sampler(sampler)

    ref_coords = []

    class RecordingMinimizer:
        def __init__(self, release_between_stages):
            self.minimizer = CartesianMinimizer(cuda_graph=is_cuda)
            self.release_between_stages = release_between_stages
            self.energies, self.gradients = [], []
            self.released_allocations, self.network_refs = [], []
            self.optimizer_refs = []

        def __call__(self, current, score_function, *, verbose):
            result = self.minimizer(current, score_function, optimizer_kwargs=opt_kw)
            net = self.minimizer.network
            self.network_refs.append(weakref.ref(net))
            self.optimizer_refs.append(weakref.ref(self.minimizer.optimizer))
            min_coords = net.masked_coords.detach().clone()
            stage = len(self.energies)
            if stage == len(ref_coords):
                ref_coords.append(min_coords.clone())
            with torch.no_grad():
                net.masked_coords.copy_(ref_coords[stage])
            net.zero_grad()
            energy = net()
            energy.sum().backward()
            self.energies.append(energy.detach().clone())
            self.gradients.append(net.masked_coords.grad.detach().clone())
            with torch.no_grad():
                net.masked_coords.copy_(min_coords)
            return result

        def release_retained_state(self):
            if not self.release_between_stages:
                return
            self.minimizer.release_retained_state()
            if is_cuda:
                self.released_allocations.append(cuda_mem())

    orig_pack = fast_relax_module.pack_rotamers

    def run(release_between_stages):
        assignments, pack_allocs = [], []

        def record_pack(current, score_function, task, verbose=False):
            if is_cuda:
                pack_allocs.append(cuda_mem())
            packed = orig_pack(current, score_function, task, verbose=verbose)
            assignments.append(
                (packed.block_type_ind.detach().clone(), packed.coords.detach().clone())
            )
            return packed

        monkeypatch.setattr(fast_relax_module, "pack_rotamers", record_pack)
        minimizer = RecordingMinimizer(release_between_stages)
        torch.manual_seed(742)
        result = tmol.fast_relax(
            pose,
            _sfxn(default_database, torch_device),
            minimizer=minimizer,
            packer_palette=palette,
            task_operations=[task_op],
            num_repeats=1,
            schedule=schedule,
        )
        return result, assignments, minimizer, pack_allocs

    with _single_threaded():
        ret_res, ret_asn, retained, _ = run(False)
        retained.minimizer.release_retained_state()
        rel_res, rel_asn, released, pack_allocs = run(True)

    coord_atol = 1e-6 if is_cuda else 0
    assert_close(rel_res.coords, ret_res.coords, rtol=0, atol=coord_atol)
    assert len(rel_asn) == len(ret_asn) == len(schedule)
    for rel, ret in zip(rel_asn, ret_asn):
        _eq(rel[0], ret[0])
        assert_close(rel[1], ret[1], rtol=0, atol=coord_atol)
    for rel_e, ret_e in zip(released.energies, retained.energies):
        assert_close(rel_e, ret_e, rtol=1e-6, atol=1e-6)
    for rel_g, ret_g in zip(released.gradients, retained.gradients):
        assert_close(rel_g, ret_g, rtol=1e-5, atol=1e-5)

    assert released.minimizer.network is None and released.minimizer.optimizer is None
    assert all(r() is None for r in (*released.network_refs, *released.optimizer_refs))
    if is_cuda:
        assert len(pack_allocs) == len(released.released_allocations) == len(schedule)
        for allocs in (pack_allocs, released.released_allocations):
            assert max(allocs) - min(allocs) < 2 * 1024**2, allocs


@pytest.mark.parametrize("n_poses", [1])
def test_fast_relax_pertuz(
    default_database, erbb2_and_pertuzumab_pdb, torch_device, n_poses
):
    _require_cuda_device(torch_device)
    n0 = 563 - 9
    res_nc = torch.zeros(
        (1, n0 + 1 + 214 + 216 + 6, 2), dtype=torch.bool, device=torch_device
    )
    res_nc[0, 100, 1] = res_nc[0, 101, 0] = True
    p = _pose(
        erbb2_and_pertuzumab_pdb,
        torch_device,
        residue_start=None,
        res_not_connected=res_nc,
    )
    pose_stack = tmol.PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    sfxn = _sfxn(default_database, torch_device)
    et = tmol.EdgeType
    edges = numpy.array(
        [
            [et.root_jump, -1, 0, 0],
            [et.polymer, 0, 100, 0],
            [et.jump, 0, 101, 0],
            [et.polymer, 101, n0, 0],
            [et.jump, 0, n0 + 1, 1],
            [et.jump, 0, n0 + 215, 2],
            [et.polymer, n0 + 1, n0 + 214, 0],
            [et.polymer, n0 + 215, n0 + 214 + 216 + 6, 0],
        ],
        dtype=numpy.int32,
    )
    ff = tmol.FoldForest.from_edges(
        numpy.tile(edges, (n_poses, 1, 1)).reshape(n_poses, -1, 4)
    )
    mm = tmol.MoveMap.from_pose_stack(pose_stack)
    # Keep Jump 0 fixed (missing loop); move jumps 1 and 2.
    pose_idx = torch.arange(n_poses, dtype=torch.int64, device=torch_device)
    for jump_idx in (1, 2):
        mm.set_move_all_jump_dofs_for_jump(pose_idx, jump_idx)
    mm.move_all_named_torsions = True
    _relax_protein(
        pose_stack, sfxn, KinematicRelaxMinimizer(fold_forest=ff, move_map=mm)
    )


def test_fast_relax_for_different_shapes(
    ubq_pdb, erbb2_and_pertuzumab_pdb, default_database, torch_device
):
    _require_cuda_device(torch_device)
    res_nc = torch.zeros((1, 40, 2), dtype=torch.bool, device=torch_device)
    res_nc[0, 0, 0] = res_nc[0, 39, 1] = True
    poses = [
        _pose(ubq_pdb, torch_device, 50, residue_start=10, res_not_connected=res_nc),
        _pose(ubq_pdb, torch_device),
        _pose(erbb2_and_pertuzumab_pdb, torch_device, residue_start=None),
    ]
    pose_stack = tmol.PoseStackBuilder.from_poses(poses, device=torch_device)
    mm = tmol.MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = mm.move_all_named_torsions = True
    _relax_protein(
        pose_stack,
        _sfxn(default_database, torch_device),
        KinematicRelaxMinimizer(
            fold_forest=tmol.FoldForest.reasonable_fold_forest(pose_stack), move_map=mm
        ),
    )


def test_fast_relax_retains_zero_weight_terms_and_cuda_imposition(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    # Slice without histidine so block_type_ind stays fixed across all stages.
    pose = constrain_all_ca(_pose(ubq_pdb, torch_device, 20, opt_h=True))
    sfxn = _sfxn(default_database, torch_device, cst=1.0)
    assert not sfxn._retain_zero_weight_terms

    builds = _count_calls(monkeypatch, CartesianSfxnNetwork, "__init__")
    schedule = (
        dict(fa_rep_pack_frac=0.1, fa_rep_min_frac=0.2, cst_frac=1.0, min_rtol=1e-2),
        dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, cst_frac=0.0, min_rtol=1e-2),
    )
    out = _relax(
        pose, sfxn, num_repeats=2, schedule=schedule, release_between_stages=False
    )
    assert (
        builds[0] == 1
        and not sfxn._retain_zero_weight_terms
        and torch.isfinite(out.coords).all()
    )

    if torch_device.type == "cuda":
        # Verify CUDA same-types imposition matches the general host-planned path.
        task = tmol.PackerTask(pose, tmol.PackerPalette())
        shared_relax.default_relax_task_operation(pose, sfxn)(task)
        fn_name = "_impose_top_rotamer_assignments_cuda_same_types"
        fast_hits = _count_calls(
            monkeypatch,
            pack_rotamers_module,
            fn_name,
            predicate=lambda r: r is not None,
        )
        fast_pose = tmol.pack_rotamers(pose, sfxn, task, seed=0)
        assert fast_hits[0] == 1
        monkeypatch.setattr(pack_rotamers_module, fn_name, lambda *a, **kw: None)
        ref_pose = tmol.pack_rotamers(pose, sfxn, task, seed=0)
        for field in ("block_type_ind", "block_coord_offset", "coords"):
            _eq(getattr(fast_pose, field), getattr(ref_pose, field))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cold_relax_reuses_graph_across_weight_ramp(ubq_pdb):
    device = torch.device("cuda")
    pose = _pose(ubq_pdb, device, 20, opt_h=True)
    score = tmol.beta2016_score_function(device=device)
    captures = []

    def after(minimizer, _current, _stage_score, _result):
        m = minimizer.minimizer.network.whole_pose_scoring_module
        captures.append(
            (m._whole_pose_plan._last_vg[1][0], m.weights, m.weights.clone())
        )

    stream = torch.cuda.current_stream()
    result = _relax(
        pose,
        score,
        minimizer=_HookedCartesianMinimizer(
            before=lambda *_: gc.collect(), after=after, max_iter=3
        ),
        release_between_stages=False,
    )
    gc.collect()
    assert torch.cuda.current_stream() == stream
    assert torch.isfinite(result.coords).all() and len(captures) == 4
    graph, weights, initial = captures[0]
    for cur_graph, cur_weights, snapshot in captures[1:]:
        assert cur_graph is graph and cur_weights is weights
        assert torch.count_nonzero(snapshot != initial) == 1


def test_fast_relax_ramp_constraints_option(ubq_pdb, default_database, torch_device):
    cases = (
        (True, True, [1.0, 0.5, 0.0, 0.0]),
        (True, False, [1.0, 1.0, 1.0, 1.0]),
        (False, False, [0.0, 0.0, 0.0, 0.0]),
    )
    scheds = [
        shared_relax._normalize_schedule(
            shared_relax.DEFAULT_RELAX_SCHEDULE,
            constrain=constrain,
            ramp_constraints=ramp,
        )
        for constrain, ramp, _ in cases
    ]
    for sched, (_, _, expected) in zip(scheds, cases, strict=True):
        assert [step[2] for step in sched] == expected

    pose = constrain_all_ca(_pose(ubq_pdb, torch_device, 15, opt_h=True))
    sfxn = _sfxn(default_database, torch_device, cst=2.0)
    for ramp, expected in ((False, [2.0, 2.0, 2.0, 2.0]), (True, [2.0, 1.0, 0.0, 0.0])):
        seen = []
        hook = _HookedCartesianMinimizer(
            before=lambda _m, _c, s: seen.append(
                float(s.get_weight(tmol.ScoreType.constraint))
            ),
            max_iter=2,
        )
        _relax(pose, sfxn, minimizer=hook, ramp_constraints=ramp)
        assert seen == expected


def test_relax_minimizer_forwards_options_and_rejects_unknown(
    ubq_pdb, default_database, torch_device
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 15, opt_h=True)
    for cls in _MINIMIZERS:
        with pytest.raises(TypeError, match="unexpected option"):
            cls(bogus_option=1)(pose, sfxn)

    called_custom_opt = False

    class TrackingLBFGS(LBFGS_Armijo):
        def __init__(self, *args, **kwargs):
            nonlocal called_custom_opt
            called_custom_opt = True
            super().__init__(*args, **kwargs)

    movable = torch.ones(
        pose.block_type_ind.shape, dtype=torch.bool, device=torch_device
    )
    km = KinematicRelaxMinimizer(
        kin_dtype=torch.float64,
        movable_blocks=movable,
        optimizer_cls=TrackingLBFGS,
        max_iter=2,
    )
    out = km(pose, sfxn)
    assert called_custom_opt and km.minimizer.movable_blocks is movable
    assert km.minimizer.kin_dtype == km.minimizer.network.kin_dtype == torch.float64
    assert torch.isfinite(out.coords).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
def test_fast_relax_outer_graph_capture_count_and_release(
    ubq_pdb, minimizer_cls, monkeypatch
):
    device = torch.device("cuda")
    pose = _pose(ubq_pdb, device, 15, opt_h=True)
    sfxn = tmol.beta2016_score_function(device=device)
    captures = _count_calls(monkeypatch, torch.cuda.CUDAGraph, "capture_begin")

    def run_cfg(cuda_graph, rel):
        captures[0] = 0
        m = minimizer_cls(cuda_graph=cuda_graph)
        out = _relax(pose, sfxn, minimizer=m, release_between_stages=rel)
        return m, out, captures[0]

    cached_min, out_cached, cached_captures = run_cfg(True, False)
    _, out_rel, released_captures = run_cfg(True, True)
    _, out_eager, _ = run_cfg(False, True)

    assert cached_captures == 1 and released_captures == 4
    _eq(out_cached.coords, out_rel.coords)
    _eq(out_cached.coords, out_eager.coords)

    opt = cached_min.minimizer._lbfgs_factory.optimizer
    assert opt is not None and opt._outer_graph_cache is not None
    if minimizer_cls is KinematicRelaxMinimizer:
        _assert_kin_defaults_cached(cached_min, cleared=False)
    cached_min.release_retained_state()
    assert opt._outer_graph_cache is None
    if minimizer_cls is KinematicRelaxMinimizer:
        _assert_kin_defaults_cached(cached_min, cleared=True)


def test_kinematic_relax_minimizer_invalidates_default_fold_forest_on_chain_id_change(
    dna_pdb, default_database, torch_device
):
    pose, sfxn = torch_pdb_pose(dna_pdb, torch_device), _sfxn(
        default_database, torch_device
    )
    km = KinematicRelaxMinimizer(max_iter=1, cuda_graph=False)
    km(pose, sfxn)
    ff_two = km._default_fold_forest
    assert ff_two is not None

    pose_one = attrs.evolve(pose, chain_id=torch.zeros_like(pose.chain_id))
    km(pose_one, sfxn)
    ff_one = km._default_fold_forest
    assert ff_one is not None and ff_one is not ff_two
    numpy.testing.assert_array_equal(
        ff_one.edges, tmol.FoldForest.reasonable_fold_forest(pose_one).edges
    )
    assert not numpy.array_equal(ff_one.edges, ff_two.edges)
    km.release_retained_state()
    _assert_kin_defaults_cached(km, cleared=True)


@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
def test_relax_minimizers_work_with_torch_lbfgs(
    ubq_pdb, default_database, torch_device, minimizer_cls
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 15, opt_h=True)
    out = minimizer_cls(optimizer_cls=torch.optim.LBFGS, max_iter=1)(
        pose, sfxn, rtol=0.01
    )
    assert torch.isfinite(out.coords).all()


def test_fast_relax_zero_repeats_returns_clone_and_validates(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 12, opt_h=True)

    def fail(*args, **kwargs):
        raise AssertionError("num_repeats=0 must not score, pack, or minimize")

    monkeypatch.setattr(sfxn, "render_whole_pose_scoring_module", fail)
    monkeypatch.setattr(fast_relax_module, "pack_rotamers", fail)

    with pytest.raises(ValueError, match="at least one step"):
        tmol.fast_relax(pose, sfxn, num_repeats=0, schedule=[])
    with pytest.warns(UserWarning, match="not 1.0"):
        out = tmol.fast_relax(pose, sfxn, num_repeats=0, schedule=[0.5])

    assert out is not pose and out.coords is not pose.coords
    _eq(out.coords, pose.coords)
    _eq(out.block_type_ind, pose.block_type_ind)


@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
@pytest.mark.parametrize("release_between_stages", [True, False])
@pytest.mark.parametrize("with_constraints", [False, True])
def test_fast_relax_minimizer_score_reuse_matches_fresh_scoring(
    ubq_pdb,
    default_database,
    torch_device,
    monkeypatch,
    minimizer_cls,
    release_between_stages,
    with_constraints,
):
    # Slice includes His68 so packing can flip histidine tautomers.
    pose = _pose(ubq_pdb, torch_device, 76, residue_start=60)
    sfxn = _sfxn(default_database, torch_device, cst=1.0 if with_constraints else None)
    if with_constraints:
        pose = constrain_all_ca(pose)

    schedule = [
        dict(fa_rep_pack_frac=0.1, fa_rep_min_frac=0.2, min_rtol=1e-2),
        dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2),
    ]

    def run_once():
        m = minimizer_cls(max_iter=3, cuda_graph=torch_device.type == "cuda")
        return _relax(
            pose,
            sfxn,
            minimizer=m,
            schedule=schedule,
            ramp_constraints=with_constraints,
            release_between_stages=release_between_stages,
        )

    with _single_threaded():
        reuse_results, out_reused, out_fresh = _run_reuse_vs_fresh(
            monkeypatch, run_once
        )

    atol = _assert_reuse_coords_match(
        reuse_results, out_reused, out_fresh, torch_device
    )
    _eq(out_reused.block_type_ind, out_fresh.block_type_ind)
    with torch.no_grad():
        assert_close(
            _score_pose(sfxn, out_reused),
            _score_pose(sfxn, out_fresh),
            atol=atol,
            rtol=0,
        )


def test_fast_relax_skips_minimizer_score_reuse_with_movable_blocks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 15)
    movable = torch.zeros(
        pose.block_type_ind.shape, dtype=torch.bool, device=torch_device
    )
    movable[0, :5] = True
    reuse_results = _record_score_reuse(monkeypatch)
    out = _relax(
        pose,
        sfxn,
        minimizer=KinematicRelaxMinimizer(
            movable_blocks=movable, max_iter=2, cuda_graph=False
        ),
        schedule=[dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2)],
        release_between_stages=True,
    )
    assert reuse_results == [None] and torch.isfinite(out.coords).all()


def test_fast_relax_rescores_when_release_retained_state_overridden(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 12)
    init_score = _score_pose(sfxn, pose)

    class CorruptingReleaseMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            self._last_pose = super().__call__(current, stage_score, **kwargs)
            return self._last_pose

        def release_retained_state(self):
            # Collapse all atoms to the origin so post-release pose is worse than input.
            self._last_pose.coords.zero_()
            super().release_retained_state()

    reuse_results = _record_score_reuse(monkeypatch)
    out = _relax(
        pose,
        sfxn,
        minimizer=CorruptingReleaseMinimizer(max_iter=2, cuda_graph=False),
        schedule=[1.0],
        release_between_stages=True,
    )
    assert reuse_results == [None] and torch.all(_score_pose(sfxn, out) <= init_score)
    _eq(out.coords, pose.coords)


def test_accept_best_recovers_nonfinite_score(ubq_pdb, torch_device):
    best = tmol.pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=10, optimize_hydrogens=False
    )
    candidate, score = best.replace(coords=best.coords + 1), best.coords.new_tensor(
        [-10.0]
    )
    for invalid in (float("nan"), float("inf"), -float("inf")):
        winner, result = shared_relax.accept_best(
            None, best, score.new_tensor([invalid]), candidate, candidate_score=score
        )
        assert torch.equal(result, score) and torch.equal(
            winner.coords, candidate.coords
        )


def test_accept_best_rejects_nonfinite_candidates_in_batch(ubq_pdb, torch_device):
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=10, optimize_hydrogens=False
    )
    best = tmol.PoseStackBuilder.from_poses([pose] * 5, device=torch_device)
    candidate = best.replace(coords=best.coords + 1)
    scores = best.coords.new_tensor([-10.0] * 5)
    proposals = scores.new_tensor([-float("inf"), -11, float("inf"), -9, float("nan")])
    winner, result = shared_relax.accept_best(
        None, best, scores, candidate, candidate_score=proposals
    )
    assert torch.equal(result, scores.new_tensor([-10, -11, -10, -10, -10]))
    expected = best.coords.clone()
    expected[1] = candidate.coords[1]
    assert torch.equal(winner.coords, expected)


def test_accept_best_all_winners_preserves_grad_ownership_and_constraints(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    best = _pose(ubq_pdb, torch_device, 10)
    cand_coords = best.coords.detach().clone().requires_grad_(True)
    candidate = best.replace(
        coords=cand_coords,
        block_type_ind=best.block_type_ind.clone(),
        block_coord_offset=best.block_coord_offset.clone(),
        pdb_info=copy.deepcopy(best.pdb_info),
    )
    sfxn = _sfxn(default_database, torch_device)
    best_score, cand_score = (best.coords.new_tensor([v]) for v in (10.0, 1.0))

    winner, winner_score = shared_relax.accept_best(
        sfxn, best, best_score, candidate, candidate_score=cand_score
    )
    _eq(winner_score, cand_score)
    assert winner.coords.requires_grad
    winner.coords.sum().backward()
    assert cand_coords.grad is not None
    _eq(cand_coords.grad, torch.ones_like(cand_coords))

    for field in ("coords", "block_type_ind", "block_coord_offset", "pdb_info"):
        assert getattr(winner, field) is not getattr(candidate, field)

    orig = (
        winner.coords.detach().clone(),
        winner.block_type_ind.clone(),
        winner.block_coord_offset.clone(),
    )
    orig_bfac = winner.pdb_info.atom_b_factor.copy()
    with torch.no_grad():
        candidate.coords.add_(5.0)
        candidate.block_type_ind.fill_(0)
        candidate.block_coord_offset.fill_(0)
    candidate.pdb_info.atom_b_factor.fill(99.0)
    _eq(
        (winner.coords.detach(), winner.block_type_ind, winner.block_coord_offset), orig
    )
    numpy.testing.assert_array_equal(winner.pdb_info.atom_b_factor, orig_bfac)

    # Immutable backend (JAX) all-winners path preserves newly attached constraints.
    constrained_cand = constrain_all_ca(best.clone_sharing_topology())
    assert best.constraint_set is None and constrained_cand.constraint_set is not None
    monkeypatch.setattr(type(shared_relax.backend_for_pose(best)), "is_mutable", False)
    imm_winner, _ = shared_relax.accept_best(
        sfxn, best, best_score, constrained_cand, candidate_score=cand_score
    )
    assert imm_winner.constraint_set is constrained_cand.constraint_set


def test_fast_relax_reactivates_removed_fa_ljrep_term(
    ubq_pdb, default_database, torch_device
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 10)
    rep = tmol.ScoreType.fa_ljrep
    sfxn.remove_term_for_score_type(rep)
    assert float(
        sfxn.get_weight(rep)
    ) != 0.0 and not sfxn.score_type_covered_by_contained_term(rep)

    seen = []
    hook = _HookedCartesianMinimizer(
        before=lambda _m, _c, s: seen.append(
            s.score_type_covered_by_contained_term(rep)
        ),
        max_iter=1,
        cuda_graph=False,
    )
    out = _relax(pose, sfxn, minimizer=hook, schedule=[1.0])
    assert seen == [True] and torch.isfinite(out.coords).all()
    assert not sfxn.score_type_covered_by_contained_term(rep)


def test_fast_relax_handles_inference_tensors_and_tensor_options(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sfxn = _pose_sfxn(ubq_pdb, default_database, torch_device, 10)

    def vec(vals):
        return torch.tensor(vals, device=torch_device)

    sfxn.set_option("custom_vec", vec([1.0, 2.0]))
    sfxn.set_option("custom_np", numpy.array([3.0, 4.0]))

    reuse_results = _record_score_reuse(monkeypatch)
    out = _relax(
        pose,
        sfxn,
        minimizer=CartesianRelaxMinimizer(max_iter=2, cuda_graph=False),
        schedule=[1.0],
        release_between_stages=True,
    )
    assert (
        sum(r is not None for r in reuse_results) == 1
        and torch.isfinite(out.coords).all()
    )
    assert not fast_relax_module._options_equal(
        {"a": vec([1.0, 2.0])}, {"a": vec([1.0, 3.0])}
    )

    saw_inf = []

    def noop_min(current, stage_score, **kw):
        saw_inf.append(stage_score._weights.is_inference())
        return current

    with torch.inference_mode():
        assert (
            fast_relax_module._tensor_version(torch.zeros(1, device=torch_device))
            is None
        )
        inf_sfxn = _sfxn(default_database, torch_device)
        inf_sfxn.set_option("inf_vec", vec([1.0, 2.0]))
        inf_out = _relax(pose, inf_sfxn, minimizer=noop_min, schedule=[0.5, 1.0])
        assert saw_inf == [False, False] and torch.isfinite(inf_out.coords).all()


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_fast_relax_score_with_minimizer_matches_caller_grad_mode(
    ubq_pdb, default_database, torch_device, monkeypatch, grad_enabled
):
    pose = _pose(ubq_pdb, torch_device, 10)
    seen_grad_modes = []

    def grad_sensitive_constraint(atoms, params):
        enabled = torch.is_grad_enabled()
        seen_grad_modes.append(enabled)
        dist = torch.linalg.norm(atoms[:, 0] - atoms[:, 1], dim=-1)
        return (dist - params[:, 0]) ** 2 + (100.0 if enabled else 0.0)

    cs = tmol.ConstraintSet.create_empty(n_poses=pose.n_poses, device=torch_device)
    atoms = torch.tensor(
        [[[0, 0, 0], [0, 1, 0]]], dtype=torch.int32, device=torch_device
    )
    params = torch.tensor([[3.8]], dtype=torch.float32, device=torch_device)
    pose = pose.replace(
        constraint_set=cs.add_constraints(grad_sensitive_constraint, atoms, params)
    )
    sfxn = _sfxn(default_database, torch_device, cst=1.0)

    class GradScopedMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            with torch.enable_grad():
                return super().__call__(current, stage_score, **kwargs)

    def run_once():
        seen_grad_modes.clear()
        out = _relax(
            pose,
            sfxn,
            minimizer=GradScopedMinimizer(max_iter=2, cuda_graph=False),
            schedule=[1.0],
            ramp_constraints=False,
            release_between_stages=True,
        )
        return out, seen_grad_modes[-1]

    with torch.set_grad_enabled(grad_enabled):
        reuse_results, (out_reused, reused_mode), (out_fresh, fresh_mode) = (
            _run_reuse_vs_fresh(monkeypatch, run_once)
        )

    _assert_reuse_coords_match(reuse_results, out_reused, out_fresh, torch_device)
    assert reused_mode is grad_enabled and fresh_mode is grad_enabled
