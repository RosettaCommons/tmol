"""Docking gates for the rigid-receptor grid and live-term backend."""

from __future__ import annotations

import gc
import math
import re
from types import SimpleNamespace
import weakref

import attr
import pytest
import torch
from torch.testing import assert_close

from tmol import PoseStackBuilder
from tmol.dock import ExactBackend, GASchedule, GridBackend, run_docking
import tmol.dock.ga as ga_mod
from tmol.dock.ga import LigandGeneLayout
from tmol.dock.ligand_dofs import build_ligand_docking_dofs as build_dofs
import tmol.dock.scoring_backend as sb_mod
from tmol.dock.scoring_backend import ScoringBackend
from tmol.pose import repeat_pose_stack, select_blocks
from tmol.score import ScoreFunction
from tmol.score.gridscore._common import pack_variant_tables, variant_rows
from tmol.score.gridscore._movable import movable_pose_stack, resolve_ligand_block
from tmol.score.gridscore.grid import GridSet
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose

CUDA_AVAILABLE = torch.cuda.is_available()
_SKIP_NO_CUDA = pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires a CUDA device")


def _eq(a, b, atol=0.0):
    assert_close(a, b, rtol=0.0, atol=atol)


def _eq_all(actuals, expecteds):
    for a, e in zip(actuals, expecteds, strict=True):
        assert torch.equal(a, e)


def _lig_coords(b, pose, blk):
    idx = b._ligand_atom_indices(pose, blk)
    pi = torch.arange(pose.n_poses, dtype=torch.int64, device=pose.coords.device)
    return pose.coords[pi[:, None], idx]


def _get_min(b, pose, dofs=None, blk=0):
    d = build_dofs(pose, blk) if dofs is None else dofs
    return b._objective_and_minimizer_for(pose, d, pose.coords.dtype, None)[1]


def _grid(case, **kw):
    return GridBackend.from_pose_stack(
        case.reference, case.ligand_block, case.param_db, kin_dtype=torch.float64, **kw
    )


def _clone_grid(case, blk, dtype, *, lk_ball_grid=None, param_db=None):
    b = case.backend
    return GridBackend(
        b.grids,
        blk,
        b.ligand_atom_types,
        b.ligand_charges,
        param_db=case.param_db if param_db is None else param_db,
        kin_dtype=dtype,
        live_hbond=b.live_hbond,
        live_ligand_intra=b.live_ligand_intra,
        live_lk_ball=b.live_lk_ball,
        lk_ball_grid=b.lk_ball_grid if lk_ball_grid is None else lk_ball_grid,
    )


def _central_diff(x, eval_fn, step=1.0e-6):
    flat = x.detach().reshape(-1)
    assert flat.numel() > 0
    fd = torch.empty_like(flat)
    for col in range(flat.numel()):
        p, m = flat.clone(), flat.clone()
        p[col] += step
        m[col] -= step
        fd[col] = (eval_fn(p.reshape_as(x), col) - eval_fn(m.reshape_as(x), col)) / (
            2.0 * step
        )
    return fd.reshape_as(x)


def _fresh_backend(case, blk):
    b = case.backend.for_ligand_block(blk)
    b._scorers, b._minimizers = {}, {}
    return b


def _set_two_pose_state(b, pose, *, bump=0.0, sync=False):
    sc = b._scorer(pose.device, pose.coords.dtype)
    tys, q = sc._type_table.repeat(2, 1), sc._charge_table.repeat(2, 1)
    if bump:
        q[1] += bump
    b._pose_atom_state = (tys, q, torch.ones_like(tys, dtype=torch.bool))
    if sync:
        sc._set_tables(tys, q)


def _propose(case, mutate, *, pose_first=False):
    g = case.layout.genes_from_pose_stack(case.population)
    mutate(g)
    if pose_first:
        pose = case.layout.pose_stack_from_genes(g)
        return case.layout.raw_dofs_from_genes(g), pose
    return case.layout.raw_dofs_from_genes(g), case.layout.pose_stack_from_genes(g)


def _run_ga(ref, b, *, generations=2, npool=4, maxiter=5, **kw):
    sched = GASchedule(
        generations=generations,
        npool=npool,
        rmsdthreshold=0.0,
        pmut=0.2,
        maxiter=maxiter,
    )
    return run_docking(ref, b, schedule=sched, seed=20260822, **kw)


def _scorer_coords(b, pose, *, repeat=1):
    sc = b._scorer(pose.device, pose.coords.dtype)
    x = sc.live_ligand_intra.ligand_pose_stack.coords
    return sc, x.repeat(repeat, 1, 1) if repeat > 1 else x


def _target_grid(*, dev=None, **kw):
    pose, db = load_target_pose() if dev is None else load_target_pose(device=dev)
    lig = find_ligand_block(pose)
    b = GridBackend.from_pose_stack(pose, lig, db, voxel_spacing=0.6, **kw)
    return pose, db, lig, b


def _forbid(mp, obj, name, msg):
    mp.setattr(obj, name, lambda *a, **kw: pytest.fail(msg))


def _case_ref(case, dev_name):
    return (
        (case.reference, case.param_db)
        if dev_name == "cpu"
        else load_target_pose(device=torch.device(dev_name))
    )


@pytest.fixture(params=["full_complex", "ligand_only"])
def grid_pose_case(cpu_grid_case, request):
    c = cpu_grid_case
    if request.param == "full_complex":
        return c
    pop = movable_pose_stack(c.population, c.ligand_block)
    dofs = build_dofs(pop, 0)
    return SimpleNamespace(
        backend=c.backend.for_ligand_block(0),
        population=pop,
        ligand_block=0,
        docking_dofs=dofs,
        layout=LigandGeneLayout.from_pose_stack(pop, dofs),
    )


def test_exact_live_lk_ball_differs_from_gridded_backend(cpu_grid_case):
    exact = _grid(cpu_grid_case, lk_ball_grid=False)
    assert exact.grids.lk_ball is None
    assert torch.any(
        exact.score(cpu_grid_case.population)
        != cpu_grid_case.backend.score(cpu_grid_case.population)
    )


def test_grid_backend_gridded_term_gradients_match_autograd_and_finite_difference(
    cpu_grid_case,
):
    c = cpu_grid_case
    coords = _lig_coords(c.backend, c.population, c.ligand_block)
    diff = coords.clone().requires_grad_(True)
    ag_e = c.backend._score_ligand_coordinates(diff)
    ag_e.sum().backward()
    e, g = c.backend._score_ligand_coordinates_with_gradients(coords)
    _eq(e, ag_e.detach(), 2.0e-12)
    _eq(g, diff.grad, 2.0e-12)
    fd = _central_diff(
        coords[:1], lambda x, _: c.backend._score_ligand_coordinates(x)[0]
    )
    assert_close(g[:1], fd, rtol=2.0e-5, atol=2.0e-5)


class _FullComplexGridBackend(ScoringBackend):
    """Legacy full-complex adapter used as the M6 numerical oracle."""

    def __init__(self, b):
        self.backend = b
        attrs = "ligand_block sidechain_blocks set_ligand_variants apply_pose_variants set_metal_term rep_scale"
        for name in attrs.split():
            setattr(self, name, getattr(b, name))

    def score(self, pose_stack):
        return self.backend.score(pose_stack)

    def minimize(self, pose_stack, docking_dofs, **kw):
        return self.backend.minimize(pose_stack, docking_dofs, **kw)


def _check_ga_parity(case, dev_name, dtype, atol):
    ref, _ = _case_ref(case, dev_name)
    blk = case.ligand_block if dev_name == "cpu" else find_ligand_block(ref)
    for lk_grid in (True, False):
        b = _clone_grid(case, blk, dtype, lk_ball_grid=lk_grid)
        full = _run_ga(
            ref, _FullComplexGridBackend(b), initialization="jitter"
        ).ga_result
        lig = _run_ga(ref, b, initialization="jitter").ga_result
        for act, exp in (
            (lig.best_energy_history, full.best_energy_history),
            (lig.best_genes, full.best_genes),
            (lig.best_pose_stack.coords, full.best_pose_stack.coords),
        ):
            assert act.numel() > 0
            _eq(act, exp, atol)
        assert lig.pool.pose_stack.max_n_blocks == 1
        assert lig.pool.pose_stack.max_n_pose_atoms == len(b.ligand_atom_types)
        assert lig.best_pose_stack.max_n_blocks == ref.max_n_blocks


@pytest.mark.slow
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp64(cpu_grid_case):
    _check_ga_parity(cpu_grid_case, "cpu", torch.float64, 1.0e-9)


@pytest.mark.slow
@_SKIP_NO_CUDA
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp32(cpu_grid_case):
    # Tolerance 5e-3 covers fp32 kinforest reassociation + water log-sum-exp;
    # the fp64 gate above checks exact equivalence.
    _check_ga_parity(cpu_grid_case, "cuda", torch.float32, 5.0e-3)


def test_lightweight_grid_dof_gradient_matches_finite_difference(grid_pose_case):
    c = grid_pose_case
    delta = [
        [0.11, -0.07, 0.05, 0.03, -0.02, 0.04],
        [-0.09, 0.08, -0.04, -0.02, 0.05, -0.03],
    ]
    raw, prop = _propose(
        c, lambda g: g[:2, :6].add_(torch.tensor(delta, dtype=g.dtype))
    )
    obj = sb_mod._LightweightGridObjective(
        c.backend, prop, c.docking_dofs, torch.float64, raw
    )
    n_lig = 1 + prop.n_poses * len(c.backend.ligand_atom_types)
    assert (
        obj.forest.id.numel() == n_lig
        if prop.max_n_blocks == 1
        else obj.forest.id.numel() > n_lig
    )
    masked = obj.initial_masked_dofs.clone().requires_grad_(True)
    e, grad = obj.energy_and_gradient(masked)
    fd = _central_diff(
        masked, lambda m, col: obj.energy_and_gradient(m)[0][int(obj.segment_ids[col])]
    )
    assert_close(grad, fd, rtol=2.0e-5, atol=2.0e-5)
    assert e.grad_fn is None and grad.grad_fn is None


@pytest.mark.slow
def test_lightweight_grid_iteration_prefixes_are_monotone(cpu_grid_case):
    c = cpu_grid_case
    raw, pose = _propose(
        c,
        lambda g: g[:, :3].add_(torch.tensor([0.25, -0.15, 0.1], dtype=g.dtype)),
        pose_first=True,
    )
    es = [c.backend.score(pose)]
    for it in range(1, 5):
        res = c.backend.minimize(pose, c.docking_dofs, maxiter=it, initial_raw_dofs=raw)
        es.append(c.backend.score(res.pose_stack))
    hist = torch.stack(es)
    _eq(torch.minimum(hist[1:], hist[:-1]), hist[1:], 1.0e-10)


@pytest.mark.slow
def test_grid_minimize_and_full_ga_cdk2_correctness(cpu_grid_case):
    c = cpu_grid_case
    raw, prop = _propose(
        c, lambda g: g[1, :2].add_(g.new_tensor([0.2, -0.1])), pose_first=True
    )
    before = c.backend.score(prop)
    after = c.backend.score(
        c.backend.minimize(
            prop, c.docking_dofs, maxiter=5, initial_raw_dofs=raw
        ).pose_stack
    )
    _eq(torch.minimum(after, before), after, 1.0e-8)
    res = _run_ga(c.reference, c.backend, initialization="jitter").ga_result
    h = res.best_energy_history
    assert torch.all(h[1:] <= h[:-1] + 1.0e-8) and torch.any(h[1:] < h[0] - 1.0e-8)
    assert torch.isfinite(res.pool.pose_stack.coords).all()
    nat = _lig_coords(c.backend, c.reference, c.ligand_block)[0]
    best = _lig_coords(c.backend, res.best_pose_stack, c.ligand_block)[0]
    assert float(torch.sqrt(torch.mean(torch.sum((best - nat) ** 2, dim=1)))) < 2.0


@pytest.mark.parametrize("explicit_bounds", [False, True])
def test_random_initial_placement_is_seeded_and_bounded(cpu_grid_case, explicit_bounds):
    c = cpu_grid_case
    pop = repeat_pose_stack(c.reference, 16)
    layout = LigandGeneLayout.from_pose_stack(pop, build_dofs(pop, c.ligand_block))
    hv, plc = layout.ligand_heavy_coords(pop)[0], ga_mod.RandomPlacement()
    if explicit_bounds:
        ctr = hv.mean(dim=0)
        bnds = torch.stack((ctr - 1.0, ctr + 1.0))
    else:
        pad = plc.pocket_padding_angstrom
        bnds = torch.stack((hv.amin(dim=0) - pad, hv.amax(dim=0) + pad))

    def init():
        return ga_mod._random_initial_genes(
            layout,
            pocket_bounds=bnds if explicit_bounds else None,
            placement=plc,
            generator=torch.Generator().manual_seed(91),
        )

    genes = init()
    _eq(genes, init())
    assert torch.all(genes[:, 6:] > -math.pi) and torch.all(genes[:, 6:] <= math.pi)
    ctrs = layout.ligand_heavy_coords(layout.pose_stack_from_genes(genes)).mean(dim=1)
    assert torch.all(ctrs >= bnds[0] - 1.0e-9) and torch.all(ctrs <= bnds[1] + 1.0e-9)


@pytest.mark.parametrize("backend_kind", ["exact", "grid"])
@pytest.mark.parametrize(
    "device_name", ["cpu", pytest.param("cuda", marks=_SKIP_NO_CUDA)]
)
def test_run_docking_returns_ranked_single_cdk2_output(
    cpu_grid_case, backend_kind, device_name
):
    dtype = torch.float64 if device_name == "cpu" else torch.float32
    ref, db = _case_ref(cpu_grid_case, device_name)
    blk = find_ligand_block(ref)
    b = (
        ExactBackend(blk, param_db=db, kin_dtype=dtype)
        if backend_kind == "exact"
        else _clone_grid(cpu_grid_case, blk, dtype, param_db=db)
    )
    res = _run_ga(ref, b, generations=1, npool=2, maxiter=1)
    pool, best = res.ga_result.pool.pose_stack, res.best_pose_stack
    assert best.n_poses == 1 and pool.n_poses == 2
    shapes = tuple(
        t.shape
        for t in (
            res.best_energies,
            res.best_genes,
            res.ranked_energies,
            res.ranked_genes,
        )
    )
    assert shapes == ((1,), (1, 8), (1, 2), (1, 2, 8))
    assert res.best_genes.device.type == device_name and res.best_genes.dtype == dtype
    assert all(
        torch.isfinite(t).all()
        for t in (res.ranked_genes, res.ranked_energies, best.coords)
    )
    assert torch.all(res.ranked_energies[:, 1:] >= res.ranked_energies[:, :-1])
    _eq(res.best_energies, res.ranked_energies[:, 0])
    _eq(res.best_genes, res.ranked_genes[:, 0])

    best_pool = pool.coords[torch.argsort(res.ga_result.pool.energies)[:1]]
    sblk = 0 if backend_kind == "grid" else blk
    if backend_kind == "grid":
        assert pool.max_n_blocks == 1 and best_pool.shape[1] == len(b.ligand_atom_types)
    ar = torch.arange(ref.block_type(0, blk).n_atoms, device=ref.device)
    exp = ref.coords.clone()
    exp[:, int(ref.block_coord_offset64[0, blk]) + ar] = best_pool[
        :, int(pool.block_coord_offset64[0, sblk]) + ar
    ]
    assert (
        best.max_n_blocks == ref.max_n_blocks
        and best.pdb_info is ref.pdb_info
        and best.constraint_set is ref.constraint_set
    )
    _eq(best.coords, exp)


def test_ligand_is_found_by_name_block_or_atom_mask():
    ref, _ = load_target_pose()
    blk = find_ligand_block(ref)
    bt = ref.block_type(0, blk)
    off = int(ref.block_coord_offset64[0, blk])
    atoms = torch.zeros(ref.coords.shape[1], dtype=torch.bool)
    atoms[off : off + bt.n_atoms] = True
    for lig in (bt.name3, blk, atoms):
        assert resolve_ligand_block(ref, lig) == blk
    partial = atoms.clone()
    partial[off] = False
    for msg, bad in (
        ("selects", "NOPE"),
        ("selects", ref.max_n_blocks + 5),
        ("selects", ~atoms),
        ("selects", torch.zeros_like(atoms)),
        ("all atoms of its block", partial),
        ("one entry per atom", torch.zeros(3, dtype=torch.bool)),
    ):
        with pytest.raises(ValueError, match=msg):
            resolve_ligand_block(ref, bad)


def test_shared_pocket_grids_match_per_ligand_grids():
    ref, db = load_target_pose()
    blk = find_ligand_block(ref)
    alone = GridBackend.from_pose_stack(ref, blk, db)
    pocket = GridBackend.pocket_grids(
        ref, blk, db, atom_types=("CH1", "OH", *alone.ligand_atom_types)
    )
    fresh, fdb = load_target_pose()
    assert fresh.packed_block_types is not ref.packed_block_types
    assert not hasattr(fresh.packed_block_types, "elec_partial_charge")
    shared = GridBackend.from_pose_stack(fresh, blk, fdb, grids=pocket)
    assert set(alone.grids.atom_type_names) < set(pocket.atom_type_names)
    assert_close(shared.score(fresh), alone.score(ref), rtol=1e-10, atol=1e-10)
    assert shared._scorer("cpu", torch.float64).grids is pocket.on(
        device="cpu", dtype=torch.float64
    )
    narrow = GridBackend.pocket_grids(ref, blk, db, atom_types=("CH1",))
    with pytest.raises(ValueError, match="lack the ligand atom types"):
        GridBackend.from_pose_stack(ref, blk, db, grids=narrow)


def test_default_pocket_grid_palette_includes_metal_bound_types(
    cdk2_pose_and_db, monkeypatch
):
    ref, db = cdk2_pose_and_db
    blk = find_ligand_block(ref)
    types = {a.atom_type for a in ref.block_type(0, blk).atoms}
    assert "Ont" not in types
    monkeypatch.setattr(sb_mod, "ligand_metal_atom_types", lambda *_: ("Ont",))
    monkeypatch.setattr(
        sb_mod, "build_grid", lambda pose, atom_types, *a, **kw: atom_types
    )
    assert set(GridBackend.pocket_grids(ref, blk, db, device="cpu")) == types | {"Ont"}


def test_grid_minimize_lowers_every_energy_and_returns_consistent_genes(grid_pose_case):
    c = grid_pose_case

    def perturb(g):
        g[:, :6] += torch.tensor([0.2, -0.1, 0.15, 0.08, -0.06, 0.04], dtype=g.dtype)
        g[:, 6:] += 0.2

    raw, prop = _propose(c, perturb)
    res = c.backend.minimize(prop, c.docking_dofs, maxiter=30, initial_raw_dofs=raw)
    before, after = c.backend.score(prop), c.backend.score(res.pose_stack)
    assert torch.all(after <= before + 1.0e-6) and torch.any(after < before - 1.0e-3)
    _eq(c.layout.pose_stack_from_genes(res.genes).coords, res.pose_stack.coords, 1.0e-9)


@pytest.mark.parametrize("per_pose_tables", [False, True])
def test_armijo_batch_matches_separate_trials(cpu_grid_case, per_pose_tables):
    c = cpu_grid_case
    pose = movable_pose_stack(c.population, c.ligand_block)
    pose.coords = pose.coords.clone()
    pose.coords[1, 0, 0] += 0.125
    b = _fresh_backend(c, 0)
    if per_pose_tables:
        _set_two_pose_state(b, pose, bump=0.5)
    obj, mn = b._objective_and_minimizer_for(
        pose, build_dofs(pose, 0), pose.coords.dtype, None
    )
    assert mn.pose_major == (not per_pose_tables)
    rows = [0, 1, 0, 1] if per_pose_tables else [0, 0, 1, 1]
    _eq(mn.objective.pose_stack.coords, pose.coords[rows])
    x = obj.initial_masked_dofs.reshape(2, -1)
    # Simulate reuse with changed bond lengths that are not minimized.
    obj.full_dofs[1:, 0].add_(0.01)
    mn.minimize(obj.full_dofs, x, 0)
    trials = torch.stack((x, x + 0.017), dim=1)
    es, gs = mn.lbfgs.evaluate(trials)
    for t in range(2):
        e, g = obj.energy_and_gradient(trials[:, t].reshape(-1))
        _eq(es[:, t], e, 1e-12)
        _eq(gs[:, t], g.reshape_as(x), 1e-12)
    sx, sf = mn.minimize(obj.full_dofs, x.clone(), 2)
    assert torch.isfinite(sx).all() and torch.isfinite(sf).all()


def test_minimizer_cache_invalidates_on_variant_and_block_type_changes(
    cpu_grid_case, torch_device
):
    c = cpu_grid_case

    def stack(poses):
        return PoseStackBuilder.from_poses(poses, device=torch_device)

    p1 = stack([select_blocks(c.reference, [c.ligand_block])])
    b = _fresh_backend(c, 0)
    dofs = build_dofs(p1, 0)
    m1 = _get_min(b, p1, dofs)
    assert m1.pose_major
    _set_two_pose_state(b, p1, sync=True)
    m2 = _get_min(b, p1, dofs)
    assert m2 is not m1 and not m2.pose_major

    b = _fresh_backend(c, 1)
    b._pose_atom_state = None
    pa, pb = (select_blocks(c.reference, [i, c.ligand_block]) for i in (0, 2))
    pu, pm = stack([pa, pa]), stack([pa, pb])
    mu = _get_min(b, pu, blk=1)
    assert mu.pose_major and not torch.equal(
        pm.block_type_ind, pm.block_type_ind[:1].expand_as(pm.block_type_ind)
    )
    mm = _get_min(b, pm, blk=1)
    assert mm is not mu and not mm.pose_major


def test_grid_backend_reuse_after_block_reordering(cpu_grid_case, torch_device):
    c = cpu_grid_case
    pose = select_blocks(c.reference, [0, c.ligand_block, 2])
    ch = torch.arange(3)[None, :]
    pose = PoseStackBuilder.from_poses(
        [attr.evolve(pose, chain_id=ch.int(), chain_id64=ch)], device=torch_device
    )
    b = c.backend.for_ligand_block(1)
    exp = b.score(pose)
    reord = select_blocks(pose, [2, 1, 0])
    assert (
        reord.packed_block_types is pose.packed_block_types
        and reord.coords.shape == pose.coords.shape
        and reord.block_coord_offset64[0, 1] != pose.block_coord_offset64[0, 1]
    )
    _eq(b.score(reord), exp, 1e-10)
    d0, d1 = build_dofs(pose, 1), build_dofs(reord, 1)
    b.minimize(pose, d0, maxiter=1)
    reused = b.minimize(reord, d1, maxiter=1)
    old = [weakref.ref(v[1]) for v in b._minimizers.values()]
    was_gc = gc.isenabled()
    gc.disable()
    try:
        b._minimizers.clear()
        assert all(r() is None for r in old)
        fresh = b.minimize(reord, d1, maxiter=1)
    finally:
        if was_gc:
            gc.enable()
    _eq(reused.pose_stack.coords, fresh.pose_stack.coords, 1e-10)
    _eq(reused.energies, fresh.energies, 1e-10)


def test_custom_weights_reach_live_intra_and_unversioned_lk_weights(tmp_path):
    pose, db, lig, b = _target_grid()
    custom = GridBackend.from_pose_stack(
        pose,
        lig,
        db,
        grids=b.grids,
        score_function=ScoreFunction(db, device=pose.device),
        lk_ball_grid=False,
    )
    assert custom.score(pose).item() == 0.0
    sc, x = _scorer_coords(custom, pose)
    assert torch.count_nonzero(sc.value_and_grad(x)[1]) == 0
    fn = tmp_path / "legacy.pt"
    b.grids.save(fn)
    st = torch.load(fn, weights_only=True)
    assert st["lk_ball_enabled"]
    del st["lk_ball_weights"]
    torch.save(st, fn)
    reused = GridBackend.from_pose_stack(
        pose, lig, db, grids=GridSet.load(fn), lk_ball_grid=True
    )
    with pytest.raises(ValueError, match="construction weights are missing"):
        reused.score(pose)


def test_value_only_grid_score_skips_ligand_backward(monkeypatch):
    pose, _, _, b = _target_grid()
    sc, x = _scorer_coords(b, pose, repeat=2)
    exp, g = sc.value_and_grad(x)
    _forbid(
        monkeypatch,
        torch.autograd,
        "grad",
        "value-only evaluation requested a ligand backward pass",
    )
    with torch.no_grad():
        _eq(sc(x), exp)
    assert torch.isfinite(g).all()


@pytest.mark.parametrize("sidechains", [(), (7,)])
def test_inference_first_grid_score_can_be_reused_for_gradients(sidechains):
    pose, db = load_target_pose()
    with torch.inference_mode():
        b = GridBackend.from_pose_stack(
            pose,
            find_ligand_block(pose),
            db,
            flexible_residues=sidechains,
            voxel_spacing=0.6,
        )
        sc, x = _scorer_coords(b, pose, repeat=2)
        e = sc(x)
        exp, g = sc.value_and_grad(x)
    leaf = x.clone().requires_grad_()
    val = sc(leaf)
    _eq(e, exp)
    _eq(val, exp)
    assert_close(torch.autograd.grad(val.sum(), leaf)[0], g)


def test_grid_backend_minimize_reuses_cached_objective_without_kinematics_rebuild(
    torch_device, monkeypatch
):
    pose, _, _, b = _target_grid(dev=torch_device)
    sp, sb, _ = b.search_view(pose)
    dofs = build_dofs(sp, sb.ligand_block)
    first = sb.minimize(sp, dofs, maxiter=2)
    shifted = attr.evolve(sp, coords=sp.coords + 0.05)
    _forbid(
        monkeypatch,
        sb_mod,
        "PoseStackKinematicsModule",
        "PoseStackKinematicsModule should not be rebuilt on cache hit",
    )
    second = sb.minimize(shifted, dofs, maxiter=2)
    assert (
        torch.isfinite(first.energies).all() and torch.isfinite(second.energies).all()
    )
    assert not torch.equal(first.pose_stack.coords, second.pose_stack.coords)


def _variant_backend(n_variants: int, dev: torch.device) -> GridBackend:
    """A GridBackend holding only the per-block-type variant atom tables."""
    b = object.__new__(GridBackend)
    b.ligand_block, b.movable_n_atoms = 1, 5
    b.live_hbond = b.live_lk_ball = None
    b._scorers = {}
    b._pose_atom_state = b._pose_intra_state = None
    b._packed_ligand_variants = b._ligand_variant_rows_cache = None
    b.ligand_variants = {
        bt: sb_mod.LigandVariantAtoms(
            local_atom=torch.tensor([0, bt, -1], device=dev),
            grid_index=torch.arange(4, device=dev) + bt,
            charges=torch.linspace(-1, 1, 4, device=dev) * bt,
            grid_present=torch.arange(4, device=dev) != bt % 4,
        )
        for bt in (2, 5, 7)[:n_variants]
    }
    return b


def _variant_pose(ligand_types, dev):
    return SimpleNamespace(
        block_type_ind64=torch.tensor(
            [[0, t, 1] for t in ligand_types], dtype=torch.int64, device=dev
        ),
        inter_residue_connections64=torch.zeros(
            (len(ligand_types), 3, 2, 2), dtype=torch.int64, device=dev
        ),
        n_poses=len(ligand_types),
        device=dev,
    )


@pytest.mark.parametrize(
    "n_variants, ligand_types, unknown",
    [
        (3, [5, 2, 7, 5], None),
        (2, [2, 2, 2], None),
        (1, [2], None),
        (3, [5, 3, 9], [3, 9]),
        (2, [2, -1], [-1]),
        (0, [4, 4], None),
    ],
)
def test_apply_pose_variants_gathers_per_pose_tables(
    n_variants, ligand_types, unknown, torch_device
):
    b, ps = _variant_backend(n_variants, torch_device), _variant_pose(
        ligand_types, torch_device
    )
    exp_bt = ps.block_type_ind64.clone()
    if unknown is not None:
        msg = f"ligand block types {unknown} have no variant atoms"
        for call in (b.apply_pose_variants, b.ligand_local_atom_map):
            with pytest.raises(ValueError, match=re.escape(msg)):
                call(ps)
        return

    for rep in range(2):
        b.apply_pose_variants(ps)
        if not n_variants:
            assert b._pose_atom_state is None and b._pose_intra_state is None
            assert b.ligand_local_atom_map(ps) is None
            return
        rows = [b.ligand_variants[t] for t in ligand_types]
        exp_a = tuple(
            torch.stack([getattr(r, k) for r in rows])
            for k in ("grid_index", "charges", "grid_present")
        )
        loc = torch.stack([r.local_atom for r in rows])
        if rep == 0:
            addrs = [t.data_ptr() for t in b._pose_atom_state]
        # Captured scorers read these by address, so a repeat rewrites them.
        assert [t.data_ptr() for t in b._pose_atom_state] == addrs
        _eq_all(b._pose_atom_state, exp_a)
        assert torch.equal(b.ligand_local_atom_map(ps), loc)
        bt, conns, idx, pres = b._pose_intra_state
        assert torch.equal(conns, ps.inter_residue_connections64) and torch.equal(
            bt, exp_bt
        )
        assert torch.equal(idx[:, :3], loc.clamp(min=0))
        assert torch.equal(
            idx[:, 3:], torch.tensor([3, 4], device=torch_device).expand(len(rows), -1)
        )
        assert torch.equal(pres[:, :3], loc >= 0) and bool(pres[:, 3:].all())


def test_apply_pose_variants_follows_replaced_variants_and_types(torch_device):
    b, ps = _variant_backend(2, torch_device), _variant_pose([5], torch_device)
    b.apply_pose_variants(ps)
    rep = _variant_backend(3, torch_device).ligand_variants
    b.ligand_variants.clear()
    b.ligand_variants[5] = rep[7]
    b.apply_pose_variants(ps)
    assert torch.equal(b._pose_atom_state[0][0], rep[7].grid_index)
    ps.block_type_ind64[0, 1] = 6
    with pytest.raises(ValueError, match=re.escape("ligand block types [6]")):
        b.ligand_local_atom_map(ps)


def test_pack_variant_tables_restacks_in_place_edits_and_rejects_bad_keys():
    rows = {2: (torch.tensor([1, 2]),), 5: (torch.tensor([3, 4]),)}
    packed = pack_variant_tables(rows)
    assert pack_variant_tables(rows, packed) is packed
    rows[5][0].add_(10)
    restacked = pack_variant_tables(rows, packed)
    assert restacked is not packed and torch.equal(
        restacked.columns[0][1], torch.tensor([13, 14])
    )
    for bad in ({}, {-1: (torch.tensor([1]),)}):
        with pytest.raises(ValueError, match="variant"):
            pack_variant_tables(bad)
    with pytest.raises(TypeError, match="integer tensor"):
        variant_rows(packed, torch.tensor([2.0]), "rows")
    assert torch.equal(
        variant_rows(packed, torch.tensor([5, 2], dtype=torch.int32), "rows"),
        torch.tensor([1, 0]),
    )


def test_apply_pose_variants_accepts_inference_mode_block_types(torch_device):
    b, exp = (_variant_backend(3, torch_device) for _ in range(2))
    exp.ligand_variants = b.ligand_variants
    with torch.inference_mode():
        inf = _variant_pose([7, 2, 7], torch_device)
    b.apply_pose_variants(inf)
    exp.apply_pose_variants(_variant_pose([7, 2, 7], torch_device))
    _eq_all(b._pose_atom_state, exp._pose_atom_state)
    assert b._ligand_variant_rows_cache is None
    assert torch.equal(b.ligand_local_atom_map(inf), exp.ligand_local_atom_map(inf))


@pytest.mark.parametrize("grid_device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("default_device", ["cpu", "cuda:0"])
def test_grid_backend_respects_host_allocations_under_default_device(
    cpu_grid_case, default_device, grid_device
):
    if not CUDA_AVAILABLE and ("cuda" in default_device or "cuda" in grid_device):
        pytest.skip("CUDA is unavailable")
    exp = cpu_grid_case.backend.score(cpu_grid_case.reference)
    stack_fn = torch.overrides._get_current_function_mode_stack
    before = list(stack_fn())
    with torch.device(default_device):
        e = _grid(cpu_grid_case, grid_device=grid_device, lk_ball_grid=True).score(
            cpu_grid_case.reference
        )
    assert list(stack_fn()) == before
    assert_close(e, exp, rtol=1e-5, atol=1e-5)
