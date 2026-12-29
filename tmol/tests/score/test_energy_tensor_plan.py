"""Torch-specific integration with native packing, autograd and direct scoring."""

from contextlib import contextmanager
import copy
import gc
from multiprocessing.reduction import ForkingPickler
import pickle
import weakref
from unittest.mock import patch

import attr
import numpy as np
import pytest
import torch
from torch.testing import assert_close

from tests.data import DATA
from tests.scientific.pose import pdb_fragment
from tests.scientific.score import repack_rotamers
from tests.scientific.score.elec import isolated_charge_database
from tests.scientific.score.masks import block_mask
import tmol
from tmol.io.details._missing_atoms import (
    _build_missing_leaf_atoms,
    _optimize_hydrogens,
)
from tmol.pack import PreparedOptHTask
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.score import (
    EnergyTensorPlan,
    EnergyTensorStore,
    ScoringTensorParameters,
    render_scoring_module,
)
from tmol.score import _energy_tensor_plan as etp
from tmol.score._whole_pose_plan import WholePosePlan
from tmol_core.runtime import backend_for_pose
from tmol_core.scoring.tensor_energy import is_zstd_tensor_record
from tmol.tests import requires_cuda
from tmol.tests.ligand.complexes import load_target_pose

_DEFAULT = object()


def _orientation(pose):
    be = backend_for_pose(pose)
    return be.opth_score_function(be.default_param_db(), device=pose.device)


def _grad(y, x, *args, **kw):
    return torch.autograd.grad(y, x, *args, **kw)[0]


def _exact(actual, expected):
    assert_close(actual, expected, rtol=0, atol=0)


def _check_grad(actual, expected, x):
    assert_close(actual, expected, rtol=1e-5, atol=1e-8)
    assert_close(_grad(actual.sum(), x), _grad(expected.sum(), x), rtol=1e-5, atol=1e-8)


def _seq_pose(seq="LSVL", device="cpu"):
    return tmol.extended_pose_stack_from_sequences(seq, device=torch.device(device))


def _weighted_score(device, db=None, **weights):
    score = tmol.ScoreFunction(
        db or tmol.ParameterDatabase.get_default(), device=device
    )
    for name, value in weights.items():
        score.set_weight(tmol.ScoreType[name], value)
    return score


def _term_module(scorer, classname):
    return next(t for t in scorer.term_modules if t.classname == classname)


def _plan(pose, *args, opt_h=False, **kwargs):
    if opt_h is not _DEFAULT:
        kwargs["optimize_hydrogens"] = opt_h
    return EnergyTensorPlan.from_pose(pose, *args, **kwargs)


def _bound(pose, *args, opt_h=False, dtype=_DEFAULT, device=_DEFAULT, **kwargs):
    bind_kw = {
        k: v for k, v in (("dtype", dtype), ("device", device)) if v is not _DEFAULT
    }
    return _plan(pose, *args, opt_h=opt_h, **kwargs).bind(**bind_kw)


def _ubq(ubq_pdb, device, end=None):
    return pdb_fragment(tmol, ubq_pdb, device, end)


def _render_whole(pose, score=None, *, db=None, **kwargs):
    sf = score or tmol.beta2016_score_function(param_db=db, device=pose.device)
    return sf.render_whole_pose_scoring_module(pose, **kwargs)


def _leaf(tensor, *, dtype=None):
    return (tensor if dtype is None else tensor.to(dtype)).detach().requires_grad_()


def _load_pose_db(path, device, **kwargs):
    pose, ctx = tmol.pose_stack_from_file(
        path, device=device, optimize_hydrogens=False, return_context=True, **kwargs
    )
    return pose, ctx.parameter_database


def _ref_scorer(pose):
    return _render_whole(pose, _weighted_score(pose.device, ref=1.0))


@contextmanager
def _default_dtype(dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _export_rotamer_scorer(pose, db, device, **weights):
    pose, rots = repack_rotamers(tmol, pose, db)
    live = _weighted_score(device, db, **weights).render_rotamer_scoring_module(
        pose, rots
    )
    params = ScoringTensorParameters()
    state = etp._export_scorer(live, tuple(rots.coords.shape), params)
    return pose, rots, live, params, state


def _assert_export_rejects(pose, scorer, match):
    for fn in (render_scoring_module, lambda p, s: _plan(p, scorer=s)):
        with pytest.raises(ValueError, match=match):
            fn(pose, scorer)


def _eval_sparse_pair(fixed, fresh, coords, *, check_static_tail=False):
    actual, pairs = fixed(coords)
    expected, ref = fresh(coords)
    if check_static_tail:
        assert pairs.numel() and pairs.is_set_to(fixed._static_tail_f32[-3])
    assert_close(pairs, ref)
    _check_grad(actual, expected, coords)
    return pairs


def test_empty_parameter_table_loads_on_explicit_device(tmp_path):
    path = tmp_path / "empty.bin"
    ScoringTensorParameters().save(path)
    with torch.device("meta"):
        loaded = ScoringTensorParameters.load(path, device="cpu")
    assert loaded.device == torch.device("cpu") and loaded.nbytes == 0


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_plan_against_live_packing(request, fixture, torch_device, tmp_path):
    pose = pdb_fragment(tmol, request.getfixturevalue(fixture), torch_device, 18)
    pbt, types = pose.packed_block_types, pose.block_type_ind64
    _, real = pose.expand_coords()
    missing = pbt.atom_is_hydrogen[types].bool() & real
    if fixture == "rna_pdb":
        missing[0, 1, pose.block_type(0, 1).atom_to_idx["OP1"]] = True
    source = torch.where(~missing[real])[0].flip(0)
    with pytest.raises(ValueError, match="mapping"):
        tmol.score.render_leaf_atom_module(pose, source.repeat(2))
    params = ScoringTensorParameters("custom")
    plan = EnergyTensorPlan.from_pose(pose, params, source)
    path, tables = tmp_path / "pose.bin", tmp_path / "parameters.pt"
    plan.save(path)
    params.save(tables)
    with pytest.raises(ValueError, match="runtime"):
        EnergyTensorPlan.load(path, ScoringTensorParameters("different"))
    with torch.inference_mode():
        loaded = ScoringTensorParameters.load(tables, "custom", device=torch_device)
    bound = EnergyTensorPlan.load(path, loaded)
    h = bound.heavy_coords(pose)
    with pytest.raises(ValueError, match="layout|shape"):
        bound.complete(h[:-1])
    orientation = _orientation(pose)
    for step in (0.0, 0.031):
        x = (h + step * h.sin()).requires_grad_()
        block = x.new_full((*real.shape, 3), float("nan"))
        block[real & ~missing] = x.flip(0)
        built = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        live = pose.replace(coords=built)
        expected, _ = _optimize_hydrogens(live, orientation, seed=73)
        with torch.no_grad():
            prep = PreparedOptHTask(live, flip_NHQ=False)
            _, rots = build_rotamers(
                live, prep.bind(live), pbt.chem_db, _annotation_plan=prep
            )
            _exact(bound._opth.conformers.build(built), rots.coords)
        fresh = bound.complete(x)
        _exact(fresh, built)
        actual = bound.optimize_hydrogens(fresh, seed=73)
        _exact(actual[0, source], x)
        assert_close(actual, expected.coords, rtol=0, atol=1e-5)
        probe = actual.detach().sin()
        g_act, g_exp = _grad(actual, x, probe), _grad(expected.coords, x, probe)
        assert_close(g_act, g_exp, rtol=1e-5, atol=1e-5)


def test_coordinate_modules_survive_inference_mode(tmp_path, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    ref = _bound(pose, opt_h=_DEFAULT)
    x = _leaf(ref.heavy_coords(pose))
    opth_p, plan_p = tmp_path / "opth.bin", tmp_path / "plan.bin"
    with torch.inference_mode():
        leaf = tmol.score.render_leaf_atom_module(pose)
        opth = tmol.score.render_opt_h_module(pose.clone())
        opth.save(opth_p)
        restored = tmol.score.TensorModule.load(opth_p, device=torch_device)
        plan = _plan(pose, opt_h=_DEFAULT)
        plan.save(plan_p)
        loaded = EnergyTensorPlan.load(plan_p, device=torch_device)
        bound = plan.to(torch_device).bind()
        assert_close(opth(leaf(x)), restored(leaf(x)))
        assert_close(loaded(x), bound(x))

    for fn in (opth, restored):
        want = ref.optimize_hydrogens(ref.complete(x))
        _check_grad(fn(leaf(x)), want, x)
    for fn in (bound, loaded):
        _check_grad(fn(x), ref(x), x)


def test_inference_then_training(tmp_path, torch_device, monkeypatch):
    source = DATA / "pdb/bysize_015_res_1lu6.pdb"
    EnergyTensorPlan.from_file(source, device=torch_device).save(tmp_path / "one.bin")
    direct = EnergyTensorPlan.load(tmp_path / "one.bin", device=torch_device)
    with torch.inference_mode():
        root = EnergyTensorStore.from_files(
            tmp_path / "store", {"a": source}, device=torch_device
        )
        store = EnergyTensorStore(root, device=torch_device, max_cached_gpu_bytes=0)
    with store:
        with torch.inference_mode():
            bound = store["a"]
        h = bound.heavy_coords(pdb_fragment(tmol, source, torch_device))
        x, y = (h + 0.01).requires_grad_(), (h - 0.02).requires_grad_()
        # No re-rendering or I/O on the hot path. The second call must not
        # overwrite the first gradient, even if a CUDA reduction rounds differently.
        for name in ("whole_pose", "rotamer"):
            monkeypatch.setattr(
                tmol.ScoreFunction, f"render_{name}_scoring_module", pytest.fail
            )
        monkeypatch.setattr(torch, "load", pytest.fail)
        losses, expected = [], []
        for h_i, weight in ((x, 0.7), (y, 1.3)):
            loss = weight * bound(h_i, seed=19)
            expected.append(_grad(loss, h_i, retain_graph=True).clone())
            losses.append(loss)
        _exact(torch.autograd.grad(losses, (x, y)), tuple(expected))
        assert_close(bound(h), direct(h))


def test_plan_uses_fresh_default_weights(default_database, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    shared = tmol.beta2016_score_function(device=torch_device)
    standard = tmol.beta2016_score_function(default_database, device=torch_device)
    channel = tmol.ScoreType.fa_ljrep
    initial = float(shared.get_weight(channel))

    def weights(scorer=None):
        return _bound(
            pose, scorer=scorer, dtype=pose.coords.dtype
        ).scorer.weights.flatten()

    try:
        shared.set_weight(channel, 0.2 * initial)
        assert_close(weights(shared), shared.weights_tensor())
        assert_close(weights(), standard.weights_tensor())
    finally:
        shared.set_weight(channel, initial)


def test_bound_plan_prepares_weights_even_with_hooks(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    record, calls = _plan(pose), []
    with torch.nn.modules.module.register_module_forward_hook(
        lambda module, args, result: calls.append(module)
    ):
        bound = record.bind()
        plan = bound.scorer._whole_pose_plan
        # A temporary hook must not defer these allocations past cache admission.
        packed = plan._pw_cache[3]
        heavy = bound.heavy_coords(pose)
        expected = bound(heavy)
        assert all(term in calls for term in bound.scorer.term_modules)

    assert_close(bound(heavy), expected)
    assert plan._pw_cache[3] is packed


def test_fork_reuses_term_setup_with_independent_execution(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    original = _bound(pose)
    h = original.heavy_coords(pose).requires_grad_()
    expected = original(h)
    with torch.inference_mode():
        local = original.fork()
    assert local.scorer._execution_modules is original.scorer._execution_modules
    assert local.scorer._cuda_graphs is not original.scorer._cuda_graphs
    if (plan := original.scorer._whole_pose_plan) is not None:
        other = local.scorer._whole_pose_plan
        assert other is not plan and other._tail_f64 is plan._tail_f64
        assert other._vg_graphs is not plan._vg_graphs and other._pw_cache is None
    local.scorer.weights.mul_(2)
    _check_grad(local(h), 2 * expected, h)
    assert_close(original(h), expected)


def test_bound_score_differentiates_coordinates_and_weights(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    bound = _bound(pose, opt_h=_DEFAULT, dtype=torch.float32)
    h, weights = _leaf(bound.heavy_coords(pose)), bound.scorer.weights.requires_grad_()
    full = bound.optimize_hydrogens(bound.complete(h), seed=19)
    expected, actual = bound.scorer(full), bound(h, seed=19)
    assert_close(actual, expected)
    assert_close(
        torch.autograd.grad(actual.sum(), (h, weights)),
        torch.autograd.grad(expected.sum(), (h, weights)),
    )


def test_mixed_parameter_bundle(dna_pdb, torch_device, tmp_path):
    params, cases = ScoringTensorParameters(), []
    load_kw = dict(prepare_ligands=True, missing_density_distance_threshold=0.0)
    paths = (
        dna_pdb,
        DATA / "disulfide/6dmz_3_47_ld.cif",
        DATA / "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
        None,
    )
    for path in paths:
        pose, db = (
            load_target_pose("cdk2", device=torch_device)
            if path is None
            else _load_pose_db(path, torch_device, **load_kw)
        )
        score, x = _render_whole(pose, db=db), pose.coords.double()
        record = etp._export_scorer(score, tuple(x.shape), params)
        cases.append((record, score, (x + 0.013 * x.sin()).requires_grad_()))
    path = tmp_path / "parameters.bin"
    params.save(path)
    loaded = ScoringTensorParameters.load(path, device=torch_device)
    kw = dict(sum_terms=False, apply_weights=False)
    for record, live, x in cases:
        scorer, _, _ = etp._bind_scorer(record, loaded, torch.float64)
        _check_grad(scorer(x, **kw), live(x, **kw), x)
    term = next(t for t in live.term_modules if hasattr(t, "term_score_poses"))
    with patch.object(term, "term_score_poses", lambda *a: None):
        with pytest.raises(ValueError, match="Unsupported"):
            etp._export_scorer(live, tuple(x.shape), params)


def test_cpu_export_owns_term_tables(tmp_path):
    pose = _seq_pose("LSVL", "cpu")
    live = _ref_scorer(pose)
    expected = live(pose.coords).clone()
    portable, plan = render_scoring_module(pose, live), _plan(pose, scorer=live)
    before = plan.save(tmp_path / "plan.bin")

    # Neither the source module nor the pose should alias the exported tables.
    live.term_modules[0].term_parameters[1].add_(9)
    pose.block_coord_offset.zero_()
    pose.inter_residue_connections.fill_(-1)
    pose.block_type_ind.zero_()
    assert plan.save(tmp_path / "plan.bin") == before
    assert_close(portable(pose.coords), expected)
    assert_close(plan.bind(dtype=torch.float32).scorer(pose.coords), expected)


def test_rendered_scorer_preserves_opth_database(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 18)
    db = isolated_charge_database(default_database, 0.5)
    score = _weighted_score(torch_device, db, ref=1)
    live = _render_whole(pose, score, _allow_mps_offload=False)

    def orient(scorer):
        return _bound(
            pose, opt_h=_DEFAULT, scorer=scorer, dtype=torch.float32
        ).optimize_hydrogens(pose.coords, seed=0)

    # Even though the final score uses only ref, OptH needs the custom charges.
    _exact(orient(live), orient(score))
    del score, db
    gc.collect()
    with pytest.raises(ValueError, match="orientation_score"):
        _plan(pose, opt_h=_DEFAULT, scorer=live)
    _plan(pose, opt_h=_DEFAULT, scorer=live, orientation_score=_orientation(pose))


def test_export_checks_rendered_pose_topology(torch_device):
    a, b = (_seq_pose(seq, torch_device) for seq in ("LAA", "IAA"))
    assert a.coords.shape == b.coords.shape
    scorer = _ref_scorer(a)
    # Cloning the layout and moving the atoms are both safe.
    moved = a.clone()
    moved.coords += 0.1
    assert_close(render_scoring_module(moved, scorer)(moved.coords), scorer(a.coords))
    _assert_export_rejects(b, scorer, "topology")
    # The rendered reference energies are stale even if the indices are shared.
    a.block_type_ind.copy_(b.block_type_ind)
    with pytest.raises(ValueError, match="topology"):
        render_scoring_module(a, scorer)


@pytest.mark.parametrize("include_frozen", [False, True])
def test_export_rejects_masked_scorer(ubq_pdb, torch_device, include_frozen):
    pose = _ubq(ubq_pdb, torch_device, 10)
    scorer = _render_whole(
        pose,
        movable_blocks=block_mask(pose, [3, 4]),
        include_frozen_energy=include_frozen,
        _allow_mps_offload=False,
    )
    _assert_export_rejects(pose, scorer, "movable_blocks")


def test_cpu_export_matches_live_packing(ubq_pdb, tmp_path, torch_device):
    path = tmp_path / "cpu.bin"
    _plan(_ubq(ubq_pdb, torch.device("cpu"), 18), opt_h=_DEFAULT).save(path)
    bound = EnergyTensorPlan.load(path, device=torch_device)
    target = _ubq(ubq_pdb, torch_device, 18)
    target.coords = target.coords + 0.029 * target.coords.sin()
    expected = tmol.pack_rotamers(
        target,
        _orientation(target),
        PreparedOptHTask(target, flip_NHQ=False),
        seed=42,
        anneal_device=torch_device,
    )
    _exact(bound._opth(target.coords, seed=42), expected.coords)
    live = _leaf(expected.coords, dtype=torch.float64)
    _check_grad(bound.scorer(live), _render_whole(target)(live), live)


def test_bound_dunbrack_shares_fused_indices(default_database, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    score = _weighted_score(torch_device, default_database, dunbrack_rot=1.0)
    params = ScoringTensorParameters()
    plan = _plan(pose, params, scorer=score)
    params = params.to(torch_device)
    original = params.nbytes
    with torch.inference_mode():
        a = plan.bind(params, dtype=torch.float32).scorer
    b = plan.bind(params, dtype=torch.float32).scorer
    # Size and stride tables remain int64 for standalone scoring.
    direct = [
        t
        for t in a.term_modules[0].term_parameters
        if isinstance(t, torch.Tensor) and t.dtype == torch.int64
    ]
    assert direct and params.nbytes == original + sum(t.nbytes // 2 for t in direct)
    for scorer in (a, b):
        tail = scorer._whole_pose_plan._tail_f32
        for table in params._derived.values():
            assert table.dtype == torch.int32 and any(table.is_set_to(t) for t in tail)
    coords = _leaf(pose.coords)
    _check_grad(a(coords), b(coords, sum_terms=False).sum(dim=0), coords)


def test_fused_indices_reject_overflow_before_caching():
    params = ScoringTensorParameters()
    key = params._add(torch.tensor([2**31], dtype=torch.int64))
    with pytest.raises(OverflowError, match="int32"):
        params._resolve(key, torch.int32)
    assert not params._derived


def test_bound_bonded_terms_share_rotamer_indices(default_database, torch_device):
    pose, rots, live, params, state = _export_rotamer_scorer(
        _seq_pose("LSVL", torch_device),
        default_database,
        torch_device,
        cart_lengths=1.0,
        gen_torsions=0.75,
    )
    # An empty group table also denotes independent sampling.
    empty = torch.empty((0, 0), dtype=torch.int32, device="cpu")
    for term in state["terms"]:
        state["tensors"][term["common"][11][1]] = empty.clone()
    with torch.inference_mode():
        bound, _, owned = etp._bind_scorer(
            state, params.to(torch_device), torch.float32
        )

    x = _leaf(rots.coords, dtype=torch.float64)
    indices = [
        _eval_sparse_pair(fixed, fresh, x)
        for fixed, fresh in zip(bound.term_modules, live.term_modules, strict=True)
    ]
    assert indices[0].is_set_to(indices[1])
    # Charge the two dispatch tables once across both terms.
    dispatch = bound.term_modules[0]._static_tail_f32[-3:-1]
    cost = bound.weights.nbytes + sum(t.nbytes for t in dispatch)
    assert owned == (cost if torch_device.type == "cuda" else 0)


@pytest.mark.parametrize(
    "path,channel",
    [
        ("disulfide/6dmz_3_47_ld.cif", tmol.ScoreType.disulfide),
        (
            "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
            tmol.ScoreType.metal_coordination,
        ),
    ],
)
def test_bound_connection_rotamers(path, channel, torch_device):
    pose, db = _load_pose_db(DATA / path, torch_device)
    pose, rots, live, params, state = _export_rotamer_scorer(
        pose, db, torch_device, **{channel.name: 1.0}
    )
    bound, _, _ = etp._bind_scorer(state, params.to(torch_device), torch.float32)
    x = rots.coords.detach().double()
    for coords in (x, x + 0.013 * x.sin()):
        coords.requires_grad_()
        _eval_sparse_pair(
            bound.term_modules[0], live.term_modules[0], coords, check_static_tail=True
        )


def test_lk_ball_direct_calls_match_rendered_tables(
    ubq_pdb, default_database, torch_device
):
    pose, rots = repack_rotamers(tmol, _ubq(ubq_pdb, torch_device, 6), default_database)
    term = tmol.score.LKBallEnergyTerm(default_database, device=torch_device)
    pbt = pose.packed_block_types
    lk = term.setup_packed_block_types(pbt)
    term.setup_poses(pose)
    # Before portable scoring the last three term arguments were objects.
    tables = (pose, pbt.hbpbt_params, lk)
    whole = term.render_whole_pose_scoring_module(pose)
    sparse = term.render_rotamer_scoring_module(pose, rots)
    coords = _leaf(pose.coords, dtype=torch.float64)
    direct, _ = term.pose_score_lk_ball(
        coords.flatten(0, 1),
        *whole.common_parameters,
        *tables,
        False,
        whole._empty_block_neighbors,
    )
    _check_grad(direct, whole(coords), coords)
    coords = _leaf(rots.coords, dtype=torch.float64)
    tail = sparse._static_tail_for_coords(coords)
    for params in (tables, tail[len(sparse.common_parameters) : -1]):
        expected, indices = sparse(coords)
        direct, pairs = term.rotamer_score_lk_ball(
            coords, *sparse.common_parameters, *params, True, indices
        )
        assert_close(pairs, indices)
        _check_grad(direct, expected, coords)


def test_opth_water_cache_lifetime(torch_device):
    pose = _seq_pose("ASL", torch_device)
    packed = _bound(pose, opt_h=_DEFAULT, device=torch_device)._opth
    term = _term_module(packed.scorer, "LKBall")
    scorer = term.term_score_poses
    with torch.no_grad():
        coords = packed.conformers.build(pose.coords)
        term(coords)
        first = weakref.ref(scorer._cache[-1])
        term(coords)
        assert scorer._cache[-1] is first()
        coords.add_(0.01)
        term(coords)
        assert first() is None
        second = weakref.ref(scorer._cache[-1])
        del coords
        assert second() is None


def test_cpu_plan_export_stays_on_cpu_with_automatic_offload(ubq_pdb, monkeypatch):
    pose = _ubq(ubq_pdb, torch.device("cpu"), 12)
    monkeypatch.setattr(tmol.ScoreFunction, "_mps_offload_plan", pytest.fail)
    plan = _plan(pose, opt_h=_DEFAULT)
    assert plan._state["packing"] is not None
    assert plan.bind().source_heavy_to_packed.device.type == "cpu"


@requires_cuda
def test_cuda_cache_budget_includes_prepared_opth_indices(ubq_pdb, tmp_path):
    root = EnergyTensorStore.from_poses(
        tmp_path, {"a": _ubq(ubq_pdb, torch.device("cpu"))}
    )
    with EnergyTensorStore(root, device="cuda", dtype=torch.float32) as store:
        bound = store["a"]
        record, opth = (
            bound.source_heavy_to_packed.untyped_storage().nbytes(),
            bound._opth,
        )
        conf = opth.conformers
        indices = (opth._layout, *opth._ig, conf._conformer_ids, conf._original_ids)
        cost = bound._owned_gpu_bytes()
        assert cost >= record + sum(t.nbytes for t in indices)
        assert store.stats()["cached_gpu_bytes"] == cost
        # A plan can be scored even if it is too large to retain.
        store.clear_cache()
        for limit, metric, want in (
            (cost - 1, "cached_entries", 0),
            (cost, "cached_gpu_bytes", cost),
        ):
            store.max_cached_gpu_bytes = limit
            assert store["a"].n_heavy == bound.n_heavy and store.stats()[metric] == want


@requires_cuda
def test_cuda_prefetched_record_tracks_consumer_stream(tmp_path, monkeypatch):
    root = EnergyTensorStore.from_poses(
        tmp_path, {"a": _seq_pose("LSVL", "cpu")}, optimize_hydrogens=False
    )
    consumer = torch.cuda.Stream()
    recorded, record = set(), torch.Tensor.record_stream

    def observe(tensor, stream):
        recorded.add((tensor.untyped_storage().data_ptr(), stream))
        return record(tensor, stream)

    with (
        torch.cuda.stream(consumer),
        EnergyTensorStore(root, device="cuda", max_cached_gpu_bytes=0) as store,
    ):
        monkeypatch.setattr(torch.Tensor, "record_stream", observe)
        store.prefetch(["a"])
        storage = store["a"].source_heavy_to_packed.untyped_storage()
        assert (storage.data_ptr(), consumer) in recorded


def test_batch_stream_ownership():
    from tmol.score._energy_tensor_store import _pose_streams

    keys, pool = ["idle", "a", "b", "a", "c"], [object(), object(), object()]
    assert _pose_streams(keys, []) == [None] * len(keys)
    assert _pose_streams(keys, pool) == [pool[0], pool[1], pool[2], pool[1], pool[0]]


def test_value_and_grad_inference_and_graph_buffers(torch_device):
    def score(inputs, *args):
        coords, weights, offset = inputs
        return coords.sum() * weights + offset, coords * weights

    plan = WholePosePlan(
        score,
        **dict.fromkeys(("term_mask", "base_flags", "shared_reach"), 0),
        **dict.fromkeys(("head_f32", "tail_f32", "extra_terms"), ()),
        slot_src=torch.zeros(1, dtype=torch.long, device=torch_device),
        slot_mask=torch.ones(1, device=torch_device),
        coordinate_shape=(2, 1, 3),
        device=torch_device,
    )
    coords = torch.ones(2, 1, 3, device=torch_device, requires_grad=True)
    weights, offset = coords.new_ones(1), coords.new_ones(2)

    def run(x, w, off):
        energy, grad = plan.value_and_grad(x, w, frozen_offset=off, use_graph=True)
        assert_close(energy, x.detach().sum() * w + off)
        assert_close(grad, x.detach() * w)

    with torch.inference_mode():
        run(coords, weights, offset)
        inf = coords.clone(), weights.clone(), offset.clone()
    for args in (
        (inf[0], weights, offset),
        (coords, inf[1], offset),
        (coords, weights, inf[2]),
    ):
        run(*args)
    assert not plan._vg_graphs
    if coords.is_cuda:
        with torch.enable_grad():
            run(coords, weights, offset)
            weights.add_(1)
            offset.add_(3)
            run(coords * 2, weights, offset)
            run(coords + 1, weights.clone(), offset.clone())
            run(coords, weights, offset[:, None])
        assert len(plan._vg_graphs) == 2
        assert all(
            not e[1].requires_grad and e[1].grad_fn is None
            for e in plan._vg_graphs.values()
        )


def test_parameter_dedup_detects_in_place_edits_and_version_bumps(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    live, params = _ref_scorer(pose), ScoringTensorParameters()
    first = _plan(pose, params, scorer=live)
    # Bypass autograd version tracking via .data to verify custom scorers still compare exact bytes.
    live.term_modules[0].term_parameters[1].data.add_(3.0)
    second = _plan(pose, params, scorer=live)
    on_dev = params.to(torch_device)
    b1, b2 = (p.bind(on_dev, dtype=torch.float32) for p in (first, second))
    assert not torch.allclose(b1(b1.heavy_coords(pose)), b2(b2.heavy_coords(pose)))

    # Default-table version cache must miss after in-place updates and ignore inference tensors.
    def f32(n):
        return torch.arange(n, dtype=torch.float32, device=torch_device)

    raw = f32(8)
    params._trust_default_tables = True
    k1 = params._add(raw, slot=("test", 0))
    raw.add_(1.0)
    assert params._add(raw, slot=("test", 0)) != k1
    with torch.inference_mode():
        k_inf = params._add(f32(8), slot=("test", 1))
    assert k_inf == k1 and not params._tables[k_inf].is_inference()

    def _assert_dedup(tensor, slot):
        params._trust_default_tables = True
        k_a = params._add(tensor, slot=slot)
        assert params._add(tensor, slot=slot) == k_a
        params._trust_default_tables = False
        assert params._add(tensor, slot=slot) == k_a

    # Strided singleton (1,) with stride (3,) must not crash byte comparison.
    strided = f32(6)[::3][:1]
    assert strided.shape == (1,) and strided.stride() == (3,)
    _assert_dedup(strided, ("strided", 0))

    # Contiguous FP32 view with 8-byte-aligned data_ptr() but 4-byte storage_offset().
    if torch_device.type == "cpu":
        shifted = torch.from_numpy(np.arange(16, dtype=np.float32)[1:])[1:]
        assert shifted.storage_offset() * shifted.element_size() == 4
        _assert_dedup(shifted, ("shifted", 0))


def test_default_table_cache_detects_cross_wrapper_shared_storage_edits(torch_device):
    pose = _seq_pose("ASL", torch_device)
    base_bound = _bound(pose, dtype=torch.float32)
    heavy = base_bound.heavy_coords(pose)
    base_score, public = base_bound(heavy), _render_whole(pose)
    target = _term_module(public, "BackboneTorsion").term_parameters[9]
    saved = target.detach().clone()
    try:
        with torch.no_grad():
            target.add_(10.0)
        edited_plan = _plan(pose)
        edited = edited_plan.bind(dtype=torch.float32)(heavy)
        assert not torch.allclose(edited, base_score)
        coords_mod = etp._BoundCoordinates(
            edited_plan._state, edited_plan._parameters(None, torch_device)
        )
        assert torch.allclose(edited, public(coords_mod.complete(heavy)), atol=1e-4)
        target.data.add_(5.0)
        assert not torch.allclose(_bound(pose, dtype=torch.float32)(heavy), edited)
    finally:
        with torch.no_grad():
            target.copy_(saved)


@pytest.mark.parametrize(
    "make_alias",
    [
        lambda p: p,
        lambda p: p.to("cpu"),
        copy.copy,
        lambda p: pickle.loads(ForkingPickler.dumps(p)),
    ],
)
def test_inline_plan_and_aliases_verify_tables_on_bind(make_alias):
    plan = _plan(_seq_pose("ASL"))
    alias = make_alias(plan)
    bound = alias.bind(dtype=torch.float32)
    with torch.no_grad():
        _term_module(bound.scorer, "BackboneTorsion").term_parameters[9].add_(10.0)
    for target in (plan, alias) if alias is not plan else (plan,):
        with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
            target.bind(dtype=torch.float32)


def test_default_table_cache_hits_on_warm_cpu_export():
    pose, hashed_bytes, real_hash = _seq_pose("ASL"), [], etp.array_sha256_key

    def _counting_hash(arr):
        hashed_bytes.append(arr.nbytes)
        return real_hash(arr)

    _plan(pose)
    with patch.object(etp, "array_sha256_key", side_effect=_counting_hash):
        assert _plan(pose) is not None and sum(hashed_bytes) < 4096


@attr.s(frozen=True, slots=True)
class _SlottedParameterDatabase(tmol.ParameterDatabase):
    label: str = attr.ib(default="custom")


def test_default_scorer_cache_respects_default_dtype_and_releases_replaced_db():
    def _default_scorer(pose=None):
        p = _seq_pose("ASL") if pose is None else pose
        return EnergyTensorPlan._module_cls._default_scorer(
            backend_for_pose(p), "beta2016", torch.device("cpu")
        )

    def unpickle(obj):
        return pickle.loads(pickle.dumps(obj, protocol=5))

    scorers = {}
    for dtype in (torch.float32, torch.float64):
        with _default_dtype(dtype):
            pose = _seq_pose("ASL")
            scorers[dtype], plan = _default_scorer(pose), _plan(pose)
            w = plan._state["inline_tables"][plan._state["scoring"]["weights"][1]]
            assert w.dtype == torch.float32
    assert scorers[torch.float64] is not scorers[torch.float32]
    with _default_dtype(torch.float32):
        assert _default_scorer() is scorers[torch.float32]

    db = tmol.ParameterDatabase.get_default()
    restored, copied_db = unpickle(db), copy.copy(db)
    assert restored.chemical is not None and restored.scoring is not None
    sub_db = _SlottedParameterDatabase(
        scoring=db.scoring, chemical=db.chemical, label="slotted-tag"
    )
    object.__setattr__(sub_db, "_default_plan_scorers", {"k": object()})
    cloned_subs = (copy.copy(sub_db), copy.deepcopy(sub_db), unpickle(sub_db))
    assert all(
        "_default_plan_scorers" not in o.__dict__
        for o in (restored, copied_db, *cloned_subs)
    )
    assert all(c.label == "slotted-tag" for c in cloned_subs)

    prev_default = tmol.ParameterDatabase.__dict__.get("_default")
    alt_db = tmol.ParameterDatabase._load_default()
    db_ref = weakref.ref(alt_db)
    try:
        tmol.ParameterDatabase._default = copied_db
        assert _default_scorer().param_db is copied_db
        tmol.ParameterDatabase._default = alt_db
        assert _plan(_seq_pose("ASL")) is not None
    finally:
        tmol.ParameterDatabase._default = prev_default
    del alt_db
    gc.collect()
    assert db_ref() is None


def test_seal_converts_legacy_pt_shard_renamed_to_bin(tmp_path):
    pose, root = _seq_pose("ASL"), tmp_path / "legacy_store"
    EnergyTensorStore.from_poses(
        root, {"a": pose}, optimize_hydrogens=False, seal=False
    )
    shard = root / "parameter_shards" / "parameters-0-of-1.bin"
    assert is_zstd_tensor_record(shard)
    params = ScoringTensorParameters()
    _plan(pose, params)
    legacy_pt = tmp_path / "legacy.pt"
    params.save(legacy_pt)
    assert not is_zstd_tensor_record(legacy_pt)
    shard.write_bytes(legacy_pt.read_bytes())
    assert not is_zstd_tensor_record(shard)

    EnergyTensorStore.seal(root)
    assert is_zstd_tensor_record(root / "parameters.bin")
    with EnergyTensorStore(root, device="cpu", dtype=torch.float32) as store:
        heavy = store["a"].heavy_coords(pose)
        assert torch.isfinite(store.score_batch(["a"], heavy[None])).all()
