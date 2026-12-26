"""Torch-specific integration with native packing, autograd and direct scoring."""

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
from tmol.score import EnergyTensorPlan, EnergyTensorStore, ScoringTensorParameters
from tmol.score._energy_tensor_plan import _bind_scorer, _export_scorer
from tmol.score._whole_pose_plan import WholePosePlan
from tmol_core.runtime import backend_for_pose
from tmol_core.scoring.tensor_energy import is_zstd_tensor_record
from tmol.tests import requires_cuda
from tmol.tests.ligand.complexes import load_target_pose


def _orientation(pose):
    backend = backend_for_pose(pose)
    return backend.opth_score_function(backend.default_param_db(), device=pose.device)


def _check_grad(actual, expected, x):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.autograd.grad(expected.sum(), x)[0],
        rtol=1e-5,
        atol=1e-8,
    )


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
            torch.testing.assert_close(
                bound._opth.conformers.build(built), rots.coords, rtol=0, atol=0
            )
        fresh = bound.complete(x)
        torch.testing.assert_close(fresh, built, rtol=0, atol=0)
        actual = bound.optimize_hydrogens(fresh, seed=73)
        torch.testing.assert_close(actual[0, source], x, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected.coords, rtol=0, atol=1e-5)
        probe = actual.detach().sin()
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, probe)[0],
            torch.autograd.grad(expected.coords, x, probe)[0],
            rtol=1e-5,
            atol=1e-5,
        )


def test_coordinate_modules_survive_inference_mode(tmp_path, torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    reference = EnergyTensorPlan.from_pose(pose).bind()
    x = reference.heavy_coords(pose).detach().requires_grad_()
    with torch.inference_mode():
        leaf = tmol.score.render_leaf_atom_module(pose)
        opth = tmol.score.render_opt_h_module(pose.clone())
        opth.save(tmp_path / "opth.bin")
        restored = tmol.score.TensorModule.load(
            tmp_path / "opth.bin", device=torch_device
        )
        plan = EnergyTensorPlan.from_pose(pose)
        plan.save(tmp_path / "plan.bin")
        loaded = EnergyTensorPlan.load(tmp_path / "plan.bin", device=torch_device)
        bound = plan.to(torch_device).bind()
        torch.testing.assert_close(opth(leaf(x)), restored(leaf(x)))
        torch.testing.assert_close(loaded(x), bound(x))

    for module in (opth, restored):
        expected = reference.optimize_hydrogens(reference.complete(x))
        _check_grad(module(leaf(x)), expected, x)
    _check_grad(bound(x), reference(x), x)
    _check_grad(loaded(x), reference(x), x)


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
        x = (h + 0.01).requires_grad_()
        y = (h - 0.02).requires_grad_()
        # No re-rendering or I/O on the hot path. The second call must not
        # overwrite the first gradient, even if a CUDA reduction rounds differently.
        for name in (
            "render_whole_pose_scoring_module",
            "render_rotamer_scoring_module",
        ):
            monkeypatch.setattr(tmol.ScoreFunction, name, pytest.fail)
        monkeypatch.setattr(torch, "load", pytest.fail)
        losses, expected = [], []
        for h_i, weight in ((x, 0.7), (y, 1.3)):
            loss = weight * bound(h_i, seed=19)
            expected.append(
                torch.autograd.grad(loss, h_i, retain_graph=True)[0].clone()
            )
            losses.append(loss)
        torch.testing.assert_close(
            torch.autograd.grad(losses, (x, y)), tuple(expected), rtol=0, atol=0
        )
        torch.testing.assert_close(bound(h), direct(h))


def test_plan_uses_fresh_default_weights(default_database, torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    shared = tmol.beta2016_score_function(device=torch_device)
    standard = tmol.beta2016_score_function(default_database, device=torch_device)
    channel = tmol.ScoreType.fa_ljrep
    initial = float(shared.get_weight(channel))

    def weights(scorer=None):
        plan = EnergyTensorPlan.from_pose(pose, scorer=scorer, optimize_hydrogens=False)
        return plan.bind(dtype=pose.coords.dtype).scorer.weights.flatten()

    try:
        shared.set_weight(channel, 0.2 * initial)
        torch.testing.assert_close(weights(shared), shared.weights_tensor())
        torch.testing.assert_close(weights(), standard.weights_tensor())
    finally:
        shared.set_weight(channel, initial)


def test_bound_plan_prepares_weights_even_with_hooks(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    record = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    calls = []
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

    torch.testing.assert_close(bound(heavy), expected)
    assert plan._pw_cache[3] is packed


def test_fork_reuses_term_setup_with_independent_execution(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    original = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False).bind()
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
    torch.testing.assert_close(original(h), expected)


def test_bound_score_differentiates_coordinates_and_weights(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    bound = EnergyTensorPlan.from_pose(pose).bind(dtype=torch.float32)
    h = bound.heavy_coords(pose).detach().requires_grad_()
    weights = bound.scorer.weights.requires_grad_()

    full = bound.optimize_hydrogens(bound.complete(h), seed=19)
    expected = bound.scorer(full)
    actual = bound(h, seed=19)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (h, weights)),
        torch.autograd.grad(expected.sum(), (h, weights)),
    )


def test_mixed_parameter_bundle(dna_pdb, torch_device, tmp_path):
    params = ScoringTensorParameters()
    cases = []
    for path in (
        dna_pdb,
        DATA / "disulfide/6dmz_3_47_ld.cif",
        DATA / "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
        None,
    ):
        if path is None:
            pose, db = load_target_pose("cdk2", device=torch_device)
        else:
            pose, ctx = tmol.pose_stack_from_file(
                path,
                device=torch_device,
                optimize_hydrogens=False,
                prepare_ligands=True,
                return_context=True,
                missing_density_distance_threshold=0.0,
            )
            db = ctx.parameter_database
        score = tmol.beta2016_score_function(
            db, device=torch_device
        ).render_whole_pose_scoring_module(pose)
        x = pose.coords.double()
        record = _export_scorer(score, tuple(x.shape), params)
        cases.append((record, score, (x + 0.013 * x.sin()).requires_grad_()))
    path = tmp_path / "parameters.bin"
    params.save(path)
    loaded = ScoringTensorParameters.load(path, device=torch_device)
    for record, live, x in cases:
        scorer, _, _ = _bind_scorer(record, loaded, torch.float64)
        kw = dict(sum_terms=False, apply_weights=False)
        _check_grad(scorer(x, **kw), live(x, **kw), x)
    term = next(t for t in live.term_modules if hasattr(t, "term_score_poses"))
    with (
        patch.object(term, "term_score_poses", lambda *a: None),
        pytest.raises(ValueError, match="Unsupported"),
    ):
        _export_scorer(live, tuple(x.shape), params)


def test_cpu_export_owns_term_tables(tmp_path):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device="cpu")
    score = tmol.ScoreFunction(tmol.ParameterDatabase.get_default(), device="cpu")
    score.set_weight(tmol.ScoreType.ref, 1.0)
    live = score.render_whole_pose_scoring_module(pose)
    expected = live(pose.coords).clone()
    portable = tmol.score.render_scoring_module(pose, live)
    plan = EnergyTensorPlan.from_pose(pose, scorer=live, optimize_hydrogens=False)
    before = plan.save(tmp_path / "plan.bin")

    # Neither the source module nor the pose should alias the exported tables.
    live.term_modules[0].term_parameters[1].add_(9)
    pose.block_coord_offset.zero_()
    pose.inter_residue_connections.fill_(-1)
    pose.block_type_ind.zero_()
    assert plan.save(tmp_path / "plan.bin") == before
    torch.testing.assert_close(portable(pose.coords), expected)
    bound = plan.bind(dtype=torch.float32)
    torch.testing.assert_close(bound.scorer(pose.coords), expected)


def test_rendered_scorer_preserves_opth_database(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 18)
    db = isolated_charge_database(default_database, 0.5)
    score = tmol.ScoreFunction(db, device=torch_device)
    score.set_weight(tmol.ScoreType.ref, 1)
    live = score.render_whole_pose_scoring_module(pose, _allow_mps_offload=False)

    def orient(scorer):
        plan = EnergyTensorPlan.from_pose(pose, scorer=scorer)
        return plan.bind(dtype=torch.float32).optimize_hydrogens(pose.coords, seed=0)

    # Even though the final score uses only ref, OptH needs the custom charges.
    torch.testing.assert_close(orient(live), orient(score), rtol=0, atol=0)
    del score, db
    gc.collect()
    with pytest.raises(ValueError, match="orientation_score"):
        EnergyTensorPlan.from_pose(pose, scorer=live)
    EnergyTensorPlan.from_pose(pose, scorer=live, orientation_score=_orientation(pose))


def test_export_checks_rendered_pose_topology(torch_device):
    a, b = (
        tmol.extended_pose_stack_from_sequences(seq, device=torch_device)
        for seq in ("LAA", "IAA")
    )
    assert a.coords.shape == b.coords.shape
    score = tmol.ScoreFunction(
        tmol.ParameterDatabase.get_default(), device=torch_device
    )
    score.set_weight(tmol.ScoreType.ref, 1.0)
    scorer = score.render_whole_pose_scoring_module(a)
    # Cloning the layout and moving the atoms are both safe.
    moved = a.clone()
    moved.coords += 0.1
    portable = tmol.score.render_scoring_module(moved, scorer)
    torch.testing.assert_close(portable(moved.coords), scorer(a.coords))

    with pytest.raises(ValueError, match="topology"):
        tmol.score.render_scoring_module(b, scorer)
    with pytest.raises(ValueError, match="topology"):
        EnergyTensorPlan.from_pose(b, scorer=scorer, optimize_hydrogens=False)

    # The rendered reference energies are stale even if the indices are shared.
    a.block_type_ind.copy_(b.block_type_ind)
    with pytest.raises(ValueError, match="topology"):
        tmol.score.render_scoring_module(a, scorer)


@pytest.mark.parametrize("include_frozen", [False, True])
def test_export_rejects_masked_scorer(ubq_pdb, torch_device, include_frozen):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    sfxn = tmol.beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(
        pose,
        movable_blocks=block_mask(pose, [3, 4]),
        include_frozen_energy=include_frozen,
        _allow_mps_offload=False,
    )
    with pytest.raises(ValueError, match="movable_blocks"):
        tmol.score.render_scoring_module(pose, scorer)
    with pytest.raises(ValueError, match="movable_blocks"):
        EnergyTensorPlan.from_pose(pose, scorer=scorer, optimize_hydrogens=False)


def test_cpu_export_matches_live_packing(ubq_pdb, tmp_path, torch_device):
    pose = pdb_fragment(tmol, ubq_pdb, torch.device("cpu"), 18)
    path = tmp_path / "cpu.bin"
    EnergyTensorPlan.from_pose(pose).save(path)
    bound = EnergyTensorPlan.load(path, device=torch_device)
    target = pdb_fragment(tmol, ubq_pdb, torch_device, 18)
    target.coords = target.coords + 0.029 * target.coords.sin()
    expected = tmol.pack_rotamers(
        target,
        _orientation(target),
        PreparedOptHTask(target, flip_NHQ=False),
        seed=42,
        anneal_device=torch_device,
    )
    actual = bound._opth(target.coords, seed=42)
    torch.testing.assert_close(actual, expected.coords, rtol=0, atol=0)
    score = tmol.beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(target)
    live = expected.coords.detach().double().requires_grad_()
    _check_grad(bound.scorer(live), score(live), live)


def test_bound_dunbrack_shares_fused_indices(default_database, torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    score = tmol.ScoreFunction(default_database, device=torch_device)
    score.set_weight(tmol.ScoreType.dunbrack_rot, 1.0)
    params = ScoringTensorParameters()
    plan = EnergyTensorPlan.from_pose(
        pose, params, scorer=score, optimize_hydrogens=False
    )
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
    coords = pose.coords.detach().requires_grad_()
    _check_grad(a(coords), b(coords, sum_terms=False).sum(dim=0), coords)


def test_fused_indices_reject_overflow_before_caching():
    params = ScoringTensorParameters()
    key = params._add(torch.tensor([2**31], dtype=torch.int64))
    with pytest.raises(OverflowError, match="int32"):
        params._resolve(key, torch.int32)
    assert not params._derived


def test_bound_bonded_terms_share_rotamer_indices(default_database, torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    pose, rots = repack_rotamers(tmol, pose, default_database)
    score = tmol.ScoreFunction(default_database, device=torch_device)
    score.set_weight(tmol.ScoreType.cart_lengths, 1.0)
    score.set_weight(tmol.ScoreType.gen_torsions, 0.75)
    live = score.render_rotamer_scoring_module(pose, rots)
    params = ScoringTensorParameters()
    state = _export_scorer(live, tuple(rots.coords.shape), params)
    # An empty group table also denotes independent sampling.
    for term in state["terms"]:
        _, key = term["common"][11]
        state["tensors"][key] = torch.empty((0, 0), dtype=torch.int32, device="cpu")
    with torch.inference_mode():
        bound, _, owned = _bind_scorer(state, params.to(torch_device), torch.float32)

    x = rots.coords.detach().double().requires_grad_()
    indices = []
    for fixed, fresh in zip(bound.term_modules, live.term_modules, strict=True):
        actual, pairs = fixed(x)
        expected, reference = fresh(x)
        torch.testing.assert_close(pairs, reference)
        _check_grad(actual, expected, x)
        indices.append(pairs)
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
    pose, ctx = tmol.pose_stack_from_file(
        DATA / path, device=torch_device, optimize_hydrogens=False, return_context=True
    )
    pose, rots = repack_rotamers(tmol, pose, ctx.parameter_database)
    score = tmol.ScoreFunction(ctx.parameter_database, device=torch_device)
    score.set_weight(channel, 1.0)
    live = score.render_rotamer_scoring_module(pose, rots)
    params = ScoringTensorParameters()
    state = _export_scorer(live, tuple(rots.coords.shape), params)
    bound, _, _ = _bind_scorer(state, params.to(torch_device), torch.float32)
    x = rots.coords.detach().double()
    for coords in (x, x + 0.013 * x.sin()):
        coords.requires_grad_()
        actual, pairs = bound.term_modules[0](coords)
        expected, reference = live.term_modules[0](coords)
        assert pairs.numel() and pairs.is_set_to(
            bound.term_modules[0]._static_tail_f32[-3]
        )
        torch.testing.assert_close(pairs, reference)
        _check_grad(actual, expected, coords)


def test_lk_ball_direct_calls_match_rendered_tables(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 6)
    pose, rots = repack_rotamers(tmol, pose, default_database)
    term = tmol.score.LKBallEnergyTerm(default_database, device=torch_device)
    pbt = pose.packed_block_types
    lk = term.setup_packed_block_types(pbt)
    term.setup_poses(pose)
    # Before portable scoring the last three term arguments were objects.
    tables = (pose, pbt.hbpbt_params, lk)
    whole = term.render_whole_pose_scoring_module(pose)
    sparse = term.render_rotamer_scoring_module(pose, rots)
    coords = pose.coords.double().requires_grad_()
    direct, _ = term.pose_score_lk_ball(
        coords.flatten(0, 1),
        *whole.common_parameters,
        *tables,
        False,
        whole._empty_block_neighbors,
    )
    _check_grad(direct, whole(coords), coords)
    coords = rots.coords.double().requires_grad_()
    tail = sparse._static_tail_for_coords(coords)
    for params in (tables, tail[len(sparse.common_parameters) : -1]):
        expected, indices = sparse(coords)
        direct, pairs = term.rotamer_score_lk_ball(
            coords, *sparse.common_parameters, *params, True, indices
        )
        torch.testing.assert_close(pairs, indices)
        _check_grad(direct, expected, coords)


def test_opth_water_cache_lifetime(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch_device)
    packed = EnergyTensorPlan.from_pose(pose).bind(device=torch_device)._opth
    term = next(t for t in packed.scorer.term_modules if t.classname == "LKBall")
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
    pose = pdb_fragment(tmol, ubq_pdb, torch.device("cpu"), 12)

    monkeypatch.setattr(tmol.ScoreFunction, "_mps_offload_plan", pytest.fail)
    plan = EnergyTensorPlan.from_pose(pose)
    assert plan._state["packing"] is not None
    assert plan.bind().source_heavy_to_packed.device.type == "cpu"


@requires_cuda
def test_cuda_cache_budget_includes_prepared_opth_indices(ubq_pdb, tmp_path):
    pose = pdb_fragment(tmol, ubq_pdb, torch.device("cpu"))
    root = EnergyTensorStore.from_poses(tmp_path, {"a": pose})
    with EnergyTensorStore(root, device="cuda", dtype=torch.float32) as store:
        bound = store["a"]
        record = bound.source_heavy_to_packed.untyped_storage().nbytes()
        opth = bound._opth
        indices = (
            opth._layout,
            *opth._ig,
            opth.conformers._conformer_ids,
            opth.conformers._original_ids,
        )
        cost = bound._owned_gpu_bytes()
        assert cost >= record + sum(t.nbytes for t in indices)
        assert store.stats()["cached_gpu_bytes"] == cost
        # A plan can be scored even if it is too large to retain.
        store.clear_cache()
        store.max_cached_gpu_bytes = cost - 1
        assert store["a"].n_heavy == bound.n_heavy
        assert store.stats()["cached_entries"] == 0
        store.max_cached_gpu_bytes = cost
        assert store["a"].n_heavy == bound.n_heavy
        assert store.stats()["cached_gpu_bytes"] == cost


@requires_cuda
def test_cuda_prefetched_record_tracks_consumer_stream(tmp_path, monkeypatch):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device="cpu")
    root = EnergyTensorStore.from_poses(tmp_path, {"a": pose}, optimize_hydrogens=False)
    consumer = torch.cuda.Stream()
    recorded = set()
    record = torch.Tensor.record_stream

    def observe(tensor, stream):
        recorded.add((tensor.untyped_storage().data_ptr(), stream))
        return record(tensor, stream)

    with (
        torch.cuda.stream(consumer),
        EnergyTensorStore(root, device="cuda", max_cached_gpu_bytes=0) as store,
    ):
        monkeypatch.setattr(torch.Tensor, "record_stream", observe)
        store.prefetch(["a"])
        bound = store["a"]
        storage = bound.source_heavy_to_packed.untyped_storage()
        assert (storage.data_ptr(), consumer) in recorded


def test_batch_stream_ownership():
    from tmol.score._energy_tensor_store import _pose_streams

    keys = ["idle", "a", "b", "a", "c"]
    assert _pose_streams(keys, []) == [None] * len(keys)
    pool = [object(), object(), object()]
    streams = _pose_streams(keys, pool)
    assert streams == [pool[0], pool[1], pool[2], pool[1], pool[0]]


def test_value_and_grad_inference_and_graph_buffers(torch_device):
    def score(inputs, *args):
        coords, weights, offset = inputs
        return coords.sum() * weights + offset, coords * weights

    plan = WholePosePlan(
        score,
        term_mask=0,
        base_flags=0,
        shared_reach=0,
        slot_src=torch.zeros(1, dtype=torch.long, device=torch_device),
        slot_mask=torch.ones(1, device=torch_device),
        head_f32=(),
        tail_f32=(),
        extra_terms=(),
        coordinate_shape=(2, 1, 3),
        device=torch_device,
    )
    coords = torch.ones(2, 1, 3, device=torch_device, requires_grad=True)
    weights = coords.new_ones(1)
    offset = coords.new_ones(2)

    def run(x, w, off):
        energy, grad = plan.value_and_grad(x, w, frozen_offset=off, use_graph=True)
        torch.testing.assert_close(energy, x.detach().sum() * w + off)
        torch.testing.assert_close(grad, x.detach() * w)

    with torch.inference_mode():
        run(coords, weights, offset)
        inferred = coords.clone(), weights.clone(), offset.clone()
    run(inferred[0], weights, offset)
    run(coords, inferred[1], offset)
    run(coords, weights, inferred[2])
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
        for entry in plan._vg_graphs.values():
            assert not entry[1].requires_grad and entry[1].grad_fn is None


def test_parameter_dedup_detects_in_place_edits_and_version_bumps(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("LSVL", device=torch_device)
    score = tmol.ScoreFunction(
        tmol.ParameterDatabase.get_default(), device=torch_device
    )
    score.set_weight(tmol.ScoreType.ref, 1.0)
    live = score.render_whole_pose_scoring_module(pose)
    params = ScoringTensorParameters()
    first = EnergyTensorPlan.from_pose(
        pose, params, scorer=live, optimize_hydrogens=False
    )
    # Bypass autograd version tracking via .data to verify custom scorers still compare exact bytes.
    live.term_modules[0].term_parameters[1].data.add_(3.0)
    second = EnergyTensorPlan.from_pose(
        pose, params, scorer=live, optimize_hydrogens=False
    )
    on_dev = params.to(torch_device)
    b1 = first.bind(on_dev, dtype=torch.float32)
    b2 = second.bind(on_dev, dtype=torch.float32)
    assert not torch.allclose(b1(b1.heavy_coords(pose)), b2(b2.heavy_coords(pose)))

    # Default-table version cache must miss after in-place updates and ignore inference tensors.
    raw = torch.arange(8, dtype=torch.float32, device=torch_device)
    params._trust_default_tables = True
    k1 = params._add(raw, slot=("test", 0))
    raw.add_(1.0)
    k2 = params._add(raw, slot=("test", 0))
    assert k1 != k2
    with torch.inference_mode():
        inf = torch.arange(8, dtype=torch.float32, device=torch_device)
        k_inf = params._add(inf, slot=("test", 1))
    assert k_inf == k1
    assert not params._tables[k_inf].is_inference()

    # Strided singleton (1,) with stride (3,) must not crash byte comparison.
    strided = torch.arange(6, dtype=torch.float32, device=torch_device)[::3][:1]
    assert strided.shape == (1,) and strided.stride() == (3,)
    ks1 = params._add(strided, slot=("strided", 0))
    ks2 = params._add(strided, slot=("strided", 0))
    assert ks1 == ks2
    params._trust_default_tables = False
    ks3 = params._add(strided, slot=("strided", 0))
    assert ks3 == ks1

    # Contiguous FP32 view with 8-byte-aligned data_ptr() but 4-byte storage_offset().
    if torch_device.type == "cpu":
        arr = np.arange(16, dtype=np.float32)
        shifted = torch.from_numpy(arr[1:])[1:]
        assert shifted.storage_offset() * shifted.element_size() == 4
        params._trust_default_tables = True
        ko1 = params._add(shifted, slot=("shifted", 0))
        ko2 = params._add(shifted, slot=("shifted", 0))
        assert ko1 == ko2
        params._trust_default_tables = False
        ko3 = params._add(shifted, slot=("shifted", 0))
        assert ko3 == ko1


def test_default_table_cache_detects_cross_wrapper_shared_storage_edits(torch_device):
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch_device)
    base_plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    base_bound = base_plan.bind(dtype=torch.float32)
    heavy = base_bound.heavy_coords(pose)
    base_score = base_bound(heavy)

    public = tmol.beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    bb_term = next(
        tm for tm in public.term_modules if tm.classname == "BackboneTorsion"
    )
    target_param = bb_term.term_parameters[9]
    saved = target_param.detach().clone()
    try:
        with torch.no_grad():
            target_param.add_(10.0)
        edited_plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
        edited_bound = edited_plan.bind(dtype=torch.float32)
        edited_score = edited_bound(heavy)
        assert not torch.allclose(edited_score, base_score)
        expected_live = public(
            tmol.score._energy_tensor_plan._BoundCoordinates(
                edited_plan._state,
                edited_plan._parameters(None, torch_device),
            ).complete(heavy)
        )
        assert torch.allclose(edited_score, expected_live, atol=1e-4)

        target_param.data.add_(5.0)
        edited2 = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False).bind(
            dtype=torch.float32
        )
        assert not torch.allclose(edited2(heavy), edited_score)
    finally:
        with torch.no_grad():
            target_param.copy_(saved)


def test_inline_plan_second_bind_detects_table_mutation():
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch.device("cpu"))
    plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    first = plan.bind(dtype=torch.float32)
    bb_term = next(
        tm for tm in first.scorer.term_modules if tm.classname == "BackboneTorsion"
    )
    with torch.no_grad():
        bb_term.term_parameters[9].add_(1.0)
    with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
        plan.bind(dtype=torch.float32)


@attr.s(frozen=True, slots=True)
class _SlottedParameterDatabase(tmol.ParameterDatabase):
    label: str = attr.ib(default="custom")


def test_inline_plan_copies_and_pickles_verify_tables_on_bind():
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch.device("cpu"))
    for make_alias in (
        lambda p: p.to("cpu"),
        copy.copy,
        lambda p: pickle.loads(ForkingPickler.dumps(p)),
    ):
        plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
        alias = make_alias(plan)
        bound_alias = alias.bind(dtype=torch.float32)
        bb_term = next(
            tm
            for tm in bound_alias.scorer.term_modules
            if tm.classname == "BackboneTorsion"
        )
        with torch.no_grad():
            bb_term.term_parameters[9].add_(10.0)
        with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
            plan.bind(dtype=torch.float32)
        with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
            alias.bind(dtype=torch.float32)


def test_default_table_cache_hits_on_warm_cpu_export():
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch.device("cpu"))
    _ = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    hashed_bytes = []
    real_hash = tmol.score._energy_tensor_plan.array_sha256_key

    def _counting_hash(arr):
        hashed_bytes.append(arr.nbytes)
        return real_hash(arr)

    with patch(
        "tmol.score._energy_tensor_plan.array_sha256_key", side_effect=_counting_hash
    ):
        plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    assert plan is not None
    assert sum(hashed_bytes) < 4096


def test_default_scorer_cache_respects_default_dtype_and_releases_replaced_db():
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        pose32 = tmol.extended_pose_stack_from_sequences(
            "ASL", device=torch.device("cpu")
        )
        scorer32 = EnergyTensorPlan._module_cls._default_scorer(
            backend_for_pose(pose32), "beta2016", torch.device("cpu")
        )
        plan32 = EnergyTensorPlan.from_pose(pose32, optimize_hydrogens=False)
        w32 = plan32._state["inline_tables"][plan32._state["scoring"]["weights"][1]]
        assert w32.dtype == torch.float32

        torch.set_default_dtype(torch.float64)
        pose64 = tmol.extended_pose_stack_from_sequences(
            "ASL", device=torch.device("cpu")
        )
        scorer64 = EnergyTensorPlan._module_cls._default_scorer(
            backend_for_pose(pose64), "beta2016", torch.device("cpu")
        )
        assert scorer64 is not scorer32
        plan64 = EnergyTensorPlan.from_pose(pose64, optimize_hydrogens=False)
        w64 = plan64._state["inline_tables"][plan64._state["scoring"]["weights"][1]]
        assert w64.dtype == torch.float32

        torch.set_default_dtype(torch.float32)
        assert (
            EnergyTensorPlan._module_cls._default_scorer(
                backend_for_pose(pose32), "beta2016", torch.device("cpu")
            )
            is scorer32
        )
    finally:
        torch.set_default_dtype(prev_dtype)

    db = tmol.ParameterDatabase.get_default()
    restored = pickle.loads(pickle.dumps(db, protocol=5))
    assert restored.chemical is not None and restored.scoring is not None
    assert "_default_plan_scorers" not in restored.__dict__

    sub_db = _SlottedParameterDatabase(
        scoring=db.scoring, chemical=db.chemical, label="slotted-tag"
    )
    object.__setattr__(sub_db, "_default_plan_scorers", {"k": object()})
    assert copy.copy(sub_db).label == "slotted-tag"
    assert "_default_plan_scorers" not in copy.copy(sub_db).__dict__
    assert copy.deepcopy(sub_db).label == "slotted-tag"
    assert "_default_plan_scorers" not in copy.deepcopy(sub_db).__dict__
    unpickled_sub = pickle.loads(pickle.dumps(sub_db, protocol=5))
    assert unpickled_sub.label == "slotted-tag"
    assert "_default_plan_scorers" not in unpickled_sub.__dict__

    copied_db = copy.copy(db)
    assert "_default_plan_scorers" not in copied_db.__dict__
    prev_default = tmol.ParameterDatabase.__dict__.get("_default")
    try:
        tmol.ParameterDatabase._default = copied_db
        pose = tmol.extended_pose_stack_from_sequences(
            "ASL", device=torch.device("cpu")
        )
        scorer = EnergyTensorPlan._module_cls._default_scorer(
            backend_for_pose(pose), "beta2016", torch.device("cpu")
        )
        assert scorer.param_db is copied_db
    finally:
        tmol.ParameterDatabase._default = prev_default

    alt_db = tmol.ParameterDatabase._load_default()
    db_ref = weakref.ref(alt_db)
    try:
        tmol.ParameterDatabase._default = alt_db
        pose = tmol.extended_pose_stack_from_sequences(
            "ASL", device=torch.device("cpu")
        )
        plan = EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
        assert plan is not None
        del pose, plan
    finally:
        tmol.ParameterDatabase._default = prev_default
    del alt_db
    gc.collect()
    assert db_ref() is None


def test_seal_converts_legacy_pt_shard_renamed_to_bin(tmp_path):
    pose = tmol.extended_pose_stack_from_sequences("ASL", device=torch.device("cpu"))
    root = tmp_path / "legacy_store"
    EnergyTensorStore.from_poses(
        root, {"a": pose}, optimize_hydrogens=False, seal=False
    )
    shard = root / "parameter_shards" / "parameters-0-of-1.bin"
    assert is_zstd_tensor_record(shard)
    params = ScoringTensorParameters()
    EnergyTensorPlan.from_pose(pose, params, optimize_hydrogens=False)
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
