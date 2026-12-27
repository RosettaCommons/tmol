"""A CPU ScoreFunction offloading its Metal-capable terms matches the host."""

from unittest.mock import patch

import pytest
import torch

from tmol import pose_stack_from_file
from tmol import (
    PackerPalette,
    PackerTask,
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
)
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    SetPackerTask,
    build_rotamers,
)
from tmol.score._mps_offload import (
    OffloadedRotamerScoringModule,
    OffloadedWholePoseScoringModule,
    mps_offload_enabled,
)

CPU = torch.device("cpu")


@pytest.fixture
def offload(monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    if not mps_offload_enabled():
        pytest.skip("needs an Apple GPU and a Metal-enabled build")


def _host_and_offloaded(render):
    """Render twice, with the offload off and then on."""
    mp = pytest.MonkeyPatch()
    mp.setenv("TMOL_MPS_OFFLOAD", "0")
    host = render()
    mp.setenv("TMOL_MPS_OFFLOAD", "1")
    offloaded = render()
    mp.undo()
    return host, offloaded


@pytest.fixture
def ubq_stack(ubq_pdb):
    one = pose_stack_from_file(ubq_pdb, device=CPU)
    return PoseStackBuilder.from_poses([one] * 3, device=CPU)


def test_whole_pose_scores_gradients_and_lanes_match_host(
    offload, default_database, ubq_stack
):
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    host, offloaded = _host_and_offloaded(
        lambda: sfxn.render_whole_pose_scoring_module(ubq_stack)
    )
    assert isinstance(offloaded, OffloadedWholePoseScoringModule)

    results = []
    for scorer in (host, offloaded):
        coords = ubq_stack.coords.clone().requires_grad_(True)
        energy = scorer(coords)
        energy.sum().backward()
        lanes = scorer(ubq_stack.coords, sum_terms=False, apply_weights=False)
        results.append((energy.detach(), coords.grad, lanes))

    (e_host, g_host, l_host), (e_off, g_off, l_off) = results
    torch.testing.assert_close(e_off, e_host, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(g_off, g_host, rtol=1e-4, atol=1e-2)
    torch.testing.assert_close(l_off, l_host, rtol=1e-5, atol=1e-3)


def test_lk_ball_metal_water_derivatives(offload, default_database, ubq_stack):
    # The default whole-pose split keeps LK-ball on the CPU. Exercise the
    # Metal backward entry explicitly, including its full 31 buffer bindings.
    coords = ubq_stack.coords.clone()
    coords[1, ::7, 0] += 0.05
    results = []
    for pose in (ubq_stack, ubq_stack.to("mps")):
        score = ScoreFunction(default_database, device=pose.device)
        for term in (ScoreType.lk_ball, ScoreType.lk_ball_iso, ScoreType.lk_bridge):
            score.set_weight(term, 1.0)
        scorer = score.render_whole_pose_scoring_module(pose)
        x = coords.to(pose.device).detach().requires_grad_(True)
        energy = scorer(x)
        (grad,) = torch.autograd.grad(energy.sum(), x)
        results.append((energy.detach().cpu(), grad.cpu()))

    (energy, grad), (metal_energy, metal_grad) = results
    torch.testing.assert_close(metal_energy, energy, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(metal_grad, grad, rtol=1e-4, atol=1e-2)


def test_masked_whole_pose_offloads_and_matches_host(
    offload, default_database, ubq_stack
):
    from tmol.score import render_scoring_module

    # A movable-block mask must reach both halves of the split rather than
    # being dropped, and the restored frozen energy must match the host's.
    mask = torch.zeros(ubq_stack.block_type_ind.shape, dtype=torch.bool)
    mask[0, 10:20] = True
    mask[1, 40:45] = True
    mask[2, :] = True
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    host, offloaded = _host_and_offloaded(
        lambda: sfxn.render_whole_pose_scoring_module(ubq_stack, movable_blocks=mask)
    )
    assert isinstance(offloaded, OffloadedWholePoseScoringModule)
    assert offloaded.gpu.movable_blocks is not None
    assert offloaded.host.movable_blocks is not None
    with pytest.raises(ValueError, match="movable_blocks"):
        render_scoring_module(ubq_stack, offloaded)

    results = []
    for scorer in (host, offloaded):
        coords = ubq_stack.coords.clone().requires_grad_(True)
        energy = scorer(coords)
        energy.sum().backward()
        results.append((energy.detach(), coords.grad))
    (e_host, g_host), (e_off, g_off) = results
    torch.testing.assert_close(e_off, e_host, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(g_off, g_host, rtol=1e-4, atol=1e-2)
    # The minimizer calls the direct gradient path with borrowed buffers.
    for scorer in (host, offloaded):
        energy, grad = scorer.value_and_grad(
            ubq_stack.coords, copy_grad=False, use_graph=False
        )
        torch.testing.assert_close(energy, e_host, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(grad, g_host, rtol=1e-4, atol=1e-2)
    unmasked = sfxn.render_whole_pose_scoring_module(ubq_stack)
    torch.testing.assert_close(e_off, unmasked(ubq_stack.coords), rtol=1e-5, atol=1e-3)


def test_in_place_weight_refresh_reaches_both_devices(
    offload, default_database, ubq_stack
):
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    host, offloaded = _host_and_offloaded(
        lambda: sfxn.render_whole_pose_scoring_module(ubq_stack)
    )
    # What the minimizers do between relax stages; both halves must see it.
    halved = sfxn.weights_tensor().unsqueeze(1) * 0.5
    with torch.no_grad():
        host.weights.copy_(halved)
        offloaded.weights.copy_(halved)
    torch.testing.assert_close(
        offloaded(ubq_stack.coords),
        host(ubq_stack.coords),
        rtol=1e-5,
        atol=1e-3,
    )


def test_float64_coordinates_score_entirely_on_host(
    offload, default_database, ubq_stack
):
    # Metal has no float64; such calls must not reach the GPU.
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    host, offloaded = _host_and_offloaded(
        lambda: sfxn.render_whole_pose_scoring_module(ubq_stack)
    )
    coords = ubq_stack.coords.to(torch.float64)
    torch.testing.assert_close(offloaded(coords), host(coords))


def test_offload_and_host_fallback_share_rendered_options(
    offload, default_database, ubq_stack
):
    score = ScoreFunction(default_database, device=CPU)
    score.set_weight(ScoreType.fa_ljrep, 1)
    score.all_terms()[0].type_params.lj_radius.mul_(1.07)
    host, split = _host_and_offloaded(
        lambda: score.render_whole_pose_scoring_module(ubq_stack)
    )
    # A subsequent render may change the term's options. The first scorer's
    # CPU fallback must still use the same parameters as its Metal kernels.
    score.set_option("soft_rep", True)
    soft = score.render_whole_pose_scoring_module(ubq_stack)
    coords = ubq_stack.coords
    assert not torch.allclose(soft(coords), host(coords))
    torch.testing.assert_close(split(coords), host(coords), rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(split(coords.double()), host(coords.double()))


def test_host_fallback_cannot_skip_changes_to_metal_terms(
    offload, default_database, ubq_stack
):
    score = ScoreFunction(default_database, device=CPU)
    score.set_weight(ScoreType.fa_elec, 1)
    host, split = _host_and_offloaded(
        lambda: score.render_whole_pose_scoring_module(ubq_stack)
    )
    coords = ubq_stack.coords
    before = split(coords)
    expected = host(coords.double())
    host.term_modules[0].term_parameters[3].zero_()
    torch.testing.assert_close(host(coords), torch.zeros_like(before))
    torch.testing.assert_close(split(coords.double()), expected)
    with split.gpu.term_modules[0].register_forward_hook(lambda m, args, out: out + 7):
        torch.testing.assert_close(split(coords), before + 7)
        with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
            split(coords.double())
        split.weights.requires_grad_(True)
        with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
            split(coords)
    split.weights.requires_grad_(False)
    charges = split.gpu.term_modules[0].term_parameters[3]
    original = charges.clone()
    try:
        charges.zero_()
        torch.testing.assert_close(split(coords), torch.zeros_like(before))
        with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
            split(coords.double())
    finally:
        charges.copy_(original)


@pytest.fixture
def repacking_case(default_database, ubq_pdb, dun_sampler):
    one = pose_stack_from_file(ubq_pdb, device=CPU, residue_start=0, residue_end=12)
    stack = PoseStackBuilder.from_poses([one, one], device=CPU)
    task = PackerTask(stack, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(FixedAAChiSampler())
    task = SetPackerTask.from_packer_task(task)
    stack, rotamer_set = build_rotamers(stack, task, default_database.chemical)
    return stack, task, rotamer_set


def test_trainable_term_tables_stay_on_host(offload, default_database, repacking_case):
    stack, _, rots = repacking_case
    score = ScoreFunction(default_database, device=CPU)
    score.set_weight(ScoreType.fa_elec, 1.0)
    term = score.all_terms()[0]
    score.pre_work_initialization(stack)
    term.get_score_term_attributes(stack)
    palette = term.setup_packed_block_types(stack.packed_block_types)
    table = term.derived_tables(palette)["globals"].requires_grad_()
    pose = score.render_whole_pose_scoring_module(stack)
    rotamer = score.render_rotamer_scoring_module(stack, rots)
    for scorer in (pose, rotamer):
        assert any(p is table for p in scorer.term_modules[0].term_parameters)


@torch.no_grad()
def test_fused_rotamer_pages_bind_the_storage_base(
    offload, default_database, repacking_case, monkeypatch
):
    stack, _, rotamers = repacking_case
    score = beta2016_score_function(device=CPU, param_db=default_database)
    gpu = score.render_rotamer_scoring_module(stack, rotamers).gpu
    fused, weights, _ = next(t for t in gpu._execution_terms(True) if t[2])
    coords = rotamers.coords.to("mps")
    dispatch = next(iter(fused.iter_packing_dispatches(coords)))[:, :16]
    assert dispatch.shape[1] == 16

    def evaluate(page):
        monkeypatch.setattr(fused, "iter_packing_dispatches", lambda _: (page,))
        ((indices, scores),) = fused.iter_packing_entries(
            coords, weights, topology_only=False
        )
        torch.testing.assert_close(indices, page)
        assert indices.storage_offset() == 0
        return indices, scores

    indices, expected = evaluate(dispatch)
    assert indices.data_ptr() == dispatch.data_ptr()
    for start in (7, 8):  # Unaligned and aligned offsets, respectively.
        page = dispatch[:, start:]
        assert page.storage_offset() == start
        _, scores = evaluate(page)
        torch.testing.assert_close(scores, expected[start:])


@pytest.mark.parametrize("radius_scale", [1.0, 1.07])
def test_rotamer_pair_energies_match_host(
    offload, default_database, repacking_case, radius_scale, monkeypatch
):
    from tmol.score import _score_function as scoring

    monkeypatch.setattr(scoring, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 1)
    stack, _, rotamer_set = repacking_case
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    sfxn.all_terms()[0].type_params.lj_radius.mul_(radius_scale)
    host, offloaded = _host_and_offloaded(
        lambda: sfxn.render_rotamer_scoring_module(stack, rotamer_set)
    )
    assert isinstance(offloaded, OffloadedRotamerScoringModule)
    with torch.no_grad():
        expected = host(rotamer_set.coords).to_dense()
        with patch.object(scoring, "_commit_mps", wraps=scoring._commit_mps) as submit:
            actual = offloaded(rotamer_set.coords).coalesce().to_dense()
        assert submit.called
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-3)

    # The packer's graph builder accumulates the reported prefix without
    # atomics, in parallel, so its keys must really be distinct.
    with torch.no_grad():
        indices, _ = offloaded.forward_sparse_entries(rotamer_set.coords)
    prefix = offloaded.unique_prefix_nnz
    assert prefix is not None and 0 < prefix <= indices.shape[1]
    n_rots = offloaded.shape[1]
    keys = (indices[0, :prefix].long() * n_rots + indices[1, :prefix]) * n_rots
    keys += indices[2, :prefix]
    assert torch.unique(keys).numel() == prefix


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotamer_gradients_and_weights_use_the_original_host_terms(
    offload, default_database, repacking_case, dtype
):
    stack, _, rotamers = repacking_case
    score = beta2016_score_function(device=CPU, param_db=default_database)
    host, split = _host_and_offloaded(
        lambda: score.render_rotamer_scoring_module(stack, rotamers)
    )
    assert [t.classname for t in split.term_modules] == [
        t.classname for t in host.term_modules
    ]

    def evaluate(scorer):
        x = rotamers.coords.to(dtype).detach().requires_grad_()
        scorer.weights.mul_(0.75)
        scorer.weights.requires_grad_()
        energy = scorer(x).coalesce().values().sum()
        return energy, *torch.autograd.grad(energy, (x, scorer.weights))

    torch.testing.assert_close(evaluate(split), evaluate(host))
    with split.gpu.term_modules[0].register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
            split(rotamers.coords.requires_grad_())


def test_offload_can_be_switched_off(default_database, ubq_stack, monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    scorer = sfxn.render_whole_pose_scoring_module(ubq_stack)
    assert not isinstance(scorer, OffloadedWholePoseScoringModule)


def test_host_only_score_functions_are_not_split(offload, default_database, ubq_stack):
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)
    for st in (ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.fa_lk):
        sfxn.set_weight(st, 0.0)
    sfxn.set_weight(ScoreType.fa_elec, 0.0)
    scorer = sfxn.render_whole_pose_scoring_module(ubq_stack)
    assert not isinstance(scorer, OffloadedWholePoseScoringModule)


def test_packer_energy_tables_match_host(
    offload, default_database, repacking_case, monkeypatch
):
    # The packer takes the split scorer's raw entries and its distinct-key
    # prefix straight into the interaction-graph builder.
    from tmol.pack._pack_rotamers import _calculate_packer_energies

    stack, task, rotamer_set = repacking_case
    sfxn = beta2016_score_function(device=CPU, param_db=default_database)

    tables = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("TMOL_MPS_OFFLOAD", flag)
        with torch.no_grad():
            tables[flag] = _calculate_packer_energies(stack, sfxn, rotamer_set, task)
    host, *_, host_bg, _, _ = tables["0"]
    offloaded, *_, offloaded_bg, _, _ = tables["1"]
    torch.testing.assert_close(offloaded_bg, host_bg, rtol=1e-4, atol=1e-3)
    # The offloaded graph is built on the GPU, so its energy tables are there.
    assert offloaded.energy2b.device.type == "mps"
    for name in ("chunk_offsets", "neighbor_blocks", "neighbor_row_offsets"):
        assert torch.equal(getattr(offloaded, name).cpu(), getattr(host, name)), name
    for name in ("energy1b", "energy2b"):
        torch.testing.assert_close(
            getattr(offloaded, name).cpu(), getattr(host, name), rtol=1e-4, atol=1e-3
        )


def test_explicit_offload_exports_live_weights_in_score_order(
    offload, ubq_pdb, default_database
):
    from tmol.score import EnergyTensorPlan

    pose = pose_stack_from_file(
        ubq_pdb, residue_end=12, device=CPU, optimize_hydrogens=False
    )
    score = beta2016_score_function(device=CPU, param_db=default_database)
    host, split = _host_and_offloaded(
        lambda: score.render_whole_pose_scoring_module(pose)
    )
    assert type(split) is OffloadedWholePoseScoringModule
    split.weights.mul_(torch.linspace(0.25, 1, split.weights.numel())[:, None])
    host.weights.copy_(split.weights)
    # Export must use the rendered terms even if the source is reconfigured.
    score.set_option("soft_rep", True)
    score.pre_work_initialization(pose)
    plan = EnergyTensorPlan.from_pose(pose, scorer=split, optimize_hydrogens=False)
    bound = plan.bind(device=CPU, dtype=torch.float64)
    coords = pose.coords.double().requires_grad_()
    reference = host(coords, sum_terms=False)
    actual = bound.scorer(coords, sum_terms=False)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), coords)[0],
        torch.autograd.grad(reference.sum(), coords)[0],
    )
    split.weights.requires_grad_(True)
    with pytest.raises(ValueError, match="trainable"):
        EnergyTensorPlan.from_pose(pose, scorer=split, optimize_hydrogens=False)


def test_offload_export_checks_gpu_only_scorer(offload, default_database, ubq_stack):
    from tmol.score import render_scoring_module

    score = ScoreFunction(default_database, device=CPU)
    score.set_weight(ScoreType.fa_ljatr, 1)
    split = score.render_whole_pose_scoring_module(ubq_stack)
    assert split.host is None
    changed = ubq_stack.clone()
    changed.bondsep.view(-1)[0] += 1
    with pytest.raises(ValueError, match="topology"):
        render_scoring_module(changed, split)

    term = split.gpu.term_modules[0]
    with term.register_forward_hook(lambda m, args, score: score + 1):
        with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
            render_scoring_module(ubq_stack, split)

    table = next(
        p for p in term.term_parameters if torch.is_tensor(p) and p.is_floating_point()
    )
    table.requires_grad_()
    with pytest.raises(ValueError, match="trainable"):
        render_scoring_module(ubq_stack, split)
    table.requires_grad_(False).mul_(0.95)
    with pytest.raises(ValueError, match="TMOL_MPS_OFFLOAD=0"):
        render_scoring_module(ubq_stack, split)
