"""Correctness and derivative gates for live ligand-intra grid scoring."""

from __future__ import annotations

import attrs
import pytest
import torch
from torch.testing import assert_close

from tests.scientific.ligand.interface import GOLDEN_PER_TERM, TERM_ORDER
from tmol import ScoreFunction, ScoreType, extended_pose_stack_from_sequences
from tmol.pose import repeat_pose_stack
from tmol.score import beta2016_score_function
from tmol.score.gridscore.live_ligand_intra import (
    LiveLigandIntraData,
    build_live_ligand_intra_data,
    score_ligand_intra,
    score_ligand_intra_with_gradients,
)
from tmol.tests.dock.test_finalization import _flexible_sidechains
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_coordinates,
    load_target_pose,
)

_INTRA_TERMS = tuple(
    "fa_ljatr fa_ljrep fa_lk fa_elec gen_torsions "
    "cart_lengths cart_angles cart_torsions cart_impropers cart_hxltorsions".split()
)


def _load_intra_data(
    target: str = "cdk2", *, flexible: bool = False, device=None, dtype=None
):
    pose, param_db = load_target_pose(target)
    lig = find_ligand_block(pose)
    data = (
        build_live_ligand_intra_data(
            pose, lig, param_db, sidechain_blocks=_flexible_sidechains(pose, lig)
        )
        if flexible
        else build_live_ligand_intra_data(pose, lig, param_db)
    )
    if device is not None:
        data = data.to(device, dtype)
    return pose, param_db, lig, data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("flexible", [False, True])
def test_intra_cuda_graph_replays_values_and_gradients(flexible):
    _, _, _, data = _load_intra_data(
        "cdk2", flexible=flexible, device="cuda", dtype=torch.float32
    )
    assert bool(data.context_block_indices) == flexible
    coords = data.ligand_pose_stack.coords.repeat(2, 1, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            score_ligand_intra_with_gradients(data, coords)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        energy, gradient = score_ligand_intra_with_gradients(data, coords)
    for disp, scale in ((0.0, 1.0), (0.01, 0.1), (0.0, 0.0)):
        data.set_rep_scale(scale)
        coords[:, 0, 0].add_(disp)
        exp_e, exp_g = score_ligand_intra_with_gradients(data, coords)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(energy).all() and torch.isfinite(gradient).all()
        assert_close(energy, exp_e)
        assert_close(gradient, exp_g)


def test_intra_preserves_offload_policy(default_database, monkeypatch):
    pose = extended_pose_stack_from_sequences("LAA", device="cpu")
    sf = ScoreFunction(default_database, device=pose.device, offload=True)
    sf.set_weight(ScoreType.fa_elec, 1)
    data = LiveLigandIntraData(pose, sf, default_database, False)
    data = data.to("cpu", torch.float32)
    assert data.score_function.offload is True

    strict = ScoreFunction(default_database, device=pose.device, offload=False)
    strict.set_weight(ScoreType.fa_elec, 1)
    data = data.to("cpu", torch.float32, score_function=strict)
    monkeypatch.setattr(
        "tmol.score._score_function.mps_offload_enabled",
        lambda: pytest.fail("strict CPU ligand scoring probed Metal"),
    )
    energy, grad = score_ligand_intra_with_gradients(
        data, data.ligand_pose_stack.coords
    )
    assert torch.isfinite(energy).all() and torch.isfinite(grad).all()


def test_clearing_intra_topology_restores_cached_batches(
    torch_device, default_database
):
    ref, var = [
        extended_pose_stack_from_sequences(seq, device=torch_device)
        for seq in ("LAA", "IAA")
    ]
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_elec, 1)
    data = LiveLigandIntraData(ref, sfxn, default_database, False)

    def evaluate(n):
        return score_ligand_intra_with_gradients(data, ref.coords.repeat(n, 1, 1))

    before = evaluate(1)
    data.set_pose_topology(var.block_type_ind64, var.inter_residue_connections64)
    changed = evaluate(1)
    assert not torch.allclose(changed[0], before[0])
    data.set_pose_topology(
        torch.cat((ref.block_type_ind64, var.block_type_ind64)), None
    )
    with pytest.raises(ValueError, match="does not divide"):
        evaluate(1)
    expected = tuple(torch.cat(p) for p in zip(before, changed))
    assert_close(evaluate(2), expected)
    data.set_pose_topology(None, None)
    for n in (1, 2):
        assert_close(evaluate(n), (before[0].expand(n), before[1].expand(n, -1, -1)))


def _perturbed_ligand_coords(pose_stack, ligand_block: int) -> torch.Tensor:
    base = ligand_coordinates(pose_stack, ligand_block)[0]
    atom = torch.arange(base.shape[0], dtype=base.dtype)[:, None]
    delta = 0.035 * torch.sin(0.7 * atom + 1.3 * torch.arange(3, dtype=base.dtype))
    return torch.stack((base, base + delta, base - 0.6 * delta))


def _full_complex_ligand_intra_oracle(
    pose_stack, lig: int, param_db, lig_coords: torch.Tensor, terms: tuple[str, ...]
) -> torch.Tensor:
    pop = repeat_pose_stack(pose_stack, lig_coords.shape[0])
    n_atoms = pop.block_type(0, lig).n_atoms
    atom_idx = (
        pop.block_coord_offset64[:, lig, None]
        + torch.arange(n_atoms, dtype=torch.int64)[None, :]
    )
    coords = pop.coords.clone()
    coords[torch.arange(pop.n_poses, dtype=torch.int64)[:, None], atom_idx] = lig_coords
    pop = attrs.evolve(pop, coords=coords)
    sfxn = beta2016_score_function(device=torch.device("cpu"), param_db=param_db)
    per_term = sfxn.render_block_pair_scoring_module(pop)(pop.coords, sum_terms=False)
    term_order = tuple(st.name for st in sfxn.all_score_types())
    assert term_order == TERM_ORDER
    return per_term[[term_order.index(t) for t in terms], :, lig, lig].sum(dim=0)


@pytest.mark.parametrize("target", GOLDEN_PER_TERM)
def test_full_live_ligand_intra_matches_exact_oracle_native_and_perturbed(target):
    pose, param_db, lig, data = _load_intra_data(target)
    lig_coords = _perturbed_ligand_coords(pose, lig)
    assert data.include_cart_bonded

    actual = score_ligand_intra(data, lig_coords)
    noncontig = torch.empty((*lig_coords.shape[:2], 6), dtype=lig_coords.dtype)[
        ..., ::2
    ]
    noncontig.copy_(lig_coords)
    assert not noncontig.is_contiguous()
    assert_close(score_ligand_intra(data, noncontig), actual, rtol=0.0, atol=0.0)
    expected = _full_complex_ligand_intra_oracle(
        pose, lig, param_db, lig_coords, _INTRA_TERMS
    )
    golden = sum(
        GOLDEN_PER_TERM[target]["ligand_intra"][TERM_ORDER.index(t)]
        for t in _INTRA_TERMS
    )
    assert_close(actual, expected, rtol=0.0, atol=1.0e-4)
    assert_close(
        actual[0], torch.tensor(golden, dtype=torch.float64), rtol=0.0, atol=1.0e-4
    )


def test_flexible_intra_whole_pose_matches_block_pair_definition():
    """Whole-pose evaluation matches block-pair at every ramp step without mutating weights."""
    _, param_db, _, data = _load_intra_data(
        "cdk2", flexible=True, device="cpu", dtype=torch.float64
    )
    pose = data.ligand_pose_stack
    context = set(data.context_block_indices)
    assert context
    shared = beta2016_score_function(device=pose.device, param_db=param_db)
    shared_before = shared.weights_tensor().clone()
    configured = data.score_function.weights_tensor().clone()

    fixed_bb = {"N", "CA", "C", "O", "H", "HA", "CB"}
    moving = torch.zeros(pose.max_n_pose_atoms, dtype=torch.bool)
    for b in range(pose.max_n_blocks):
        if b in context:
            continue
        start = int(pose.block_coord_offset64[0, b])
        for atom, a in enumerate(pose.block_type(0, b).atoms):
            if b == 0 or a.name not in fixed_bb:
                moving[start + atom] = True
    gen = torch.Generator().manual_seed(3)
    coords = pose.coords.repeat(3, 1, 1)
    noise = torch.randn(coords.shape, generator=gen, dtype=coords.dtype)
    coords = coords + 0.1 * noise * moving[None, :, None].to(coords.dtype)

    pop = repeat_pose_stack(pose, coords.shape[0])
    mask = torch.ones_like(pop.block_type_ind, dtype=torch.bool)
    mask[:, list(context)] = False
    pairs = data.score_function.render_block_pair_scoring_module(
        pop, movable_blocks=mask
    )
    rep = data.score_function.all_score_types().index(ScoreType.fa_ljrep)
    for scale in (1.0, 0.1, 0.02, 0.0, 1.0):
        data.set_rep_scale(scale)
        with torch.enable_grad():
            leaf = coords.detach().requires_grad_(True)
            pairs.weights[rep] = configured[rep] * scale
            expected = pairs(leaf)[:, mask[0, :, None] | mask[0, None, :]].sum(dim=1)
            (exp_grad,) = torch.autograd.grad(expected.sum(), leaf)
        energies, grad = score_ligand_intra_with_gradients(data, coords)
        assert_close(energies, expected.detach(), atol=1e-6, rtol=1e-8)
        assert_close(grad[:, moving], exp_grad[:, moving], atol=1e-5, rtol=1e-6)
        assert_close(data.score_function.weights_tensor(), configured)
    assert_close(shared.weights_tensor(), shared_before)
