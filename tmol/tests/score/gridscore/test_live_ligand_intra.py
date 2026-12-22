"""Correctness and derivative gates for live ligand-intra grid scoring."""

from __future__ import annotations

import attrs
import pytest
import torch

from tmol import ScoreFunction, ScoreType, extended_pose_stack_from_sequences
from tmol.score import beta2016_score_function
from tmol.score.gridscore.live_ligand_intra import (
    LiveLigandIntraData,
    build_live_ligand_intra_data,
    score_ligand_intra,
    score_ligand_intra_with_gradients,
)
from tmol.pose import repeat_pose_stack
from tmol.tests.dock.test_finalization import _flexible_sidechains
from tests.scientific.ligand.interface import GOLDEN_PER_TERM, TERM_ORDER
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_coordinates,
    load_target_pose,
)

_BASE_INTRA_TERMS = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "gen_torsions",
)
_CART_INTRA_TERMS = (
    "cart_lengths",
    "cart_angles",
    "cart_torsions",
    "cart_impropers",
    "cart_hxltorsions",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("flexible", [False, True])
def test_intra_cuda_graph_replays_values_and_gradients(flexible):
    reference, param_db = load_target_pose("cdk2")
    ligand_block = find_ligand_block(reference)
    data = build_live_ligand_intra_data(
        reference,
        ligand_block,
        param_db,
        sidechain_blocks=(
            _flexible_sidechains(reference, ligand_block) if flexible else ()
        ),
    ).to("cuda", torch.float32)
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
    for displacement, scale in ((0.0, 1.0), (0.01, 0.1), (0.0, 0.0)):
        data.set_rep_scale(scale)
        coords[:, 0, 0].add_(displacement)
        expected = score_ligand_intra_with_gradients(data, coords)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(energy).all() and torch.isfinite(gradient).all()
        torch.testing.assert_close(energy, expected[0])
        torch.testing.assert_close(gradient, expected[1])


def test_clearing_intra_topology_restores_cached_batches(
    torch_device, default_database
):
    reference, variant = [
        extended_pose_stack_from_sequences(seq, device=torch_device)
        for seq in ("LAA", "IAA")
    ]
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.fa_elec, 1)
    data = LiveLigandIntraData(reference, score, default_database, False)

    def evaluate(n):
        return score_ligand_intra_with_gradients(data, reference.coords.repeat(n, 1, 1))

    before = evaluate(1)
    data.set_pose_topology(
        variant.block_type_ind64, variant.inter_residue_connections64
    )
    changed = evaluate(1)
    assert not torch.allclose(changed[0], before[0])
    data.set_pose_topology(
        torch.cat((reference.block_type_ind64, variant.block_type_ind64)), None
    )
    with pytest.raises(ValueError, match="does not divide"):
        evaluate(1)
    expected = tuple(torch.cat(pair) for pair in zip(before, changed))
    torch.testing.assert_close(evaluate(2), expected)
    data.set_pose_topology(None, None)
    for n in (1, 2):
        torch.testing.assert_close(
            evaluate(n), (before[0].expand(n), before[1].expand(n, -1, -1))
        )


def _perturbed_ligand_coords(pose_stack, ligand_block: int) -> torch.Tensor:
    base = ligand_coordinates(pose_stack, ligand_block)[0]
    atom = torch.arange(base.shape[0], dtype=base.dtype)[:, None]
    axes = torch.arange(3, dtype=base.dtype)[None, :]
    delta = 0.035 * torch.sin(0.7 * atom + 1.3 * axes)
    return torch.stack((base, base + delta, base - 0.6 * delta))


def _full_complex_ligand_intra_oracle(
    pose_stack,
    ligand_block: int,
    param_db,
    ligand_coords: torch.Tensor,
    terms: tuple[str, ...],
) -> torch.Tensor:
    population = repeat_pose_stack(pose_stack, ligand_coords.shape[0])
    pose_indices = torch.arange(population.n_poses, dtype=torch.int64)
    type_index = int(population.block_type_ind64[0, ligand_block])
    n_atoms = population.packed_block_types.active_block_types[type_index].n_atoms
    atom_indices = (
        population.block_coord_offset64[:, ligand_block, None]
        + torch.arange(n_atoms, dtype=torch.int64)[None, :]
    )
    coords = population.coords.clone()
    coords[pose_indices[:, None], atom_indices] = ligand_coords
    population = attrs.evolve(population, coords=coords)
    score_function = beta2016_score_function(
        device=torch.device("cpu"), param_db=param_db
    )
    scorer = score_function.render_block_pair_scoring_module(population)
    per_term = scorer(population.coords, sum_terms=False)
    term_order = tuple(
        score_type.name for score_type in score_function.all_score_types()
    )
    assert term_order == TERM_ORDER
    term_indices = [term_order.index(term) for term in terms]
    return per_term[term_indices, :, ligand_block, ligand_block].sum(dim=0)


@pytest.mark.parametrize("target", GOLDEN_PER_TERM)
def test_full_live_ligand_intra_matches_exact_oracle_native_and_perturbed(target):
    pose_stack, param_db = load_target_pose(target)
    ligand_block = find_ligand_block(pose_stack)
    data = build_live_ligand_intra_data(pose_stack, ligand_block, param_db)
    ligand_coords = _perturbed_ligand_coords(pose_stack, ligand_block)
    # All five committed ligand parameter files contain bonds explicitly marked
    # as ring bonds, independently pinning the cart-bonded inclusion decision.
    assert data.include_cart_bonded
    terms = _BASE_INTRA_TERMS + _CART_INTRA_TERMS

    actual = score_ligand_intra(data, ligand_coords)
    padded = torch.empty((*ligand_coords.shape[:2], 6), dtype=ligand_coords.dtype)
    noncontiguous = padded[..., ::2]
    noncontiguous.copy_(ligand_coords)
    assert not noncontiguous.is_contiguous()
    noncontiguous_actual = score_ligand_intra(data, noncontiguous)
    expected = _full_complex_ligand_intra_oracle(
        pose_stack,
        ligand_block,
        param_db,
        ligand_coords,
        terms,
    )
    golden_native = sum(
        GOLDEN_PER_TERM[target]["ligand_intra"][TERM_ORDER.index(term)]
        for term in terms
    )
    oracle_error = torch.max(torch.abs(actual - expected))
    golden_error = abs(float(actual[0]) - golden_native)
    print(
        f"{target} ligand-intra: max live/exact error={float(oracle_error):.3e} "
        f"native golden error={golden_error:.3e}"
    )
    torch.testing.assert_close(noncontiguous_actual, actual, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1.0e-4)
    torch.testing.assert_close(
        actual[0],
        torch.tensor(golden_native, dtype=torch.float64),
        rtol=0.0,
        atol=1.0e-4,
    )


def test_flexible_intra_whole_pose_matches_block_pair_definition():
    """The whole-pose evaluation equals the block-pair one at every ramp step.

    Only the ligand and the sidechain chi atoms move, as in docking.
    The ramp must leave both the configured and shared beta2016 weights intact.
    """
    reference, param_db = load_target_pose("cdk2")
    ligand_block = find_ligand_block(reference)
    data = build_live_ligand_intra_data(
        reference,
        ligand_block,
        param_db,
        sidechain_blocks=_flexible_sidechains(reference, ligand_block),
    ).to("cpu", torch.float64)
    pose = data.ligand_pose_stack
    context = set(data.context_block_indices)
    assert context
    shared = beta2016_score_function(device=pose.device, param_db=param_db)
    shared_before = shared.weights_tensor().clone()
    configured = data.score_function.weights_tensor().clone()

    # Move the ligand and every sidechain atom past CB; hold backbones and
    # context fixed.
    moving = torch.zeros(pose.max_n_pose_atoms, dtype=torch.bool)
    for block in range(pose.max_n_blocks):
        if block in context:
            continue
        block_type = pose.block_type(0, block)
        start = int(pose.block_coord_offset64[0, block])
        for atom, name in enumerate(a.name for a in block_type.atoms):
            if block == 0 or name not in ("N", "CA", "C", "O", "H", "HA", "CB"):
                moving[start + atom] = True
    generator = torch.Generator().manual_seed(3)
    coords = pose.coords.repeat(3, 1, 1)
    coords = coords + 0.1 * torch.randn(
        coords.shape, generator=generator, dtype=coords.dtype
    ) * moving[None, :, None].to(coords.dtype)

    population = repeat_pose_stack(pose, coords.shape[0])
    mask = torch.ones_like(population.block_type_ind, dtype=torch.bool)
    mask[:, list(context)] = False
    pairs = data.score_function.render_block_pair_scoring_module(
        population, movable_blocks=mask
    )
    rep = data.score_function.all_score_types().index(ScoreType.fa_ljrep)
    for scale in (1.0, 0.1, 0.02, 0.0, 1.0):
        data.set_rep_scale(scale)
        with torch.enable_grad():
            leaf = coords.detach().requires_grad_(True)
            pairs.weights[rep] = configured[rep] * scale
            matrix = pairs(leaf)
            expected = matrix[:, mask[0, :, None] | mask[0, None, :]].sum(dim=1)
            (expected_grad,) = torch.autograd.grad(expected.sum(), leaf)
        energies, grad = score_ligand_intra_with_gradients(data, coords)
        torch.testing.assert_close(energies, expected.detach(), atol=1e-6, rtol=1e-8)
        torch.testing.assert_close(
            grad[:, moving], expected_grad[:, moving], atol=1e-5, rtol=1e-6
        )
        torch.testing.assert_close(data.score_function.weights_tensor(), configured)
    torch.testing.assert_close(shared.weights_tensor(), shared_before)
