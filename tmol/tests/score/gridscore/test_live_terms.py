"""Live ligand-vs-fixed-receptor hbond / LK-ball against the existing tmol terms.

The oracle is the stock term evaluated through block-pair scoring of the whole
receptor-ligand pose; the live kernels must give the same ligand-receptor
interface energies and (autograd) ligand-coordinate gradients on every device.
"""

import attr
import pytest
import torch

from tmol_core.pose.builder import PoseStackBuilder
from tmol.score import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.score.gridscore.live_hbond import (
    build_live_hbond_data,
    score_ligand_hbond,
    set_hbond_pose_variants,
)
from tmol.score.gridscore.live_lk_ball import (
    build_live_lk_ball_data,
    score_ligand_lk_ball,
    set_lk_ball_pose_variants,
)
from tests.scientific.ligand.interface import GOLDEN_PER_TERM, TERM_ORDER
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_coordinates,
    load_target_pose,
)

_TERMS = {
    "hbond": (build_live_hbond_data, score_ligand_hbond, (ScoreType.hbond,)),
    "lk_ball": (
        build_live_lk_ball_data,
        score_ligand_lk_ball,
        (
            ScoreType.lk_ball_iso,
            ScoreType.lk_ball,
            ScoreType.lk_bridge,
            ScoreType.lk_bridge_uncpl,
        ),
    ),
}


@pytest.mark.parametrize("target", GOLDEN_PER_TERM)
@pytest.mark.parametrize("term", list(_TERMS))
def test_live_term_matches_existing_term(term, target, torch_device):
    build, score_live, score_types = _TERMS[term]
    pose_stack, param_db = load_target_pose(target)
    ligand = find_ligand_block(pose_stack)
    offset = int(pose_stack.block_coord_offset64[0, ligand])
    n_atoms = pose_stack.block_type(0, ligand).n_atoms
    n_poses = 4

    data = build(pose_stack, ligand, param_db).to(torch_device, torch.float64)
    generator = torch.Generator().manual_seed(0)
    native = ligand_coordinates(pose_stack, ligand)
    noise = 0.1 * torch.randn((n_poses, n_atoms, 3), generator=generator)
    ligand_coords = (native + noise).to(torch_device, torch.float64)
    ligand_coords.requires_grad_(True)

    live = score_live(data, ligand_coords).reshape(n_poses, -1)
    (live_grad,) = torch.autograd.grad(live.sum(), ligand_coords)

    sfxn = ScoreFunction(param_db, device=torch_device)
    for score_type in score_types:
        sfxn.set_weight(score_type, 1.0)
    stack = PoseStackBuilder.from_poses([pose_stack] * n_poses, device=torch_device)
    scorer = sfxn.render_block_pair_scoring_module(stack)
    coords = stack.coords.clone().to(torch.float64)
    coords[:, offset : offset + n_atoms] = ligand_coords
    pair = scorer(coords, sum_terms=False, apply_weights=False)
    # Ligand-receptor interface: the ligand's row and column minus its diagonal.
    interface = pair[:, :, ligand].sum(-1) + pair[:, :, :, ligand].sum(-1)
    interface = interface - 2 * pair[:, :, ligand, ligand]
    (ref_grad,) = torch.autograd.grad(interface.sum(), ligand_coords)

    golden = GOLDEN_PER_TERM[target]["interface"]
    if any(golden[TERM_ORDER.index(t.name)] for t in score_types):
        assert live.abs().max() > 0  # the perturbed pose still has contacts
    torch.testing.assert_close(live, interface.T, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(live_grad, ref_grad, rtol=1e-5, atol=1e-5)


def test_live_lk_ball_rejects_covalently_connected_ligand():
    pose_stack, param_db = load_target_pose("fxa")
    ligand = find_ligand_block(pose_stack)
    receptor = next(
        b
        for b in range(pose_stack.max_n_blocks)
        if b != ligand and int(pose_stack.block_type_ind64[0, b]) >= 0
    )
    connections = pose_stack.inter_residue_connections64.clone()
    connections[0, ligand, 0] = torch.tensor((receptor, 0))
    connected = attr.evolve(pose_stack, inter_residue_connections64=connections)
    with pytest.raises(ValueError, match="ligand bond to reach a retained block"):
        build_live_lk_ball_data(connected, ligand, param_db)
    # Retaining the partner makes the same bond legal.
    build_live_lk_ball_data(connected, ligand, param_db, extra_blocks=(receptor,))


@pytest.mark.parametrize(
    "build, update, score",
    [
        (build_live_hbond_data, set_hbond_pose_variants, score_ligand_hbond),
        (build_live_lk_ball_data, set_lk_ball_pose_variants, score_ligand_lk_ball),
    ],
)
def test_live_variant_tables_reuse_storage(build, update, score, torch_device):
    pose, params = load_target_pose(next(iter(GOLDEN_PER_TERM)))
    ligand = find_ligand_block(pose)
    index = int(pose.block_type_ind64[0, ligand])
    slots = torch.arange(pose.block_type(0, ligand).n_atoms).flip(0)
    data = build(pose, ligand, params, ligand_atom_maps={index: slots}).to(
        torch_device, torch.float32
    )
    coords = ligand_coordinates(pose, ligand).to(torch_device, torch.float32)
    coords.requires_grad_()
    expected = score(data, coords)
    (grad,) = torch.autograd.grad(expected.sum(), coords)
    update(data, [index, index])
    addresses = [t.data_ptr() for t in data._pose_tables()]
    for table in data._pose_tables():
        table.zero_()
    update(data, iter([index, index]))
    assert [t.data_ptr() for t in data._pose_tables()] == addresses
    listed = [t.clone() for t in data._pose_tables()]
    for table in data._pose_tables():
        table.zero_()
    # Device block types gather the same rows without a host round trip.
    update(data, torch.tensor([index, index], device=torch_device))
    assert [t.data_ptr() for t in data._pose_tables()] == addresses
    for table, listed_table in zip(data._pose_tables(), listed, strict=True):
        assert torch.equal(table, listed_table)
    batch = coords.flip(1).repeat(2, 1, 1)
    actual = score(data, batch)
    (actual_grad,) = torch.autograd.grad(actual.sum(), batch)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        actual_grad, grad.flip(1).expand_as(batch), rtol=1e-5, atol=1e-5
    )
    for unknown in ([index, -1], torch.tensor([index + 1], device=torch_device)):
        with pytest.raises(ValueError, match="ligand block types"):
            update(data, unknown)


def test_live_lk_ball_degenerate_water_matches_reference(torch_device):
    """Polar sites whose constructed waters are all NaN contribute zero."""
    pose, params = load_target_pose("fxa")
    ligand = find_ligand_block(pose)
    data = build_live_lk_ball_data(pose, ligand, params).to(torch_device, torch.float64)
    coords = ligand_coordinates(pose, ligand).to(torch_device, torch.float64)
    # Collapse supporting base atoms on acceptor-only polar sites so all their
    # water slots evaluate to NaN while heavy-atom coordinates remain finite.
    bad = coords.clone()
    water_atoms = data.ligand_water_atoms[0]
    water_kinds = data.ligand_water_kinds[0]
    collapsed = 0
    for p in range(water_kinds.shape[0]):
        kinds = [int(water_kinds[p, w]) for w in range(4) if int(water_kinds[p, w]) > 0]
        if kinds and all(k == 2 for k in kinds):
            for w in range(4):
                if int(water_kinds[p, w]) == 2:
                    anchor = int(water_atoms[p, w, 0])
                    base = int(water_atoms[p, w, 1])
                    bad[0, base] = bad[0, anchor]
            collapsed += 1
    assert collapsed > 0
    bad.requires_grad_()
    live = score_ligand_lk_ball(data, bad)
    (live_grad,) = torch.autograd.grad(live.sum(), bad)
    # Compare against reference whole-pose LKBall on the exact same coordinates.
    score_types = _TERMS["lk_ball"][2]
    sfxn = ScoreFunction(params, device=torch_device)
    for st in score_types:
        sfxn.set_weight(st, 1.0)
    stack = PoseStackBuilder.from_poses([pose], device=torch_device)
    scorer = sfxn.render_block_pair_scoring_module(stack)
    full_coords = stack.coords.clone().to(torch.float64)
    offset = int(pose.block_coord_offset[0, ligand])
    n_atoms = pose.block_type(0, ligand).n_atoms
    full_coords[:, offset : offset + n_atoms] = bad
    pair = scorer(full_coords, sum_terms=False, apply_weights=False)
    interface = pair[:, :, ligand].sum(-1) + pair[:, :, :, ligand].sum(-1)
    interface = interface - 2 * pair[:, :, ligand, ligand]
    (ref_grad,) = torch.autograd.grad(interface.sum(), bad)
    assert live.isfinite().all()
    assert live_grad.isfinite().all()
    torch.testing.assert_close(live, interface.T, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(live_grad, ref_grad, rtol=1e-5, atol=1e-5)
