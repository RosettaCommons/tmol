"""Live ligand-vs-fixed-receptor hbond / LK-ball against the existing tmol terms."""

import attr
import pytest
import torch

from tests.scientific.ligand.interface import GOLDEN_PER_TERM, TERM_ORDER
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
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_coordinates,
    load_target_pose,
)
from tmol_core.pose.builder import PoseStackBuilder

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


def _reference_interface(pose, ligand, param_db, score_types, ligand_coords, device):
    sfxn = ScoreFunction(param_db, device=device)
    for st in score_types:
        sfxn.set_weight(st, 1.0)
    stack = PoseStackBuilder.from_poses([pose] * ligand_coords.shape[0], device=device)
    coords = stack.coords.clone().to(torch.float64)
    off, n = (
        int(pose.block_coord_offset64[0, ligand]),
        pose.block_type(0, ligand).n_atoms,
    )
    coords[:, off : off + n] = ligand_coords
    pair = sfxn.render_block_pair_scoring_module(stack)(
        coords, sum_terms=False, apply_weights=False
    )
    iface = (
        pair[:, :, ligand].sum(-1)
        + pair[:, :, :, ligand].sum(-1)
        - 2 * pair[:, :, ligand, ligand]
    )
    return iface.T, torch.autograd.grad(iface.sum(), ligand_coords)[0]


@pytest.mark.parametrize("target", GOLDEN_PER_TERM)
@pytest.mark.parametrize("term", list(_TERMS))
def test_live_term_matches_existing_term(term, target, torch_device):
    build, score_live, score_types = _TERMS[term]
    pose, db = load_target_pose(target)
    lig = find_ligand_block(pose)
    n_atoms, n_poses = pose.block_type(0, lig).n_atoms, 4

    data = build(pose, lig, db).to(torch_device, torch.float64)
    noise = 0.1 * torch.randn(
        (n_poses, n_atoms, 3), generator=torch.Generator().manual_seed(0)
    )
    lig_coords = (ligand_coordinates(pose, lig) + noise).to(torch_device, torch.float64)
    lig_coords.requires_grad_(True)

    live = score_live(data, lig_coords).reshape(n_poses, -1)
    (live_grad,) = torch.autograd.grad(live.sum(), lig_coords)
    ref, ref_grad = _reference_interface(
        pose, lig, db, score_types, lig_coords, torch_device
    )

    golden = GOLDEN_PER_TERM[target]["interface"]
    if any(golden[TERM_ORDER.index(t.name)] for t in score_types):
        assert live.abs().max() > 0
    torch.testing.assert_close(live, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(live_grad, ref_grad, rtol=1e-5, atol=1e-5)


def test_live_lk_ball_rejects_covalently_connected_ligand():
    pose, db = load_target_pose("fxa")
    lig = find_ligand_block(pose)
    rec = next(
        b
        for b in range(pose.max_n_blocks)
        if b != lig and int(pose.block_type_ind64[0, b]) >= 0
    )
    conns = pose.inter_residue_connections64.clone()
    conns[0, lig, 0] = torch.tensor((rec, 0))
    connected = attr.evolve(pose, inter_residue_connections64=conns)
    with pytest.raises(ValueError, match="ligand bond to reach a retained block"):
        build_live_lk_ball_data(connected, lig, db)
    build_live_lk_ball_data(connected, lig, db, extra_blocks=(rec,))


@pytest.mark.parametrize(
    "build, update, score",
    [
        (build_live_hbond_data, set_hbond_pose_variants, score_ligand_hbond),
        (build_live_lk_ball_data, set_lk_ball_pose_variants, score_ligand_lk_ball),
    ],
)
def test_live_variant_tables_reuse_storage(build, update, score, torch_device):
    pose, params = load_target_pose(next(iter(GOLDEN_PER_TERM)))
    lig = find_ligand_block(pose)
    idx = int(pose.block_type_ind64[0, lig])
    slots = torch.arange(pose.block_type(0, lig).n_atoms).flip(0)
    data = build(pose, lig, params, ligand_atom_maps={idx: slots}).to(
        torch_device, torch.float32
    )
    coords = (
        ligand_coordinates(pose, lig).to(torch_device, torch.float32).requires_grad_()
    )
    expected = score(data, coords)
    (grad,) = torch.autograd.grad(expected.sum(), coords)

    update(data, [idx, idx])
    addrs = [t.data_ptr() for t in data._pose_tables()]
    snapshots = []
    for arg in (iter([idx, idx]), torch.tensor([idx, idx], device=torch_device)):
        for t in data._pose_tables():
            t.zero_()
        update(data, arg)
        assert [t.data_ptr() for t in data._pose_tables()] == addrs
        snapshots.append([t.clone() for t in data._pose_tables()])
    for a, b in zip(*snapshots, strict=True):
        assert torch.equal(a, b)

    batch = coords.flip(1).repeat(2, 1, 1)
    actual = score(data, batch)
    (actual_grad,) = torch.autograd.grad(actual.sum(), batch)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        actual_grad, grad.flip(1).expand_as(batch), rtol=1e-5, atol=1e-5
    )
    for unknown in ([idx, -1], torch.tensor([idx + 1], device=torch_device)):
        with pytest.raises(ValueError, match="ligand block types"):
            update(data, unknown)


def test_live_lk_ball_degenerate_water_matches_reference(torch_device):
    """Polar sites whose constructed waters are all NaN contribute zero."""
    pose, params = load_target_pose("fxa")
    lig = find_ligand_block(pose)
    data = build_live_lk_ball_data(pose, lig, params).to(torch_device, torch.float64)
    bad = ligand_coordinates(pose, lig).to(torch_device, torch.float64).clone()
    atoms, kinds = data.ligand_water_atoms[0], data.ligand_water_kinds[0].tolist()
    collapsed = 0
    for p, row in enumerate(kinds):
        pos = [k for k in row if k > 0]
        if pos and all(k == 2 for k in pos):
            for w, k in enumerate(row):
                if k == 2:
                    bad[0, int(atoms[p, w, 1])] = bad[0, int(atoms[p, w, 0])]
            collapsed += 1
    assert collapsed > 0
    bad.requires_grad_()
    live = score_ligand_lk_ball(data, bad)
    (live_grad,) = torch.autograd.grad(live.sum(), bad)
    ref, ref_grad = _reference_interface(
        pose, lig, params, _TERMS["lk_ball"][2], bad, torch_device
    )
    assert live.isfinite().all() and live_grad.isfinite().all()
    torch.testing.assert_close(live, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(live_grad, ref_grad, rtol=1e-5, atol=1e-5)
