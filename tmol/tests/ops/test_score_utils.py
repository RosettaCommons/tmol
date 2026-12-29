from types import SimpleNamespace

import biotite.structure as struc
import pytest
import torch

from tmol import (
    PoseStackBuilder,
    atom_array_from_pose_stack,
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    pose_stack_from_atom_array,
    pose_stack_from_file,
    run_cart_min,
)
from tmol.ops import select_blocks_from_pose_stack, select_from_pose_stack
import tmol.ops._score_utils as score_utils
from tmol.ops._score_utils import _build_coord_mask_for_mask_and_nearby_blocks


def _mock_pose(device, n_poses, n_blocks):
    return SimpleNamespace(
        device=device,
        n_poses=n_poses,
        block_type_ind=torch.zeros(n_poses, n_blocks, dtype=torch.int32, device=device),
        coords=torch.empty(n_poses, 0, 3, device=device),
    )


def test_sidechain_mask_treats_missing_mainchain_as_all_sidechain(torch_device):
    residue_type = SimpleNamespace(
        properties=SimpleNamespace(polymer=SimpleNamespace(mainchain_atoms=None)),
        atom_to_idx={},
    )
    pbt = SimpleNamespace(
        atom_is_real=torch.tensor([[True, True, False]], device=torch_device),
        active_block_types=[residue_type],
    )
    torch.testing.assert_close(
        score_utils._sidechain_atom_mask_for_block_type(
            SimpleNamespace(packed_block_types=pbt)
        ),
        pbt.atom_is_real,
    )


def test_select_from_pose_stack_matches_res_mask_to_coord_mask(torch_device):
    pose_stack = extended_pose_stack_from_sequences(
        ["AAA:KKKKK", "AA"], device=torch_device
    )
    block_mask = select_blocks_from_pose_stack(pose_stack, "[*,A,*]")
    torch.testing.assert_close(
        select_from_pose_stack(pose_stack, "[*,A,*]"),
        score_utils.res_mask_to_coord_mask(pose_stack, block_mask),
    )


def test_block_masks_must_be_on_the_pose_device(torch_device):
    meta_pose = extended_pose_stack_from_sequences(["AGA", "AGA"], device=torch_device)
    meta_mask = torch.zeros(
        (meta_pose.n_poses, meta_pose.max_n_blocks), dtype=bool, device="meta"
    )
    for fn in (
        _build_coord_mask_for_mask_and_nearby_blocks,
        score_utils.build_coord_mask_for_mask_and_interacting_atoms,
    ):
        with pytest.raises(ValueError, match="mask is on device 'meta'"):
            fn(meta_pose, meta_mask)


@pytest.mark.parametrize(
    "memory_efficient,einsum", [(False, False), (True, False), (True, True)]
)
def test_cross_block_sum_handles_different_mask_sizes(
    torch_device, monkeypatch, memory_efficient, einsum
):
    monkeypatch.setattr(score_utils, "_EINSUM_MIN_BYTES", 0 if einsum else float("inf"))
    scores = (
        torch.arange(64, dtype=torch.float32, device=torch_device)
        .reshape(2, 2, 4, 4)
        .requires_grad_(True)
    )
    mask = torch.tensor(
        [[True, False, False, False], [True, True, False, False]], device=torch_device
    )
    other = torch.tensor(
        [[False, True, False, False], [False, False, True, True]], device=torch_device
    )
    actual = score_utils._sum_cross_block_scores(
        scores, mask, other, memory_efficient=memory_efficient
    )
    expected = torch.empty_like(actual)
    expected[:, 0] = scores[:, 0, 0, 1] + scores[:, 0, 1, 0]
    expected[:, 1] = scores[:, 1, :2, 2:].sum(dim=(1, 2)) + scores[:, 1, 2:, :2].sum(
        dim=(1, 2)
    )
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    selected = (mask.unsqueeze(2) & other.unsqueeze(1)) | (
        other.unsqueeze(2) & mask.unsqueeze(1)
    )
    torch.testing.assert_close(
        scores.grad, selected.unsqueeze(0).expand_as(scores).to(scores.dtype)
    )


@pytest.mark.parametrize("broadcast", [False, True])
def test_default_sum_is_bitwise_legacy_equivalent(torch_device, broadcast):
    gen = torch.Generator(device=torch_device).manual_seed(17)
    scores = torch.randn(5, 3, 32, 32, generator=gen, device=torch_device)
    mask = torch.zeros(3, 32, dtype=torch.bool, device=torch_device)
    mask[:, :11] = True
    other = ~mask
    if broadcast:
        mask, other = mask[:1].expand_as(mask), other[:1].expand_as(other)
    cross = (mask.unsqueeze(2) & other.unsqueeze(1)) | (
        other.unsqueeze(2) & mask.unsqueeze(1)
    )
    expected = (
        scores[cross.unsqueeze(0).expand(5, -1, -1, -1)].view(5, 3, -1).sum(dim=2)
    )
    assert torch.equal(
        score_utils._sum_cross_block_scores(scores, mask, other), expected
    )


@pytest.mark.parametrize("partners", ["complement", "overlap", "empty"])
def test_shared_interface_matches_independent_masks(ubq_40_60_pose_stack, partners):
    pose = ubq_40_60_pose_stack
    blocks = torch.arange(pose.max_n_blocks, device=pose.device)
    mask = (blocks < 3).expand(pose.n_poses, -1)
    other = (
        None
        if partners == "complement"
        else (blocks == (2 if partners == "overlap" else -1)).expand_as(mask)
    )
    kwargs = dict(minimize=False, sum_terms=False)
    expected = score_utils.calculate_block_pair_ddg(
        pose, mask.clone(), None if other is None else other.clone(), **kwargs
    )
    actual = score_utils.calculate_block_pair_ddg(pose, mask, other, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_block_centroids_and_radii_with_padding(ubq_40_60_pose_stack):
    pose = ubq_40_60_pose_stack
    coords, real = pose.expand_coords()
    centers = (coords * real.unsqueeze(-1)).sum(dim=2) / real.sum(dim=2, keepdim=True)
    radii = ((coords - centers.unsqueeze(2)).square().sum(dim=3).sqrt() * real).amax(
        dim=2
    )
    for actual, ref in zip(
        score_utils.compute_block_centroids_and_furthest_dist(pose),
        (centers, radii),
        strict=True,
    ):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0, equal_nan=True)


def test_per_residue_energy_and_gradient_for_strided_scores(torch_device):
    scores = (
        torch.arange(18, dtype=torch.float64, device=torch_device)
        .view(2, 3, 3)
        .transpose(-1, -2)
        .requires_grad_()
    )
    residue_weights = scores.new_tensor([0.5, 2, 4])
    energy = score_utils.per_residue_block_pair_energies(scores)
    torch.testing.assert_close(
        energy, (scores.sum(-2) + scores.sum(-1)) * 0.5, rtol=0, atol=0
    )
    gradient = torch.autograd.grad((energy * residue_weights).sum(), scores)[0]
    pair_weights = (residue_weights[:, None] + residue_weights) * 0.5
    torch.testing.assert_close(gradient, pair_weights.expand_as(scores), rtol=0, atol=0)


def test_single_block_indices_match_boolean_masks(torch_device):
    gen = torch.Generator(device=torch_device).manual_seed(29)
    rand_scores = torch.randn(5, 3, 7, 7, generator=gen, device=torch_device)
    idx3 = torch.tensor([1, 4, 2], device=torch_device)
    mask3 = torch.zeros(3, 7, dtype=torch.bool, device=torch_device)
    mask3.scatter_(1, idx3[:, None], True)
    other = torch.tensor(
        [
            [True, True, False, True, False, False, True],
            [False, True, True, False, False, True, False],
            [True, False, False, True, True, False, True],
        ],
        device=torch_device,
    )
    torch.testing.assert_close(
        score_utils._sum_single_block_cross_scores(rand_scores, idx3, other),
        score_utils._sum_cross_block_scores(
            rand_scores, mask3, other, memory_efficient=True
        ),
    )


def test_calculate_ddg_accepts_single_block_indices(torch_device):
    scores = torch.arange(64, device=torch_device, dtype=torch.float32).reshape(
        2, 2, 4, 4
    )
    weights = torch.tensor([0.25, 1.5], device=torch_device).reshape(2, 1, 1, 1)

    def render_weighted(_pose, *, interaction_only=False):
        assert interaction_only

        class Scorer:
            def __init__(self):
                self.weights = weights

            def __call__(self, _coords, sum_terms, apply_weights=True):
                return weights * scores if apply_weights else scores

        return Scorer()

    sfxn = SimpleNamespace(
        device=torch_device, render_block_pair_scoring_module=render_weighted
    )
    idx2 = torch.tensor([0, 2], device=torch_device)
    mask2 = torch.zeros(2, 4, dtype=torch.bool, device=torch_device)
    mask2.scatter_(1, idx2[:, None], True)
    pose2 = _mock_pose(torch_device, 2, 4)
    torch.testing.assert_close(
        score_utils.calculate_block_pair_ddg(pose2, idx2, sfxn=sfxn, minimize=False),
        score_utils.calculate_block_pair_ddg(pose2, mask2, sfxn=sfxn, minimize=False),
    )
    with pytest.raises(TypeError, match="integer dtype"):
        score_utils.calculate_block_pair_ddg(
            pose2, idx2.float(), sfxn=sfxn, minimize=False
        )


def test_calculate_ddg_retains_diagonal_terms_for_overlapping_masks(torch_device):
    diag_scores = torch.zeros((1, 1, 2, 2), device=torch_device)
    diag_scores[0, 0, 0, 0] = 3
    rendered_modes = []
    diag_sfxn = SimpleNamespace(
        device=torch_device,
        render_block_pair_scoring_module=lambda _p, *, interaction_only=False: (
            rendered_modes.append(interaction_only)
            or (lambda _c, sum_terms, apply_weights=True: diag_scores)
        ),
    )
    overlap = torch.tensor([[True, False]], device=torch_device)
    result = score_utils.calculate_block_pair_ddg(
        _mock_pose(torch_device, 1, 2), overlap, overlap, sfxn=diag_sfxn, minimize=False
    )
    torch.testing.assert_close(result, torch.tensor([3.0], device=torch_device))
    assert rendered_modes == [False]


def test_interacting_coord_mask_matches_per_pose_reference(
    biotite_1ubq: struc.AtomArray, systems_bysize, torch_device
):
    pose = pose_stack_from_atom_array(
        biotite_1ubq, device=torch_device, optimize_hydrogens=False
    )
    shorter = pose_stack_from_file(
        systems_bysize[40],
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    poses = PoseStackBuilder.from_poses([pose, shorter, pose], device=torch_device)
    block_mask = torch.zeros_like(poses.block_type_ind, dtype=torch.bool)
    block_mask[0, 0] = block_mask[1, 5] = True
    block_mask[2, [0, 5]] = True

    residue_mask = score_utils.res_mask_to_coord_mask(poses, block_mask)
    sidechain_mask = score_utils.build_sidechain_coord_mask(poses)
    actual = score_utils.build_coord_mask_for_mask_and_interacting_atoms(
        poses, block_mask
    )

    exp_res = torch.zeros_like(residue_mask)
    exp_sc = torch.zeros_like(sidechain_mask)
    pbt = poses.packed_block_types
    for pi in range(poses.n_poses):
        for bi in range(poses.max_n_blocks):
            bti = int(poses.block_type_ind64[pi, bi])
            if bti < 0:
                continue
            rt = pbt.active_block_types[bti]
            off = int(poses.block_coord_offset64[pi, bi])
            if block_mask[pi, bi]:
                exp_res[pi, off : off + int(pbt.n_atoms[bti])] = True
            mc = set(rt.properties.polymer.mainchain_atoms)
            for ai, atom in enumerate(rt.atoms):
                if atom.name not in mc:
                    exp_sc[pi, off + ai] = True

    assert torch.equal(residue_mask, exp_res)
    assert torch.equal(sidechain_mask, exp_sc)
    assert score_utils.build_sidechain_coord_mask(poses) is sidechain_mask

    expected = residue_mask.clone()
    for pi in range(poses.n_poses):
        sel = poses.coords[pi, residue_mask[pi]]
        diff = poses.coords[pi, :, None, :] - sel[None, :, :]
        nearby = torch.sqrt((diff**2).sum(dim=2)).amin(dim=1) <= 5.0
        expected[pi] |= nearby & poses.real_atoms[pi] & sidechain_mask[pi]

    build = score_utils.build_coord_mask_for_mask_and_interacting_atoms
    assert torch.equal(actual, expected)
    assert torch.equal(actual, build(poses, block_mask))
    assert torch.equal(actual, build(poses, block_mask, max_workspace_bytes=1))

    mixed = block_mask.clone()
    mixed[[0, 2]] = False
    mixed_res = build(poses, mixed, max_workspace_bytes=1)
    assert not mixed_res[[0, 2]].any() and torch.equal(mixed_res[1], expected[1])
    assert not build(poses, torch.zeros_like(block_mask)).any()
    assert torch.equal(build(poses, block_mask, interaction_distance=-1), residue_mask)
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        build(poses, block_mask, max_workspace_bytes=0)


def test_build_coord_mask_and_minimize_for_first_residue(
    biotite_1ubq: struc.AtomArray, torch_device
):
    pose_stack = pose_stack_from_atom_array(
        biotite_1ubq, device=torch_device, optimize_hydrogens=False
    )
    mask = torch.zeros_like(
        pose_stack.block_coord_offset, dtype=torch.bool, device=torch_device
    )
    mask[:, 0] = True
    coord_mask = _build_coord_mask_for_mask_and_nearby_blocks(pose_stack, mask)
    assert coord_mask.shape == pose_stack.coords.shape[:2]
    assert coord_mask.dtype == torch.bool and coord_mask.count_nonzero().item() > 0

    minimized = run_cart_min(
        pose_stack, beta2016_score_function(device=torch_device), coord_mask
    )
    result = atom_array_from_pose_stack(minimized)
    assert isinstance(result, struc.AtomArray) and result.array_length() > 0
    assert not torch.any(torch.isnan(minimized.coords))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_single_pose_ddg_projects_dense_pairs_in_order(torch_device, ubq_pdb, dtype):
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=8, optimize_hydrogens=False
    )
    pose.coords = pose.coords.to(dtype)
    score = beta2016_score_function(device=torch_device)
    mask = (torch.arange(2 * pose.max_n_blocks, device=torch_device)[None] % 3 == 0)[
        :, ::2
    ]
    dense = score.render_block_pair_scoring_module(pose, interaction_only=True)(
        pose.coords, sum_terms=False
    )
    for selected in (mask, torch.zeros_like(mask)):
        cross = (selected.T & ~selected) | (~selected.T & selected)
        actual = score_utils.calculate_block_pair_ddg(
            pose, selected, sfxn=score, minimize=False, sum_terms=False
        )
        torch.testing.assert_close(actual, dense[..., cross].sum(-1), atol=0, rtol=0)
    with pytest.raises(ValueError, match="mask is on device"):
        score_utils.calculate_block_pair_ddg(pose, mask.to("meta"), minimize=False)
