import torch

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.query import select_blocks_from_pose_stack
from tmol.score._score_function import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.score import beta2016_score_function
from tmol.pack._pack_rotamers import pack_rotamers
from tmol_core.pack.task import PackerTask, PackerPalette
from tmol.pack import ConjugatedSCSampler, IncludeCurrentSampler, SidechainSampler
from tmol.optimization._minimizers import run_cart_min
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device

_EINSUM_MIN_BYTES = 512 * 1024 * 1024
_DEFAULT_INTERACTION_DISTANCE_WORKSPACE_BYTES = 256 * 1024 * 1024


def _cached_attr(obj, name: str, build):
    if hasattr(obj, name):
        return getattr(obj, name)
    value = build()
    object.__setattr__(obj, name, value)
    return value


def _nearby_block_mask(
    pose_stack: PoseStack, mask: Tensor[torch.bool][:, :]
) -> Tensor[torch.bool][:, :]:
    adjacency = compute_block_adjacency(
        *compute_block_centroids_and_furthest_dist(pose_stack)
    )
    return (mask.unsqueeze(2) & adjacency).any(dim=1)


def _cross_block_mask(mask, other_mask):
    forward = mask.unsqueeze(-1) & other_mask.unsqueeze(-2)
    return forward | forward.transpose(-1, -2)


def _sum_cross_block_scores(
    block_pair_scores: Tensor[torch.float32][:, :, :, :],
    mask: Tensor[torch.bool][:, :],
    other_mask: Tensor[torch.bool][:, :],
    *,
    memory_efficient: bool = False,
) -> Tensor[torch.float32][:, :]:
    """Sum both orientations selected by two ``[n_poses, n_blocks]`` block masks."""
    cross_mask = _cross_block_mask(mask, other_mask)
    n_terms, n_poses = block_pair_scores.shape[:2]

    if not memory_efficient:
        if cross_mask.shape[0] == 1:
            return block_pair_scores[..., cross_mask[0]].sum(dim=-1)
        selected = block_pair_scores[:, cross_mask]
        counts = cross_mask.sum(dim=(1, 2)).tolist()
        if min(counts) != max(counts):
            return torch.stack(
                [part.sum(dim=1) for part in selected.split(counts, dim=1)], dim=1
            )
        return selected.reshape(n_terms, n_poses, -1).sum(dim=2)

    if (
        block_pair_scores.numel() * block_pair_scores.element_size()
        >= _EINSUM_MIN_BYTES
    ):
        return torch.einsum(
            "tpij,pij->tp", block_pair_scores, cross_mask.to(block_pair_scores.dtype)
        )
    return block_pair_scores.masked_fill(~cross_mask.unsqueeze(0), 0).sum(dim=(2, 3))


def _sum_single_block_cross_scores(
    block_pair_scores: Tensor[torch.float32][:, :, :, :],
    block_indices: Tensor[torch.int64][:],
    other_mask: Tensor[torch.bool][:, :],
    *,
    sets_are_disjoint: bool = False,
) -> Tensor[torch.float32][:, :]:
    """Sum interactions between one block per pose and selected partner blocks."""
    n_terms, n_poses, n_blocks, _ = block_pair_scores.shape
    idx = block_indices.reshape(1, n_poses, 1, 1)
    rows = block_pair_scores.gather(2, idx.expand(n_terms, -1, 1, n_blocks)).squeeze(2)
    columns = block_pair_scores.gather(3, idx.expand(n_terms, -1, n_blocks, 1)).squeeze(
        3
    )
    if sets_are_disjoint:
        return rows.add_(columns).mul_(other_mask.unsqueeze(0)).sum(dim=2)

    diagonal = rows.gather(
        2, block_indices[None, :, None].expand(n_terms, -1, 1)
    ).squeeze(2)
    cross_scores = rows.add_(columns).mul_(other_mask.unsqueeze(0)).sum(dim=2)
    diagonal_selected = other_mask.gather(1, block_indices[:, None]).squeeze(1)
    # Subtract the duplicate diagonal contribution when a block is in both sets.
    return cross_scores - diagonal * diagonal_selected.unsqueeze(0)


def calculate_block_pair_ddg(
    pose_stack: PoseStack,
    mask: Tensor[torch.bool][:, :] | Tensor[torch.int64][:],
    mask2: Tensor[torch.bool][:, :] | None = None,
    sfxn: ScoreFunction | None = None,
    max_workspace_bytes: int | None = None,
    param_db: ParameterDatabase | None = None,
    *,
    minimize: bool = True,
    pack: bool = False,
    memory_efficient: bool = False,
    sum_terms: bool = True,
    return_pose_stack: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, PoseStack]:
    """Score interactions between two block sets in each pose.

    ``mask`` selects the first set (``[n_poses, n_blocks]`` bool or ``[n_poses]``
    int indices) and ``mask2`` defaults to ``~mask``. Raises ``ValueError`` if
    ``mask``, ``mask2``, or ``sfxn`` is on a different device than ``pose_stack``.
    """
    _check_same_device(
        ("pose_stack", pose_stack), ("mask", mask), ("mask2", mask2), ("sfxn", sfxn)
    )
    single_block_indices = None
    if mask.ndim == 1 and mask.dtype != torch.bool:
        if torch.is_floating_point(mask) or torch.is_complex(mask):
            raise TypeError("single-block mask indices must have an integer dtype")
        if mask.shape[0] != pose_stack.n_poses:
            raise ValueError("mask must contain one block index per pose")
        single_block_indices = mask.to(dtype=torch.long)
        mask = torch.zeros_like(pose_stack.block_type_ind, dtype=torch.bool)
        mask.scatter_(1, single_block_indices[:, None], True)

    if sfxn is None:
        sfxn = beta2016_score_function(device=pose_stack.device)

    if pack:
        pack_mask = mask | _nearby_block_mask(pose_stack, mask)
        task = PackerTask(pose_stack, PackerPalette())
        task.add_conformer_sampler(
            ConjugatedSCSampler(
                SidechainSampler.from_database(
                    param_db or getattr(sfxn, "_param_db", None),
                    device=pose_stack.device,
                )
            )
        )
        task.add_conformer_sampler(IncludeCurrentSampler())
        task.restrict_to_repacking()
        task.disable_packing_by_block_mask(~pack_mask)
        pose_stack = pack_rotamers(pose_stack, sfxn, task)

    if minimize:
        pose_stack = run_cart_min(
            pose_stack,
            sfxn,
            build_coord_mask_for_mask_and_interacting_atoms(
                pose_stack, mask, max_workspace_bytes=max_workspace_bytes
            ),
        )

    shared = mask.stride(0) == 0 and (mask2 is None or mask2.stride(0) == 0)
    default_reduction = not memory_efficient and single_block_indices is None
    if shared and default_reduction:
        mask = mask[0]
        if mask2 is not None:
            mask2 = mask2[0]
    other_mask = mask2 if mask2 is not None else ~mask
    sets_are_disjoint = mask2 is None or not bool((mask & other_mask).any())
    scorer = sfxn.render_block_pair_scoring_module(
        pose_stack, interaction_only=sets_are_disjoint
    )
    if default_reduction and (
        shared
        or (
            pose_stack.n_poses == 1
            and getattr(scorer, "_interaction_lanes", None) is not None
        )
    ):
        if not shared:
            mask, other_mask = mask[0], other_mask[0]
        ddg_scores = scorer.score_interactions(
            pose_stack.coords,
            _cross_block_mask(mask, other_mask).nonzero(),
            sum_terms=False,
        )
    elif single_block_indices is None:
        ddg_scores = _sum_cross_block_scores(
            scorer(pose_stack.coords, sum_terms=False),
            mask,
            other_mask,
            memory_efficient=memory_efficient,
        )
    else:
        ddg_scores = _sum_single_block_cross_scores(
            scorer(pose_stack.coords, sum_terms=False, apply_weights=False),
            single_block_indices,
            other_mask,
            sets_are_disjoint=sets_are_disjoint,
        ) * scorer.weights[:, 0, 0, 0].unsqueeze(1)

    if sum_terms:
        ddg_scores = ddg_scores.sum(dim=0)
    return (ddg_scores, pose_stack) if return_pose_stack else ddg_scores


def per_residue_block_pair_energies(block_pair_scores: torch.Tensor) -> torch.Tensor:
    """Reduce ``[..., n_blocks, n_blocks]`` block-pair scores to one energy per residue."""
    diag = torch.diagonal(block_pair_scores, dim1=-2, dim2=-1)
    symmetrized = block_pair_scores + block_pair_scores.transpose(-2, -1)
    torch.diagonal(symmetrized, dim1=-2, dim2=-1).zero_()
    return diag + 0.5 * symmetrized.sum(dim=-1)


def block_energies(
    pose_stack: PoseStack,
    pose: int,
    blocks: list,
    score_function: ScoreFunction,
    score_type: ScoreType,
) -> list:
    """Weighted energy of one term involving each block (row + column - diagonal)."""
    _check_same_device(("pose_stack", pose_stack), ("score_function", score_function))
    block_scorer = score_function.render_block_pair_scoring_module(pose_stack)
    terms = block_scorer(pose_stack.coords, sum_terms=False, apply_weights=True)
    pair = terms[score_function.all_score_types().index(score_type), pose]
    return [float(pair[b].sum() + pair[:, b].sum() - pair[b, b]) for b in blocks]


def get_chain_mask(pose_stack: PoseStack, chain: str) -> torch.Tensor:
    """Boolean ``[n_poses, max_n_blocks]`` mask where a block has ``chain``."""
    return torch.as_tensor(
        pose_stack.pdb_info.chain_labels == chain,
        dtype=torch.bool,
        device=pose_stack.device,
    )


def res_mask_to_coord_mask(
    pose_stack: PoseStack, mask: Tensor[torch.bool][:, :]
) -> Tensor[torch.bool][:, :]:
    """Expand a ``[n_poses, n_blocks]`` block selection into a real-atom mask."""
    _check_same_device(("pose_stack", pose_stack), ("mask", mask))
    block_for_atom, _, real_atoms = _compact_atom_layout(pose_stack)
    return mask.gather(1, block_for_atom) & real_atoms


def select_from_pose_stack(
    pose_stack: PoseStack, selection_string: str
) -> Tensor[torch.bool][:, :]:
    """Atom mask shaped ``[n_poses, max_n_atoms]`` from a block selection string."""
    return res_mask_to_coord_mask(
        pose_stack, select_blocks_from_pose_stack(pose_stack, selection_string)
    )


def _compact_atom_layout(
    pose_stack: PoseStack,
) -> tuple[
    Tensor[torch.int64][:, :],
    Tensor[torch.int64][:, :],
    Tensor[torch.bool][:, :],
]:
    """Map compact pose coordinates to cached ``(block, local_atom, real_atoms)``."""

    def _build():
        n_poses, max_n_atoms, _ = pose_stack.coords.shape
        atom_index = (
            torch.arange(max_n_atoms, device=pose_stack.device)
            .expand(n_poses, -1)
            .contiguous()
        )
        # Replace zero-padded block offsets with an end sentinel so rows are sorted.
        block_starts = pose_stack.block_coord_offset64.masked_fill(
            pose_stack.block_type_ind64 < 0, max_n_atoms
        )
        block_for_atom = (
            torch.searchsorted(block_starts.contiguous(), atom_index, right=True)
            .sub_(1)
            .clamp_(0, pose_stack.max_n_blocks - 1)
        )
        real_atoms = pose_stack.real_atoms
        atom_in_block = atom_index.sub(
            pose_stack.block_coord_offset64.gather(1, block_for_atom)
        ).masked_fill_(~real_atoms, 0)
        return (block_for_atom, atom_in_block, real_atoms)

    return _cached_attr(pose_stack, "_score_utils_compact_atom_layout", _build)


def _sidechain_atom_mask_for_block_type(
    pose_stack: PoseStack,
) -> Tensor[torch.bool][:, :]:
    """Return a cached ``[n_types, max_n_block_atoms]`` side-chain mask."""
    pbt = pose_stack.packed_block_types

    def _build():
        mask = pbt.atom_is_real.clone()
        for idx, rt in enumerate(pbt.active_block_types):
            polymer = rt.properties.polymer
            if polymer is not None and polymer.mainchain_atoms:
                mask[idx, [rt.atom_to_idx[a] for a in polymer.mainchain_atoms]] = False
        return mask

    return _cached_attr(pbt, "_sidechain_atom_mask", _build)


def build_sidechain_coord_mask(
    pose_stack: PoseStack,
) -> Tensor[torch.bool][:, :]:
    """Select side-chain atoms (all real atoms for non-polymers) in each pose."""

    def _build():
        block_for_atom, atom_in_block, real_atoms = _compact_atom_layout(pose_stack)
        bt = pose_stack.block_type_ind64.gather(1, block_for_atom).clamp_min(0)
        return (
            _sidechain_atom_mask_for_block_type(pose_stack)[bt, atom_in_block]
            & real_atoms
        )

    return _cached_attr(pose_stack, "_score_utils_sidechain_coord_mask", _build)


def compute_block_centroids_and_furthest_dist(
    pose_stack: PoseStack,
) -> tuple[Tensor[torch.float32][:, :, 3], Tensor[torch.float32][:, :]]:
    """Compute each block's centroid and enclosing radius (NaN for padding)."""
    coords, real = pose_stack.expand_coords()
    dtype = torch.promote_types(coords.dtype, torch.float32)
    centers = coords.sum(dim=2, dtype=dtype) / real.sum(dim=2, keepdim=True).float()
    distances = (coords - centers.unsqueeze(2)).square().sum(dim=3).sqrt()
    return centers, (distances * real).amax(dim=2)


@torch.no_grad()
def build_coord_mask_for_mask_and_interacting_atoms(
    pose_stack: PoseStack,
    mask: Tensor[torch.bool][:, :],
    interaction_distance: float = 5.0,
    *,
    max_workspace_bytes: int | None = None,
) -> Tensor[torch.bool][:, :]:
    """Select masked blocks and nearby side-chain atoms within ``interaction_distance``."""
    _check_same_device(("pose_stack", pose_stack), ("mask", mask))
    if max_workspace_bytes is None:
        max_workspace_bytes = _DEFAULT_INTERACTION_DISTANCE_WORKSPACE_BYTES
    if max_workspace_bytes <= 0:
        raise ValueError("max_workspace_bytes must be positive")

    coord_mask = res_mask_to_coord_mask(pose_stack, mask)
    if interaction_distance < 0:
        return coord_mask

    n_masked_atoms = coord_mask.sum(dim=1)
    max_n_masked_atoms = int(n_masked_atoms.max().item())
    if max_n_masked_atoms == 0:
        return coord_mask

    coords = pose_stack.coords
    n_poses, max_n_atoms, coordinate_dim = coords.shape
    selected = coords[coord_mask]
    slots = torch.arange(max_n_masked_atoms, device=coords.device)
    valid = slots < n_masked_atoms[:, None]
    starts = n_masked_atoms.cumsum(0) - n_masked_atoms
    masked_coords = selected[
        (starts[:, None] + slots).clamp_max_(selected.shape[0] - 1)
    ]

    bytes_per_pose = (
        max_n_atoms * max_n_masked_atoms * (coordinate_dim + 1) * coords.element_size()
    )
    poses_per_chunk = max(1, max_workspace_bytes // bytes_per_pose)
    nearby_atoms = torch.empty_like(coord_mask)
    cutoff_sq = interaction_distance * interaction_distance
    for first_pose in range(0, n_poses, poses_per_chunk):
        batch = slice(first_pose, first_pose + poses_per_chunk)
        sq_dist = (
            (coords[batch, :, None] - masked_coords[batch, None]).square_().sum(dim=-1)
        )
        sq_dist.masked_fill_(~valid[batch, None], float("inf"))
        nearby_atoms[batch] = sq_dist.amin(dim=-1) <= cutoff_sq

    return coord_mask | (nearby_atoms & build_sidechain_coord_mask(pose_stack))


def _build_coord_mask_for_mask_and_nearby_blocks(
    pose_stack: PoseStack, mask: Tensor[torch.bool][:, :]
) -> Tensor[torch.bool][:, :]:
    """Select masked blocks and side chains of centroid-adjacent blocks."""
    return res_mask_to_coord_mask(pose_stack, mask) | (
        res_mask_to_coord_mask(pose_stack, _nearby_block_mask(pose_stack, mask))
        & build_sidechain_coord_mask(pose_stack)
    )


def compute_block_adjacency(
    block_centroids: Tensor[torch.float32][:, :, 3],
    block_furthest_dist: Tensor[torch.float32][:, :],
    constant: float = 5.0,
) -> Tensor[torch.bool][:, :, :]:
    """Find blocks whose enclosing spheres are within ``constant`` Angstroms."""
    _check_same_device(
        ("block_centroids", block_centroids),
        ("block_furthest_dist", block_furthest_dist),
    )
    centroid_dists = (
        (block_centroids.unsqueeze(2) - block_centroids.unsqueeze(1))
        .square_()
        .sum(dim=-1)
        .sqrt_()
    )
    dist_sum = block_furthest_dist.unsqueeze(2) + block_furthest_dist.unsqueeze(1)
    adjacency = centroid_dists < (dist_sum + constant)
    adjacency.diagonal(dim1=-2, dim2=-1).fill_(False)
    return adjacency
