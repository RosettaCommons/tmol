from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tmol_core.io.split_block_mapping import SplitBlockMapping
from tmol.types._torch import Tensor
from tmol_core.scoring.fragment_interactions import (  # noqa: F401
    FragmentInteractionScores,
    FragmentRecord,
    _LegacyFragmentMapping,
    _LegacyFragmentRecord,
    _NormalizedFragmentRecord,
    fragment_mapping_plan,
    fragments_per_chunk,
    validate_fragment_interaction_request,
)

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack
    from tmol.score._score_function import ScoreFunction

_FRAGMENT_REDUCTION_WORKSPACE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class _FragmentMappingData:
    source_mapping: SplitBlockMapping | _LegacyFragmentMapping
    fragment_records: tuple[FragmentRecord, ...]
    record_linear_indices: Tensor[torch.int64][:]
    fragment_block_indices: Tensor[torch.int64][:]


def _fragment_mapping_data(
    pose_stack: PoseStack, mapping: SplitBlockMapping | _LegacyFragmentMapping
) -> _FragmentMappingData:
    cached = getattr(pose_stack, "_fragment_interaction_mapping_data", None)
    dev = pose_stack.block_type_ind.device
    if (
        isinstance(cached, _FragmentMappingData)
        and cached.source_mapping is mapping
        and cached.record_linear_indices.device == dev
    ):
        return cached
    plan = fragment_mapping_plan(mapping, pose_stack.n_poses, pose_stack.max_n_blocks)
    data = _FragmentMappingData(
        source_mapping=mapping,
        fragment_records=plan.fragment_records,
        record_linear_indices=torch.tensor(
            plan.record_linear_indices, dtype=torch.int64, device=dev
        ),
        fragment_block_indices=torch.tensor(
            plan.fragment_block_indices, dtype=torch.int64, device=dev
        ),
    )
    pose_stack._fragment_interaction_mapping_data = data
    return data


def _sum_fragment_partner_scores(
    block_pair_scores: torch.Tensor,
    partner_mask: Tensor[torch.bool][:, :],
    fragment_block_indices: Tensor[torch.int64][:],
    *,
    max_workspace_bytes: int = _FRAGMENT_REDUCTION_WORKSPACE_BYTES,
) -> torch.Tensor:
    n_terms, n_poses, n_blocks, _ = block_pair_scores.shape
    n_frags = fragment_block_indices.numel()
    if not (n_frags and n_terms and n_poses and n_blocks):
        return (
            block_pair_scores.sum(dim=(-2, -1))
            .unsqueeze(-1)
            .expand(n_terms, n_poses, n_frags)
        )
    chunk_size = fragments_per_chunk(
        n_terms,
        n_poses,
        n_blocks,
        block_pair_scores.element_size(),
        max_workspace_bytes,
    )
    partner_w = partner_mask.to(dtype=block_pair_scores.dtype)
    partials = []
    for idx in fragment_block_indices.split(chunk_size):
        sel = torch.index_select(block_pair_scores, 2, idx)
        sel.add_(torch.index_select(block_pair_scores, 3, idx).transpose(-1, -2))
        partials.append(torch.einsum("tpfb,pb->tpf", sel, partner_w))
    return partials[0] if len(partials) == 1 else torch.cat(partials, dim=2)


def calculate_fragment_interactions(
    pose_stack: PoseStack,
    partner_mask: Tensor[torch.bool][:, :],
    sfxn: ScoreFunction,
    *,
    mapping: SplitBlockMapping | _LegacyFragmentMapping | None = None,
    sum_terms: bool = False,
) -> FragmentInteractionScores:
    """Score each ligand fragment against the blocks selected by ``partner_mask``.

    Use the pose's parameter database for ``sfxn``. The boolean mask must
    match ``pose_stack.block_type_ind`` in shape and device and exclude all
    ligand fragments. Each pose must have the same fragment layout.

    The result's ``mapping`` identifies the fragment columns of ``scores``.
    Scores have shape ``[term, pose, fragment]``, or ``[pose, fragment]``
    with ``sum_terms=True``.
    """
    _, data = validate_fragment_interaction_request(
        pose_stack,
        partner_mask,
        sfxn=sfxn,
        mapping=mapping,
        is_bool_dtype=lambda m: m.dtype == torch.bool,
        is_same_device=lambda m, ps: m.device == ps.device,
        plan_for_mapping=lambda m: _fragment_mapping_data(pose_stack, m),
        has_overlap=lambda m, d: bool(m.flatten()[d.record_linear_indices].any()),
    )
    bp = sfxn.render_block_pair_scoring_module(pose_stack, interaction_only=True)(
        pose_stack.coords, sum_terms=False
    )
    result = _sum_fragment_partner_scores(bp, partner_mask, data.fragment_block_indices)
    return FragmentInteractionScores(
        scores=result.sum(dim=0) if sum_terms else result, mapping=data.fragment_records
    )
