"""JAX execution of the common original-fragment attribution contract."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.fragment_interactions import (
    FragmentInteractionScores,
    validate_fragment_interaction_request,
)


@partial(jax.jit, static_argnames=("n_fragments", "sum_terms"))
def _fragment_values(values, indices, columns, partner_mask, *, n_fragments, sum_terms):
    poses, left, right = indices
    result = jnp.zeros(
        (values.shape[0], partner_mask.shape[0], n_fragments), values.dtype
    )
    if n_fragments:
        for frag, partner in ((left, right), (right, left)):
            col = columns[frag]
            sel = (col >= 0) & partner_mask[poses, partner]
            result = result.at[:, poses, jnp.maximum(col, 0)].add(
                jnp.where(sel[None], values, 0)
            )
    return result.sum(0) if sum_terms else result


class FragmentScorer:
    """Prepared fragment/partner identities with differentiable coordinates."""

    def __init__(self, pose, partner_mask, sfxn, mapping, sum_terms):
        from .block_pair import BlockPairScorer

        _, plan = validate_fragment_interaction_request(
            pose,
            partner_mask,
            sfxn=sfxn,
            mapping=mapping,
            is_bool_dtype=lambda m: m.dtype == jnp.bool_,
            is_same_device=lambda m, ps: isinstance(m, jax.Array)
            and m.device == ps.device,
            has_overlap=lambda m, p: bool(
                np.asarray(m).reshape(-1)[list(p.record_linear_indices)].any()
            ),
        )
        self.mapping, self.partner_mask, self.sum_terms = (
            plan.fragment_records,
            partner_mask,
            sum_terms,
        )
        self.indices = jax.device_put(
            np.asarray(plan.fragment_block_indices, np.int32), pose.device
        )
        self.scorer = BlockPairScorer(
            sfxn,
            pose,
            interaction_only=True,
            _partner_mask=np.asarray(partner_mask),
            _fragment_blocks=plan.fragment_block_indices,
        )
        cols = np.full(pose.block_type_ind.shape[1], -1, np.int32)
        cols[list(plan.fragment_block_indices)] = np.arange(len(self.mapping))
        self.columns = jax.device_put(cols, pose.device)

    def __call__(self, coords):
        values, indices = self.scorer.pair_values(coords)
        return _fragment_values(
            values,
            indices,
            self.columns,
            self.partner_mask,
            n_fragments=self.indices.size,
            sum_terms=self.sum_terms,
        )


def render_fragment_interactions(
    pose_stack, partner_mask, sfxn, *, mapping=None, sum_terms=False
):
    return FragmentScorer(pose_stack, partner_mask, sfxn, mapping, sum_terms)


def calculate_fragment_interactions(
    pose_stack, partner_mask, sfxn, *, mapping=None, sum_terms=False
):
    scorer = render_fragment_interactions(
        pose_stack, partner_mask, sfxn, mapping=mapping, sum_terms=sum_terms
    )
    return FragmentInteractionScores(scorer(pose_stack.coords), scorer.mapping)
