from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cache
from typing import Any, TYPE_CHECKING

import torch

from tmol.chemical import RefinedResidueType
from tmol_core.scoring.channels import MOVABLE_BLOCK_TERMS, TERM_N_BODIES, term_name
from tmol_core.pose.builder import _lockstep_group_for_block
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.score.common._scoring_module import (
    TermBlockPairScoringModule,
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)

if TYPE_CHECKING:
    from tmol.pack import RotamerSet


@cache
def _exact_bridge():
    from tmol._load_ext import _load_bridge

    return _load_bridge()


@dataclass(frozen=True)
class _ExactScoreOps:
    """Arguments shared by the six ExactScoreOp entries in torch_exact_kernels.hh."""

    op_id: int
    lockstep: bool = False

    def pose(self, rot_coords, *rest):
        # The native interface takes tensors only. Drop max_n_rots_per_pose.
        args = [*rest[:11], *rest[12:-1]]
        return _exact_bridge().exact_pose_score(
            rot_coords, args, self.op_id, bool(rest[-1])
        )

    def rotamer(self, rot_coords, *rest, topology_only=False):
        # Rotamer tails insert lockstep_group_for_block before max_n_rots_per_pose.
        common = 12 if self.lockstep else 11
        args = [*rest[:common], *rest[13:-1]]
        return _exact_bridge().exact_rotamer_score(
            rot_coords, args, self.op_id, bool(rest[-1]), bool(topology_only)
        )

    def packing(self, rot_coords, *rest):
        yield self.rotamer(rot_coords, *rest[:-1], topology_only=rest[-1])


class EnergyTerm:
    """Base protocol for topology setup and rendering of one energy term."""

    _class_name: str | None = None
    _term_key: str | None = None
    _n_bodies: int | None = None
    _takes_movable_blocks: bool | None = None
    _shared_rotamer_dispatch: bool = False
    _rotamer_dispatch_key: Hashable | None = None
    _exact_ops: _ExactScoreOps | None = None
    score_only_in_no_grad: bool = False

    def __init__(self, **kwargs):
        pass

    @classmethod
    def class_name(cls) -> str:
        if cls._class_name is not None:
            return cls._class_name
        if cls._term_key is not None:
            return term_name(cls._term_key)
        raise NotImplementedError()

    @classmethod
    def score_types(cls) -> list[Any]:
        if cls._term_key is not None:
            from tmol.score._score_types import _score_types_for_term

            return _score_types_for_term(cls._term_key)
        raise NotImplementedError()

    def n_bodies(self) -> int:
        if self._n_bodies is not None:
            return self._n_bodies
        if self._term_key is not None:
            return TERM_N_BODIES[self._term_key]
        raise NotImplementedError()

    def accepts_shared_rotamer_dispatch(self) -> bool:
        return self._shared_rotamer_dispatch

    def rotamer_dispatch_key(self) -> Hashable | None:
        return self._rotamer_dispatch_key

    def get_packing_rotamer_score_term_function(self) -> Callable | None:
        if self._exact_ops is not None and self._exact_ops.lockstep:
            return self._exact_ops.packing
        return None

    def setup_block_type(self, block_type: RefinedResidueType) -> None:
        pass

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        pass

    def setup_poses(self, pose_stack: PoseStack) -> None:
        pass

    def set_options(self, options: dict) -> None:
        pass

    def get_score_term_attributes(self, pose_stack: PoseStack):
        raise NotImplementedError()

    def get_pose_score_term_function(self):
        if self._exact_ops is None:
            raise NotImplementedError()
        return self._exact_ops.pose

    def get_rotamer_score_term_function(self):
        if self._exact_ops is None:
            raise NotImplementedError()
        return self._exact_ops.rotamer

    def get_block_neighbor_cutoff(self) -> float | None:
        return None

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[object]:
        return self.get_score_term_attributes(pose_stack)

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        return False

    def block_pair_score_term_is_invariant_zero_off_diagonal(
        self, pose_stack: PoseStack
    ) -> bool:
        return self.n_bodies() == 1

    def takes_movable_blocks(self) -> bool:
        if self._takes_movable_blocks is not None:
            return self._takes_movable_blocks
        return self._term_key in MOVABLE_BLOCK_TERMS

    def _score_term_attributes_with_movable_blocks(self, pose_stack: PoseStack):
        attrs = list(self.get_score_term_attributes(pose_stack))
        if not self.takes_movable_blocks():
            return attrs, None
        slot = len(attrs)
        attrs.append(torch.empty((0, 0), dtype=torch.int32, device=pose_stack.device))
        return attrs, slot

    def _render_module(
        self, pose_stack: PoseStack, module_cls, *, include_no_grad: bool
    ):
        attrs, movable_slot = self._score_term_attributes_with_movable_blocks(
            pose_stack
        )
        extra = (
            {"score_only_in_no_grad": self.score_only_in_no_grad}
            if include_no_grad
            else {}
        )
        module = module_cls(
            self.class_name(),
            pose_stack,
            attrs,
            self.get_pose_score_term_function(),
            self.get_block_neighbor_cutoff(),
            **extra,
        )
        if movable_slot is not None:
            module._movable_blocks_slot = movable_slot
        return module

    def render_whole_pose_scoring_module(
        self, pose_stack: PoseStack
    ) -> TermWholePoseScoringModule | ZeroTermPoseScoringModule:
        if self.pose_score_term_is_invariant_zero(pose_stack):
            return ZeroTermPoseScoringModule(
                self.class_name(),
                len(self.score_types()),
                pose_stack.n_poses,
                pose_stack.device,
            )
        return self._render_module(
            pose_stack, TermWholePoseScoringModule, include_no_grad=True
        )

    def render_block_pair_scoring_module(
        self, pose_stack: PoseStack, *, interaction_only: bool = False
    ) -> TermBlockPairScoringModule | ZeroTermPoseScoringModule:
        if self.pose_score_term_is_invariant_zero(pose_stack) or (
            interaction_only
            and self.block_pair_score_term_is_invariant_zero_off_diagonal(pose_stack)
        ):
            return ZeroTermPoseScoringModule(
                self.class_name(),
                len(self.score_types()),
                pose_stack.n_poses,
                pose_stack.device,
                pose_stack.max_n_blocks,
            )
        return self._render_module(
            pose_stack, TermBlockPairScoringModule, include_no_grad=False
        )

    def render_rotamer_scoring_module(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> TermRotamerScoringModule:
        try:
            f = self.get_rotamer_score_term_function()
        except NotImplementedError:
            f = self.get_score_term_function()
        return TermRotamerScoringModule(
            self.class_name(),
            rotamer_set,
            self.get_rotamer_score_term_attributes(pose_stack, rotamer_set),
            f,
            _lockstep_group_for_block(pose_stack, rotamer_set),
            self.get_block_neighbor_cutoff(),
            self.accepts_shared_rotamer_dispatch(),
            self.rotamer_dispatch_key(),
            self.get_packing_rotamer_score_term_function(),
        )
