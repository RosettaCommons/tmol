from __future__ import annotations

from collections.abc import Callable, Hashable
from importlib import import_module
from typing import Any, TYPE_CHECKING

import torch

from tmol.chemical import RefinedResidueType
from tmol.pose._conjugated_groups import _lockstep_group_for_block
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.pose._pose_stack import PoseStack
from tmol.score.common._scoring_module import (
    TermBlockPairScoringModule,
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)

if TYPE_CHECKING:
    from tmol.pack import RotamerSet


class EnergyTerm:
    """Base protocol for topology setup and rendering of one energy term."""

    _class_name: str | None = None
    _term_key: str | None = None
    _n_bodies: int | None = None
    _takes_movable_blocks: bool = False
    _shared_rotamer_dispatch: bool = False
    _rotamer_dispatch_key: Hashable | None = None
    _pose_op: tuple[str, str] | None = None
    _rotamer_op: tuple[str, str] | None = None
    _packing_op: tuple[str, str] | None = None
    score_only_in_no_grad: bool = False

    def __init__(self, **kwargs):
        pass

    @classmethod
    def class_name(cls) -> str:
        if cls._class_name is not None:
            return cls._class_name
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
        raise NotImplementedError()

    def accepts_shared_rotamer_dispatch(self) -> bool:
        return self._shared_rotamer_dispatch

    def rotamer_dispatch_key(self) -> Hashable | None:
        return self._rotamer_dispatch_key

    def _resolve_op(self, spec: tuple[str, str] | None) -> Callable | None:
        return None if spec is None else getattr(import_module(spec[0]), spec[1])

    def get_packing_rotamer_score_term_function(self) -> Callable | None:
        return self._resolve_op(self._packing_op)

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
        op = self._resolve_op(self._pose_op)
        if op is None:
            raise NotImplementedError()
        return op

    def get_rotamer_score_term_function(self):
        op = self._resolve_op(self._rotamer_op)
        if op is None:
            raise NotImplementedError()
        return op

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
        return self._takes_movable_blocks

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
