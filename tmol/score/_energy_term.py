from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING, NamedTuple

import torch

from tmol.chemical import RefinedResidueType
from tmol_core.scoring.channels import (
    MOVABLE_BLOCK_TERMS,
    PAIR_LAYOUTS,
    TERM_CLASSES,
    ScoreTerm,
)
from tmol.score._score_types import ScoreType
from tmol_core.pose.builder import _lockstep_group_for_block
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.score.common._scoring_module import (
    TermBlockPairScoringModule,
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _RotamerInputs,
    _reusable_setup,
    _shared_rotamer_tensors,
)

if TYPE_CHECKING:
    from tmol.pack import RotamerSet


@cache
def _score_bridge(name):
    from tmol._load_ext import _load_bridge

    return getattr(_load_bridge(), name)


@dataclass(frozen=True)
class _ExactScoreOps:
    """Adapt the public tensor layout to a registered native score."""

    key: str
    lockstep: bool = False

    def pose(self, rot_coords, *rest):
        # The native interface takes tensors only. Drop max_n_rots_per_pose.
        args = [*rest[:11], *rest[12:-1]]
        return _score_bridge("pose_" + self.key)(rot_coords, args, bool(rest[-1]))

    def rotamer(self, rot_coords, *rest, topology_only=False):
        # Rotamer tails insert lockstep_group_for_block before max_n_rots_per_pose.
        common = 12 if self.lockstep else 11
        args = [*rest[:common], *rest[13:-1]]
        return _score_bridge("rotamer_" + self.key)(
            rot_coords, args, bool(rest[-1]), bool(topology_only)
        )

    def packing(self, rot_coords, *rest):
        yield self.rotamer(rot_coords, *rest[:-1], topology_only=rest[-1])


def _pair_pose(key, coords, *args, split_pairs=False, waters=None, water_meta=()):
    # The last three arguments are the reach, block-pair flag and neighbors.
    tensors = [*args[:11], *args[12:-3], args[-1]]
    op = _score_bridge("pose_" + key)
    reach, pairs = float(args[-3]), bool(args[-2])
    if waters is not None:
        return op(coords, waters, tensors, water_meta, reach, pairs, split_pairs)
    return op(coords, tensors, reach, pairs, split_pairs)


def _pair_rotamer(key, shared, coords, *args, waters=None):
    if shared:
        tensors = _shared_rotamer_tensors(coords, args, param_end=-3)
        reach, pairs = args[-3:-1]
    else:
        tensors = [*args[:12], *args[13:-2]]
        reach, pairs = args[-2:]
    op = _score_bridge("rotamer_" + key)
    if waters is not None:
        return op(coords, waters, tensors, float(reach), bool(pairs))
    return op(coords, tensors, float(reach), bool(pairs))


class _PairScoreOps:
    """Bind the callables once so fusion can recognize unmodified terms."""

    def __init__(self, key, shared_dispatch):
        self.pose = partial(_pair_pose, key)
        self.rotamer = partial(_pair_rotamer, key, shared_dispatch)


class _ScoreKernels(NamedTuple):
    """Calls that need only prepared tensors, with no live term or database."""

    pose: Callable
    rotamer: Callable
    packing: Callable | None = None


class EnergyTerm(ScoreTerm):
    """Base protocol for topology setup and rendering of one energy term."""

    _score_type = ScoreType
    _shared_rotamer_dispatch: bool = False
    _rotamer_dispatch_key: Hashable | None = None
    _score_ops: _ExactScoreOps | _PairScoreOps | None = None
    score_only_in_no_grad: bool = False

    @staticmethod
    @cache
    def _registered_term_class(key):
        import tmol.score

        return getattr(tmol.score, TERM_CLASSES[key])

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls._term_key in PAIR_LAYOUTS:
            cls._score_ops = _PairScoreOps(cls._term_key, cls._shared_rotamer_dispatch)
        elif cls._native is not None:
            cls._score_ops = _ExactScoreOps(cls._term_key, cls._native.lockstep)

    def __init__(self, **kwargs):
        pass

    def accepts_shared_rotamer_dispatch(self) -> bool:
        return self._shared_rotamer_dispatch

    def rotamer_dispatch_key(self) -> Hashable | None:
        return self._rotamer_dispatch_key

    @classmethod
    def _prepared_kernels(cls):
        ops = cls._score_ops
        if ops is None:
            raise NotImplementedError()
        packing = (
            ops.packing if isinstance(ops, _ExactScoreOps) and ops.lockstep else None
        )
        return _ScoreKernels(ops.pose, ops.rotamer, packing)

    def get_packing_rotamer_score_term_function(self) -> Callable | None:
        return self._prepared_kernels().packing if self._score_ops else None

    def setup_block_type(self, block_type: RefinedResidueType) -> None:
        pass

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        pass

    def setup_poses(self, pose_stack: PoseStack) -> None:
        pass

    def get_score_term_attributes(self, pose_stack: PoseStack):
        raise NotImplementedError()

    def get_pose_score_term_function(self):
        return self._prepared_kernels().pose

    def get_rotamer_score_term_function(self):
        return self._prepared_kernels().rotamer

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

    def _score_term_attributes_with_movable_blocks(self, pose_stack: PoseStack):
        attrs = list(self.get_score_term_attributes(pose_stack))
        if not self.takes_movable_blocks():
            return attrs, None
        slot = len(attrs)
        attrs.append(torch.empty((0, 0), dtype=torch.int32, device=pose_stack.device))
        return attrs, slot

    @classmethod
    def _bind_prepared(cls, inputs, args, cutoff, *, score_only_in_no_grad=False):
        """Bind native arguments after a device transfer or archive load."""
        name = cls.class_name()
        kernels = cls._prepared_kernels()
        if isinstance(inputs, _RotamerInputs):
            module = TermRotamerScoringModule(
                name,
                inputs,
                args,
                kernels.rotamer,
                None,
                cutoff,
                cls._shared_rotamer_dispatch,
                cls._rotamer_dispatch_key,
                kernels.packing,
            )
        else:
            module = TermWholePoseScoringModule(
                name, inputs, args, kernels.pose, cutoff, score_only_in_no_grad
            )
            if cls._term_key in MOVABLE_BLOCK_TERMS:
                module._movable_blocks_slot = len(args) - 1
        module.n_score_types = len(cls.score_types())
        return module

    @_reusable_setup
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
            (
                self._prepared_kernels().pose
                if self._native and self._is_stock
                else self.get_pose_score_term_function()
            ),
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

    @_reusable_setup
    def render_rotamer_scoring_module(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> TermRotamerScoringModule:
        if self._native and self._is_stock:
            kernels = self._prepared_kernels()
            f, packing = kernels.rotamer, kernels.packing
        else:
            # Keep custom term implementations and their instance overrides.
            try:
                f = self.get_rotamer_score_term_function()
            except NotImplementedError:
                f = self.get_score_term_function()
            packing = self.get_packing_rotamer_score_term_function()
        return TermRotamerScoringModule(
            self.class_name(),
            rotamer_set,
            self.get_rotamer_score_term_attributes(pose_stack, rotamer_set),
            f,
            _lockstep_group_for_block(pose_stack, rotamer_set),
            self.get_block_neighbor_cutoff(),
            self.accepts_shared_rotamer_dispatch(),
            self.rotamer_dispatch_key(),
            packing,
        )
