"""Concrete packing task, palette, and sampling policy over ``Backend``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING, Any, Collection

import attr
import numpy as np

from tmol_core.array import check_int32
from tmol_core.pack.chi import (
    DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
    DEFAULT_CHI_SAMPLE_LIMIT,
)
from tmol_core.pack.palette import (  # noqa: F401 (legacy helper reexports)
    _backbone_signatures as _core_backbone_signatures,
    _exchangeable as _exchangeable,
    _mainchain_elements as _mainchain_elements,
    _set_compare as _set_compare,
    prepare_packer_palette,
)
from tmol_core.runtime import (
    Array,
    Backend,
    backend_for_array,
    backend_for_pose,
    to_numpy as _runtime_to_numpy,
)

if TYPE_CHECKING:
    from tmol_core.pack.samplers import ConformerSampler
    from tmol_core.pose.packed_block_types import PackedBlockTypes
    from tmol_core.pose.pose_stack import PoseStack

_PALETTE_ANNOTATION_ATTRS = {
    False: "default_packer_palette_annotations",
    True: "noncanonical_packer_palette_annotations",
}


def chi_sample_budget(expanded_limit: int, limit: int) -> tuple[int, int]:
    """Validate the two positive integer limits without coercing real values."""
    try:
        if isinstance(expanded_limit, bool) or isinstance(limit, bool):
            raise TypeError
        expanded_limit, limit = operator.index(expanded_limit), operator.index(limit)
    except TypeError:
        raise ValueError("chi sample budget limits must be positive integers") from None
    if expanded_limit < 1 or limit < 1:
        raise ValueError("chi sample budget limits must be positive integers")
    return expanded_limit, limit


@dataclass(frozen=True)
class PackingTaskRows:
    real_block_pose: Array
    real_block_block: Array
    cons_bt_pose: Array
    cons_bt_block: Array
    cons_bt_which_block_type: Array
    cons_bt_block_type: Array
    global_block_ind_for_considered_block_types: Array
    allowed_bt_pose: Array
    allowed_bt_block: Array
    allowed_bt_which_block_type: Array
    allowed_bt_block_type: Array
    is_cons_bt_allowed: Array
    allowed_cons_bt: Array


def prepare_packing_task_rows(
    is_real_block: np.ndarray, considered: np.ndarray, allowed: np.ndarray
) -> PackingTaskRows:
    """Map padded choices to stable pose/block/slot-ordered concrete rows."""
    return _packing_rows(is_real_block, considered, allowed, np.nonzero)


def _packing_rows(
    is_real_block: Array, considered: Array, allowed: Array, nonzero: Callable
) -> PackingTaskRows:
    real_pose, real_block = nonzero(is_real_block)
    pose, block, slot = nonzero(considered != -1)
    allowed_pose, allowed_block, allowed_slot = nonzero(allowed)
    selected = allowed[pose, block, slot]
    return PackingTaskRows(
        real_pose,
        real_block,
        pose,
        block,
        slot,
        considered[pose, block, slot],
        considered.shape[1] * pose + block,
        allowed_pose,
        allowed_block,
        allowed_slot,
        considered[allowed_pose, allowed_block, allowed_slot],
        selected,
        nonzero(selected)[0],
    )


@attr.define(slots=True, frozen=True)
class PackerPalleteAnnotation:
    """Cached residue-type compatibility arrays for a packer palette."""

    max_n_allowed: int
    n_allowed_block_types_for_block_type: Array
    allowed_block_types_for_block_type: Array
    allowed_block_type_is_orig: Array
    restrict_to_repacking_masks: Array


def _backbone_signatures(pbt: PackedBlockTypes) -> list[Any]:
    return _core_backbone_signatures(pbt.chem_db, pbt.active_block_types)


def _annotate_packed_block_types_for_default_packer_palette(
    pbt: PackedBlockTypes, noncanonical_design: bool = False
) -> PackerPalleteAnnotation:
    attr_name = _PALETTE_ANNOTATION_ATTRS[bool(noncanonical_design)]
    cached = getattr(pbt, attr_name, None)
    if cached is not None:
        return cached
    be = backend_for_array(pbt.n_atoms)
    data = prepare_packer_palette(
        pbt.chem_db, pbt.active_block_types, noncanonical_design
    )
    annotation = PackerPalleteAnnotation(
        max_n_allowed=data.max_n_allowed,
        n_allowed_block_types_for_block_type=be.from_numpy(
            data.n_allowed, device=pbt.device, dtype=be.idx_dtype
        ),
        allowed_block_types_for_block_type=be.from_numpy(
            data.allowed_types, device=pbt.device, dtype=be.idx_dtype
        ),
        allowed_block_type_is_orig=be.from_numpy(
            data.is_original, device=pbt.device, dtype=be.dtype("bool")
        ),
        restrict_to_repacking_masks=be.from_numpy(
            data.repack_mask, device=pbt.device, dtype=be.dtype("bool")
        ),
    )
    setattr(pbt, attr_name, annotation)
    return annotation


class PackerPalette:
    """Define which residue types may replace each original residue type.

    Args:
        noncanonical_design: Also offer noncanonical residue types (such as AIB)
            and opposite-chirality amino acids (L <-> D) as replacements for
            other residues. Off by default, so a noncanonical type is considered
            only where the input already has it.
    """

    def __init__(self, *, noncanonical_design: bool = False) -> None:
        from tmol_core.pack.samplers import FallbackSampler

        self.noncanonical_design = bool(noncanonical_design)
        self._fallback = FallbackSampler()

    def _prepare(
        self, pbt: PackedBlockTypes, orig: Array
    ) -> tuple[Backend, PackerPalleteAnnotation, Array]:
        be = backend_for_array(pbt.n_atoms)
        if be.is_array(orig):
            be.same_device(("pbt", pbt.device), ("orig", orig))
        if be.name == "jax":
            indices = be.to_numpy(orig)
            if indices.ndim != 2 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(
                    "original block types must be a two-dimensional integer array"
                )
            if np.any(indices < -1) or np.any(indices >= pbt.n_types):
                raise ValueError("original block type index is outside the palette")
            if not be.is_array(orig):
                orig = be.from_numpy(indices, device=pbt.device, dtype=be.idx_dtype)
        ann = _annotate_packed_block_types_for_default_packer_palette(
            pbt, self.noncanonical_design
        )
        return be, ann, orig

    def block_types_from_original(
        self, pbt: PackedBlockTypes, orig: Array
    ) -> tuple[Array, Array, Array]:
        """Return residue-type choices allowed by the default palette."""
        be, ann, orig = self._prepare(pbt, orig)
        with be.device_scope(pbt.device):
            if ann.n_allowed_block_types_for_block_type.shape[0] == 0:
                return (
                    be.zeros(orig.shape, dtype=be.idx_dtype, device=pbt.device),
                    be.full(
                        (*orig.shape, ann.max_n_allowed),
                        -1,
                        dtype=be.idx_dtype,
                        device=pbt.device,
                    ),
                    be.zeros(
                        (*orig.shape, ann.max_n_allowed),
                        dtype=be.dtype("bool"),
                        device=pbt.device,
                    ),
                )
            real = orig >= 0
            safe = be.clip_min(orig, 0)
            n_allowed = be.where(
                real, ann.n_allowed_block_types_for_block_type[safe], 0
            )
            allowed = be.where(
                real[..., None], ann.allowed_block_types_for_block_type[safe], -1
            )
            is_orig = real[..., None] & ann.allowed_block_type_is_orig[safe]
            return n_allowed, allowed, is_orig

    def create_restrict_to_repacking_mask(
        self, pbt: PackedBlockTypes, orig: Array
    ) -> Array:
        """Return choices that preserve each block's original residue name."""
        be, ann, orig = self._prepare(pbt, orig)
        with be.device_scope(pbt.device):
            if ann.restrict_to_repacking_masks.shape[0] == 0:
                return be.zeros(
                    (*orig.shape, ann.max_n_allowed),
                    dtype=be.dtype("bool"),
                    device=pbt.device,
                )
            return (orig >= 0)[..., None] & ann.restrict_to_repacking_masks[
                be.clip_min(orig, 0)
            ]

    def default_conformer_samplers(self) -> list[ConformerSampler]:
        """Return the default fallback sampler covering uncovered positions."""
        # Tasks own the list. The stateless, frozen sampler belongs to the palette.
        return [self._fallback]


class PackerTask:
    """Configure residue identities, conformers, and movable sites for packing."""

    def __init__(
        self, pose_stack: PoseStack, palette: PackerPalette | None = None
    ) -> None:
        palette = PackerPalette() if palette is None else palette
        be = backend_for_pose(pose_stack)
        self._backend = be
        self.pbt = pose_stack.packed_block_types
        self.device = pose_stack.device
        self._bind_pose(pose_stack)
        orig_block_type = (
            be.clone(be.detach(pose_stack.block_type_ind64))
            if be.name == "torch"
            else self.pose_stack.block_type_ind
        )
        self.per_block_orig_block_type = orig_block_type
        self.is_real_block = orig_block_type >= 0
        (
            self.per_block_n_considered_block_types,
            self.per_block_considered_block_types,
            self.per_block_considered_block_types_is_orig,
        ) = palette.block_types_from_original(self.pbt, orig_block_type)
        self.restrict_to_repacking_masks = palette.create_restrict_to_repacking_mask(
            self.pbt, orig_block_type
        )
        self.conformer_samplers = list(
            {id(s): s for s in palette.default_conformer_samplers()}.values()
        )
        self.conformer_sampler_index = {
            id(sampler): i for i, sampler in enumerate(self.conformer_samplers)
        }
        considered_shape = self.per_block_considered_block_types.shape
        self.per_block_is_block_type_allowed = (
            self.per_block_considered_block_types >= 0
        )
        self.per_block_conformer_sampler_allowed = be.ones(
            (*self.is_real_block.shape, len(self.conformer_samplers)),
            dtype=be.dtype("bool"),
            device=self.device,
        )
        self.per_block_chi_expansion = be.zeros(
            (*considered_shape, 4), dtype=be.dtype("int32"), device=self.device
        )
        self._bump_check = False
        self.chi_sample_expanded_limit = DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT
        self.chi_sample_limit = DEFAULT_CHI_SAMPLE_LIMIT
        self.chi_sample_budget: tuple[int, int] | None = None
        if be.name == "torch":
            self.real_block_pose, self.real_block_block = be.nonzero_tuple(
                self.is_real_block
            )

    def _validate_block_mask(
        self, block_mask: Array, *, name: str = "block_mask"
    ) -> Array:
        be = self._backend
        on_device = be.is_array(block_mask)
        if on_device:
            be.same_device(("task", self.device), (name, block_mask))
            is_bool = be.is_bool_dtype(block_mask)
        else:
            block_mask = _runtime_to_numpy(block_mask)
            is_bool = block_mask.dtype == np.bool_
        shape = tuple(self.is_real_block.shape)
        if block_mask.shape != shape or not is_bool:
            raise ValueError(f"{name} must be boolean with shape {shape}")
        if on_device:
            return block_mask
        return be.from_numpy(block_mask, device=self.device, dtype=be.dtype("bool"))

    def _bind_pose(self, pose_stack: PoseStack) -> None:
        pose_stack = pose_stack._snapshot_host_topology()
        self.pose_stack = pose_stack
        self._coordinate_shape = pose_stack.coords.shape
        self._topology = (
            pose_stack.block_type_ind,
            pose_stack.block_coord_offset,
            pose_stack.inter_residue_connections,
        )

    def _validate_pose(self, pose_stack: PoseStack) -> None:
        be = self._backend
        if (
            pose_stack.packed_block_types is not self.pbt
            or pose_stack.coords.shape != self._coordinate_shape
            or pose_stack.device != self.device
            or any(
                expected is not actual
                and not np.array_equal(be.to_numpy(expected), be.to_numpy(actual))
                for expected, actual in zip(
                    self._topology,
                    (
                        pose_stack.block_type_ind,
                        pose_stack.block_coord_offset,
                        pose_stack.inter_residue_connections,
                    ),
                )
            )
        ):
            raise ValueError(
                "sampling task belongs to a different pose layout or device"
            )

    def set_chi_sample_budget(self, expanded_limit: int, limit: int) -> None:
        """Set expansion/fallback budgets without mutating reusable samplers."""
        expanded_limit, limit = chi_sample_budget(expanded_limit, limit)
        self.chi_sample_expanded_limit = expanded_limit
        self.chi_sample_limit = limit
        self.chi_sample_budget = (expanded_limit, limit)

    def or_bump_check(self, setting: bool = True) -> None:
        """Enable bump checking without allowing later calls to disable it."""
        self._bump_check |= bool(setting)

    @property
    def bump_check(self) -> bool:
        """Whether to discard rotamers with high estimated interaction energies.

        Off by default. Call ``or_bump_check()`` to reduce the search space.
        This heuristic can exclude the best assignment.
        """
        return self._bump_check

    def restrict_to_repacking(self, block_mask: Array | None = None) -> None:
        """Restrict selected blocks (or all blocks if omitted) to original name."""
        restriction = self.restrict_to_repacking_masks
        if block_mask is not None:
            restriction = (
                restriction | ~self._validate_block_mask(block_mask)[..., None]
            )
        self.per_block_is_block_type_allowed = (
            self.per_block_is_block_type_allowed & restriction
        )

    def restrict_absent_name3s(
        self, name3s: Collection[str], block_mask: Array | None = None
    ) -> None:
        """Keep only allowed block types whose ``name3`` is in ``name3s``.

        A single string specifies one exact name. Omit ``block_mask`` to
        restrict all blocks. If a masked block loses its last choice, raise
        ``ValueError`` and leave the task unchanged.
        """
        be = self._backend
        names = {name3s} if isinstance(name3s, str) else frozenset(name3s)
        mask = self._validate_block_mask(block_mask) if block_mask is not None else None
        matches = be.from_numpy(
            [bt.name3 in names for bt in self.pbt.active_block_types],
            device=self.device,
            dtype=be.dtype("bool"),
        )
        considered = self.per_block_considered_block_types
        restriction = (considered >= 0) & matches[be.clip_min(considered, 0)]
        if mask is not None:
            restriction = restriction | ~mask[..., None]
        previous = self.per_block_is_block_type_allowed
        allowed = previous & restriction
        if mask is not None:
            emptied = (
                mask
                & self.is_real_block
                & be.any(previous, axis=-1)
                & ~be.any(allowed, axis=-1)
            )
            if bool(be.any(emptied)):
                pose, block = map(int, np.argwhere(be.to_numpy(emptied))[0])
                orig_bt = int(self.per_block_orig_block_type[pose, block])
                original_name = (
                    self.pbt.active_block_types[orig_bt].name
                    if orig_bt >= 0
                    else "padding"
                )
                raise ValueError(
                    f"pose {pose} block {block} ({original_name}): no allowed block type "
                    f"has a name3 in {sorted(names)}"
                )
        self.per_block_is_block_type_allowed = allowed

    def disable_packing_by_block_mask(self, block_type_mask: Array) -> None:
        """Disable packing at selected pose/block entries."""
        mask = self._validate_block_mask(block_type_mask, name="block_type_mask")
        self.per_block_is_block_type_allowed = (
            self.per_block_is_block_type_allowed & ~mask[..., None]
        )

    def add_conformer_sampler(self, sampler: Any) -> None:
        """Enable this sampler everywhere, expanding sampler bundles if supported."""
        expand = getattr(sampler, "expand_into_task", None)
        if expand is not None:
            expand(self)
            return
        be = self._backend
        self.add_conformer_sampler_by_block_mask(
            sampler,
            be.ones(
                self.is_real_block.shape, dtype=be.dtype("bool"), device=self.device
            ),
        )

    def add_conformer_sampler_by_block_mask(
        self, sampler: Any, block_type_mask: Array
    ) -> None:
        """Enable this sampler in the mask, extending any existing selection."""
        be = self._backend
        mask = self._validate_block_mask(block_type_mask, name="block_type_mask")
        index = self.conformer_sampler_index.get(id(sampler))
        if index is None:
            self.conformer_sampler_index[id(sampler)] = len(self.conformer_samplers)
            self.conformer_samplers.append(sampler)
            self.per_block_conformer_sampler_allowed = be.concatenate(
                (self.per_block_conformer_sampler_allowed, mask[..., None]), axis=-1
            )
        else:
            cur = self.per_block_conformer_sampler_allowed
            if be.is_mutable:
                cur[:, :, index] |= mask
            else:
                self.per_block_conformer_sampler_allowed = be.scatter_set(
                    cur, (slice(None), slice(None), index), cur[:, :, index] | mask
                )

    def disable_sampler_by_block_mask(self, sampler: Any, block_mask: Array) -> None:
        """Stop one sampler building rotamers for the masked blocks."""
        be = self._backend
        index = self.conformer_sampler_index[id(sampler)]
        mask = self._validate_block_mask(block_mask)
        cur = self.per_block_conformer_sampler_allowed
        if be.is_mutable:
            cur[:, :, index] &= ~mask
        else:
            self.per_block_conformer_sampler_allowed = be.scatter_set(
                cur, (slice(None), slice(None), index), cur[:, :, index] & ~mask
            )

    def or_expand_chi(self, chi_ind: int) -> None:
        """Request one extra standard-deviation sample for a chi torsion."""
        self.or_expand_chi_to(chi_ind, 1)

    def or_expand_chi_to(self, chi_ind: int, sample_level: int) -> None:
        """Raise a chi torsion's expansion level without lowering it."""
        be = self._backend
        if be.name == "jax" and (not 0 <= chi_ind < 4 or not 0 <= sample_level <= 1):
            raise ValueError("native sampling supports chi indices 0-3 and levels 0-1")
        cur = self.per_block_chi_expansion
        self.per_block_chi_expansion = be.scatter_set(
            cur,
            (slice(None), slice(None), slice(None), chi_ind),
            be.clip_min(cur[:, :, :, chi_ind], sample_level),
        )


PackerTaskBase = PackerTask


class SetPackerTask:
    """Snapshot of task masks with canonical concrete row identities."""

    _bind_pose = PackerTask._bind_pose
    _validate_pose = PackerTask._validate_pose

    @classmethod
    def from_packer_task(cls, task: PackerTask) -> SetPackerTask:
        """Freeze a mutable ``PackerTask`` into concrete indexed packing rows."""
        be = task._backend
        inputs = (
            task.is_real_block,
            task.per_block_considered_block_types,
            task.per_block_is_block_type_allowed,
        )
        # Dynamic nonzero sizes synchronize, but leave the thirteen result
        # columns on the device that will consume them.
        device_rows = be.name == "torch" and be.device_kind(task.device) == "cuda"
        rows = (
            _packing_rows(*inputs, be.nonzero_tuple)
            if device_rows
            else prepare_packing_task_rows(*(be.to_numpy(v) for v in inputs))
        )
        snapshot = cls()
        for name, value in vars(task).items():
            if name in vars(rows):
                continue
            if be.is_mutable and be.is_array(value):
                value = be.clone(value)
            setattr(snapshot, name, value)
        snapshot.bump_check = task.bump_check
        snapshot.conformer_samplers = list(task.conformer_samplers)
        snapshot.conformer_sampler_index = dict(task.conformer_sampler_index)
        for name, value in vars(rows).items():
            if device_rows:
                if not be.is_bool_dtype(value):
                    value = be.cast(value, be.idx_dtype)
                setattr(snapshot, name, value)
                continue
            dtype = None
            if value.dtype.kind in "iu":
                dtype = be.idx_dtype
                if be.name == "jax":
                    value = check_int32(value, "packing row indices exceed int32")
            setattr(
                snapshot, name, be.from_numpy(value, device=task.device, dtype=dtype)
            )
        return snapshot
