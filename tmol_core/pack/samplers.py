"""Unified conformer sampler interfaces, basic samplers, and budget helpers."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, ClassVar

import attr
import numpy as np

from tmol_core.pack.chi import (  # noqa: F401
    apply_chi_sample_budget as _apply_chi_sample_budget,
    budgeted_chi_samples as _budgeted_chi_samples,
    checked_sample_count,
    chi_depths as _chi_depths,
    chi_moving_roots as _chi_moving_roots,
    fixed_amino_acid_roots,
    is_fixed_amino_acid,
    n_conformers as _n_conformers,
    sidechain_roots_for_chis as _sc_roots_for_chis,
)
from tmol_core.pack.conformer_merge import (
    check_task_sample_budget as _core_check_task_sample_budget,
    validate_task_sample_budget,
)
from tmol_core.pack.conformer_policy import fallback_mask, include_current_mask
from tmol_core.runtime import (
    Array,
    Device,
    backend_for_array,
    backend_for_device,
    backend_for_pose,
)

if TYPE_CHECKING:
    from tmol_core.chemical.restypes import RefinedResidueType
    from tmol_core.database.context import ParameterDatabase
    from tmol_core.pack.task import PackerTask, SetPackerTask
    from tmol_core.pose.packed_block_types import PackedBlockTypes
    from tmol_core.pose.pose_stack import PoseStack

ConformerSample = tuple[Array, Array, dict[str, Any]]


def _sampler_for_task(sampler: Any, task: Any) -> tuple[Any, Any]:
    """Apply an explicit task budget to a private sampler/task view."""
    budget = getattr(task, "chi_sample_budget", None)
    if budget is None or budget == (
        sampler.chi_sample_expanded_limit,
        sampler.chi_sample_limit,
    ):
        return sampler, task
    configured = attr.evolve(
        sampler, chi_sample_expanded_limit=budget[0], chi_sample_limit=budget[1]
    )
    private_task = copy(task)
    private_task.conformer_sampler_index = dict(task.conformer_sampler_index)
    private_task.conformer_sampler_index[id(configured)] = task.conformer_sampler_index[
        id(sampler)
    ]
    return configured, private_task


def _checked_sample_count(counts: Array, expanded_limit: int, limit: int) -> int:
    """Check index capacity and budget before narrowing counts or allocating rows."""
    be = backend_for_array(counts)
    n_counts = int(np.prod(counts.shape))
    if n_counts == 0 or n_counts > (1 << 31) - 1:
        return checked_sample_count(n_counts, 0, 0, 0, expanded_limit, limit)
    arr = be.to_numpy(counts)
    return checked_sample_count(
        n_counts,
        int(arr.sum(dtype=np.int64)),
        int(arr.min()),
        int(arr.max()),
        expanded_limit,
        limit,
    )


def _check_task_sample_budget(task: Any, samples: list[Any]) -> None:
    """Bound combined sampler/type rows through the common budget policy."""
    budget = getattr(task, "chi_sample_budget", None)
    shape = task.per_block_orig_block_type.shape
    if budget is None or not all(shape):
        return
    be = backend_for_array(samples[0][0])
    if be.device_kind(be.device_of(samples[0][0])) == "cpu":
        _core_check_task_sample_budget(
            shape,
            be.to_numpy(task.cons_bt_pose),
            be.to_numpy(task.cons_bt_block),
            np.stack([be.to_numpy(s[0]) for s in samples]),
            budget,
        )
        return
    counts = be.sum(
        be.stack([be.cast(s[0], be.dtype("int64")) for s in samples], axis=0), axis=0
    )
    per_block = be.zeros(
        (shape[0] * shape[1],), dtype=be.dtype("int64"), device=be.device_of(counts)
    )
    per_block = be.scatter_add(
        per_block, task.cons_bt_pose * shape[1] + task.cons_bt_block, counts
    )
    arr = be.to_numpy(per_block)
    idx = int(arr.argmax())
    validate_task_sample_budget(int(arr[idx]), idx, shape, budget)


def _selection_inputs(
    sampler: Any, pose_stack: PoseStack, task: Any, *, check_database: bool = False
) -> tuple[Any, Any, tuple[Array, Array, Array], int]:
    from tmol_core.pack.task import PackerTask, SetPackerTask

    be = backend_for_pose(pose_stack)
    if be.is_tracer(pose_stack.coords):
        raise TypeError("dynamic conformer sampling requires eager coordinates")
    if isinstance(task, PackerTask):
        task = SetPackerTask.from_packer_task(task)
    if be.name == "jax":
        task._validate_pose(pose_stack)
    if id(sampler) not in task.conformer_sampler_index:
        if be.name == "jax":
            raise ValueError("sampler must be registered with the packing task")
        raise AssertionError(
            "This sampler is not in the PackerTask's conformer samplers"
        )
    if check_database:
        param_db = getattr(sampler, "_parameter_database", None)
        pose_chem = pose_stack.packed_block_types.chem_db
        if (
            param_db is not None
            and pose_chem is not param_db.chemical
            and getattr(pose_chem, "_base_chem_db", None) is not param_db.chemical
        ):
            raise ValueError(
                "sampler database does not match the pose chemistry context"
            )
    rows = (task.cons_bt_pose, task.cons_bt_block, task.cons_bt_which_block_type)
    return be, task, rows, task.conformer_sampler_index[id(sampler)]


@attr.s(auto_attribs=True)
class ConformerSampler:
    """Interface for creating and applying packing conformer samples."""

    samples_after_other_samplers: ClassVar[bool] = False

    @classmethod
    def sampler_name(cls) -> str:
        """Return the stable name used for sampler-specific annotations."""
        raise NotImplementedError()

    def annotate_residue_type(self, residue_type: RefinedResidueType) -> None:
        """Attach optional sampler metadata to one residue type."""
        pass

    def annotate_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        """Attach optional sampler metadata to packed block types."""
        pass

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        """Return whether this sampler supports a residue type."""
        raise NotImplementedError()

    def defines_rotamers_for_block_types(
        self, packed_block_types: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        """Return a per-index boolean mask indicating whether each block type is supported."""
        be = backend_for_array(packed_block_types.n_atoms)
        indices = be.to_numpy(block_type_inds)
        size = len(packed_block_types.active_block_types)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("block type indices must be integers")
        if np.any((indices < -size) | (indices >= size)):
            raise IndexError("block type index is outside the palette")
        supported = be.from_numpy(
            [
                self.defines_rotamers_for_residue_type(rt)
                for rt in packed_block_types.active_block_types
            ],
            device=packed_block_types.device,
            dtype=be.dtype("bool"),
        )
        idx = (
            block_type_inds
            if be.is_array(block_type_inds)
            else be.from_numpy(indices, device=packed_block_types.device)
        )
        return supported[idx]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        """Return side-chain roots used to transfer main-chain geometry."""
        raise NotImplementedError()

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        """Return counts, considered-block index per rotamer, and sampler data."""
        raise NotImplementedError()

    def fill_dofs_for_samples(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        orig_kinforest: Any,
        orig_dofs_kto: Array,
        gbt_for_conformer: Array,
        block_type_ind_for_conformer: Array,
        n_dof_atoms_offset_for_conformer: Array,
        conformer_built_by_sampler: Array,
        conf_inds_for_sampler: Array,
        sampler_n_rots_for_gbt: Array,
        sampler_gbt_for_rotamer: Array,
        sample_dict: dict[str, Any],
        conf_dofs_kto: Array,
    ) -> None:
        """Write this sampler's conformer degrees of freedom in place."""
        raise NotImplementedError()


@attr.s(auto_attribs=True)
class ChiSampler(ConformerSampler):
    """Base class for samplers that define conformers through chi angles."""

    _cast_chi_to_coords_dtype: ClassVar[bool] = False

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        """Create chi samples and preserve their defining atoms and angles."""
        n_rots_for_gbt, gbt_for_rotamer, chi_atoms, chi = self.sample_chi_for_poses(
            pose_stack, task
        )
        be = backend_for_pose(pose_stack)
        if self._cast_chi_to_coords_dtype and be.name == "jax":
            chi = be.cast(chi, pose_stack.coords.dtype)
        return (
            n_rots_for_gbt,
            gbt_for_rotamer,
            dict(chi_defining_atom_for_rotamer=chi_atoms, chi_for_rotamers=chi),
        )

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> tuple[Array, Array, Array, Array]:
        raise NotImplementedError()

    def fill_dofs_for_samples(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        orig_kinforest: Any,
        orig_dofs_kto: Array,
        gbt_for_conformer: Array,
        block_type_ind_for_conformer: Array,
        n_dof_atoms_offset_for_conformer: Array,
        conformer_built_by_sampler: Array,
        conf_inds_for_sampler: Array,
        sampler_n_rots_for_gbt: Array,
        sampler_gbt_for_rotamer: Array,
        sample_dict: dict[str, Any],
        conf_dofs_kto: Array,
    ) -> None:
        backend_for_pose(pose_stack).pack_fill_dofs(
            "chi",
            self,
            pose_stack,
            task,
            orig_dofs_kto,
            gbt_for_conformer,
            block_type_ind_for_conformer,
            n_dof_atoms_offset_for_conformer,
            conf_inds_for_sampler,
            sampler_n_rots_for_gbt,
            sampler_gbt_for_rotamer,
            sample_dict,
            conf_dofs_kto,
        )


@attr.s(auto_attribs=True, frozen=True)
class IncludeCurrentSampler(ConformerSampler):
    """Add each packable residue's current conformation to its rotamer set."""

    @classmethod
    def sampler_name(cls) -> str:
        return cls.__name__

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        return True

    def defines_rotamers_for_block_types(
        self, packed_block_types: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        be = backend_for_array(packed_block_types.n_atoms)
        if be.name == "jax":
            return super().defines_rotamers_for_block_types(
                packed_block_types, block_type_inds
            )
        return be.ones(
            block_type_inds.shape,
            dtype=be.dtype("bool"),
            device=packed_block_types.device,
        )

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return (residue_type.default_jump_connection_atom,)

    @staticmethod
    def _result(be: Any, selected: Array) -> ConformerSample:
        counts = be.cast(selected, be.dtype("int32"))
        if be.name == "jax":
            indices = be.from_numpy(
                np.flatnonzero(be.to_numpy(selected)).astype(np.int32),
                device=be.device_of(selected),
                dtype=be.dtype("int32"),
            )
        else:
            indices = be.cast(be.nonzero_flat(counts), be.dtype("int32"))
        return counts, indices, {"copy_input_coordinates": True}

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        be, task, rows, sampler_ind = _selection_inputs(self, pose_stack, task)
        with be.device_scope(pose_stack.device):
            selected = include_current_mask(
                task.per_block_considered_block_types_is_orig[rows],
                task.per_block_is_block_type_allowed[rows],
                task.per_block_conformer_sampler_allowed[
                    task.cons_bt_pose, task.cons_bt_block, sampler_ind
                ],
            )
        return self._result(be, selected)

    def fill_dofs_for_samples(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        orig_kinforest: Any,
        orig_dofs_kto: Array,
        gbt_for_conformer: Array,
        block_type_ind_for_conformer: Array,
        n_dof_atoms_offset_for_conformer: Array,
        conformer_built_by_sampler: Array,
        conf_inds_for_sampler: Array,
        sampler_n_rots_for_gbt: Array,
        sampler_gbt_for_rotamer: Array,
        sample_dict: dict[str, Any],
        conf_dofs_kto: Array,
    ) -> None:
        if sampler_gbt_for_rotamer.shape[0] == 0:
            return
        backend_for_pose(pose_stack).pack_fill_dofs(
            "current",
            pose_stack,
            task,
            gbt_for_conformer,
            block_type_ind_for_conformer,
            n_dof_atoms_offset_for_conformer,
            conf_inds_for_sampler,
            orig_dofs_kto,
            conf_dofs_kto,
        )


@attr.s(auto_attribs=True, frozen=True)
class FallbackSampler(IncludeCurrentSampler):
    """Include the input conformation only for blocks no other sampler covered."""

    samples_after_other_samplers: ClassVar[bool] = True

    def create_samples_for_poses(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        *,
        built_rotamer_counts: Array | None = None,
    ) -> ConformerSample:
        be, task, rows, sampler_ind = _selection_inputs(self, pose_stack, task)
        with be.device_scope(pose_stack.device):
            if built_rotamer_counts is None:
                other_built = be.zeros(
                    (task.cons_bt_pose.shape[0],),
                    dtype=be.dtype("bool"),
                    device=pose_stack.device,
                )
            else:
                if not be.is_array(built_rotamer_counts):
                    built_rotamer_counts = be.from_numpy(
                        built_rotamer_counts, device=pose_stack.device
                    )
                if built_rotamer_counts.shape != task.cons_bt_pose.shape:
                    raise ValueError(
                        "built counts must have one row per considered choice"
                    )
                built = be.cast(built_rotamer_counts > 0, be.dtype("int32"))
                covered = be.zeros(
                    task.per_block_n_considered_block_types.shape[:2],
                    dtype=be.dtype("int32"),
                    device=pose_stack.device,
                )
                covered = be.scatter_add(
                    covered, (task.cons_bt_pose, task.cons_bt_block), built
                )
                other_built = covered[task.cons_bt_pose, task.cons_bt_block] > 0

            no_allowed = ~be.any(task.per_block_is_block_type_allowed, axis=-1)[
                task.cons_bt_pose, task.cons_bt_block
            ]
            all_disabled = ~be.any(
                task.per_block_conformer_sampler_allowed[
                    task.cons_bt_pose, task.cons_bt_block
                ],
                axis=-1,
            )
            selected = fallback_mask(
                task.per_block_considered_block_types_is_orig[rows],
                no_allowed,
                all_disabled,
                other_built,
                task.per_block_conformer_sampler_allowed[
                    task.cons_bt_pose, task.cons_bt_block, sampler_ind
                ],
            )
        return self._result(be, selected)


@attr.s(auto_attribs=True, frozen=True)
class FixedAAChiSampler(ChiSampler):
    """Generate one ideal side-chain conformer for fixed amino acids."""

    _cast_chi_to_coords_dtype: ClassVar[bool] = True

    @classmethod
    def sampler_name(cls) -> str:
        return "FixedAAChiSampler"

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        return is_fixed_amino_acid(residue_type)

    def defines_rotamers_for_block_types(
        self, packed_block_types: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        be = backend_for_array(packed_block_types.n_atoms)
        if be.name == "jax":
            return super().defines_rotamers_for_block_types(
                packed_block_types, block_type_inds
            )
        if not hasattr(packed_block_types, "fixed_aa_chi_sampler_builds_bt"):
            self.annotate_packed_block_types(packed_block_types)
        return packed_block_types.fixed_aa_chi_sampler_builds_bt[block_type_inds]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return fixed_amino_acid_roots(residue_type)

    def annotate_residue_type(self, residue_type: RefinedResidueType) -> None:
        if not hasattr(residue_type, "fixed_aa_chi_sampler_builds_bt"):
            setattr(
                residue_type,
                "fixed_aa_chi_sampler_builds_bt",
                is_fixed_amino_acid(residue_type),
            )

    def annotate_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        if hasattr(packed_block_types, "fixed_aa_chi_sampler_builds_bt"):
            return
        be = backend_for_array(packed_block_types.n_atoms)
        builds_bt = be.from_numpy(
            [is_fixed_amino_acid(bt) for bt in packed_block_types.active_block_types],
            dtype=be.dtype("bool"),
            device=packed_block_types.device,
        )
        setattr(packed_block_types, "fixed_aa_chi_sampler_builds_bt", builds_bt)

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> tuple[Array, Array, Array, Array]:
        be, task, rows, sampler_ind = _selection_inputs(self, pose_stack, task)
        pbt = pose_stack.packed_block_types
        self.annotate_packed_block_types(pbt)
        with be.device_scope(pose_stack.device):
            builds = pbt.fixed_aa_chi_sampler_builds_bt[task.cons_bt_block_type]
            allowed = task.per_block_conformer_sampler_allowed[
                task.cons_bt_pose, task.cons_bt_block, sampler_ind
            ]
            bt_allowed = task.per_block_is_block_type_allowed[rows]
            selected = allowed & builds & bt_allowed
            counts = be.cast(selected, be.dtype("int32"))
            if be.name == "jax":
                gbt_for_rotamer = be.from_numpy(
                    np.flatnonzero(be.to_numpy(selected)).astype(np.int32),
                    device=pose_stack.device,
                    dtype=be.dtype("int32"),
                )
            else:
                gbt_for_rotamer = be.cast(be.nonzero_flat(counts), be.dtype("int32"))
            n = int(gbt_for_rotamer.shape[0])
            chi = be.zeros((n, 1), dtype=be.dtype("float32"), device=pose_stack.device)
            atoms = be.full(
                (n, 1), -1, dtype=be.dtype("int32"), device=pose_stack.device
            )
            return counts, gbt_for_rotamer, atoms, chi


@attr.s(auto_attribs=True, frozen=True)
class SidechainSampler:
    """Every sampler needed to move an ordinary protein side chain."""

    samplers: tuple[ConformerSampler, ...]

    @classmethod
    def from_database(
        cls, param_db: ParameterDatabase, *, device: Device | None = None
    ) -> SidechainSampler:
        """Bundle the rotamer-library and fixed-chi samplers for ``param_db``."""
        be = backend_for_device(device)
        return cls((be.dunbrack_sampler(param_db, device=device), FixedAAChiSampler()))

    def expand_into_task(self, task: PackerTask) -> None:
        """Register each bundled sampler on ``task``."""
        for sampler in self.samplers:
            task.add_conformer_sampler(sampler)


@attr.s(auto_attribs=True, frozen=True)
class ConjugatedSCSampler:
    """Sample side chains while keeping covalently linked groups together."""

    sidechain: SidechainSampler

    def expand_into_task(self, task: PackerTask) -> None:
        """Register the side-chain bundle, then group conjugated residues."""
        self.sidechain.expand_into_task(task)
        backend_for_pose(task.pose_stack).add_conjugated_group_sampler(
            task, task.pose_stack
        )
