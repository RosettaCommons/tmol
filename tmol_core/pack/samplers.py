"""Unified conformer sampler interfaces, basic samplers, and budget helpers."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, ClassVar

import attr
import numpy as np

from tmol_core.pack.chi import (
    DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
    DEFAULT_CHI_SAMPLE_LIMIT,
    checked_sample_count,
    fixed_amino_acid_roots,
    is_fixed_amino_acid,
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
    backend_name_for_object,
    backend_for_pose,
    get_runtime,
)

if TYPE_CHECKING:
    from tmol_core.chemical.restypes import RefinedResidueType
    from tmol_core.database.context import ParameterDatabase
    from tmol_core.pack.task import PackerTask, SetPackerTask
    from tmol_core.pose.packed_block_types import PackedBlockTypes
    from tmol_core.pose.pose_stack import PoseStack

ConformerSample = tuple[Array, Array, dict[str, Any]]


def _choice_arrays(be, task, *arrays):
    # Dynamic JAX samples already use host rows for Dunbrack and merging.
    # Gather their masks there too, avoiding a compiled gather per task shape.
    values = (
        task.cons_bt_pose,
        task.cons_bt_block,
        task.per_block_conformer_sampler_allowed,
        *arrays,
    )
    return tuple(map(be.to_numpy, values)) if be.name == "jax" else values


def _i32_indices(be, selected, device):
    if be.name == "jax":
        return (
            be.from_numpy(selected, device=device, dtype=be.dtype("int32")),
            be.from_numpy(
                np.flatnonzero(selected), device=device, dtype=be.dtype("int32")
            ),
        )
    counts = be.cast(selected, be.dtype("int32"))
    return counts, be.cast(be.nonzero_flat(counts), be.dtype("int32"))


def _sampler_for_task(sampler: Any, task: Any) -> tuple[Any, Any]:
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
    be = backend_for_array(counts)
    n = int(np.prod(counts.shape))
    if n == 0 or n > (1 << 31) - 1:
        return checked_sample_count(n, 0, 0, 0, expanded_limit, limit)
    arr = be.to_numpy(counts)
    return checked_sample_count(
        n,
        int(arr.sum(dtype=np.int64)),
        int(arr.min()),
        int(arr.max()),
        expanded_limit,
        limit,
    )


def _sample_on_host(be, array):
    # Dynamic JAX gathers otherwise compile once per active candidate count.
    return be.name == "jax" or be.device_kind(be.device_of(array)) == "cpu"


def _check_task_sample_budget(task: Any, samples: list[Any]) -> None:
    budget = getattr(task, "chi_sample_budget", None)
    shape = task.per_block_orig_block_type.shape
    if budget is None or not all(shape):
        return
    be = backend_for_array(samples[0][0])
    if _sample_on_host(be, samples[0][0]):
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
    per_block = be.scatter_add(
        be.zeros(
            (shape[0] * shape[1],), dtype=be.dtype("int64"), device=be.device_of(counts)
        ),
        task.cons_bt_pose * shape[1] + task.cons_bt_block,
        counts,
    )
    arr = be.to_numpy(per_block)
    idx = int(arr.argmax())
    validate_task_sample_budget(int(arr[idx]), idx, shape, budget)


def _selection_inputs(
    sampler: Any, pose_stack: PoseStack, task: Any, *, check_database: bool = False
) -> tuple[Any, Any, int]:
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
    return be, task, task.conformer_sampler_index[id(sampler)]


@attr.s(auto_attribs=True)
class ConformerSampler:
    """Interface for creating and applying packing conformer samples."""

    samples_after_other_samplers: ClassVar[bool] = False

    @classmethod
    def sampler_name(cls) -> str:
        """Return the sampler name used to identify its conformers."""
        raise NotImplementedError()

    def annotate_residue_type(self, residue_type: RefinedResidueType) -> None:
        """Prepare any sampling data needed for this residue type."""

    def annotate_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        """Prepare sampling data for the packed residue types on their device."""

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        """Return whether the sampler supports this residue type."""
        raise NotImplementedError()

    def defines_rotamers_for_block_types(
        self, pbt: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        be = backend_for_array(pbt.n_atoms)
        indices = be.to_numpy(block_type_inds)
        size = len(pbt.active_block_types)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("block type indices must be integers")
        if np.any((indices < -size) | (indices >= size)):
            raise IndexError("block type index is outside the palette")
        supported = be.from_numpy(
            [
                self.defines_rotamers_for_residue_type(rt)
                for rt in pbt.active_block_types
            ],
            device=pbt.device,
            dtype=be.dtype("bool"),
        )
        idx = (
            block_type_inds
            if be.is_array(block_type_inds)
            else be.from_numpy(indices, device=pbt.device)
        )
        return supported[idx]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        """Name the atoms where the sampled part of this residue begins."""
        raise NotImplementedError()

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        """Return sample counts, the block choice for each rotamer and sampler data.

        Counts follow the task's considered block types. Each rotamer's index
        points into that list. ``fill_dofs_for_samples`` uses the sampler data
        to build the corresponding conformers.
        """
        raise NotImplementedError()

    def fill_dofs_for_samples(self, *args, **kwargs) -> None:
        """Fill the conformer degrees of freedom for this sampler's rotamers."""
        raise NotImplementedError()


@attr.s(auto_attribs=True)
class ChiSampler(ConformerSampler):
    """Base class for samplers that define conformers through chi angles."""

    _cast_chi_to_coords_dtype: ClassVar[bool] = False

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        n_rots, gbt, chi_atoms, chi = self.sample_chi_for_poses(pose_stack, task)
        be = backend_for_pose(pose_stack)
        if self._cast_chi_to_coords_dtype and be.name == "jax":
            chi = be.cast(chi, pose_stack.coords.dtype)
        return (
            n_rots,
            gbt,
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
        del orig_kinforest, conformer_built_by_sampler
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
        self, pbt: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        be = backend_for_array(pbt.n_atoms)
        if be.name == "jax":
            return super().defines_rotamers_for_block_types(pbt, block_type_inds)
        return be.ones(block_type_inds.shape, dtype=be.dtype("bool"), device=pbt.device)

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return (residue_type.default_jump_connection_atom,)

    @staticmethod
    def _result(be: Any, selected: Array, device: Device) -> ConformerSample:
        counts, indices = _i32_indices(be, selected, device)
        return counts, indices, {"copy_input_coordinates": True}

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> ConformerSample:
        be, task, index = _selection_inputs(self, pose_stack, task)
        poses, blocks, samplers, slots, original, allowed = _choice_arrays(
            be,
            task,
            task.cons_bt_which_block_type,
            task.per_block_considered_block_types_is_orig,
            task.is_cons_bt_allowed,
        )
        selected = include_current_mask(
            original[poses, blocks, slots], allowed, samplers[poses, blocks, index]
        )
        return self._result(be, selected, pose_stack.device)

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
        del (
            orig_kinforest,
            conformer_built_by_sampler,
            sampler_n_rots_for_gbt,
            sample_dict,
        )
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

    #: Run last so the sampler can use the number of rotamers actually built.
    samples_after_other_samplers: ClassVar[bool] = True

    def create_samples_for_poses(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        *,
        built_rotamer_counts: Array | None = None,
    ) -> ConformerSample:
        """Copy the input at fixed blocks and wherever other samplers built nothing.

        ``built_rotamer_counts`` gives the number of rotamers already built for
        each considered block type. Omitting it assumes no previous samples.
        """
        be, task, index = _selection_inputs(self, pose_stack, task)
        poses, blocks, samplers, slots, original, allowed = _choice_arrays(
            be,
            task,
            task.cons_bt_which_block_type,
            task.per_block_considered_block_types_is_orig,
            task.per_block_is_block_type_allowed,
        )
        shape = allowed.shape[:2]
        covered = (
            np.zeros(shape, dtype=bool)
            if be.name == "jax"
            else be.zeros(shape, dtype=be.dtype("int32"), device=pose_stack.device)
        )
        if built_rotamer_counts is not None:
            counts = built_rotamer_counts
            if be.name == "jax":
                counts = be.to_numpy(counts)
            elif not be.is_array(counts):
                counts = be.from_numpy(counts, device=pose_stack.device)
            if counts.shape != poses.shape:
                raise ValueError("built counts must have one row per considered choice")
            if be.name == "jax":
                np.logical_or.at(covered, (poses, blocks), counts > 0)
            else:
                covered = be.scatter_add(
                    covered, (poses, blocks), be.cast(counts > 0, be.dtype("int32"))
                )
        selected = fallback_mask(
            original[poses, blocks, slots],
            ~allowed.any(-1)[poses, blocks],
            ~samplers.any(-1)[poses, blocks],
            covered[poses, blocks] > 0,
            samplers[poses, blocks, index],
        )
        return self._result(be, selected, pose_stack.device)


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
        self, pbt: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        be = backend_for_array(pbt.n_atoms)
        if be.name == "jax":
            return super().defines_rotamers_for_block_types(pbt, block_type_inds)
        if not hasattr(pbt, "fixed_aa_chi_sampler_builds_bt"):
            self.annotate_packed_block_types(pbt)
        return pbt.fixed_aa_chi_sampler_builds_bt[block_type_inds]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return fixed_amino_acid_roots(residue_type)

    def annotate_residue_type(self, block_type: RefinedResidueType) -> None:
        if not hasattr(block_type, "fixed_aa_chi_sampler_builds_bt"):
            block_type.fixed_aa_chi_sampler_builds_bt = is_fixed_amino_acid(block_type)

    def annotate_packed_block_types(self, packed_block_types: PackedBlockTypes) -> None:
        pbt = packed_block_types
        if hasattr(pbt, "fixed_aa_chi_sampler_builds_bt"):
            return
        be = backend_for_array(pbt.n_atoms)
        pbt.fixed_aa_chi_sampler_builds_bt = be.from_numpy(
            [is_fixed_amino_acid(bt) for bt in pbt.active_block_types],
            dtype=be.dtype("bool"),
            device=pbt.device,
        )

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> tuple[Array, Array, Array, Array]:
        be, task, index = _selection_inputs(self, pose_stack, task)
        pbt = pose_stack.packed_block_types
        self.annotate_packed_block_types(pbt)
        poses, blocks, samplers, types, supported, allowed = _choice_arrays(
            be,
            task,
            task.cons_bt_block_type,
            pbt.fixed_aa_chi_sampler_builds_bt,
            task.is_cons_bt_allowed,
        )
        selected = samplers[poses, blocks, index] & supported[types] & allowed
        device = pose_stack.device
        counts, gbt = _i32_indices(be, selected, device)
        shape = (gbt.shape[0], 1)
        return (
            counts,
            gbt,
            be.full(shape, -1, dtype=be.dtype("int32"), device=device),
            be.zeros(shape, dtype=be.dtype("float32"), device=device),
        )


@attr.s(auto_attribs=True, frozen=True)
class SidechainSampler:
    """Every sampler needed to move an ordinary protein side chain."""

    samplers: tuple[ConformerSampler, ...]

    @classmethod
    def from_database(
        cls, param_db: ParameterDatabase, *, device: Device | None = None
    ) -> SidechainSampler:
        """Combine Dunbrack and fixed amino acid sampling on the chosen device."""
        be = get_runtime(
            backend_name_for_object(device) or backend_name_for_object(param_db)
        )
        return cls((be.dunbrack_sampler(param_db, device=device), FixedAAChiSampler()))

    def expand_into_task(self, task: PackerTask) -> None:
        """Add each side-chain sampler to the packing task."""
        for sampler in self.samplers:
            task.add_conformer_sampler(sampler)


@attr.s(auto_attribs=True, frozen=True)
class ConjugatedSCSampler:
    """Sample side chains while keeping covalently linked groups together."""

    sidechain: SidechainSampler

    def expand_into_task(self, task: PackerTask) -> None:
        """Add side-chain and joint covalent-group sampling to the task."""
        self.sidechain.expand_into_task(task)
        backend_for_pose(task.pose_stack).add_conjugated_group_sampler(
            task, task.pose_stack
        )


# ---------------------------------------------------------------------------
# Shared OptH, NA-chi, and Conjugated-group sampler implementations
# ---------------------------------------------------------------------------


def _annotate_residue_kinematics(restype: Any, backend: Any = None) -> None:
    from tmol_core.pack.kinematics import annotate_residue_rotamer_kinematics

    be = get_runtime() if backend is None else backend
    annotate_residue_rotamer_kinematics(restype, be.inverse_kinematics_cpu)


def _sample_values(be, device, indices, parameters):
    """Gather dynamic rows on the host unless parameters need an autodiff graph."""
    if not be.tracks_gradients(*parameters):
        return np, indices, tuple(map(be.to_numpy, parameters))
    return be, tuple(be.from_numpy(i, device=device) for i in indices), parameters


def _set_sampler_budget(sampler):
    from tmol_core.pack.task import chi_sample_budget

    expanded, limit = chi_sample_budget(
        sampler.chi_sample_expanded_limit, sampler.chi_sample_limit
    )
    object.__setattr__(sampler, "chi_sample_expanded_limit", expanded)
    object.__setattr__(sampler, "chi_sample_limit", limit)


def _sampler_flag(value: bool) -> bool:
    # attrs copies the converter's parameter type to the generated constructor.
    return bool(value)


@attr.s(auto_attribs=True, frozen=True, kw_only=True)
class OptHSamplerBase(IncludeCurrentSampler):
    """Shared proton-chi and NHQ-flip conformer sampler."""

    flip_NHQ: bool = attr.ib(default=True, converter=_sampler_flag)
    chi_sample_expanded_limit: int = DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT
    chi_sample_limit: int = DEFAULT_CHI_SAMPLE_LIMIT

    def __attrs_post_init__(self) -> None:
        _set_sampler_budget(self)

    budget = property(
        lambda self: (self.chi_sample_expanded_limit, self.chi_sample_limit)
    )

    def _annotation_key(self):
        return (self.chi_sample_expanded_limit, self.chi_sample_limit, self.flip_NHQ)

    @classmethod
    def sampler_name(cls) -> str:
        return "OptHSampler"

    def annotate_residue_type(
        self,
        residue_type: RefinedResidueType,
        budget: tuple[int, int] | None = None,
        *,
        backend: Any = None,
    ) -> Any:
        from tmol_core.pack.opth import annotate_opth_residue

        b_exp, b_lim = budget or self.budget
        return annotate_opth_residue(
            residue_type,
            b_exp,
            b_lim,
            lambda rt: _annotate_residue_kinematics(rt, backend),
        )

    _annotate_residue_type = annotate_residue_type

    def _annotate_packed_block_types(
        self, pbt: PackedBlockTypes, budget: tuple[int, int] | None = None
    ):
        from tmol_core.pack.opth import (
            OptHSamplerPackedBlockTypeCache,
            pack_opth_metadata,
        )

        b_exp, b_lim = budget or self.budget
        key = (b_exp, b_lim, self.flip_NHQ)
        if getattr(pbt, "_opth_sampler_key", None) == key and hasattr(
            pbt, "opth_sample_cache"
        ):
            return pbt.opth_sample_cache
        be = backend_for_array(pbt.n_atoms)
        host = pack_opth_metadata(
            [
                self.annotate_residue_type(bt, (b_exp, b_lim), backend=be)
                for bt in pbt.active_block_types
            ],
            pbt.max_n_atoms,
            self.flip_NHQ,
        )
        cache = OptHSamplerPackedBlockTypeCache(
            **{
                f.name: be.from_numpy(getattr(host, f.name), device=pbt.device)
                for f in attr.fields(OptHSamplerPackedBlockTypeCache)
            }
        )
        pbt.opth_sample_cache, pbt._opth_sampler_host_cache, pbt._opth_sampler_key = (
            cache,
            host,
            key,
        )
        return cache

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        from tmol_core.pack.opth import opth_builds_residue

        return opth_builds_residue(
            self.annotate_residue_type(residue_type), self.flip_NHQ
        )

    def defines_rotamers_for_block_types(
        self, pbt: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        return self._annotate_packed_block_types(pbt).opth_sample_for_bt[
            block_type_inds
        ]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        cache = self.annotate_residue_type(residue_type)
        chis = [cs.chi_dihedral for cs in residue_type.chi_samples if cs.is_proton]
        if self.flip_NHQ and cache.nhq_chi_col >= 0:
            chis.append(f"chi{cache.nhq_chi_col + 1}")
        return _sc_roots_for_chis(residue_type, chis)

    def _assert_no_dun_opth_conflict(
        self, be: Any, task: Any, sampler_idx: int
    ) -> None:
        opt_allowed = task.per_block_conformer_sampler_allowed[:, :, sampler_idx]
        for i, other in enumerate(task.conformer_samplers):
            if other is not self and other.sampler_name() == "DunbrackChiSampler":
                if bool(
                    be.any(
                        opt_allowed & task.per_block_conformer_sampler_allowed[:, :, i]
                    )
                ):
                    raise RuntimeError(
                        "OptHSampler and DunbrackChiSampler cannot both be assigned "
                        "to the same block. DunbrackChiSampler already samples proton "
                        "chi angles as part of each library rotamer."
                    )

    def _measure_flips(
        self,
        be: Any,
        pose: PoseStack,
        host: Any,
        orig_types: np.ndarray,
        physical: np.ndarray,
    ) -> Array:
        p, b = physical // pose.max_n_blocks, physical % pose.max_n_blocks
        atoms = (
            p[:, None] * pose.max_n_pose_atoms
            + be.to_numpy(pose.block_coord_offset)[p, b, None]
            + host.nhq_chi_4atoms[orig_types[p, b]]
        )
        with be.device_scope(pose.device):
            c = pose.coords.reshape(-1, 3)[
                be.from_numpy(atoms, device=pose.device, dtype=be.idx_dtype)
            ]
            return be.coord_dihedrals(
                c[:, 0], c[:, 1], c[:, 2], c[:, 3], output_dtype=be.dtype("float32")
            )

    def create_samples_for_poses(
        self, pose_stack: PoseStack, task: Any
    ) -> ConformerSample:
        from tmol_core.pack.opth import opth_sampling_counts, opth_sampling_fill

        be, task, sampler_idx = _selection_inputs(self, pose_stack, task)
        configured, task = _sampler_for_task(self, task)
        if configured is not self:
            return configured.create_samples_for_poses(pose_stack, task)
        pbt = pose_stack.packed_block_types
        cache = self._annotate_packed_block_types(pbt)
        self._assert_no_dun_opth_conflict(be, task, sampler_idx)
        host = getattr(pbt, "_opth_sampler_host_cache", None)
        # Mutable device metadata can be edited independently of the host copy.
        # Trainable sample values are always gathered from the live table below.
        if host is None or (
            be.is_mutable
            and be.device_kind(pose_stack.device) != "cpu"
            and any(
                be.array_version(getattr(cache, f.name)) != 0
                for f in attr.fields(type(cache))
                if f.name != "expanded_samples"
            )
        ):
            host = pbt._opth_sampler_host_cache = type(cache)(
                **{
                    f.name: be.to_numpy(getattr(cache, f.name))
                    for f in attr.fields(type(cache))
                }
            )
        c_types, c_poses, c_blocks, orig_types = (
            be.to_numpy(a).astype(np.int64, copy=False)
            for a in (
                task.cons_bt_block_type,
                task.cons_bt_pose,
                task.cons_bt_block,
                pose_stack.block_type_ind,
            )
        )
        counts = opth_sampling_counts(
            c_types,
            c_poses,
            c_blocks,
            orig_types,
            be.to_numpy(task.is_cons_bt_allowed).astype(bool, copy=False),
            be.to_numpy(
                task.per_block_conformer_sampler_allowed[:, :, sampler_idx]
            ).astype(bool, copy=False),
            host.n_samples_for_bt_by_orig_bt[int(self.flip_NHQ)],
        )
        total = checked_sample_count(
            len(counts),
            int(counts.sum()),
            int(counts.min(initial=0)),
            int(counts.max(initial=0)),
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
        )
        if host.expanded_samples.size + orig_types.size >= 1 << 31:
            raise OverflowError("OptH parameter source indices exceed int32")
        device = pose_stack.device
        counts_dev = be.from_numpy(counts.astype(np.int32), device=device)
        dtype = pose_stack.coords.dtype if be.name == "jax" else be.dtype("float32")
        extra = {"opth_dof_initialization": True} if be.name == "jax" else {}
        if total == 0:
            w = host.expanded_samples.shape[1]
            return (
                counts_dev,
                be.empty((0,), dtype=be.dtype("int32"), device=device),
                {
                    "chi_defining_atom_for_rotamer": be.empty(
                        (0, w), dtype=be.dtype("int32"), device=device
                    ),
                    "chi_for_rotamers": be.empty((0, w), dtype=dtype, device=device),
                    **extra,
                },
            )
        owners, atoms, sources, shifts, physical = opth_sampling_fill(
            c_types, c_poses, c_blocks, orig_types, host, counts
        )
        flips = (
            self._measure_flips(be, pose_stack, host, orig_types, physical)
            if self.flip_NHQ and len(physical)
            else be.zeros(
                (max(1, len(physical)),), dtype=be.dtype("float32"), device=device
            )
        )
        samples = cache.expanded_samples if be.is_mutable else host.expanded_samples
        xp, (sources, shifts), (samples, flips) = _sample_values(
            be, device, (sources, shifts), (samples, flips)
        )
        table = xp.concatenate((samples.reshape(-1), flips))
        values = xp.where(sources >= 0, table[sources] + shifts, 0.0)
        return (
            counts_dev,
            be.from_numpy(owners, device=device),
            {
                "chi_defining_atom_for_rotamer": be.from_numpy(atoms, device=device),
                "chi_for_rotamers": be.from_numpy(values, device=device, dtype=dtype),
                **extra,
            },
        )


@attr.s(auto_attribs=True, frozen=True)
class NaChiSamplerBase(ChiSampler):
    """Shared DNA/RNA glycosidic and proton chi sampler."""

    _cast_chi_to_coords_dtype: ClassVar[bool] = True

    params: Any
    element_for_atom_type: dict
    chi_sample_level: int = attr.ib(default=0, kw_only=True)
    sample_syn: bool = attr.ib(default=True, kw_only=True, converter=_sampler_flag)
    chi_sample_expanded_limit: int = attr.ib(
        default=DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT, kw_only=True
    )
    chi_sample_limit: int = attr.ib(default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True)

    def __attrs_post_init__(self) -> None:
        from tmol_core.pack.na_sampling import CHI_STEPS

        if self.chi_sample_level not in CHI_STEPS:
            raise ValueError("NA chi sample level must be in 0..4")
        _set_sampler_budget(self)

    @classmethod
    def sampler_name(cls) -> str:
        return "NaChiRotamerSampler"

    def _annotation_key(self):
        return (
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
            tuple(sorted(self.element_for_atom_type.items())),
        )

    def annotate_residue_type(
        self, residue_type: RefinedResidueType, *, backend: Any = None
    ) -> dict[str, Any]:
        from tmol_core.pack.na_sampling import annotate_na_sampler_residue

        key = self._annotation_key()
        if getattr(residue_type, "_na_chi_sampler_key", None) == key and hasattr(
            residue_type, "na_chi_sampler_params"
        ):
            return residue_type.na_chi_sampler_params
        p = annotate_na_sampler_residue(
            residue_type,
            self.element_for_atom_type,
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
            lambda rt: _annotate_residue_kinematics(rt, backend),
        )
        residue_type.na_chi_sampler_params, residue_type._na_chi_sampler_key = p, key
        return p

    def annotate_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> dict[str, Any]:
        from tmol_core.pack.na_sampling import pack_na_sampler_params

        pbt = packed_block_types
        key = self._annotation_key()
        be = backend_for_array(pbt.n_atoms)
        cached = getattr(pbt, "na_chi_sampler_cache", None)
        if (
            getattr(pbt, "_na_chi_sampler_key", None) == key
            and cached is not None
            and be.device_of(cached["chi_atom"]) == be.device_of(pbt.n_atoms)
        ):
            return cached
        host = pack_na_sampler_params(
            [
                self.annotate_residue_type(bt, backend=be)
                for bt in pbt.active_block_types
            ]
        )
        cache = {
            k: be.from_numpy(v, device=pbt.device) if isinstance(v, np.ndarray) else v
            for k, v in host.items()
        }
        cache["_has_any_na"] = bool(np.any(host["builds_bt"]))
        cache["_chi_atom_dtype"] = host["chi_atom"].dtype
        pbt.na_chi_sampler_cache, pbt._na_chi_sampler_key = cache, key
        return cache

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        return self.annotate_residue_type(residue_type)["base"] >= 0

    def defines_rotamers_for_block_types(
        self, pbt: PackedBlockTypes, block_type_inds: Array
    ) -> Array:
        return self.annotate_packed_block_types(pbt)["builds_bt"][block_type_inds]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return _sc_roots_for_chis(
            residue_type,
            ("chi1",) + tuple(cs.chi_dihedral for cs in residue_type.chi_samples),
        )

    def _param_value(self, name: str):
        return (
            self.params[name]
            if isinstance(self.params, dict)
            else getattr(self.params, name)
        )

    def _compute_pucker(
        self, be, pose, host, active_gbt, c_poses, c_blocks
    ) -> np.ndarray:
        from tmol_core.pack.na_sampling import na_sampling_pucker

        pucker = np.full(len(c_poses), -1, dtype=np.int64)
        if not len(active_gbt):
            return pucker
        # Measure each active sugar once, even when several bases are allowed.
        unique, inverse = np.unique(
            c_poses[active_gbt] * pose.max_n_blocks + c_blocks[active_gbt],
            return_inverse=True,
        )
        coords = pose.coords
        on_host = _sample_on_host(be, coords)
        # For small accelerator batches only the five ring atoms need to cross
        # to the host. For large batches keep both indices and weights on device.
        if on_host or len(unique) <= 384:
            types = be.to_numpy(pose.block_type_ind)
            offsets = be.to_numpy(pose.block_coord_offset)
            ring_table = host["ring"]
            if on_host:
                coords = be.to_numpy(coords)
        else:
            unique = be.from_numpy(unique, device=pose.device)
            types, offsets = pose.block_type_ind64, pose.block_coord_offset64
            ring_table = pose.packed_block_types.na_chi_sampler_cache["ring"]
        rows, blocks = unique // pose.max_n_blocks, unique % pose.max_n_blocks
        bt = types[rows, blocks]
        rings = ring_table[bt.clip(0)]
        flat = rows[:, None] * coords.shape[1] + offsets[rows, blocks, None] + rings
        pucker[active_gbt] = na_sampling_pucker(
            coords.reshape(-1, 3),
            flat,
            (rings >= 0) & (bt[:, None] >= 0),
            self._param_value("pucker_temperature"),
        )[inverse]
        return pucker

    def _fill_na_samples(self, be, device, cache, host, c_types, pucker, steps, counts):
        from tmol_core.pack.na_sampling import na_chi_indices
        from tmol_core.scoring.na_torsion import N_BASE_PER_POLYMER, SYN_MEAN

        owners, rows, combo, base, pk, anti, step = na_chi_indices(
            c_types, host["base"], pucker, host["n_combos"], steps, counts
        )
        atoms = host["chi_atom"][rows]
        xp, indices, (proton, means, sdev) = _sample_values(
            be,
            device,
            (rows, combo, base, pk, anti, step),
            (
                cache["proton"],
                self._param_value("chi_means"),
                self._param_value("sdev_chi"),
            ),
        )
        rows, combo, base, pk, anti, step = indices
        center = xp.where(anti, means[base, pk], SYN_MEAN)
        degrees = center + step * sdev[base // N_BASE_PER_POLYMER]
        chi = xp.concatenate(
            ((degrees * (np.pi / 180.0))[:, None], proton[rows, combo]), axis=1
        )
        return (
            be.from_numpy(owners, device=device),
            be.from_numpy(atoms, device=device),
            be.from_numpy(chi, device=device, dtype=be.dtype("float32")),
        )

    def _empty_na_samples(self, be, device, cache, counts_shape):
        counts = be.zeros(counts_shape, dtype=be.dtype("int32"), device=device)
        chi_atom = cache["chi_atom"]
        n_chi = int(chi_atom.shape[1])
        atoms_dtype = chi_atom.dtype if be.is_array(chi_atom) else be.dtype("int32")
        owners = be.zeros((0,), dtype=be.dtype("int32"), device=device)
        atoms = be.zeros((0, n_chi), dtype=atoms_dtype, device=device)
        chi = be.zeros((0, n_chi), dtype=be.dtype("float32"), device=device)
        return counts, owners, atoms, chi

    def _param_on_device(self, be, name: str, device):
        val = self._param_value(name)
        if isinstance(val, (int, float)):
            return val
        if be.is_array(val) and be.device_of(val) == device:
            return val
        return be.from_numpy(val, device=device)

    def _sample_chi_device(self, be, pose_stack, task, sampler_idx, cache):
        from tmol_core.pack.na_sampling import CHI_STEPS, MAX_SYN_WELL
        from tmol_core.scoring.na_torsion import N_BASE_PER_POLYMER, SYN_MEAN
        from tmol_core.scoring.na_torsion_reference import pucker_weights

        device = pose_stack.device
        n_cons = int(task.cons_bt_pose.shape[0])
        if (
            n_cons == 0
            or pose_stack.coords.shape[1] == 0
            or pose_stack.block_type_ind.shape[1] == 0
        ):
            return self._empty_na_samples(be, device, cache, task.cons_bt_pose.shape)

        idx_dtype = be.dtype("int64")
        c_poses = be.cast(task.cons_bt_pose, idx_dtype)
        c_blocks = be.cast(task.cons_bt_block, idx_dtype)
        c_types = be.cast(task.cons_bt_block_type, idx_dtype)

        base_table = cache["base"]
        ring_table = cache["ring"]
        n_combos_table = cache["n_combos"]
        chi_atom_table = cache["chi_atom"]
        builds_bt = cache["builds_bt"]
        proton_table = cache["proton"]

        active = (
            be.cast(
                task.per_block_conformer_sampler_allowed[
                    c_poses, c_blocks, sampler_idx
                ],
                be.dtype("bool"),
            )
            & be.cast(task.is_cons_bt_allowed, be.dtype("bool"))
            & builds_bt[c_types]
        )

        # Measure only unique active NA sugar rings on device.
        n_poses = int(pose_stack.block_type_ind.shape[0])
        max_n_blocks = int(pose_stack.block_type_ind.shape[1])
        pb_key = c_poses * max_n_blocks + c_blocks
        active_blocks_mask = be.scatter_add(
            be.zeros((n_poses * max_n_blocks,), dtype=be.dtype("int32"), device=device),
            pb_key,
            be.cast(active, be.dtype("int32")),
        )
        unique_pb = be.nonzero_flat(active_blocks_mask > 0)
        if unique_pb.shape[0] == 0:
            return self._empty_na_samples(be, device, cache, task.cons_bt_pose.shape)

        u_poses = unique_pb // max_n_blocks
        u_blocks = unique_pb % max_n_blocks
        bt = be.cast(pose_stack.block_type_ind[u_poses, u_blocks], idx_dtype)
        rings = ring_table[be.clip_min(bt, 0)]
        valid = (rings >= 0) & (bt[:, None] >= 0)
        flat = (
            u_poses * pose_stack.coords.shape[1]
            + be.cast(pose_stack.block_coord_offset[u_poses, u_blocks], idx_dtype)
        )[:, None] + rings
        coords_flat = be.detach(pose_stack.coords).reshape(-1, 3)
        xyz = coords_flat[be.where(valid, flat, 0)]
        temp = self._param_on_device(be, "pucker_temperature", device)
        best = pucker_weights(xyz, temp).argmax(-1)
        u_pucker = be.where(valid.all(-1), best, -1)
        pucker_grid = be.scatter_set(
            be.full((n_poses * max_n_blocks,), -1, dtype=idx_dtype, device=device),
            unique_pb,
            be.cast(u_pucker, idx_dtype),
        )
        pucker = be.where(active, pucker_grid[pb_key], -1)

        base = base_table[c_types]
        ok = active & (pucker >= 0) & (base >= 0)
        safe_base = be.clip_min(base, 0)
        safe_pk = be.clip_min(pucker, 0)
        n_steps = len(CHI_STEPS[self.chi_sample_level])
        if self.sample_syn:
            polymer = safe_base // N_BASE_PER_POLYMER
            well_syn = self._param_on_device(be, "well_chi_syn", device)
            syn = (polymer == 1) & (well_syn[1, safe_pk, safe_base] <= MAX_SYN_WELL)
            well_mult = be.where(syn, 2, 1)
        else:
            well_mult = 1
        raw_combos = be.cast(n_combos_table[c_types], idx_dtype)
        safe_combos = be.where(
            raw_combos > (1 << 31),
            1 << 31,
            be.clip_min(raw_combos, -1),
        )
        counts_i64 = be.where(ok, well_mult * n_steps * safe_combos, 0)

        # Single 3-scalar sync for budget validation and sync-free output sizing.
        stats = be.stack((be.sum(counts_i64), be.amin(counts_i64), be.amax(counts_i64)))
        total, minimum, maximum = (int(v) for v in be.to_numpy(stats))
        checked_sample_count(
            n_cons,
            total,
            minimum,
            maximum,
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
        )
        if total == 0:
            return self._empty_na_samples(be, device, cache, task.cons_bt_pose.shape)

        offsets = be.cumsum(counts_i64, axis=0) - counts_i64
        owners_i64 = be.repeat_interleave(
            be.arange(n_cons, dtype=idx_dtype, device=device),
            counts_i64,
            output_size=total,
        )
        local = be.arange(total, dtype=idx_dtype, device=device) - offsets[owners_i64]
        rows = c_types[owners_i64]
        row_n_combos = n_combos_table[rows]
        slot = local // row_n_combos
        combo = local % row_n_combos
        anti = slot < n_steps
        base_r = base_table[rows]
        pk_r = pucker[owners_i64]

        steps_cache = cache.setdefault("_steps", {})
        steps_dev = steps_cache.get(self.chi_sample_level)
        if steps_dev is None:
            steps_dev = be.from_numpy(
                np.asarray(CHI_STEPS[self.chi_sample_level], dtype=np.float32),
                device=device,
                dtype=be.dtype("float32"),
            )
            steps_cache[self.chi_sample_level] = steps_dev
        step_r = steps_dev[slot % n_steps]

        means = self._param_on_device(be, "chi_means", device)
        sdev = self._param_on_device(be, "sdev_chi", device)
        center = be.where(anti, means[base_r, pk_r], SYN_MEAN)
        degrees = center + step_r * sdev[base_r // N_BASE_PER_POLYMER]
        chi = be.concatenate(
            ((degrees * (np.pi / 180.0))[:, None], proton_table[rows, combo]), axis=1
        )
        return (
            be.cast(counts_i64, be.dtype("int32")),
            be.cast(owners_i64, be.dtype("int32")),
            chi_atom_table[rows],
            be.cast(chi, be.dtype("float32")),
        )

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: Any
    ) -> tuple[Array, Array, Array, Array]:
        from tmol_core.pack.na_sampling import CHI_STEPS, MAX_SYN_WELL, na_chi_counts
        from tmol_core.scoring.na_torsion import N_BASE_PER_POLYMER

        be, task, sampler_idx = _selection_inputs(
            self, pose_stack, task, check_database=True
        )
        configured, task = _sampler_for_task(self, task)
        if configured is not self:
            return configured.sample_chi_for_poses(pose_stack, task)
        cache = self.annotate_packed_block_types(pose_stack.packed_block_types)
        if not cache.get("_has_any_na", True):
            return self._empty_na_samples(
                be, pose_stack.device, cache, task.cons_bt_pose.shape
            )
        if not _sample_on_host(be, pose_stack.coords):
            return self._sample_chi_device(be, pose_stack, task, sampler_idx, cache)
        if not bool(be.any(cache["builds_bt"][task.cons_bt_block_type])):
            return self._empty_na_samples(
                be, pose_stack.device, cache, task.cons_bt_pose.shape
            )
        host = {
            k: be.to_numpy(cache[k])
            for k in ("base", "ring", "n_combos", "chi_atom", "builds_bt")
        }
        c_poses, c_blocks, c_types = (
            be.to_numpy(a).astype(np.int64, copy=False)
            for a in (task.cons_bt_pose, task.cons_bt_block, task.cons_bt_block_type)
        )
        active = (
            be.to_numpy(
                task.per_block_conformer_sampler_allowed[:, :, sampler_idx]
            ).astype(bool, copy=False)[c_poses, c_blocks]
            & be.to_numpy(task.is_cons_bt_allowed).astype(bool, copy=False)
            & host["builds_bt"][c_types]
        )
        pucker = self._compute_pucker(
            be, pose_stack, host, np.flatnonzero(active), c_poses, c_blocks
        )
        steps = np.asarray(CHI_STEPS[self.chi_sample_level], dtype=np.float32)
        counts = na_chi_counts(
            c_types,
            host["base"],
            pucker,
            host["n_combos"],
            active,
            be.to_numpy(self._param_value("well_chi_syn")),
            steps,
            sample_syn=self.sample_syn,
            bases_per_polymer=N_BASE_PER_POLYMER,
            max_syn_well=MAX_SYN_WELL,
        )
        checked_sample_count(
            counts.size,
            int(counts.sum()),
            int(counts.min(initial=0)),
            int(counts.max(initial=0)),
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
        )
        owners, atoms, chi = self._fill_na_samples(
            be, pose_stack.device, cache, host, c_types, pucker, steps, counts
        )
        return (
            be.from_numpy(
                counts.astype(np.int32),
                device=pose_stack.device,
                dtype=be.dtype("int32"),
            ),
            owners,
            atoms,
            chi,
        )


def conjugated_groups_for_pose(pose: PoseStack):
    """Detect covalently conjugated block groups on any backend's ``PoseStack``."""
    from tmol_core.pose.builder import _find_conjugated_groups

    return _find_conjugated_groups(pose)


def _extract_annotation_key_parts(value, sources: list):
    """Flatten nested ``AnnotationKey`` values into ``sources`` and pure settings."""
    from tmol_core.cache import AnnotationKey

    if isinstance(value, AnnotationKey):
        live = [ref() for ref in value.sources]
        if any(src is None for src in live):
            return False, True, None
        start = len(sources)
        sources.extend(live)
        alive, _, cleaned = _extract_annotation_key_parts(value.settings, sources)
        if not alive:
            return False, True, None
        return True, True, ("__annotation_key__", start, len(live), cleaned)
    if isinstance(value, (tuple, list)):
        cleaned = []
        found = False
        for item in value:
            alive, item_found, cleaned_item = _extract_annotation_key_parts(
                item, sources
            )
            if not alive:
                return False, True, None
            found = found or item_found
            cleaned.append(cleaned_item)
        return True, found, tuple(cleaned) if isinstance(value, tuple) else cleaned
    if isinstance(value, dict):
        cleaned_dict = {}
        found = False
        for k, v in value.items():
            alive_k, key_found, _ = _extract_annotation_key_parts(k, [])
            if not alive_k or key_found:
                return False, True, None
            alive_v, val_found, cv = _extract_annotation_key_parts(v, sources)
            if not alive_v:
                return False, True, None
            found = found or val_found
            cleaned_dict[k] = cv
        return True, found, cleaned_dict
    if isinstance(value, (frozenset, set)):
        for item in value:
            alive, item_found, _ = _extract_annotation_key_parts(item, [])
            if not alive or item_found:
                return False, True, None
        return True, False, value
    return True, False, value


@attr.s(auto_attribs=True)
class ConjugatedChiSamplerBase(ChiSampler):
    """Shared joint planning and enumeration for covalently conjugated groups."""

    chi_sample_expanded_limit: int = 100
    chi_sample_limit: int = 1000
    library_sampler: object = None
    include_current: bool = True

    @classmethod
    def sampler_name(cls) -> str:
        return "ConjugatedChiSampler"

    def _annotation_key(self):
        from tmol_core.cache import AnnotationKey

        lib = self.library_sampler
        base = (
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
            bool(self.include_current),
        )
        if lib is None:
            return (*base, None)
        lib_key_fn = getattr(lib, "_annotation_key", None)
        if callable(lib_key_fn):
            lib_key = lib_key_fn()
            sources = []
            alive, _, cleaned = _extract_annotation_key_parts(lib_key, sources)
            if not alive:
                return AnnotationKey((lambda: None,), settings=(*base, type(lib)))
            if sources or isinstance(lib_key, AnnotationKey):
                return AnnotationKey.from_sources(
                    *sources, settings=(*base, type(lib), cleaned)
                )
            return (*base, type(lib), cleaned)
        try:
            return AnnotationKey.from_sources(lib, settings=(*base, type(lib)))
        except TypeError:
            return AnnotationKey((lambda: None,), settings=(*base, type(lib)))

    def defines_rotamers_for_residue_type(self, rt: RefinedResidueType) -> bool:
        from tmol_core.pack.conjugated import has_conjugation_connection

        return has_conjugation_connection(rt)

    def first_sc_atoms_for_residue_type(
        self, rt: RefinedResidueType
    ) -> tuple[str, ...]:
        return _sc_roots_for_chis(
            rt, [cs.chi_dihedral for cs in rt.chi_samples if not cs.is_proton]
        )

    def _find_groups(self, pose: PoseStack):
        return conjugated_groups_for_pose(pose)

    def _group_topology(self, pose: PoseStack, group, block_types, fixed_owners):
        from tmol_core.pack.conjugated import cached_group_sampling_topology

        return cached_group_sampling_topology(
            pose.packed_block_types,
            group,
            block_types[group.pose, list(group.blocks)],
            fixed_owners,
        )

    def _sampling_plans(
        self, pose: PoseStack, block_types: np.ndarray, allowed_rows=None
    ):
        from tmol_core.pack.conjugated import group_sampling_plans

        return group_sampling_plans(
            self._find_groups(pose),
            pose.packed_block_types.active_block_types,
            block_types,
            allowed_rows,
            include_anchor=self.library_sampler is not None,
            topology_for_group=lambda g, f: self._group_topology(
                pose, g, block_types, f
            ),
        )

    @staticmethod
    def _measure_group_angles(pose: PoseStack, group, columns):
        from tmol_core.pose.query import _measure_torsions, torsion_requests

        if not columns:
            return np.empty(0, dtype=np.float64)
        bt_np = backend_for_array(pose.block_type_ind).to_numpy(pose.block_type_ind)
        active_types = pose.packed_block_types.active_block_types
        requests = [
            req
            for owner, name, _b, _c in columns
            for req in torsion_requests(
                active_types, bt_np, group.pose, group.blocks[owner], name
            )
        ]
        return _measure_torsions(pose, requests, degrees=False)

    def group_conformers(
        self, pose_stack: PoseStack, anchor_chi=None, budget=None, *, plans=None
    ):
        from tmol_core.pack.conjugated import enumerate_group_conformers

        be = backend_for_array(pose_stack.block_type_ind)
        if plans is None:
            plans = self._sampling_plans(
                pose_stack, be.to_numpy(pose_stack.block_type_ind)
            )
        expanded, limit = budget or (
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
        )
        return enumerate_group_conformers(
            plans,
            anchor_chi,
            expanded,
            limit,
            include_anchor=self.library_sampler is not None,
            include_current=self.include_current,
            measure_angles=lambda g, cols: self._measure_group_angles(
                pose_stack, g, cols
            ),
        )

    def anchor_library_chi(self, pose_stack, task, groups_or_plans, *, plans=None):
        from tmol_core.pack.conjugated import (
            GroupSamplingPlan,
            collect_anchor_library_chi,
        )

        be = backend_for_array(pose_stack.block_type_ind)
        bt_np = be.to_numpy(pose_stack.block_type_ind)
        dev = getattr(pose_stack, "device", None) or be.device_of(
            task.per_block_conformer_sampler_allowed
        )
        if plans is None:
            plans = (
                groups_or_plans
                if groups_or_plans and isinstance(groups_or_plans[0], GroupSamplingPlan)
                else [
                    GroupSamplingPlan(
                        g, self._group_topology(pose_stack, g, bt_np, ()), ()
                    )
                    for g in groups_or_plans
                ]
            )
        return collect_anchor_library_chi(
            self.library_sampler,
            pose_stack,
            task,
            plans,
            block_type_ind=bt_np,
            mask_to_device=lambda arr: be.from_numpy(
                arr, device=dev, dtype=be.dtype("bool")
            ),
            to_numpy=be.to_numpy,
        )

    def _plan_group_samples(self, pose_stack: PoseStack, task: Any):
        from tmol_core.pack.conjugated import group_sample_layout, group_task_rows

        be, task, index = _selection_inputs(self, pose_stack, task)
        types = be.to_numpy(pose_stack.block_type_ind)
        allowed = group_task_rows(
            be.to_numpy(task.cons_bt_pose),
            be.to_numpy(task.cons_bt_block),
            be.to_numpy(task.cons_bt_block_type),
            be.to_numpy(task.is_cons_bt_allowed),
            be.to_numpy(task.per_block_conformer_sampler_allowed[..., index]),
        )
        plans = self._sampling_plans(pose_stack, types, allowed)
        groups = self.group_conformers(
            pose_stack,
            self.anchor_library_chi(pose_stack, task, plans, plans=plans),
            getattr(task, "chi_sample_budget", None),
            plans=plans,
        )
        counts, choices, rows, correlated = group_sample_layout(
            plans,
            [len(s) for _, _, s in groups],
            allowed,
            types,
            int(task.cons_bt_pose.shape[0]),
        )
        return be, plans, groups, counts, choices, rows, correlated
