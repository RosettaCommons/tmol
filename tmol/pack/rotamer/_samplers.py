"""Consolidated PyTorch conformer samplers, kinforest, fingerprint, and group helpers."""

from collections import OrderedDict
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Optional

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol.kinematics._kinematics import KinForest
from tmol_core.pose.builder import (  # noqa: F401
    ConjugatedGroup,
    _find_conjugated_groups,
    _lockstep_group_for_block,
)
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._annotation_cache import (
    AnnotationKey,
    _get_or_store_annotation,
)
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.na_torsion import pucker_weights  # monkeypatchable by tests
from tmol.score.na_torsion._params import (
    N_BASE_PER_POLYMER,
    N_PUCKER,
    SYN_MEAN,
    NaTorsionParams,
)
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.kinematics.scan_ordering import (
    repeat_local_kinforest,
    repeat_local_scan_plan,
)
from tmol_core.pack.chi import (  # noqa: F401
    DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
    DEFAULT_CHI_SAMPLE_LIMIT,
    apply_chi_sample_budget as _apply_chi_sample_budget,
    budgeted_chi_samples as _budgeted_chi_samples,
    checked_sample_count,
    chi_depths as _chi_depths,
    chi_moving_roots as _chi_moving_roots,
    n_conformers as _n_conformers,
    sidechain_roots_for_chis as _sc_roots_for_chis,
)
from tmol_core.pack.conjugated import (  # noqa: F401
    GroupSamplingPlan,
    GroupSamplingTopology,
    cached_group_sampling_topology,
    collect_anchor_library_chi,
    enumerate_group_conformers,
    group_atom_context,
    group_sample_layout,
    group_sampling_plans,
    group_sampling_topology,
    group_task_rows,
    group_torsion_nodes,
    has_conjugation_connection as _has_conjugation,
    register_conjugated_group_sampler,
    registration_masks,
    resolve_group_atom as _resolve_group_atom,
    sampled_group_chi,
)
from tmol_core.pack.correlation import (
    _ROTAMER_LAYOUT_FIELDS,
    collapse_rotamer_layout,
)
from tmol_core.pack.dunbrack import (  # noqa: F401
    DUNBRACK_SAMPLING_TABLE_ARGUMENTS,
    DunSamplerPBTCache,
    DunSamplerRTCache,
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from tmol_core.pack.fingerprint import (  # noqa: F401
    AtomFingerprint,
    MCFingerprint,
    MCFingerprints,
    _mainchain_region,
    _mc_inds_for_chiral_mc_atom,
    annotate_residue_type_with_sampler_fingerprints as _annotate_residue_type_with_sampler_fingerprints,  # noqa: E501
    create_mainchain_fingerprint,
    create_non_sidechain_fingerprint,
    fingerprint_mapping_layout,
    pack_fingerprint_rows,
    prepare_pbt_atom_copy_plan,
)
from tmol_core.pack.kinematics import (  # noqa: F401
    PackedRotamerKintree,
    RotamerKintree,
    annotate_residue_rotamer_kinematics,
    pack_rotamer_kinematics,
    prepare_block_group_rotamer_kinematics,
    prepare_pbt_rotamer_kinematics,
    prepare_rotamer_kinematics,
)
from tmol_core.pack.na_sampling import (  # noqa: F401
    CHI_STEPS,
    MAX_SYN_WELL,
    annotate_na_sampler_residue,
    expanded_samples as _expanded_samples,
    na_chi_counts,
    na_chi_fill,
    pack_na_sampler_params,
    proton_combinations as _proton_combinations,
)
from tmol_core.pack.opth import (  # noqa: F401
    OptHSamplerPackedBlockTypeCache,
    OptHSamplerRTCache,
    _build_empty_proton_cache,
    _compute_nhq_downstream_kfo,
    annotate_opth_residue,
    opth_builds_residue,
    opth_sampling_counts,
    opth_sampling_fill,
    opth_sampling_proton,
    pack_opth_metadata,
)
from tmol_core.pack.samplers import (  # noqa: F401
    ChiSampler,
    ConformerSample,
    ConformerSampler,
    ConjugatedChiSamplerBase,
    ConjugatedSCSampler,
    FallbackSampler,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    NaChiSamplerBase,
    OptHSamplerBase,
    SidechainSampler,
    _check_task_sample_budget,
    _checked_sample_count,
    _sampler_for_task,
)
from tmol_core.pack.sampling_request import (
    backbone_dihedral_indices,
    build_dunbrack_request,
)
from tmol_core.pack.sidechain import (  # noqa: F401
    sidechain_atoms_from_parents as _bfs_sidechain_atoms_jit,
    sidechain_region,
)
from tmol_core.pack.task import PackerTask, SetPackerTask

# ---------------------------------------------------------------------------
# Residue kinforest, BFS sidechain, mainchain fingerprints & DOF copy helpers
# ---------------------------------------------------------------------------


def _host_array(value: torch.Tensor) -> numpy.ndarray:
    return value.detach().cpu().numpy()


def _inverse_cpu(*arrays):
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    return _inverse_kin(*(torch.from_numpy(a) for a in arrays)).numpy()


@_validate_args
def _bfs_sidechain_atoms(restype: RefinedResidueType, sc_roots: list[int]):
    return sidechain_region(restype, sc_roots)[1]


def _rotamer_kinforest_from_data(data, n_atoms, atom_names, mainchain_atoms, ideal):
    return prepare_rotamer_kinematics(
        data, n_atoms, atom_names, mainchain_atoms, ideal, _inverse_cpu
    )


@_validate_args
def _construct_single_residue_kinforest(restype: RefinedResidueType):
    annotate_residue_rotamer_kinematics(restype, _inverse_cpu)


def _construct_block_group_kinforest(
    block_types, links, anchor: int = 0, kinforest_data=None
):
    return prepare_block_group_rotamer_kinematics(
        block_types,
        links,
        inverse_kinematics=_inverse_cpu,
        anchor=anchor,
        kinforest_data=kinforest_data,
    )


@_validate_args
def _coalesce_single_residue_kinforests(pbt: PackedBlockTypes):
    prepare_pbt_rotamer_kinematics(pbt, inverse_kinematics=_inverse_cpu)


@_validate_args
def _create_non_sidechain_fingerprint(
    rt: RefinedResidueType,
    parents: NDArray[numpy.int32][:],
    sc_atoms: NDArray[numpy.int32][:],
    chem_db: PatchedChemicalDatabase,
):
    return create_non_sidechain_fingerprint(rt, parents, sc_atoms, chem_db)


@_validate_args
def _create_mainchain_fingerprint(
    rt: RefinedResidueType, sc_roots: tuple[str, ...], chem_db: PatchedChemicalDatabase
):
    return create_mainchain_fingerprint(rt, sc_roots, chem_db)


def _find_unique_fingerprints(pbt: PackedBlockTypes):
    return prepare_pbt_atom_copy_plan(
        pbt, inverse_kinematics=_inverse_cpu, idx_dtype_name="int64"
    )


@_validate_args
def _copy_dofs_from_orig_to_rotamers_for_sampler(
    poses: PoseStack,
    task,
    sampler_name: str | int,
    gbt_for_rot: Tensor[torch.int64][:],
    block_type_ind_for_rot: Tensor[torch.int64][:],
    conf_inds_for_sampler: Tensor[torch.int64][:],
    sampler_n_rots_for_gbt: Tensor[torch.int32][:],
    sampler_gbt_for_rotamer: Tensor[torch.int32][:],
    n_dof_atoms_offset_for_rot: Tensor[torch.int64][:],
    orig_dofs_kto: Tensor[torch.float32][:, 9],
    rot_dofs_kto: Tensor[torch.float32][:, 9],
) -> None:
    if (
        conf_inds_for_sampler.numel() == 0
        or poses.packed_block_types.mc_fingerprints.atom_mapping.shape[1] == 0
    ):
        return
    from ._build_rotamers import copy_mainchain_dofs, mainchain_copy_metadata

    metadata, sampler = mainchain_copy_metadata(
        poses,
        task,
        sampler_name,
        gbt_for_rot,
        block_type_ind_for_rot,
        conf_inds_for_sampler,
        n_dof_atoms_offset_for_rot,
    )
    copy_mainchain_dofs(*metadata, orig_dofs_kto, rot_dofs_kto, sampler)


def _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(
    poses: PoseStack,
    task: PackerTask,
    sampler_name: str | int,
    gbt_for_rot: Tensor[torch.int64][:],
    block_type_ind_for_rot: Tensor[torch.int64][:],
    conf_inds_for_sampler: Tensor[torch.int64][:],
    sampler_n_rots_for_gbt: Tensor[torch.int32][:],
    sampler_gbt_for_rotamer: Tensor[torch.int32][:],
    n_dof_atoms_offset_for_rot: Tensor[torch.int64][:],
) -> tuple[Tensor[torch.int64][:], Tensor[torch.int64][:]]:
    if conf_inds_for_sampler.numel() == 0:
        return conf_inds_for_sampler, conf_inds_for_sampler
    if poses.packed_block_types.mc_fingerprints.atom_mapping.shape[1] == 0:
        empty = conf_inds_for_sampler[:0]
        return empty, empty
    from ._build_rotamers import mainchain_copy_metadata, mainchain_row_indices

    metadata, sampler = mainchain_copy_metadata(
        poses,
        task,
        sampler_name,
        gbt_for_rot,
        block_type_ind_for_rot,
        conf_inds_for_sampler,
        n_dof_atoms_offset_for_rot,
    )
    src, dst = mainchain_row_indices(metadata, sampler, poses.device)
    return dst, src


@_validate_args
def _assign_chi_dofs_from_samples(
    pbt: PackedBlockTypes,
    block_type_ind_for_rot: Tensor[torch.int64][:],
    conf_inds_for_sampler: Tensor[torch.int64][:],
    sampler_n_rots_for_bt: Tensor[torch.int32][:],
    sampler_gbt_for_rotamer: Tensor[torch.int32][:],
    n_dof_atoms_offset_for_rot: Tensor[torch.int64][:],
    chi_atoms: Tensor[torch.int32][:, :],
    chi: Tensor[torch.float32][:, :],
    rot_dofs_kto: Tensor[torch.float32][:, 9],
) -> None:
    assert chi_atoms.shape == chi.shape
    if chi_atoms.numel() == 0:
        return
    from ._build_rotamers import (
        _build_ring_chi_phi_c_corrections,
        _kinforest_device_indices,
        assign_chi_dofs,
    )

    assign_chi_dofs(
        block_type_ind_for_rot,
        n_dof_atoms_offset_for_rot,
        conf_inds_for_sampler,
        chi_atoms,
        chi,
        _kinforest_device_indices(pbt, pbt.device),
        _build_ring_chi_phi_c_corrections(pbt).to(dtype=chi.dtype),
        rot_dofs_kto,
    )


def _create_full_dof_inds_to_copy_from_orig_to_rotamers_for_include_current_sampler(
    poses: PoseStack,
    task: SetPackerTask,
    gbt_for_rot: Tensor[torch.int64][:],
    block_type_ind_for_rot: Tensor[torch.int64][:],
    conf_inds_for_sampler: Tensor[torch.int64][:],
    sampler_n_rots_for_gbt: Tensor[torch.int32][:],
    sampler_gbt_for_rotamer: Tensor[torch.int32][:],
    n_dof_atoms_offset_for_rot: Tensor[torch.int64][:],
) -> tuple[Tensor[torch.int64][:], Tensor[torch.int64][:]]:
    if conf_inds_for_sampler.numel() == 0:
        return conf_inds_for_sampler, conf_inds_for_sampler
    from ._build_rotamers import current_conformer_copy_segments
    from ._conformer_compiled import conformer_row_indices

    sizes, source, target = current_conformer_copy_segments(
        poses,
        task,
        gbt_for_rot,
        block_type_ind_for_rot,
        n_dof_atoms_offset_for_rot,
        conf_inds_for_sampler,
    )
    ends = sizes.cumsum(0)
    packed = torch.cat((ends.new_zeros(1), ends))
    indices = conformer_row_indices(source, target, packed, int(ends[-1]), 0).to(
        poses.device
    )
    return indices[1], indices[0]


def _torch_pack_fill_dofs(kind: str, *args) -> None:
    if kind == "current":
        from ._build_rotamers import copy_current_conformer_dofs

        copy_current_conformer_dofs(*args)
        return
    if kind == "chi":
        (
            sampler,
            pose_stack,
            task,
            orig_dofs,
            gbt,
            bt,
            off,
            conf_inds,
            n_rots,
            gbt_rot,
            sample_dict,
            conf_dofs,
        ) = args
        _copy_dofs_from_orig_to_rotamers_for_sampler(
            pose_stack,
            task,
            id(sampler),
            gbt,
            bt,
            conf_inds,
            n_rots,
            gbt_rot,
            off,
            orig_dofs,
            conf_dofs,
        )
        chi = sample_dict["chi_for_rotamers"]
        if chi.shape[0] != 0:
            _assign_chi_dofs_from_samples(
                pose_stack.packed_block_types,
                bt,
                conf_inds,
                n_rots,
                gbt_rot,
                off,
                sample_dict["chi_defining_atom_for_rotamer"],
                chi,
                conf_dofs,
            )
        return
    raise ValueError(f"unknown fill_dofs kind: {kind!r}")


# ---------------------------------------------------------------------------
# DunbrackChiSampler
# ---------------------------------------------------------------------------

_sampling_precision_cache = WeakIdentityLRU(capacity=4)


@attr.s(auto_attribs=True, eq=False)
class DunbrackChiSampler(ChiSampler):
    """Sample amino-acid side-chain conformers from Dunbrack libraries."""

    dun_param_resolver: DunbrackParamResolver
    chi_sample_expanded_limit: int = attr.ib(
        default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True
    )
    chi_sample_limit: int = attr.ib(default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True)

    def __eq__(self, other):
        if not isinstance(other, DunbrackChiSampler):
            return NotImplemented
        return (
            self.dun_param_resolver is other.dun_param_resolver
            and self.chi_sample_expanded_limit == other.chi_sample_expanded_limit
            and self.chi_sample_limit == other.chi_sample_limit
        )

    def __hash__(self):
        return hash(
            (
                id(self.dun_param_resolver),
                self.chi_sample_expanded_limit,
                self.chi_sample_limit,
            )
        )

    def __attrs_post_init__(self):
        self._annotation_key()

    def _annotation_key(self):
        resolver = self.dun_param_resolver
        if getattr(self, "_annotation_resolver", None) is not resolver:
            if not resolver.all_table_indices.index.is_unique:
                raise ValueError("Dunbrack residue-to-library names must be unique")
            self._library_indices = resolver.all_table_indices[
                "dun_table_name"
            ].to_dict()
            self._nchi_for_table = tuple(
                resolver.scoring_db_aux.nchi_for_table_set.cpu().tolist()
            )
            self._library_sizes = tuple(
                resolver.sampling_db.n_rotamers_for_tableset.cpu().tolist()
            )
            self._sampling_metadata = DunbrackSamplingMetadata(
                self._library_indices, self._nchi_for_table, self._library_sizes
            )
            self._annotation_resolver, self._annotation_settings = resolver, None
        settings = (self.chi_sample_expanded_limit, self.chi_sample_limit)
        if self._annotation_settings != settings:
            self._sampler_key = AnnotationKey.from_sources(resolver, settings=settings)
            self._annotation_settings = settings
        return self._sampler_key

    device = property(lambda self: self.dun_param_resolver.device)

    @classmethod
    @_validate_args
    def from_database(
        cls, param_resolver: DunbrackParamResolver
    ) -> "DunbrackChiSampler":
        return cls(dun_param_resolver=param_resolver)

    @classmethod
    def sampler_name(cls) -> str:
        return "DunbrackChiSampler"

    def _library_index(self, lib_name: str) -> int:
        self._annotation_key()
        return int(self._library_indices.get(lib_name, -1))

    def annotate_residue_type(self, restype: RefinedResidueType) -> DunSamplerRTCache:
        return _get_or_store_annotation(
            restype,
            "_dun_sampler_annotation",
            self._annotation_key(),
            lambda: prepare_dunbrack_sampler_residue(
                restype,
                self._sampling_metadata,
                expanded_limit=self.chi_sample_expanded_limit,
                limit=self.chi_sample_limit,
                prepare_kinematics=_construct_single_residue_kinforest,
            ),
            attr="dun_sampler_cache",
        )

    def annotate_packed_block_types(self, pbt: PackedBlockTypes) -> DunSamplerPBTCache:
        def build():
            bts = pbt.active_block_types
            for rt in bts:
                self.annotate_residue_type(rt)
            host = pack_dunbrack_sampler_metadata(
                bts,
                [rt.dun_sampler_cache for rt in bts],
                [self.defines_rotamers_for_residue_type(rt) for rt in bts],
            )
            cache = attr.evolve(
                host,
                **{
                    n: torch.tensor(getattr(host, n), device=pbt.device)
                    for n in (
                        "bbdihe_uaids",
                        "chi_defining_atom",
                        "non_dunbrack_sample_counts",
                        "non_dunbrack_samples",
                        "defines_rotamers_for_block_types",
                        "rottable_set_for_bt",
                    )
                },
            )
            pbt.dun_sampler_cache, pbt._dun_sampler_host_metadata = cache, host
            return cache

        return _get_or_store_annotation(
            pbt,
            "_dun_sampler_annotation",
            self._annotation_key(),
            build,
            fields=("dun_sampler_cache", "_dun_sampler_host_metadata"),
        )

    def defines_rotamers_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> bool:
        self._annotation_key()
        return self._sampling_metadata.defines_rotamers(residue_type)

    def defines_rotamers_for_block_types(
        self, pbt: PackedBlockTypes, block_type_inds: Tensor[torch.int64]
    ) -> Tensor[torch.bool]:
        self.annotate_packed_block_types(pbt)
        return pbt.dun_sampler_cache.defines_rotamers_for_block_types[block_type_inds]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        self._annotation_key()
        return self._sampling_metadata.sidechain_roots(residue_type)

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        configured, task = _sampler_for_task(self, task)
        if configured is not self:
            return configured.sample_chi_for_poses(pose_stack, task)
        assert self.device == pose_stack.coords.device
        pbt = pose_stack.packed_block_types
        self.annotate_packed_block_types(pbt)
        from tmol_core.pose.query import _measure_torsion_indices

        def _measure_frozen(indices):
            with torch.no_grad():
                return _measure_torsion_indices(pose_stack, indices, degrees=False)

        request = build_dunbrack_request(
            pose_stack,
            task,
            pbt._dun_sampler_host_metadata,
            task.conformer_sampler_index[id(self)],
            _host_array(pbt.atom_downstream_of_conn),
            to_numpy=_host_array,
            real_dtype=(
                numpy.float64
                if pose_stack.coords.dtype == torch.float64
                else numpy.float32
            ),
            measure_frozen=_measure_frozen,
        )
        if not request.has_allowed:
            empty_chi = torch.zeros((0, 4), dtype=torch.int32, device=self.device)
            return (
                torch.zeros(request.n_gbt, dtype=torch.int32, device=self.device),
                torch.zeros(0, dtype=torch.int32, device=self.device),
                empty_chi,
                empty_chi.to(dtype=pose_stack.coords.dtype),
            )

        def dev_arr(v):
            r = torch.tensor(
                v,
                device=self.device,
                dtype=pose_stack.coords.dtype if v.dtype.kind == "f" else None,
            )
            return (
                r
                if r.numel()
                else torch.empty(r.shape, dtype=r.dtype, device=self.device)
            )

        sampled_chi = self.launch_rotamer_building(
            pose_stack.coords.reshape(-1, 3),
            *(dev_arr(v) for v in request.kernel_args),
            max_samples_per_restype=max(
                getattr(task, "chi_sample_budget", None) or (0,)
            ),
        )
        return self.package_samples_for_output(
            pbt,
            task,
            request.n_gbt,
            dev_arr(request.bbt_to_gbt),
            dev_arr(request.block_type_ind_for_bbt),
            request.max_n_chi,
            sampled_chi,
        )

    def atom_indices_for_backbone_dihedral(
        self, pose_stack: PoseStack, bb_dihedral_ind: int
    ) -> torch.Tensor:
        pbt = pose_stack.packed_block_types
        self.annotate_packed_block_types(pbt)
        indices = backbone_dihedral_indices(
            pbt._dun_sampler_host_metadata,
            _host_array(pose_stack.block_type_ind),
            _host_array(pose_stack.block_coord_offset),
            _host_array(pose_stack.inter_residue_connections),
            _host_array(pbt.atom_downstream_of_conn),
            pose_stack.max_n_pose_atoms,
        )
        return torch.tensor(indices[:, :, bb_dihedral_ind], device=self.device)

    def _sampling_database_for_dtype(self, dtype):
        resolver = self.dun_param_resolver
        if dtype == resolver.sampling_db.rotameric_prob_tables.dtype:
            return resolver.sampling_db
        return SimpleNamespace(
            **_sampling_precision_cache.get_or_create(
                resolver,
                dtype,
                lambda: {
                    f.name: (v.to(dtype=dtype) if v.is_floating_point() else v)
                    for f in attr.fields(type(resolver.sampling_db))
                    for v in (getattr(resolver.sampling_db, f.name),)
                },
            )
        )

    def launch_rotamer_building(
        self, coords: torch.Tensor, *args: Any, max_samples_per_restype: int = 0
    ) -> list[torch.Tensor]:
        from .dunbrack._compiled import _dun_sample_chi

        db = self._sampling_database_for_dtype(coords.dtype)
        return _dun_sample_chi(
            coords,
            *(getattr(db, n) for n in DUNBRACK_SAMPLING_TABLE_ARGUMENTS),
            *args,
            max_samples_per_restype,
        )

    def package_samples_for_output(
        self,
        pbt: PackedBlockTypes,
        task: SetPackerTask,
        n_gbt_total: int,
        bbt_to_gbt: Tensor[torch.int64][:],
        block_type_ind_for_brt: Tensor[torch.int64][:],
        max_n_chi: int,
        sampled_chi: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert sampled_chi[0].shape[0] == bbt_to_gbt.shape[0] == sampled_chi[1].shape[0]
        n_rots = torch.zeros((n_gbt_total,), dtype=torch.int32, device=self.device)
        n_rots[bbt_to_gbt] = sampled_chi[0]
        brt, chi = sampled_chi[2], sampled_chi[3]
        gbt = bbt_to_gbt[brt].to(torch.int32)
        pbt_cda = pbt.dun_sampler_cache.chi_defining_atom
        cda = torch.full(
            (chi.shape[0], max_n_chi), -1, dtype=torch.int32, device=self.device
        )
        w = min(max_n_chi, pbt_cda.shape[1])
        if chi.shape[1] < w:
            padded = torch.zeros((chi.shape[0], w), dtype=chi.dtype, device=chi.device)
            padded[:, : chi.shape[1]] = chi
            chi = padded
        cda[:, :w] = pbt_cda[block_type_ind_for_brt[brt.to(torch.int64)], :w]
        return n_rots, gbt, cda, chi


def create_dunbrack_sampler_from_database(
    param_db: ParameterDatabase, *, device: torch.device | None = None
) -> DunbrackChiSampler:
    return DunbrackChiSampler.from_database(
        DunbrackParamResolver.from_database(
            param_db.scoring.dun, resolve_device(device)
        )
    )


# ---------------------------------------------------------------------------
# OptHSampler + autograd wrappers
# ---------------------------------------------------------------------------


def _opth_fill_dofs(
    pose_stack,
    task,
    gbt,
    bt,
    off,
    conf_inds,
    orig_dofs,
    chi_atoms,
    chi_vals,
    conf_dofs,
    flip_NHQ,
) -> None:
    from ._build_rotamers import (
        _build_ring_chi_phi_c_corrections,
        _kinforest_device_indices,
        assign_chi_dofs,
        copy_current_conformer_dofs,
        reset_opth_dofs,
    )

    pbt = pose_stack.packed_block_types
    copy_current_conformer_dofs(
        pose_stack, task, gbt, bt, off, conf_inds, orig_dofs, conf_dofs
    )
    reset_opth_dofs(
        bt,
        off,
        conf_inds,
        chi_atoms,
        pbt.opth_sample_cache,
        pbt.rotamer_kinforest.dofs_ideal,
        conf_dofs,
        flip_NHQ,
    )
    if chi_atoms.numel():
        assign_chi_dofs(
            bt,
            off,
            conf_inds,
            chi_atoms,
            chi_vals,
            _kinforest_device_indices(pbt, conf_dofs.device),
            _build_ring_chi_phi_c_corrections(pbt).to(dtype=chi_vals.dtype),
            conf_dofs,
        )


def _opth_inputs(sampler, pose, task, flip_values=None):
    cache = pose.packed_block_types.opth_sample_cache
    if flip_values is None:
        flip_values = torch.zeros(
            pose.block_type_ind64.shape, dtype=torch.float32, device=pose.device
        )
    idx = task.conformer_sampler_index[id(sampler)]
    return [
        task.cons_bt_block_type,
        task.cons_bt_pose,
        task.cons_bt_block,
        pose.block_type_ind64,
        task.is_cons_bt_allowed,
        task.per_block_conformer_sampler_allowed[:, :, idx],
        cache.n_samples_for_bt_by_orig_bt,
        cache.nhq_chi_col,
        cache.nhq_chi_atom,
        cache.is_his,
        cache.has_proton_chi,
        cache.chi_defining_atom,
        cache.n_samples_per_chi,
        cache.expanded_samples,
        flip_values,
    ]


class _OptHSampleValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        dev = args[0].device
        owners, atoms, values, sources = (
            torch.from_numpy(a).to(dev)
            for a in opth_sampling_fill(
                *(
                    _host_array(args[i])
                    for i in (0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15)
                )
            )
        )
        ctx.save_for_backward(sources)
        ctx.shapes = (args[13].shape, args[14].shape)
        ctx.sizes = (args[13].numel(), args[14].numel())
        ctx.mark_non_differentiable(owners, atoms)
        return owners, atoms, values

    @staticmethod
    def backward(ctx, _go, _ga, grad_values):
        res = [None] * 17
        if grad_values is not None:
            (sources,) = ctx.saved_tensors
            active = sources >= 0
            grad = grad_values.new_zeros(sum(ctx.sizes)).index_add(
                0, sources[active], grad_values[active]
            )
            res[13] = grad[: ctx.sizes[0]].reshape(ctx.shapes[0])
            res[14] = grad[ctx.sizes[0] :].reshape(ctx.shapes[1])
        return tuple(res)


class _OptHProtonValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        dev = args[0].device
        atoms, values, sources = (
            torch.from_numpy(a).to(dev)
            for a in opth_sampling_proton(*(_host_array(a) for a in args[:7]), args[7])
        )
        ctx.save_for_backward(sources)
        ctx.shape, ctx.size = args[6].shape, args[6].numel()
        ctx.mark_non_differentiable(atoms)
        return atoms, values

    @staticmethod
    def backward(ctx, _ga, grad_values):
        res = [None] * 8
        if grad_values is not None:
            (sources,) = ctx.saved_tensors
            active = sources >= 0
            res[6] = (
                grad_values.new_zeros(ctx.size)
                .index_add(0, sources[active], grad_values[active])
                .reshape(ctx.shape)
            )
        return tuple(res)


@attr.s(auto_attribs=True, frozen=True)
class OptHSampler(OptHSamplerBase):
    """Build rotamers by sampling proton chi angles and optional NHQ flips."""

    flip_NHQ: bool = attr.ib(default=True, kw_only=True)
    chi_sample_expanded_limit: int = attr.ib(
        default=DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT, kw_only=True
    )
    chi_sample_limit: int = attr.ib(default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True)

    def _fill_opth_samples(
        self,
        be,
        pose,
        task,
        sampler_idx,
        host,
        c_types,
        c_poses,
        c_blocks,
        orig_types,
        flips,
        counts,
    ):
        inputs = _opth_inputs(self, pose, task, flip_values=flips)
        owners, atoms, values = _OptHSampleValues.apply(
            *inputs, torch.from_numpy(counts).to(pose.device), int(counts.sum())
        )
        return owners.to(pose.device), atoms.to(pose.device), values.to(pose.device)

    def _fill_proton_chi_for_all_blocks(
        self,
        pose_stack,
        task,
        rot_offset_for_gbt,
        gbt_for_rotamer,
        chi_defining_atom_for_rotamer,
        chi_for_rotamers,
    ):
        c = pose_stack.packed_block_types.opth_sample_cache
        atoms, values = _OptHProtonValues.apply(
            task.cons_bt_block_type,
            rot_offset_for_gbt.to(torch.int64),
            gbt_for_rotamer.to(torch.int32),
            c.has_proton_chi,
            c.chi_defining_atom,
            c.n_samples_per_chi,
            c.expanded_samples,
            chi_for_rotamers.shape[1],
        )
        active = atoms >= 0
        chi_defining_atom_for_rotamer[active] = atoms[active]
        chi_for_rotamers[active] = values[active]

    def fill_dofs_for_samples(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        orig_kinforest: Any,
        orig_dofs: Tensor[torch.float32][:, 9],
        gbt: Tensor[torch.int64][:],
        block_type: Tensor[torch.int64][:],
        off: Tensor[torch.int64][:],
        built: Tensor[torch.bool][:],
        conf_inds: Tensor[torch.int64][:],
        n_rots: Tensor[torch.int32][:],
        gbt_rot: Tensor[torch.int32][:],
        sample_dict: dict[str, Any],
        conf_dofs: Tensor[torch.float32][:, 9],
    ) -> None:
        if gbt_rot.shape[0] != 0:
            _opth_fill_dofs(
                pose_stack,
                task,
                gbt,
                block_type,
                off,
                conf_inds,
                orig_dofs,
                sample_dict["chi_defining_atom_for_rotamer"],
                sample_dict["chi_for_rotamers"],
                conf_dofs,
                self.flip_NHQ,
            )


# ---------------------------------------------------------------------------
# NaChiRotamerSampler + autograd wrapper
# ---------------------------------------------------------------------------


class _NaChiSampleValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        inputs, counts, _, policy = args[:11], args[11], args[12], args[13]
        dev = inputs[0].device
        owners, atoms, chi, offsets = (
            torch.from_numpy(a).to(dev)
            for a in na_chi_fill(
                *(_host_array(inputs[i]) for i in (0, 1, 2, 3, 5, 6, 8, 9, 10)),
                _host_array(counts),
                bases_per_polymer=policy[1],
                syn_mean=policy[3],
            )
        )
        ctx.save_for_backward(*inputs, owners, offsets)
        ctx.bases_per_polymer = policy[1]
        ctx.mark_non_differentiable(owners, atoms)
        return owners, atoms, chi

    @staticmethod
    def backward(ctx, _go, _ga, grad_chi):
        (
            types,
            base,
            pucker,
            n_combos,
            _,
            _,
            proton,
            _,
            means,
            sdev,
            steps,
            owners,
            offsets,
        ) = ctx.saved_tensors
        res = [None] * 14
        if grad_chi is None:
            return tuple(res)
        tfr = types[owners]
        local = (
            torch.arange(len(owners), device=owners.device, dtype=torch.int64)
            - offsets[owners]
        )
        combo = local % n_combos[tfr]
        slot = torch.div(local, n_combos[tfr], rounding_mode="floor")
        bfr = base[tfr]
        ag = grad_chi[:, 0] * (torch.pi / 180.0)
        if ctx.needs_input_grad[8]:
            res[8] = (
                torch.zeros_like(means)
                .flatten()
                .index_add(
                    0, bfr * means.shape[1] + pucker[owners], ag * (slot < len(steps))
                )
                .reshape_as(means)
            )
        if ctx.needs_input_grad[9]:
            poly = torch.div(bfr, ctx.bases_per_polymer, rounding_mode="floor")
            res[9] = torch.zeros_like(sdev).index_add(
                0, poly, ag * steps[slot % len(steps)]
            )
        if ctx.needs_input_grad[6]:
            res[6] = (
                torch.zeros_like(proton)
                .reshape(proton.shape[0] * proton.shape[1], proton.shape[2])
                .index_add(0, tfr * proton.shape[1] + combo, grad_chi[:, 1:])
                .reshape_as(proton)
            )
        return tuple(res)


@attr.s(auto_attribs=True, frozen=True)
class NaChiRotamerSampler(NaChiSamplerBase):
    """Glycosidic and proton chi rotamers for DNA and RNA."""

    params: NaTorsionParams
    element_for_atom_type: dict
    chi_sample_level: int = attr.ib(default=0, kw_only=True)
    sample_syn: bool = attr.ib(default=True, kw_only=True)
    chi_sample_expanded_limit: int = attr.ib(
        default=DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT, kw_only=True
    )
    chi_sample_limit: int = attr.ib(default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True)
    device: torch.device | None = attr.ib(default=None, kw_only=True)

    def __attrs_post_init__(self) -> None:
        object.__setattr__(
            self,
            "device",
            _check_same_device(
                ("device", self.device), ("params", self.params.backbone_means)
            ),
        )

    @classmethod
    def from_database(
        cls,
        param_db: ParameterDatabase,
        chi_sample_level: int = 0,
        *,
        sample_syn: bool = True,
        device: torch.device | None = None,
    ) -> "NaChiRotamerSampler":
        device = resolve_device(device)
        return cls(
            params=NaTorsionParams.from_database(param_db.scoring.na_torsion, device),
            element_for_atom_type={
                at.name: at.element for at in param_db.chemical.atom_types
            },
            chi_sample_level=chi_sample_level,
            sample_syn=sample_syn,
            device=device,
        )

    def _compute_pucker(self, be, pose, host, active_gbt, c_poses, c_blocks):
        pucker = numpy.full(len(c_poses), -1, dtype=numpy.int64)
        if not len(active_gbt):
            return pucker
        cache = pose.packed_block_types.na_chi_sampler_cache
        ug, inv = numpy.unique(
            c_poses[active_gbt] * pose.max_n_blocks + c_blocks[active_gbt],
            return_inverse=True,
        )
        up = torch.as_tensor(
            ug // pose.max_n_blocks, dtype=torch.int64, device=pose.device
        )
        ub = torch.as_tensor(
            ug % pose.max_n_blocks, dtype=torch.int64, device=pose.device
        )
        ring_local = cache["ring"][pose.block_type_ind64[up, ub]]
        ok = ring_local >= 0
        index = (
            pose.block_coord_offset64[up, ub].unsqueeze(-1) + ring_local
        ).clamp_min(0)
        flat = up.unsqueeze(-1) * pose.coords.shape[1] + index
        raw = pose.coords.reshape(-1, 3)[flat.reshape(-1)].reshape(*index.shape, 3)
        xyz = torch.where(ok.unsqueeze(-1), raw, torch.zeros_like(raw))
        w = pucker_weights(
            xyz.reshape(-1, 5, 3), self.params.pucker_temperature
        ).reshape(up.shape[0], N_PUCKER)
        val = torch.where(ok.all(-1), w.argmax(dim=-1), torch.full_like(up, -1))
        pucker[active_gbt] = val.cpu().numpy()[inv]
        return pucker

    def _fill_na_samples(
        self, be, pose, cache, host, c_types, pucker, active, steps, counts, n_rots
    ):
        dev = pose.device
        inputs = [
            torch.as_tensor(c_types, dtype=torch.int64, device=dev),
            cache["base"],
            torch.as_tensor(pucker, dtype=torch.int64, device=dev),
            cache["n_combos"],
            torch.as_tensor(active, dtype=torch.bool, device=dev),
            cache["chi_atom"],
            cache["proton"],
            self.params.well_chi_syn,
            self.params.chi_means,
            self.params.sdev_chi,
            torch.as_tensor(steps, dtype=torch.float32, device=dev),
        ]
        return _NaChiSampleValues.apply(
            *inputs,
            torch.as_tensor(counts, device=dev),
            n_rots,
            (self.sample_syn, N_BASE_PER_POLYMER, MAX_SYN_WELL, SYN_MEAN),
        )


# ---------------------------------------------------------------------------
# Conjugated groups & ConjugatedChiSampler
# ---------------------------------------------------------------------------

_KINEMATICS_BATCH_ATOMS = 4096


def _group_sampling_topology_impl(group, pose_stack, fixed_owners=()):
    return group_sampling_topology(
        group,
        pose_stack.packed_block_types.active_block_types,
        pose_stack.block_type_ind[group.pose, list(group.blocks)].tolist(),
        fixed_owners,
    )


def _group_sampling_topology(group, pose_stack, fixed_owners=()):
    return cached_group_sampling_topology(
        pose_stack.packed_block_types,
        group,
        pose_stack.block_type_ind[group.pose, list(group.blocks)].tolist(),
        fixed_owners,
        build_topology=lambda: _group_sampling_topology_impl(
            group, pose_stack, fixed_owners
        ),
    )


def _group_sampled_chi(
    group,
    pose_stack,
    expanded_limit,
    limit,
    library_size=1,
    reserve_current=False,
    topology=None,
    exclude_axes=(),
    include_anchor=False,
    sampled_members=None,
):
    return sampled_group_chi(
        group,
        topology or _group_sampling_topology(group, pose_stack),
        expanded_limit,
        limit,
        library_size,
        reserve_current,
        exclude_axes,
        include_anchor,
        sampled_members,
    )


def _add_conjugated_group_sampler(task, pose_stack, sampler=None, exclude=()):
    return register_conjugated_group_sampler(
        task,
        _find_conjugated_groups(pose_stack),
        (pose_stack.n_poses, pose_stack.max_n_blocks),
        sampler=sampler,
        exclude=exclude,
        make_sampler=lambda library: ConjugatedChiSampler(library_sampler=library),
        mask_to_device=lambda arr: torch.tensor(
            arr, dtype=torch.bool, device=pose_stack.device
        ),
        is_passthrough_sampler=lambda other: isinstance(
            other, (FallbackSampler, IncludeCurrentSampler)
        ),
    )


def add_conjugated_group_sampler(
    task: PackerTask,
    *,
    sampler: Optional[SidechainSampler] = None,
    exclude: Sequence[SidechainSampler] = (),
) -> Optional[ConjugatedSCSampler]:
    """Register conjugated-group rotamer sampling on ``task`` for its ``pose_stack``."""
    return _add_conjugated_group_sampler(
        task, task.pose_stack, sampler=sampler, exclude=exclude
    )


def _collapse_group_rotamers(pose_stack, rotamer_set, groups):
    result = collapse_rotamer_layout(rotamer_set, groups)
    if result is None:
        return None
    collapse, group, conformer = result
    dev = rotamer_set.coords.device
    return (
        attr.evolve(
            collapse,
            rot_map=torch.as_tensor(collapse.rot_map, device=dev),
            **{
                "compact_"
                + key: torch.as_tensor(getattr(collapse, "compact_" + key), device=dev)
                for key in _ROTAMER_LAYOUT_FIELDS
            },
        ),
        torch.as_tensor(group, device=dev),
        torch.as_tensor(conformer, device=dev),
    )


def _collapse_group_energies(energies, collapse, group_of_rot, conformer_of_rot):
    energies = energies.coalesce()
    idx, vals = energies.indices(), energies.values()
    r1, r2 = idx[1].to(torch.int64), idx[2].to(torch.int64)
    g1, g2 = group_of_rot[r1], group_of_rot[r2]
    keep = ~((g1 >= 0) & (g1 == g2) & (conformer_of_rot[r1] != conformer_of_rot[r2]))
    n1, n2 = collapse.rot_map[r1[keep]], collapse.rot_map[r2[keep]]
    swap = (
        collapse.compact_block_ind_for_rot[n1] > collapse.compact_block_ind_for_rot[n2]
    )
    n_c = collapse.compact_to_orig.shape[0]
    new_idx = torch.stack(
        [idx[0][keep], torch.where(swap, n2, n1), torch.where(swap, n1, n2)]
    )
    return torch.sparse_coo_tensor(
        new_idx, vals[keep], size=(energies.shape[0], n_c, n_c), device=vals.device
    ).coalesce()


def _repeated_kinforest(rot_kf, count, device):
    return torch.tensor(
        repeat_local_kinforest(rot_kf, count), dtype=torch.int32, device=device
    )


def _fold_group_conformers(rot_kf, dofs):
    from tmol.kinematics.compiled._compiled_ops import _forward_only_op

    count, n_atoms = dofs.shape[0], dofs.shape[1] - 1
    if count == 0:
        return dofs.new_empty((0, n_atoms, 3))
    chunk = max(1, _KINEMATICS_BATCH_ATOMS // n_atoms)
    if count > chunk:
        return torch.cat(
            [
                _fold_group_conformers(rot_kf, dofs[s : s + chunk])
                for s in range(0, count, chunk)
            ]
        )
    nodes, scans, gens = repeat_local_scan_plan(rot_kf, count)
    coords = _forward_only_op(
        torch.cat([dofs[0, :1], dofs[:, 1:].reshape(-1, 9)]),
        torch.tensor(nodes, dtype=torch.int32, device=dofs.device),
        torch.tensor(scans, dtype=torch.int32, device=dofs.device),
        torch.tensor(gens, dtype=torch.int32, device="cpu"),
        _repeated_kinforest(rot_kf, count, dofs.device),
    )
    return coords[1:].reshape(count, n_atoms, 3)[
        :, torch.tensor(numpy.argsort(rot_kf.id), device=dofs.device)
    ]


def _measure_member_dofs(rot_kf, coords):
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    count, n_atoms = coords.shape[:2]
    if count == 0:
        return coords.new_empty((0, n_atoms, 9))
    chunk = max(1, _KINEMATICS_BATCH_ATOMS // n_atoms)
    if count > chunk:
        return torch.cat(
            [
                _measure_member_dofs(rot_kf, coords[s : s + chunk])
                for s in range(0, count, chunk)
            ]
        )
    stack = _repeated_kinforest(rot_kf, count, coords.device)
    atom_order = torch.tensor(rot_kf.id, dtype=torch.int64, device=coords.device)
    ordered = torch.cat(
        [coords.new_zeros((1, 3)), coords[:, atom_order].reshape(-1, 3)]
    )
    return _inverse_kin(
        ordered, stack[:, 2], stack[:, 3], stack[:, 4], stack[:, 5], stack[:, 1]
    )[1:].reshape(count, n_atoms, 9)


@attr.s(auto_attribs=True)
class ConjugatedChiSampler(ConjugatedChiSamplerBase):
    """Jointly sample covalently conjugated side-chain groups."""

    def _find_groups(self, pose: PoseStack):
        return _find_conjugated_groups(pose)

    def _group_topology(self, pose: PoseStack, group, block_types, fixed_owners):
        return _group_sampling_topology(group, pose, fixed_owners)

    def _group_kinforest(self, pose_stack: PoseStack, group):
        pbt = pose_stack.packed_block_types
        key = (
            tuple(pose_stack.block_type_ind[group.pose, list(group.blocks)].tolist()),
            group.links,
        )
        cache = getattr(pbt, "conjugated_kinforest_cache", None)
        if cache is None:
            cache = pbt.conjugated_kinforest_cache = OrderedDict()
        if key not in cache:
            topo = _group_sampling_topology(group, pose_stack)
            cache[key] = _construct_block_group_kinforest(
                topo.block_types,
                group.links,
                anchor=0,
                kinforest_data=(topo.kinforest, topo.offsets),
            )
            if len(cache) > 32:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def group_coords(self, pose_stack: PoseStack, group, columns, conformers):
        from tmol.kinematics.compiled._compiled_ops import _inverse_kin

        rot_kf, offsets = self._group_kinforest(pose_stack, group)
        dev, pbt = pose_stack.device, pose_stack.packed_block_types

        def _t(x):
            return torch.tensor(numpy.asarray(x, dtype=numpy.int32), device=dev)

        kinforest = KinForest(
            id=_t(numpy.concatenate([[-1], rot_kf.id])),
            doftype=_t(numpy.concatenate([[0], rot_kf.doftype])),
            parent=_t(numpy.concatenate([[0], rot_kf.parent + 1])),
            frame_x=_t(numpy.concatenate([[0], rot_kf.frame_x + 1])),
            frame_y=_t(numpy.concatenate([[0], rot_kf.frame_y + 1])),
            frame_z=_t(numpy.concatenate([[0], rot_kf.frame_z + 1])),
        )
        group_coords = torch.cat(
            [
                pose_stack.coords[
                    group.pose,
                    int(pose_stack.block_coord_offset[group.pose, b]) : int(
                        pose_stack.block_coord_offset[group.pose, b]
                    )
                    + int(pbt.n_atoms[int(pose_stack.block_type_ind[group.pose, b])]),
                ]
                for b in group.blocks
            ],
            dim=0,
        )
        kf_coords = torch.cat(
            [torch.zeros((1, 3), dtype=torch.float32, device=dev), group_coords]
        )[kinforest.id.to(torch.int64) + 1]
        kf_coords[0, :] = 0
        dofs = _inverse_kin(
            kf_coords,
            kinforest.parent,
            kinforest.frame_x,
            kinforest.frame_y,
            kinforest.frame_z,
            kinforest.doftype,
        )
        stacked = dofs.unsqueeze(0).repeat(conformers.shape[0], 1, 1)
        nodes = group_torsion_nodes(rot_kf, columns, int(offsets[-1]))
        if columns:
            current = torch.as_tensor(
                self._measure_group_angles(pose_stack, group, columns),
                dtype=torch.float32,
                device=dev,
            )
            node_t = torch.tensor(nodes, dtype=torch.int64, device=dev)
            stacked[:, node_t, 3] = dofs[node_t, 3] + (
                torch.tensor(conformers, dtype=torch.float32, device=dev) - current
            )
        return kinforest, stacked, offsets

    def create_samples_for_poses(self, pose_stack: PoseStack, task):
        dev = pose_stack.device
        _, _plans, groups, counts, mapping, plan, correlated = self._plan_group_samples(
            pose_stack, task
        )
        return (
            torch.tensor(counts, dtype=torch.int32, device=dev),
            torch.tensor(mapping, dtype=torch.int32, device=dev),
            dict(groups=groups, plan=plan, correlated_gbts=correlated),
        )

    def fill_dofs_for_samples(
        self,
        pose_stack,
        task,
        orig_kinforest,
        orig_dofs_kto,
        gbt_for_conformer,
        block_type_ind_for_conformer,
        n_dof_atoms_offset_for_conformer,
        conformer_built_by_sampler,
        conf_inds_for_sampler,
        sampler_n_rots_for_gbt,
        sampler_gbt_for_rotamer,
        sample_dict,
        conf_dofs_kto,
    ):
        pbt = pose_stack.packed_block_types
        conf_indices = conf_inds_for_sampler.cpu().numpy()
        dof_offsets = n_dof_atoms_offset_for_conformer.cpu().numpy()
        block_types = pose_stack.block_type_ind.cpu().numpy()
        if numpy.any((conf_indices < 0) | (conf_indices >= len(dof_offsets))):
            raise IndexError("conjugated rotamer maps to an invalid global conformer")
        destinations = dof_offsets[conf_indices] + 1
        for gi, (group, columns, conformers) in enumerate(sample_dict["groups"]):
            _, dofs, offsets = self.group_coords(pose_stack, group, columns, conformers)
            rot_kf, _ = self._group_kinforest(pose_stack, group)
            folded = _fold_group_conformers(rot_kf, dofs)
            for pgi, owner, _gbt, first in sample_dict["plan"]:
                if pgi != gi:
                    continue
                block = group.blocks[owner]
                bt = pbt.active_block_types[int(block_types[group.pose, block])]
                _construct_single_residue_kinforest(bt)
                lo, hi = int(offsets[owner]), int(offsets[owner + 1])
                member_dofs = _measure_member_dofs(
                    bt.rotamer_kinforest, folded[:, lo:hi]
                )
                starts = destinations[first : first + len(folded)]
                if len(starts) != len(folded) or numpy.any(
                    (starts < 1) | (starts + hi - lo > conf_dofs_kto.shape[0])
                ):
                    raise IndexError(
                        f"conjugated group block {block} maps outside the global dof rows"
                    )
                rows = torch.tensor(
                    starts[:, None] + numpy.arange(hi - lo),
                    dtype=torch.int64,
                    device=pose_stack.device,
                )
                conf_dofs_kto[rows] = member_dofs
