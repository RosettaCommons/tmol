"""Consolidated PyTorch conformer samplers, kinforest, fingerprint, and group helpers."""

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol.kinematics._kinematics import KinForest
from tmol_core.pose.builder import _find_conjugated_groups
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.runtime import get_runtime, to_numpy
from tmol.score._annotation_cache import (
    AnnotationKey,
    _get_or_store_annotation,
)
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.na_torsion._params import NaTorsionParams
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device, _dev_tensor, _numpy_from_tensors
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.kinematics.scan_ordering import (
    repeat_local_kinforest,
    repeat_local_scan_plan,
)
from tmol_core.pack.chi import DEFAULT_CHI_SAMPLE_LIMIT
from tmol_core.pack.conjugated import (
    cached_group_sampling_topology,
    group_torsion_nodes,
    register_conjugated_group_sampler,
    resolve_group_atom,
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
    annotate_residue_type_with_sampler_fingerprints as _annotate_residue_type_with_sampler_fingerprints,  # noqa: E501
    create_mainchain_fingerprint,
    create_non_sidechain_fingerprint,
    prepare_pbt_atom_copy_plan,
)
from tmol_core.pack.kinematics import (
    annotate_residue_rotamer_kinematics,
    prepare_block_group_rotamer_kinematics,
    prepare_pbt_rotamer_kinematics,
)
from tmol_core.pack.opth import opth_sampling_proton
from tmol_core.pack.samplers import (  # noqa: F401
    ChiSampler,
    ConjugatedChiSamplerBase,
    ConjugatedSCSampler,
    FallbackSampler,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    NaChiSamplerBase,
    OptHSamplerBase,
    SidechainSampler,
    _check_task_sample_budget,
    _sampler_for_task,
)
from tmol_core.pack.sampling_request import (
    backbone_dihedral_indices,
    build_dunbrack_request,
)
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.pack.task import PackerTask, SetPackerTask

# ---------------------------------------------------------------------------
# Residue kinforest, BFS sidechain, mainchain fingerprints & DOF copy helpers
# ---------------------------------------------------------------------------


@_validate_args
def _bfs_sidechain_atoms(restype: RefinedResidueType, sc_roots: list[int]):
    return sidechain_region(restype, sc_roots)[1]


@_validate_args
def _construct_single_residue_kinforest(restype: RefinedResidueType):
    annotate_residue_rotamer_kinematics(
        restype, get_runtime("torch").inverse_kinematics_cpu
    )


def _construct_block_group_kinforest(
    block_types, links, anchor: int = 0, kinforest_data=None
):
    return prepare_block_group_rotamer_kinematics(
        block_types,
        links,
        inverse_kinematics=get_runtime("torch").inverse_kinematics_cpu,
        anchor=anchor,
        kinforest_data=kinforest_data,
    )


@_validate_args
def _coalesce_single_residue_kinforests(pbt: PackedBlockTypes):
    prepare_pbt_rotamer_kinematics(pbt)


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
    return prepare_pbt_atom_copy_plan(pbt)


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
            self._sampling_metadata = DunbrackSamplingMetadata(
                resolver.all_table_indices["dun_table_name"].to_dict(),
                resolver.block_parameters[1]["nchi_for_table_set"].tolist(),
                resolver.sampling_db.n_rotamers_for_tableset.cpu().tolist(),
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

    @property
    def metadata(self) -> DunbrackSamplingMetadata:
        """Host library names and sampling counts for the active resolver."""
        self._annotation_key()
        return self._sampling_metadata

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

    def annotate_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> DunSamplerPBTCache:
        pbt = packed_block_types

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
        return self.metadata.defines_rotamers(residue_type)

    def defines_rotamers_for_block_types(
        self, pbt: PackedBlockTypes, block_type_inds: Tensor[torch.int64]
    ) -> Tensor[torch.bool]:
        self.annotate_packed_block_types(pbt)
        return pbt.dun_sampler_cache.defines_rotamers_for_block_types[block_type_inds]

    def first_sc_atoms_for_residue_type(
        self, residue_type: RefinedResidueType
    ) -> tuple[str, ...]:
        return self.metadata.sidechain_roots(residue_type)

    def sample_chi_for_poses(
        self, pose_stack: PoseStack, task: SetPackerTask
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        configured, task = _sampler_for_task(self, task)
        if configured is not self:
            return configured.sample_chi_for_poses(pose_stack, task)
        _check_same_device(("sampler", self.device), ("pose_stack", pose_stack.coords))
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
            pbt.atom_downstream_of_conn,
            to_numpy_many=_numpy_from_tensors,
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
            dtype = pose_stack.coords.dtype if v.dtype.kind == "f" else None
            return _dev_tensor(
                v, self.device, dtype, non_blocking=self.device.type == "cuda"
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
            to_numpy(pose_stack.block_type_ind),
            to_numpy(pose_stack.block_coord_offset),
            to_numpy(pose_stack.inter_residue_connections),
            to_numpy(pbt.atom_downstream_of_conn),
            pose_stack.max_n_pose_atoms,
        )
        return torch.tensor(indices[:, :, bb_dihedral_ind], device=self.device)

    def _sampling_database_for_dtype(self, dtype):
        resolver = self.dun_param_resolver
        tables = resolver.sampling_db
        if dtype == tables.rotameric_prob_tables.dtype:
            return tables
        return _sampling_precision_cache.get_or_create(
            resolver,
            dtype,
            lambda: attr.evolve(
                tables,
                **{
                    k: v.to(dtype=dtype)
                    for k, v in attr.asdict(tables, recurse=False).items()
                    if v.is_floating_point()
                },
            ),
        )

    def launch_rotamer_building(
        self,
        coords: torch.Tensor,
        ndihe_for_res: torch.Tensor,
        dihedral_offset_for_res: torch.Tensor,
        dihedral_atom_inds: torch.Tensor,
        bubl_and_rottable_set_for_buildable_restype: torch.Tensor,
        chi_expansion_for_buildable_restype: torch.Tensor,
        non_dunbrack_expansion_for_buildable_restype: torch.Tensor,
        non_dunbrack_expansion_counts_for_buildable_restype: torch.Tensor,
        prob_cumsum_limit_for_buildable_restype: torch.Tensor,
        nchi_for_buildable_restype: torch.Tensor,
        max_samples_per_restype: int = 0,
    ) -> list[torch.Tensor]:
        from .dunbrack._compiled import _dun_sample_chi

        db = self._sampling_database_for_dtype(coords.dtype)
        return _dun_sample_chi(
            coords,
            *(getattr(db, n) for n in DUNBRACK_SAMPLING_TABLE_ARGUMENTS),
            ndihe_for_res,
            dihedral_offset_for_res,
            dihedral_atom_inds,
            bubl_and_rottable_set_for_buildable_restype,
            chi_expansion_for_buildable_restype,
            non_dunbrack_expansion_for_buildable_restype,
            non_dunbrack_expansion_counts_for_buildable_restype,
            prob_cumsum_limit_for_buildable_restype,
            nchi_for_buildable_restype,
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
    """Build a Dunbrack side-chain sampler using the pose's database and device."""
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


@attr.s(auto_attribs=True, frozen=True)
class OptHSampler(OptHSamplerBase):
    """Build rotamers by sampling proton chi angles and optional NHQ flips."""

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
        owners = to_numpy(gbt_for_rotamer)
        atoms, sources = opth_sampling_proton(
            to_numpy(task.cons_bt_block_type)[owners],
            numpy.arange(len(owners)) - to_numpy(rot_offset_for_gbt)[owners],
            SimpleNamespace(
                has_proton_chi=to_numpy(c.has_proton_chi),
                chi_defining_atom=to_numpy(c.chi_defining_atom),
                n_samples_per_chi=to_numpy(c.n_samples_per_chi),
                expanded_samples=c.expanded_samples,
            ),
            chi_for_rotamers.shape[1],
        )
        atoms = torch.as_tensor(atoms, device=pose_stack.device)
        sources = torch.as_tensor(sources, device=pose_stack.device)
        active = atoms >= 0
        chi_defining_atom_for_rotamer[active] = atoms[active]
        chi_for_rotamers[active] = c.expanded_samples.flatten()[sources[active]]

    def fill_dofs_for_samples(
        self,
        pose_stack: PoseStack,
        task: SetPackerTask,
        orig_kinforest: Any,
        orig_dofs_kto: Tensor[torch.float32][:, 9],
        gbt_for_conformer: Tensor[torch.int64][:],
        block_type_ind_for_conformer: Tensor[torch.int64][:],
        n_dof_atoms_offset_for_conformer: Tensor[torch.int64][:],
        conformer_built_by_sampler: Tensor[torch.bool][:],
        conf_inds_for_sampler: Tensor[torch.int64][:],
        sampler_n_rots_for_gbt: Tensor[torch.int32][:],
        sampler_gbt_for_rotamer: Tensor[torch.int32][:],
        sample_dict: dict[str, Any],
        conf_dofs_kto: Tensor[torch.float32][:, 9],
    ) -> None:
        if sampler_gbt_for_rotamer.shape[0] != 0:
            _opth_fill_dofs(
                pose_stack,
                task,
                gbt_for_conformer,
                block_type_ind_for_conformer,
                n_dof_atoms_offset_for_conformer,
                conf_inds_for_sampler,
                orig_dofs_kto,
                sample_dict["chi_defining_atom_for_rotamer"],
                sample_dict["chi_for_rotamers"],
                conf_dofs_kto,
                self.flip_NHQ,
            )


@attr.s(auto_attribs=True, frozen=True)
class NaChiRotamerSampler(NaChiSamplerBase):
    """Glycosidic and proton chi rotamers for DNA and RNA."""

    params: NaTorsionParams
    element_for_atom_type: dict
    device: torch.device | None = attr.ib(default=None, kw_only=True)

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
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
        """Build a nucleic-acid chi sampler from the chemical and scoring tables.

        ``chi_sample_level=0`` samples the well centers. Levels 1–4 add
        offsets from the centers. Set ``sample_syn=False`` to skip syn states.
        """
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


# ---------------------------------------------------------------------------
# Conjugated groups & ConjugatedChiSampler
# ---------------------------------------------------------------------------

_KINEMATICS_BATCH_ATOMS = 4096
_CONJUGATED_DEVICE_KINFOREST_CACHE = WeakIdentityLRU(capacity=64)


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


def _chunked_kinematics(tensor, n_atoms, out_tail, fn):
    count = tensor.shape[0]
    if count == 0:
        return tensor.new_empty((0, *out_tail))
    chunk = max(1, _KINEMATICS_BATCH_ATOMS // n_atoms)
    if count > chunk:
        return torch.cat([fn(tensor[s : s + chunk]) for s in range(0, count, chunk)])
    return fn(tensor)


def _fold_group_conformers(rot_kf, dofs):
    from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op

    n_atoms = dofs.shape[1] - 1

    def _run(batch):
        count = batch.shape[0]
        nodes, scans, gens = repeat_local_scan_plan(rot_kf, count)
        coords = _forward_with_ht_op(
            torch.cat([batch[0, :1], batch[:, 1:].reshape(-1, 9)]),
            torch.tensor(nodes, dtype=torch.int32, device=batch.device),
            torch.tensor(scans, dtype=torch.int32, device=batch.device),
            torch.tensor(gens, dtype=torch.int32, device="cpu"),
            _repeated_kinforest(rot_kf, count, batch.device),
        )[0]
        return coords[1:].reshape(count, n_atoms, 3)[
            :, torch.tensor(numpy.argsort(rot_kf.id), device=batch.device)
        ]

    return _chunked_kinematics(dofs, n_atoms, (n_atoms, 3), _run)


def _measure_member_dofs(rot_kf, coords):
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    n_atoms = coords.shape[1]

    def _run(batch):
        count = batch.shape[0]
        stack = _repeated_kinforest(rot_kf, count, batch.device)
        atom_order = torch.tensor(rot_kf.id, dtype=torch.int64, device=batch.device)
        ordered = torch.cat(
            [batch.new_zeros((1, 3)), batch[:, atom_order].reshape(-1, 3)]
        )
        return _inverse_kin(
            ordered, stack[:, 2], stack[:, 3], stack[:, 4], stack[:, 5], stack[:, 1]
        )[1:].reshape(count, n_atoms, 9)

    return _chunked_kinematics(coords, n_atoms, (n_atoms, 9), _run)


@attr.s(auto_attribs=True)
class ConjugatedChiSampler(ConjugatedChiSamplerBase):
    """Jointly sample covalently conjugated side-chain groups."""

    def _group_kinforest(self, pose_stack: PoseStack, group, *, block_type_tuple=None):
        pbt = pose_stack.packed_block_types
        if block_type_tuple is None:
            block_type_tuple = tuple(
                pose_stack.block_type_ind[group.pose, list(group.blocks)].tolist()
            )
        key = (block_type_tuple, group.links)
        cache = getattr(pbt, "conjugated_kinforest_cache", None)
        if cache is None:
            cache = pbt.conjugated_kinforest_cache = OrderedDict()
        if key not in cache:
            topo = cached_group_sampling_topology(pbt, group, key[0])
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

    @staticmethod
    def _group_device_kinforest(pbt, key, rot_kf, dev):
        def build():
            with torch.inference_mode(False), torch.no_grad():
                packed = numpy.stack(
                    [
                        numpy.concatenate([[-1], rot_kf.id]),
                        numpy.concatenate([[0], rot_kf.doftype]),
                        numpy.concatenate([[0], rot_kf.parent + 1]),
                        numpy.concatenate([[0], rot_kf.frame_x + 1]),
                        numpy.concatenate([[0], rot_kf.frame_y + 1]),
                        numpy.concatenate([[0], rot_kf.frame_z + 1]),
                    ],
                    axis=0,
                ).astype(numpy.int32, copy=False)
                fields = torch.from_numpy(packed).to(dev, non_blocking=True).unbind(0)
                kinforest = KinForest(
                    id=fields[0],
                    doftype=fields[1],
                    parent=fields[2],
                    frame_x=fields[3],
                    frame_y=fields[4],
                    frame_z=fields[5],
                )
                return (kinforest, kinforest.id.to(torch.int64) + 1)

        entry = _CONJUGATED_DEVICE_KINFOREST_CACHE.get_or_create_many(
            (pbt, rot_kf.id), (key, dev), build
        )
        if dev.type == "cuda":
            stream = torch.cuda.current_stream(dev)
            kinforest, id_plus1 = entry
            for field in (
                kinforest.id,
                kinforest.doftype,
                kinforest.parent,
                kinforest.frame_x,
                kinforest.frame_y,
                kinforest.frame_z,
                id_plus1,
            ):
                field.record_stream(stream)
        return entry

    @staticmethod
    def _gather_group_coords(pose_stack: PoseStack, group, offsets):
        dev = pose_stack.device
        total_atoms = int(offsets[-1])
        if total_atoms == 0:
            return pose_stack.coords.new_empty((0, 3))
        blocks_t = torch.tensor(group.blocks, dtype=torch.int64, device=dev)
        block_starts = pose_stack.block_coord_offset[group.pose, blocks_t].to(
            torch.int64
        )
        block_sizes = torch.tensor(numpy.diff(offsets), dtype=torch.int64, device=dev)
        atom_block = torch.repeat_interleave(
            torch.arange(len(group.blocks), dtype=torch.int64, device=dev),
            block_sizes,
            output_size=total_atoms,
        )
        offsets_dev = torch.tensor(offsets[:-1], dtype=torch.int64, device=dev)
        local = (
            torch.arange(total_atoms, dtype=torch.int64, device=dev)
            - offsets_dev[atom_block]
        )
        return pose_stack.coords[group.pose, block_starts[atom_block] + local]

    def _measure_group_angles_device(
        self, pose_stack: PoseStack, group, columns, group_coords, block_type_tuple
    ):
        from tmol.numeric import coord_dihedrals

        with torch.no_grad():
            dev, pbt = pose_stack.device, pose_stack.packed_block_types
            topo = cached_group_sampling_topology(pbt, group, block_type_tuple)
            quads = []
            all_internal = True
            for owner, name, _b, _c in columns:
                uaids = topo.block_types[owner].torsion_to_uaids[name]
                atoms = [
                    resolve_group_atom(
                        u, owner, topo.block_types, topo.offsets, topo.partners
                    )
                    for u in uaids
                ]
                if any(a < 0 for a in atoms):
                    all_internal = False
                    break
                quads.append(atoms)
            if not all_internal:
                return torch.as_tensor(
                    self._measure_group_angles(pose_stack, group, columns),
                    dtype=torch.float32,
                    device=dev,
                )
            idx = torch.tensor(quads, dtype=torch.int64, device=dev)
            return coord_dihedrals(
                *(group_coords[idx[:, k]].to(torch.float64) for k in range(4)),
                output_dtype=pose_stack.coords.dtype,
            ).to(torch.float32)

    def _group_coords_with_kinforest(
        self, pose_stack: PoseStack, group, columns, conformers, block_type_tuple=None
    ):
        dev, pbt = pose_stack.device, pose_stack.packed_block_types
        if block_type_tuple is None:
            block_type_tuple = tuple(
                pose_stack.block_type_ind[group.pose, list(group.blocks)].tolist()
            )
        rot_kf, offsets = self._group_kinforest(
            pose_stack, group, block_type_tuple=block_type_tuple
        )
        key = (block_type_tuple, group.links)
        kinforest, id_plus1 = self._group_device_kinforest(pbt, key, rot_kf, dev)
        with torch.no_grad():
            group_coords = self._gather_group_coords(pose_stack, group, offsets)
            kf_coords = torch.cat(
                [group_coords.new_zeros((1, 3)), group_coords], dim=0
            )[id_plus1]
            kf_coords[0, :] = 0
            dofs = kinforest.inverse(kf_coords)
            stacked = dofs.unsqueeze(0).repeat(conformers.shape[0], 1, 1)
            nodes = group_torsion_nodes(rot_kf, columns, int(offsets[-1]))
            if columns:
                current = self._measure_group_angles_device(
                    pose_stack, group, columns, group_coords, block_type_tuple
                )
                node_t = torch.tensor(nodes, dtype=torch.int64, device=dev)
                stacked[:, node_t, 3] = dofs[node_t, 3] + (
                    torch.as_tensor(conformers, dtype=torch.float32, device=dev)
                    - current
                )
        return kinforest, stacked, offsets, rot_kf

    def group_coords(self, pose_stack: PoseStack, group, columns, conformers):
        kinforest, stacked, offsets, _ = self._group_coords_with_kinforest(
            pose_stack, group, columns, conformers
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
        groups = sample_dict["groups"]
        if not groups and conf_inds_for_sampler.numel() == 0:
            return
        pbt = pose_stack.packed_block_types
        dev = pose_stack.device
        conf_indices = conf_inds_for_sampler.to(torch.int64)
        n_total_confs = int(n_dof_atoms_offset_for_conformer.shape[0])
        if conf_indices.numel() > 0:
            if n_total_confs == 0:
                raise IndexError(
                    "conjugated rotamer maps to an invalid global conformer"
                )
            bad_conf = (conf_indices < 0) | (conf_indices >= n_total_confs)
            safe_conf = conf_indices.clamp(0, n_total_confs - 1)
            destinations = (
                n_dof_atoms_offset_for_conformer[safe_conf].to(torch.int64) + 1
            )
        else:
            bad_conf = torch.zeros((), dtype=torch.bool, device=dev)
            destinations = conf_indices.new_empty((0,))

        # Transfer only the block types belonging to conjugated groups (one small sync).
        group_pairs = [
            (group.pose, block) for group, _, _ in groups for block in group.blocks
        ]
        if group_pairs:
            p_idx = torch.tensor(
                [p for p, _ in group_pairs], dtype=torch.int64, device=dev
            )
            b_idx = torch.tensor(
                [b for _, b in group_pairs], dtype=torch.int64, device=dev
            )
            bt_flat = pose_stack.block_type_ind[p_idx, b_idx].tolist()
            group_bt_tuples = []
            cursor = 0
            for group, _, _ in groups:
                n_blocks = len(group.blocks)
                group_bt_tuples.append(tuple(bt_flat[cursor : cursor + n_blocks]))
                cursor += n_blocks
        else:
            group_bt_tuples = []

        # Precompute group offsets and validate all destination bounds in one sync.
        group_offsets = [
            self._group_kinforest(pose_stack, group, block_type_tuple=bt_tuple)[1]
            for (group, _, _), bt_tuple in zip(groups, group_bt_tuples)
        ]
        plan = sample_dict["plan"]
        n_dof_rows = int(conf_dofs_kto.shape[0])
        bad_flags = [bad_conf.any()]
        plan_slices = []
        for pgi, owner, _gbt, first in plan:
            group, _, conformers = groups[pgi]
            n_conf = len(conformers)
            lo = int(group_offsets[pgi][owner])
            hi = int(group_offsets[pgi][owner + 1])
            starts = destinations[first : first + n_conf]
            if starts.shape[0] != n_conf:
                raise IndexError(
                    f"conjugated group block {group.blocks[owner]} maps outside the global dof rows"
                )
            bad_flags.append(((starts < 1) | (starts + (hi - lo) > n_dof_rows)).any())
            plan_slices.append((pgi, owner, lo, hi, starts))
        if torch.stack(bad_flags).any().item():
            if bad_conf.any().item():
                raise IndexError(
                    "conjugated rotamer maps to an invalid global conformer"
                )
            for pgi, owner, lo, hi, starts in plan_slices:
                if ((starts < 1) | (starts + (hi - lo) > n_dof_rows)).any().item():
                    block = groups[pgi][0].blocks[owner]
                    raise IndexError(
                        f"conjugated group block {block} maps outside the global dof rows"
                    )

        by_group = [[] for _ in range(len(groups))]
        for pgi, owner, lo, hi, starts in plan_slices:
            by_group[pgi].append((owner, lo, hi, starts))

        use_fast_group_coords = type(
            self
        ).group_coords is ConjugatedChiSampler.group_coords and "group_coords" not in getattr(
            self, "__dict__", ()
        )
        for gi, ((group, columns, conformers), bt_tuple) in enumerate(
            zip(groups, group_bt_tuples)
        ):
            if use_fast_group_coords:
                _, dofs, _, rot_kf = self._group_coords_with_kinforest(
                    pose_stack, group, columns, conformers, block_type_tuple=bt_tuple
                )
            else:
                _, dofs, _ = self.group_coords(pose_stack, group, columns, conformers)
                rot_kf, _ = self._group_kinforest(
                    pose_stack, group, block_type_tuple=bt_tuple
                )
            folded = _fold_group_conformers(rot_kf, dofs)
            for owner, lo, hi, starts in by_group[gi]:
                bt = pbt.active_block_types[int(bt_tuple[owner])]
                _construct_single_residue_kinforest(bt)
                member_dofs = _measure_member_dofs(
                    bt.rotamer_kinforest, folded[:, lo:hi]
                )
                rows = starts[:, None] + torch.arange(
                    hi - lo, dtype=torch.int64, device=dev
                )
                conf_dofs_kto[rows] = member_dofs
