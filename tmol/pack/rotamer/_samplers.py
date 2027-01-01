"""Consolidated PyTorch conformer samplers, kinforest, fingerprint, and group helpers."""

from functools import partial
from types import SimpleNamespace
from typing import Any

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.kinematics._kinematics import KinForest
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score._annotation_cache import AnnotationKey, _get_or_store_annotation
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.na_torsion._params import NaTorsionParams
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._device import (
    _check_same_device,
    _dev_tensor,
    _numpy_from_tensors,
    resolve_device,
)
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.kinematics import scan_ordering as _so
from tmol_core.pack import (
    conjugated as _conj,
    correlation as _corr,
    dunbrack as _dun,
    kinematics as _kin,
    sampling_request as _sr,
)
from tmol_core.pack.chi import DEFAULT_CHI_SAMPLE_LIMIT
from tmol_core.pack.conjugated import cached_group_sampling_topology
from tmol_core.pack.dunbrack import (
    DunbrackSamplingMetadata,
    DunSamplerPBTCache,
    DunSamplerRTCache,
)
from tmol_core.pack.fingerprint import (  # noqa: F401
    annotate_residue_type_with_sampler_fingerprints as _annotate_residue_type_with_sampler_fingerprints,  # noqa: E501
    create_mainchain_fingerprint as _create_mainchain_fingerprint,
    create_non_sidechain_fingerprint as _create_non_sidechain_fingerprint,
    prepare_pbt_atom_copy_plan as _find_unique_fingerprints,
)
from tmol_core.pack.kinematics import (  # noqa: F401
    prepare_pbt_rotamer_kinematics as _coalesce_single_residue_kinforests,
)
from tmol_core.pack.opth import opth_sampling_proton
from tmol_core.pack.samplers import (  # noqa: F401
    ChiSampler,
    ConjugatedChiSamplerBase,
    FallbackSampler,
    IncludeCurrentSampler,
    NaChiSamplerBase,
    OptHSamplerBase,
    _check_task_sample_budget,
    _sampler_for_task,
)
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.builder import _find_conjugated_groups
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.runtime import get_runtime, to_numpy

_KINEMATICS_BATCH_ATOMS = 4096
_CONJUGATED_DEVICE_KINFOREST_CACHE = WeakIdentityLRU(capacity=64)
_sampling_precision_cache = WeakIdentityLRU(capacity=4)


def _t(x, dev, dt=None):
    return torch.tensor(x, dtype=dt, device=dev)


def _upload(v, dev, fdt):
    return _dev_tensor(
        v, dev, fdt if v.dtype.kind == "f" else None, non_blocking=dev.type == "cuda"
    )


def _bfs_sidechain_atoms(restype, sc_roots):
    return sidechain_region(restype, sc_roots)[1]


def _construct_single_residue_kinforest(restype):
    ik = get_runtime("torch").inverse_kinematics_cpu
    _kin.annotate_residue_rotamer_kinematics(restype, ik)


def _construct_block_group_kinforest(block_types, links, anchor=0, kinforest_data=None):
    ik = get_runtime("torch").inverse_kinematics_cpu
    kw = dict(inverse_kinematics=ik, anchor=anchor, kinforest_data=kinforest_data)
    return _kin.prepare_block_group_rotamer_kinematics(block_types, links, **kw)


def _mainchain_copy_setup(poses, task, sampler, gbt, bt, cinds, off):
    if (
        not cinds.numel()
        or not poses.packed_block_types.mc_fingerprints.atom_mapping.shape[1]
    ):
        return None
    from ._build_rotamers import mainchain_copy_metadata

    return mainchain_copy_metadata(poses, task, sampler, gbt, bt, cinds, off)


def _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(
    poses,
    task,
    sampler_name,
    gbt_for_rot,
    block_type_ind_for_rot,
    conf_inds_for_sampler,
    sampler_n_rots_for_gbt,
    sampler_gbt_for_rotamer,
    n_dof_atoms_offset_for_rot,
):
    setup = _mainchain_copy_setup(
        poses,
        task,
        sampler_name,
        gbt_for_rot,
        block_type_ind_for_rot,
        conf_inds_for_sampler,
        n_dof_atoms_offset_for_rot,
    )
    if setup is None:
        empty = conf_inds_for_sampler
        empty = empty[:0] if empty.numel() else empty
        return empty, empty
    from ._build_rotamers import mainchain_row_indices

    src, dst = mainchain_row_indices(*setup, poses.device)
    return dst, src


def _assign_sampled_chi(pbt, device, selection, atoms, chi, dofs):
    from . import _build_rotamers as b

    idx = b._kinforest_device_indices(pbt, device)
    corr = b._build_ring_chi_phi_c_corrections(pbt).to(dtype=chi.dtype)
    b.assign_chi_dofs(*selection, atoms, chi, idx, corr, dofs)


def _assign_chi_dofs_from_samples(
    pbt, bt, conf_inds, _n_rots, _gbt, offset, chi_atoms, chi, dofs
):
    assert chi_atoms.shape == chi.shape
    if chi_atoms.numel():
        _assign_sampled_chi(
            pbt, pbt.device, (bt, offset, conf_inds), chi_atoms, chi, dofs
        )


def _create_full_dof_inds_to_copy_from_orig_to_rotamers_for_include_current_sampler(
    poses, task, gbt, bt, conf_inds, _n_rots, _gbt, offset
):
    if not conf_inds.numel():
        return conf_inds, conf_inds
    from . import _build_rotamers as b, _conformer_compiled as cc

    sizes, src, dst = b.current_conformer_copy_segments(
        poses, task, gbt, bt, offset, conf_inds
    )
    p = b._packed_offsets(sizes)
    s, d = cc.conformer_row_indices(src, dst, p, int(p[-1]), 0).to(poses.device)
    return d, s


def _torch_pack_fill_dofs(kind, *args):
    from . import _build_rotamers as b

    if kind == "current":
        return b.copy_current_conformer_dofs(*args)
    if kind != "chi":
        raise ValueError(f"unknown fill_dofs kind: {kind!r}")
    sampler, poses, task, orig, gbt, bt, off, inds, _n, _g, samples, dofs = args
    if setup := _mainchain_copy_setup(poses, task, id(sampler), gbt, bt, inds, off):
        b.copy_mainchain_dofs(*setup[0], orig, dofs, setup[1])
    if (chi := samples["chi_for_rotamers"]).shape[0]:
        atoms = samples["chi_defining_atom_for_rotamer"]
        _assign_chi_dofs_from_samples(
            poses.packed_block_types, bt, inds, _n, _g, off, atoms, chi, dofs
        )


@attr.s(auto_attribs=True, eq=False)
class DunbrackChiSampler(ChiSampler):
    """Sample amino-acid side-chain conformers from Dunbrack libraries."""

    dun_param_resolver: DunbrackParamResolver
    chi_sample_expanded_limit: int = attr.ib(
        default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True
    )
    chi_sample_limit: int = attr.ib(default=DEFAULT_CHI_SAMPLE_LIMIT, kw_only=True)
    device = property(lambda self: self.dun_param_resolver.device)

    def _limits(self):
        return (self.chi_sample_expanded_limit, self.chi_sample_limit)

    def __eq__(self, other):
        if not isinstance(other, DunbrackChiSampler):
            return NotImplemented
        same_r = self.dun_param_resolver is other.dun_param_resolver
        return same_r and self._limits() == other._limits()

    def __hash__(self):
        return hash((id(self.dun_param_resolver), *self._limits()))

    def __attrs_post_init__(self):
        self._annotation_key()

    def _annotation_key(self):
        r = self.dun_param_resolver
        if getattr(self, "_annotation_resolver", None) is not r:
            if not r.all_table_indices.index.is_unique:
                raise ValueError("Dunbrack residue-to-library names must be unique")
            self._sampling_metadata = DunbrackSamplingMetadata(
                r.all_table_indices["dun_table_name"].to_dict(),
                r.block_parameters[1]["nchi_for_table_set"].tolist(),
                r.sampling_db.n_rotamers_for_tableset.cpu().tolist(),
            )
            self._annotation_resolver, self._annotation_settings = r, None
        if self._annotation_settings != (settings := self._limits()):
            self._sampler_key = AnnotationKey.from_sources(r, settings=settings)
            self._annotation_settings = settings
        return self._sampler_key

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
        key, (el, lim) = self._annotation_key(), self._limits()
        build = partial(
            _dun.prepare_dunbrack_sampler_residue,
            restype,
            self._sampling_metadata,
            expanded_limit=el,
            limit=lim,
            prepare_kinematics=_construct_single_residue_kinforest,
        )
        return _get_or_store_annotation(
            restype, "_dun_sampler_annotation", key, build, attr="dun_sampler_cache"
        )

    def annotate_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> DunSamplerPBTCache:
        pbt = packed_block_types

        def build():
            bts = pbt.active_block_types
            for rt in bts:
                self.annotate_residue_type(rt)
            host = _dun.pack_dunbrack_sampler_metadata(
                bts,
                [rt.dun_sampler_cache for rt in bts],
                [self.defines_rotamers_for_residue_type(rt) for rt in bts],
            )
            raw = attr.asdict(host, recurse=False).items()
            pbt.dun_sampler_cache = attr.evolve(
                host, **{n: _t(v, pbt.device) for n, v in raw if n != "frozen_chi"}
            )
            pbt._dun_sampler_host_metadata = host
            return pbt.dun_sampler_cache

        flds = ("dun_sampler_cache", "_dun_sampler_host_metadata")
        return _get_or_store_annotation(
            pbt, "_dun_sampler_annotation", self._annotation_key(), build, fields=flds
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
        cfg, task = _sampler_for_task(self, task)
        if cfg is not self:
            return cfg.sample_chi_for_poses(pose_stack, task)
        _check_same_device(("sampler", self.device), ("pose_stack", pose_stack.coords))
        ps, pbt, dev = pose_stack, pose_stack.packed_block_types, self.device
        dt = ps.coords.dtype
        self.annotate_packed_block_types(pbt)
        from tmol_core.pose.query import _measure_torsion_indices

        req = _sr.build_dunbrack_request(
            ps,
            task,
            pbt._dun_sampler_host_metadata,
            task.conformer_sampler_index[id(self)],
            pbt.atom_downstream_of_conn,
            to_numpy_many=_numpy_from_tensors,
            real_dtype=numpy.float64 if dt == torch.float64 else numpy.float32,
            measure_frozen=torch.no_grad()(
                lambda idx: _measure_torsion_indices(ps, idx, degrees=False)
            ),
        )
        if not req.has_allowed:
            z = torch.zeros((0, 4), dtype=torch.int32, device=dev)
            return z.new_zeros(req.n_gbt), z.new_zeros(0), z, z.to(dt)
        up = partial(_upload, dev=dev, fdt=dt)
        budget = max(getattr(task, "chi_sample_budget", None) or (0,))
        sampled = self.launch_rotamer_building(
            ps.coords.reshape(-1, 3),
            *map(up, req.kernel_args),
            max_samples_per_restype=budget,
        )
        bbt, bt_bbt = up(req.bbt_to_gbt), up(req.block_type_ind_for_bbt)
        return self.package_samples_for_output(
            pbt, task, req.n_gbt, bbt, bt_bbt, req.max_n_chi, sampled
        )

    def atom_indices_for_backbone_dihedral(
        self, pose_stack: PoseStack, bb_dihedral_ind: int
    ) -> torch.Tensor:
        pbt, ps = pose_stack.packed_block_types, pose_stack
        self.annotate_packed_block_types(pbt)
        src = (ps.block_type_ind, ps.block_coord_offset, ps.inter_residue_connections)
        idx = _sr.backbone_dihedral_indices(
            pbt._dun_sampler_host_metadata,
            *map(to_numpy, (*src, pbt.atom_downstream_of_conn)),
            ps.max_n_pose_atoms,
        )
        return _t(idx[:, :, bb_dihedral_ind], self.device)

    def _sampling_database_for_dtype(self, dtype):
        r = self.dun_param_resolver
        tbl = r.sampling_db
        if dtype == tbl.rotameric_prob_tables.dtype:
            return tbl

        def cast():
            items = attr.asdict(tbl, recurse=False).items()
            return attr.evolve(
                tbl, **{k: v.to(dtype) for k, v in items if v.is_floating_point()}
            )

        return _sampling_precision_cache.get_or_create(r, dtype, cast)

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
        tables = (getattr(db, n) for n in _dun.DUNBRACK_SAMPLING_TABLE_ARGUMENTS)
        return _dun_sample_chi(
            coords,
            *tables,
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
        n_rots[bbt_to_gbt], brt, chi = sampled_chi[0], sampled_chi[2], sampled_chi[3]
        pbt_cda = pbt.dun_sampler_cache.chi_defining_atom
        cda = n_rots.new_full((chi.shape[0], max_n_chi), -1)
        w = min(max_n_chi, pbt_cda.shape[1])
        if chi.shape[1] < w:
            chi = torch.nn.functional.pad(chi, (0, w - chi.shape[1]))
        cda[:, :w] = pbt_cda[block_type_ind_for_brt[brt.long()], :w]
        return n_rots, bbt_to_gbt[brt].to(torch.int32), cda, chi


def default_dunbrack_chi_sampler(
    *, device: torch.device | None = None
) -> DunbrackChiSampler:
    """Build a sampler from the default parameter database."""
    return create_dunbrack_sampler_from_database(
        ParameterDatabase.get_default(), device=device
    )


def create_dunbrack_sampler_from_database(
    param_db: ParameterDatabase, *, device: torch.device | None = None
) -> DunbrackChiSampler:
    """Build a Dunbrack side-chain sampler using the pose's database and device."""
    dev = resolve_device(device)
    return DunbrackChiSampler.from_database(
        DunbrackParamResolver.from_database(param_db.scoring.dun, dev)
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
        c, dev = pose_stack.packed_block_types.opth_sample_cache, pose_stack.device
        owners = to_numpy(gbt_for_rotamer)
        rtypes = to_numpy(task.cons_bt_block_type)[owners]
        loffs = numpy.arange(len(owners)) - to_numpy(rot_offset_for_gbt)[owners]
        cnp = SimpleNamespace(
            expanded_samples=c.expanded_samples,
            has_proton_chi=to_numpy(c.has_proton_chi),
            chi_defining_atom=to_numpy(c.chi_defining_atom),
            n_samples_per_chi=to_numpy(c.n_samples_per_chi),
        )
        atoms, src = (
            torch.as_tensor(a, device=dev)
            for a in opth_sampling_proton(rtypes, loffs, cnp, chi_for_rotamers.shape[1])
        )
        act = atoms >= 0
        chi_defining_atom_for_rotamer[act] = atoms[act]
        chi_for_rotamers[act] = c.expanded_samples.flatten()[src[act]]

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
        if not sampler_gbt_for_rotamer.shape[0]:
            return
        from ._build_rotamers import copy_current_conformer_dofs, reset_opth_dofs

        pbt, dofs = pose_stack.packed_block_types, conf_dofs_kto
        atoms = sample_dict["chi_defining_atom_for_rotamer"]
        vals = sample_dict["chi_for_rotamers"]
        sel = (
            block_type_ind_for_conformer,
            n_dof_atoms_offset_for_conformer,
            conf_inds_for_sampler,
        )
        copy_current_conformer_dofs(
            pose_stack, task, gbt_for_conformer, *sel, orig_dofs_kto, dofs
        )
        ideal = pbt.rotamer_kinforest.dofs_ideal
        reset_opth_dofs(*sel, atoms, pbt.opth_sample_cache, ideal, dofs, self.flip_NHQ)
        if atoms.numel():
            _assign_sampled_chi(pbt, dofs.device, sel, atoms, vals, dofs)


@attr.s(auto_attribs=True, frozen=True)
class NaChiRotamerSampler(NaChiSamplerBase):
    """Glycosidic and proton chi rotamers for DNA and RNA."""

    params: NaTorsionParams
    element_for_atom_type: dict
    device: torch.device | None = attr.ib(default=None, kw_only=True)

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        dev = _check_same_device(
            ("device", self.device), ("params", self.params.backbone_means)
        )
        object.__setattr__(self, "device", dev)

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
        dev = resolve_device(device)
        els = {a.name: a.element for a in param_db.chemical.atom_types}
        return cls(
            params=NaTorsionParams.from_database(param_db.scoring.na_torsion, dev),
            element_for_atom_type=els,
            chi_sample_level=chi_sample_level,
            sample_syn=sample_syn,
            device=dev,
        )


def _add_conjugated_group_sampler(task, pose_stack, sampler=None, exclude=()):
    dev, shape = pose_stack.device, (pose_stack.n_poses, pose_stack.max_n_blocks)
    pt = (FallbackSampler, IncludeCurrentSampler)
    return _conj.register_conjugated_group_sampler(
        task,
        _find_conjugated_groups(pose_stack),
        shape,
        sampler=sampler,
        exclude=exclude,
        make_sampler=lambda lib: ConjugatedChiSampler(library_sampler=lib),
        mask_to_device=lambda a: _t(a, dev, torch.bool),
        is_passthrough_sampler=lambda o: isinstance(o, pt),
    )


def _collapse_group_rotamers(pose_stack, rotamer_set, groups):
    if (res := _corr.collapse_rotamer_layout(rotamer_set, groups)) is None:
        return None
    collapse, group, conf, dev = *res, rotamer_set.coords.device
    flds = ("rot_map", *(f"compact_{k}" for k in _corr._ROTAMER_LAYOUT_FIELDS))
    moved = {k: torch.as_tensor(getattr(collapse, k), device=dev) for k in flds}
    g, c = torch.as_tensor(group, device=dev), torch.as_tensor(conf, device=dev)
    return attr.evolve(collapse, **moved), g, c


def _collapse_group_energies(energies, collapse, group_of_rot, conformer_of_rot):
    energies = energies.coalesce()
    idx, vals = energies.indices(), energies.values()
    r1, r2 = idx[1].long(), idx[2].long()
    g1, g2 = group_of_rot[r1], group_of_rot[r2]
    keep = ~((g1 >= 0) & (g1 == g2) & (conformer_of_rot[r1] != conformer_of_rot[r2]))
    n1, n2 = collapse.rot_map[r1[keep]], collapse.rot_map[r2[keep]]
    cblk = collapse.compact_block_ind_for_rot
    swap, n_c = cblk[n1] > cblk[n2], collapse.compact_to_orig.shape[0]
    row = torch.stack(
        [idx[0][keep], torch.where(swap, n2, n1), torch.where(swap, n1, n2)]
    )
    return torch.sparse_coo_tensor(
        row, vals[keep], (energies.shape[0], n_c, n_c), device=vals.device
    ).coalesce()


def _chunked_kinematics(rot_kf, tensor, n_atoms, out_tail, fn):
    if not (count := tensor.shape[0]) or not n_atoms:
        return tensor.new_empty((count, *out_tail))
    chunk = max(1, _KINEMATICS_BATCH_ATOMS // max(1, n_atoms))

    def step(b):
        kf = _t(_so.repeat_local_kinforest(rot_kf, b.shape[0]), b.device, torch.int32)
        return fn(b, b.shape[0], b.device, kf)

    if count <= chunk:
        return step(tensor)
    return torch.cat([step(tensor[s : s + chunk]) for s in range(0, count, chunk)])


def _fold_group_conformers(rot_kf, dofs):
    from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op

    n = dofs.shape[1] - 1

    def run(b, c, dev, kf):
        nodes, scans, gens = _so.repeat_local_scan_plan(rot_kf, c)
        flat = torch.cat([b[0, :1], b[:, 1:].reshape(-1, 9)])
        n_t, s_t = _t(nodes, dev, torch.int32), _t(scans, dev, torch.int32)
        g_t = _t(gens, "cpu", torch.int32)
        coords = _forward_with_ht_op(flat, n_t, s_t, g_t, kf)[0]
        return coords[1:].reshape(c, n, 3)[:, _t(numpy.argsort(rot_kf.id), dev)]

    return _chunked_kinematics(rot_kf, dofs, n, (n, 3), run)


def _measure_member_dofs(rot_kf, coords):
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    n = coords.shape[1]

    def run(b, c, dev, s):
        order = _t(rot_kf.id, dev, torch.int64)
        xyz = torch.cat([b.new_zeros((1, 3)), b[:, order].reshape(-1, 3)])
        d = _inverse_kin(xyz, s[:, 2], s[:, 3], s[:, 4], s[:, 5], s[:, 1])
        return d[1:].reshape(c, n, 9)

    return _chunked_kinematics(rot_kf, coords, n, (n, 9), run)


def _group_types(poses, group, bt_tuple=None):
    if bt_tuple is not None:
        return bt_tuple
    return tuple(poses.block_type_ind[group.pose, list(group.blocks)].tolist())


@attr.s(auto_attribs=True)
class ConjugatedChiSampler(ConjugatedChiSamplerBase):
    """Jointly sample covalently conjugated side-chain groups."""

    def _group_kinforest(self, pose_stack, group, *, block_type_tuple=None):
        pbt = pose_stack.packed_block_types
        bt = _group_types(pose_stack, group, block_type_tuple)

        def build():
            t = cached_group_sampling_topology(pbt, group, bt)
            return _construct_block_group_kinforest(
                t.block_types, group.links, 0, (t.kinforest, t.offsets)
            )

        key = (bt, group.links)
        return _conj._lru_cache_on(pbt, "conjugated_kinforest_cache", key, build)

    @staticmethod
    def _group_device_kinforest(pbt, key, rot_kf, dev):
        def build():
            with torch.inference_mode(False), torch.no_grad():
                raw = torch.from_numpy(_so.repeat_local_kinforest(rot_kf, 1).T.copy())
                kf = KinForest(*raw.to(dev, non_blocking=True).unbind(0))
                return kf, kf.id.long() + 1

        entry = _CONJUGATED_DEVICE_KINFOREST_CACHE.get_or_create_many(
            (pbt, rot_kf.id), (key, dev), build
        )
        if dev.type == "cuda":
            st = torch.cuda.current_stream(dev)
            for f in (*attr.astuple(entry[0], recurse=False), entry[1]):
                f.record_stream(st)
        return entry

    def _group_coords_for_types(
        self, pose_stack, group, columns, conformers, bt, rot_kf, offsets
    ):
        dev, pbt = pose_stack.device, pose_stack.packed_block_types
        kf, id_p1 = self._group_device_kinforest(pbt, (bt, group.links), rot_kf, dev)
        with torch.no_grad():
            total = int(offsets[-1])
            if total:
                blks, offs, lens = (
                    _t(v, dev, torch.int64)
                    for v in (group.blocks, offsets[:-1], numpy.diff(offsets))
                )
                starts = pose_stack.block_coord_offset[group.pose, blks].long()
                rep = torch.repeat_interleave(starts - offs, lens, output_size=total)
                idx = rep + torch.arange(total, dtype=torch.int64, device=dev)
                gcoords = pose_stack.coords[group.pose, idx]
            else:
                gcoords = pose_stack.coords.new_empty((0, 3))
            kfc = torch.cat([gcoords.new_zeros((1, 3)), gcoords], dim=0)[id_p1]
            kfc[0, :] = 0
            dofs = kf.inverse(kfc)
            stacked = dofs.unsqueeze(0).repeat(conformers.shape[0], 1, 1)
            if columns:
                from tmol.numeric import coord_dihedrals

                t = cached_group_sampling_topology(pbt, group, bt)
                topo = (t.block_types, t.offsets, t.partners)
                res = _conj.resolve_group_atom
                quads = [
                    [res(u, o, *topo) for u in t.block_types[o].torsion_to_uaids[nm]]
                    for o, nm, _, _ in columns
                ]
                if any(min(q) < 0 for q in quads):
                    vals = self._measure_group_angles(pose_stack, group, columns)
                    cur = torch.as_tensor(vals, dtype=torch.float32, device=dev)
                else:
                    qi = _t(quads, dev, torch.int64)
                    pts = (gcoords[qi[:, k]].double() for k in range(4))
                    cur = coord_dihedrals(
                        *pts, output_dtype=pose_stack.coords.dtype
                    ).float()
                nt = _t(
                    _conj.group_torsion_nodes(rot_kf, columns, total), dev, torch.int64
                )
                confs_t = torch.as_tensor(conformers, dtype=torch.float32, device=dev)
                stacked[:, nt, 3] = dofs[nt, 3] + (confs_t - cur)
        return kf, stacked, offsets

    def group_coords(self, pose_stack: PoseStack, group, columns, conformers):
        bt = _group_types(pose_stack, group)
        rot_kf, offsets = self._group_kinforest(pose_stack, group, block_type_tuple=bt)
        return self._group_coords_for_types(
            pose_stack, group, columns, conformers, bt, rot_kf, offsets
        )

    def create_samples_for_poses(self, pose_stack: PoseStack, task):
        dev = pose_stack.device
        _, _, groups, counts, mapping, plan, corr = self._plan_group_samples(
            pose_stack, task
        )
        c_t, m_t = _t(counts, dev, torch.int32), _t(mapping, dev, torch.int32)
        return c_t, m_t, dict(groups=groups, plan=plan, correlated_gbts=corr)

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
        groups, cinds = sample_dict["groups"], conf_inds_for_sampler
        if not groups and not cinds.numel():
            return
        pbt, dev = pose_stack.packed_block_types, pose_stack.device
        offs, dofs = n_dof_atoms_offset_for_conformer, conf_dofs_kto
        cinds, n_confs, n_rows = cinds.long(), int(offs.shape[0]), int(dofs.shape[0])
        bad_msg = "conjugated rotamer maps to an invalid global conformer"
        if cinds.numel() and not n_confs:
            raise IndexError(bad_msg)
        dests = offs[cinds.clamp(0, max(0, n_confs - 1))].long() + 1
        pairs = [(g.pose, b) for g, _, _ in groups for b in g.blocks]
        ps, blks = _t(pairs, dev, torch.int64).reshape(-1, 2).unbind(1)
        types = iter(pose_stack.block_type_ind[ps, blks].tolist() if groups else ())
        bt_tuples = [tuple(next(types) for _ in g.blocks) for g, _, _ in groups]
        gkfs = [
            self._group_kinforest(pose_stack, g, block_type_tuple=bt)
            for (g, _, _), bt in zip(groups, bt_tuples)
        ]
        bad_flags = [((cinds < 0) | (cinds >= n_confs)).any()]
        by_group, owners = [[] for _ in groups], []
        row_msg = "conjugated group block {} maps outside the global dof rows"
        for pgi, owner, _gbt_i, first in sample_dict["plan"]:
            group, _, confs = groups[pgi]
            n_c, goff = len(confs), gkfs[pgi][1]
            lo, hi = int(goff[owner]), int(goff[owner + 1])
            starts = dests[first : first + n_c]
            if starts.shape[0] != n_c:
                raise IndexError(row_msg.format(group.blocks[owner]))
            bad_flags.append(((starts < 1) | (starts + (hi - lo) > n_rows)).any())
            by_group[pgi].append((owner, lo, hi, starts))
            owners.append(group.blocks[owner])
        if (flags := torch.stack(bad_flags)).any().item():
            invalid, *bad_rows = flags.tolist()
            msg = bad_msg if invalid else row_msg.format(owners[bad_rows.index(True)])
            raise IndexError(msg)
        cls_gc = type(self).group_coords is ConjugatedChiSampler.group_coords
        fast = cls_gc and "group_coords" not in vars(self)
        for gi, ((g, cols, confs), bt_t, (rot_kf, goff)) in enumerate(
            zip(groups, bt_tuples, gkfs)
        ):
            if fast:
                _, gdofs, _ = self._group_coords_for_types(
                    pose_stack, g, cols, confs, bt_t, rot_kf, goff
                )
            else:
                _, gdofs, _ = self.group_coords(pose_stack, g, cols, confs)
            folded = _fold_group_conformers(rot_kf, gdofs)
            del gdofs
            for owner, lo, hi, starts in by_group[gi]:
                bt = pbt.active_block_types[int(bt_t[owner])]
                _construct_single_residue_kinforest(bt)
                md = _measure_member_dofs(bt.rotamer_kinforest, folded[:, lo:hi])
                dofs[starts[:, None] + torch.arange(hi - lo, device=dev)] = md
                del md
            del folded
