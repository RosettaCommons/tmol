"""Standard native/Torch energy terms over shared ``tmol_core.scoring``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from operator import attrgetter
from types import SimpleNamespace
from typing import Any
import weakref

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.pose._constraint_set import ConstraintSet
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.constraints import prepare_geometric_constraint_groups
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._annotation_cache import (
    AnnotationKey,
    _cached_annotation,
    _get_or_store_annotation,
    _latest_annotation,
    _store_annotation,
)
from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.score._chemical_database import AtomTypeParamResolver
from tmol._load_ext import _load_bridge
from tmol.score._energy_term import EnergyTerm, _ScoreKernels
from tmol_core.scoring.atom_ids import AtomNames
from tmol_core.scoring.channels import bind_score_terms
from tmol.score.common._scoring_module import (
    _coordinate_independent_score,
    _diagonal_rotamer_scores,
    _float64_parameters,
    _iter_rotamer_dispatches,
    _parameter_versions,
    _parameters_changed,
    _reusable_setup,
)
from tmol.score.disulfide._params import DisulfideGlobalParams
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.hbond._hbond_dependent_term import HBondDependentTerm
from tmol.score.hbond._params import CompactedHBondDatabase
from tmol.score.ljlk._params import LJLKParamResolver
from tmol.utility import resolve_device
from tmol.utility._device import _dev_tensor
from tmol.numeric._bspline import BSplineInterpolation
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import block_pair_count
from tmol_core.scoring import constraints as _cphys
from tmol_core.scoring.disulfide import (
    disulfide_parameter_columns,
    DisulfidePreparation,
    disulfide_connections,
)
from tmol_core.scoring.dunbrack_topology import (
    DunbrackBlockAttrs,
    dunbrack_torsion,
    pack_dunbrack_blocks,
    pack_dunbrack_field,
    prepare_dunbrack_block,
)
from tmol_core.scoring.hbond import (
    hbond_base_inputs,
    hbond_parameter_tables,
    hbond_tables,
)
from tmol_core.scoring.ljlk import ljlk_type_parameters
from tmol_core.scoring.lk_ball import (
    LKBallBlockData,
    WATER_TORSION_FIELDS,
    lk_ball_tables,
    water_tables,
    native_lk_ball_global_parameters,
    native_lk_ball_type_parameters,
    native_water_gen_global_parameters,
    pack_lk_ball_blocks,
    prepare_lk_ball_block,
)
from tmol_core.scoring.metal import MetalCoordinationPreparation
from tmol_core.scoring.plan import (
    RotamerScoreInputs,
    pose_score_inputs,
    rotamer_score_indices,
)

_PACK_HBOND_ROTAMER_CANDIDATE_WINDOW = 32 * 1024


_water_torsions = attrgetter(*WATER_TORSION_FIELDS)


def _set_attrs(obj, mapping: dict[str, Any]):
    for k, v in mapping.items():
        setattr(obj, k, v)


def _scoring_annotation(term, pbt, name, key):
    """Reuse the active tables without republishing every residue attribute."""
    cached = _latest_annotation(pbt, name, key)
    return term.setup_packed_block_types(pbt) if cached is None else cached


@_reusable_setup
def _pair_parameters(*args):
    """Share integer topology, but isolate editable tables from cached chemistry."""
    tables = list(args)
    for i, t in enumerate(tables):
        if torch.is_tensor(t) and t.is_floating_point() and not t.requires_grad:
            tables[i] = t.clone()
    return tables


def _direct_pair_args(args, prepare):
    """Accept the original pose and annotation arguments in direct term calls."""
    if isinstance(args[-4], PoseStack):
        # HBond callers can omit the precomputed base indices.
        args = (*args[:-2], None, *args[-2:])
    if isinstance(args[-5], PoseStack):
        args = (*args[:-5], *prepare(*args[-5:-2]), *args[-2:])
    return _float64_parameters(args) if args[0].dtype == torch.float64 else args


class _PairEnergyTerm(BondDependentTerm, AtomNames):
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis


# Device copies of host palette tables, reused while the host array lives.
_DEVICE_TABLES = WeakIdentityLRU(capacity=256)


def _device_table(arr: numpy.ndarray, device: torch.device) -> torch.Tensor:
    return _DEVICE_TABLES.get_or_create(
        arr, (device,), lambda: torch.as_tensor(numpy.array(arr), device=device)
    )


class _AtomPairEnergyTerm(_PairEnergyTerm):
    """Serve a shared atom-pair preparation with device tables per palette."""

    @classmethod
    def _bind_native(cls):
        super()._bind_native()
        # Charge layouts share other terms' rotamer dispatch and skip
        # derivatives when autograd is off.
        cls._shared_rotamer_dispatch = cls._native.charged
        cls.score_only_in_no_grad = cls._native.charged

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self._init_preparations(param_db)
        parameters = self.parameter_sets()
        self._parameter_names = tuple(parameters)
        for name, fields in parameters.items():
            values = {
                k: torch.as_tensor(v, device="cpu").to(
                    device, non_blocking=device.type == "cuda"
                )
                for k, v in fields.items()
            }
            setattr(self, name, SimpleNamespace(**values))
        self._max_dis = self.reach()
        self._palette_key = AnnotationKey.from_sources(param_db, settings=(device,))
        self._annotation = f"_{self._term_key}_annotation"
        self._derived = None

    def setup_block_type(self, block_type: RefinedResidueType) -> None:
        super().setup_block_type(block_type)
        self.validate_block(block_type)

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes) -> dict:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        base = self._palette_key
        key = AnnotationKey(base.sources, base.settings + self.palette_settings(pbt))

        def build():
            tables = {
                k: v if k.startswith("_") else _device_table(v, self.device)
                for k, v in self.palette_tables(pbt).items()
            }
            _set_attrs(pbt, {a: tables[k] for k, a in self.exports.items()})
            return tables

        return _get_or_store_annotation(
            pbt, self._annotation, key, build, fields=tuple(self.exports.values())
        )

    def derived_tables(self, palette: dict) -> dict:
        """Tables derived from the live parameter sets, reused until they change."""
        settings = self.parameter_settings()
        cached = self._derived
        if (
            cached is not None
            and cached[0] is palette
            and cached[1] == settings
            and not _parameters_changed(cached[2])
        ):
            return cached[3]
        sets = {name: vars(getattr(self, name)) for name in self._parameter_names}
        tensors = (t for fields in sets.values() for t in fields.values())
        with torch.device(self.device):
            tables = self.parameter_tables(sets, palette, torch)
        tables = {k: torch.as_tensor(v, device=self.device) for k, v in tables.items()}
        self._derived = (palette, settings, _parameter_versions(tensors), tables)
        return tables

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        pbt = pose_stack.packed_block_types
        palette = self.setup_packed_block_types(pbt)
        sep = pose_stack._ensure_bondsep()
        return _pair_parameters(
            sep.near_blocks,
            sep.bondsep,
            pbt.n_atoms,
            *self.tables(pbt, palette, self.derived_tables(palette)),
            self._max_dis,
        )


_HBOND_REACH_CACHE = WeakIdentityLRU(capacity=256)


@cache
def _hbond_neighbor_reach():
    return _load_bridge().hbond_neighbor_reach()


def _hbond_reach_for_table(global_param_table: torch.Tensor) -> float:
    if global_param_table.is_inference():
        return max(
            _hbond_neighbor_reach(),
            abs(float(global_param_table[0, 5].item())),
        )
    return _HBOND_REACH_CACHE.get_or_create(
        global_param_table,
        (global_param_table._version,),
        lambda: max(
            _hbond_neighbor_reach(),
            abs(float(global_param_table[0, 5].item())),
        ),
    )


def _cache_hbond_reach(global_param_table: torch.Tensor, reach: float) -> None:
    if not global_param_table.is_inference():
        _HBOND_REACH_CACHE.get_or_create(
            global_param_table,
            (global_param_table._version,),
            lambda: reach,
        )


def _hbond_bases(common, connections, tables):
    coords, offsets, _, first, first_types, blocks, poses, types = common[:8]
    args = (
        offsets,
        first,
        first_types,
        blocks,
        poses,
        connections,
        *hbond_base_inputs(tables),
        types,
    )
    return _load_bridge().hbond_base_indices(coords.numel() // 3, args)


def _hbond_base_indices(pose_stack, hb, rotamer_set=None):
    if rotamer_set is None:
        common = (pose_stack.coords, *pose_score_inputs(pose_stack))
    else:
        common = (
            rotamer_set.coords,
            *(t.to(torch.int32) for t in rotamer_score_indices(rotamer_set)),
        )
    return _hbond_bases(
        common,
        pose_stack.inter_residue_connections,
        hbond_tables(pose_stack.packed_block_types, hb),
    )


class HBondEnergyTerm(_PairEnergyTerm, HBondDependentTerm):
    hb_param_db: CompactedHBondDatabase

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.hb_param_db = CompactedHBondDatabase.from_database(
            param_db.chemical, param_db.scoring.hbond, device
        )
        distances = [
            p.xmax
            for p in param_db.scoring.hbond.polynomial_parameters
            if p.dimension == "hbgd_AHdist"
        ]
        max_ha_dis = abs(float(numpy.float32(max(distances, default=0.0))))
        self._max_dis = max(_hbond_neighbor_reach(), max_ha_dis)
        _cache_hbond_reach(self.hb_param_db.global_param_table, self._max_dis)

    score_only_in_no_grad = property(lambda self: self.device.type == "cuda")

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(
            cls._score_hbond_pose, cls._score_hbond_rotamers, cls._iter_hbond_scores
        )

    def get_pose_score_term_function(self) -> Callable:
        return self.pose_score_hbond

    def get_rotamer_score_term_function(self) -> Callable:
        return self.rotamer_score_hbond

    def get_packing_rotamer_score_term_function(self) -> Callable:
        return self.iter_packing_rotamer_scores

    def _param_tables(self, coords_dtype):
        pair, poly, glob = hbond_parameter_tables(self.hb_param_db)
        return pair.to(coords_dtype), poly, glob.to(coords_dtype)

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._hbond_allow_split_pairs = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 4096
            and int((pose_stack.block_type_ind >= 0).sum()) >= 2048
        )

    @classmethod
    def _bind_prepared(cls, inputs, args, cutoff, *, score_only_in_no_grad=False):
        reach = _hbond_reach_for_table(args[20])
        if cutoff is not None:
            reach = max(float(cutoff), reach)
        return super()._bind_prepared(
            inputs, args, reach, score_only_in_no_grad=score_only_in_no_grad
        )

    @staticmethod
    def _hbond_score_args(common, params, block_pair):
        # The native score gathers the current base coordinates by index.
        bases = params[22]
        if bases is None:
            bases = _hbond_bases(common, params[0], params[3:18])
        reach = _hbond_reach_for_table(params[20])
        return (
            *common,
            *params[1:6],
            *params[10:21],
            bases,
            reach,
            block_pair,
        )

    def _direct_hbond_args(self, args, common_len):
        if isinstance(args[-4], PoseStack) or isinstance(args[-5], PoseStack):
            reach = _hbond_reach_for_table(self.hb_param_db.global_param_table)
        else:
            reach = _hbond_reach_for_table(args[common_len + 20])
        prepared = _direct_pair_args(args, self._hbond_parameters)
        _cache_hbond_reach(prepared[common_len + 20], reach)
        return prepared

    def pose_score_hbond(self, *args) -> list[torch.Tensor]:
        return self._score_hbond_pose(*self._direct_hbond_args(args, 13))

    def rotamer_score_hbond(self, *args) -> list[torch.Tensor]:
        return self._score_hbond_rotamers(*self._direct_hbond_args(args, 14))

    def iter_packing_rotamer_scores(
        self, *args
    ) -> Iterator[Sequence[torch.Tensor | None]]:
        return self._iter_hbond_scores(*self._direct_hbond_args(args, 14))

    @classmethod
    def _score_hbond_pose(cls, *args):
        common, params, (pairs, neighbors) = args[:13], args[13:-2], args[-2:]
        return cls._score_ops.pose(
            *cls._hbond_score_args(common, params, pairs),
            neighbors,
            split_pairs=params[21],
        )

    @classmethod
    def _score_hbond_rotamers(cls, *args):
        common, params, (pairs, indices) = args[:14], args[14:-2], args[-2:]
        return cls._score_ops.rotamer(
            *cls._hbond_score_args(common, params, pairs), indices
        )

    @classmethod
    def _iter_hbond_scores(cls, *args):
        common, params, (pairs, topology_only) = args[:14], args[14:-2], args[-2:]
        reach = _hbond_reach_for_table(params[20])
        prep = None if topology_only else cls._hbond_score_args(common, params, pairs)
        for idx in _iter_rotamer_dispatches(
            common,
            params[3],
            reach,
            _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW,
        ):
            yield (None, idx) if topology_only else cls._score_ops.rotamer(*prep, idx)

    def _hbond_attrs(self, pose_stack: PoseStack, rotamer_set=None):
        pbt = pose_stack.packed_block_types
        hb = _scoring_annotation(self, pbt, "_hbond_annotation", self._hbond_packed_key)
        bases = _hbond_base_indices(pose_stack, hb, rotamer_set)
        return self._hbond_parameters(pose_stack, hb, bases)

    def _hbond_parameters(self, pose_stack, hb, bases):
        pbt = pose_stack.packed_block_types
        sep = pose_stack._ensure_bondsep()
        params = _pair_parameters(
            pose_stack.inter_residue_connections,
            sep.near_blocks,
            sep.bondsep,
            *hbond_tables(pbt, hb),
            *hbond_parameter_tables(self.hb_param_db),
            getattr(pose_stack, "_hbond_allow_split_pairs", False),
            bases,
        )
        _cache_hbond_reach(
            params[20], _hbond_reach_for_table(self.hb_param_db.global_param_table)
        )
        return params

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack)

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack, rotamer_set)


def _water_inputs(common, params, groups):
    # Only the rotamer topology and the water tables enter generation.
    if groups is False:
        groups = torch.full_like(common[4], -1)
    return (
        common[1],
        *common[3:8],
        common[11],
        groups,
        *params[:2],
        *params[3:20],
    )


def _lk_ball_args(common, params, pairs):
    return (*common, params[0], *params[20:22], *params[1:4], *params[22:29], pairs)


@dataclass
class _LKBallRotamers:
    """Reuse waters across packing pages within one rendered scorer."""

    ops: _ScoreKernels
    _cache = None

    def _discard(self, owner):
        if self._cache is not None and self._cache[0] is owner:
            self._cache = None

    def __call__(self, *args):
        common, params, (pairs, indices) = args[:14], args[14:-2], args[-2:]
        coords = common[0]
        keep = not coords.is_inference() and not (
            torch.is_grad_enabled() and coords.requires_grad
        )
        # Water geometry depends on the global parameters and three torsion
        # tables. Double-precision calls can also replace these tensors.
        if keep:
            tables = _parameter_versions(params[16:20])
            keep = not _parameters_changed(tables)
        cached = self._cache if keep else None
        if (
            cached is not None
            and cached[0]() is coords
            and cached[1] == coords._version
            and cached[2] == tables
        ):
            waters = cached[3]
        else:
            waters = _load_bridge().water_gen(
                coords, _water_inputs(common, params, common[12])
            )
            if keep:
                self._cache = (
                    weakref.ref(coords, self._discard),
                    coords._version,
                    tables,
                    waters,
                )
        return self.ops.rotamer(
            *_lk_ball_args(common, params, pairs), indices, waters=waters
        )


class LKBallEnergyTerm(AtomTypeDependentTerm, _PairEnergyTerm, HBondDependentTerm):
    ljlk_param_resolver: LJLKParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        # Block annotation uses the host rows. Keep the device tensors for
        # water generation and the live grid without a device-to-host copy.
        host = ljlk_type_parameters(self.atom_type_index, param_db.scoring.ljlk)
        self._lk_ball_type_params = native_lk_ball_type_parameters(
            host.fields(attr.asdict(self.atom_type_resolver.params, recurse=False))
        )
        atoms = AtomTypeParamResolver.from_database(param_db.chemical, device=device)
        self.ljlk_param_resolver = LJLKParamResolver._from_host(
            atoms, param_db.scoring.ljlk, host
        )
        srcs = (param_db.chemical, param_db.scoring.hbond, param_db.scoring.ljlk)
        self._lk_ball_block_key = AnnotationKey.from_sources(
            *srcs, settings=(self.tile_size,)
        )
        self._lk_ball_packed_key = AnnotationKey.from_sources(
            *srcs,
            settings=(device, self.tile_size),
        )
        gp = param_db.scoring.ljlk.global_parameters
        self._max_dis = float(gp.max_dis)
        self._lk_ball_global_params = torch.from_numpy(
            native_lk_ball_global_parameters(gp)
        ).to(device)
        self._lk_ball_water_gen_global_params = torch.from_numpy(
            native_water_gen_global_parameters(gp)
        ).to(device)

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(cls._score_lk_ball_pose, _LKBallRotamers(cls._score_ops))

    def get_pose_score_term_function(self) -> Callable:
        return self.pose_score_lk_ball

    def get_rotamer_score_term_function(self) -> Callable:
        return self.rotamer_score_lk_ball

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> LKBallBlockData[numpy.ndarray]:
        super().setup_block_type(block_type)
        return self._lk_ball_block(block_type)

    def _lk_ball_block(self, block_type):
        self.ljlk_param_resolver.validate_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_lk_ball_annotation",
            self._lk_ball_block_key,
            lambda: prepare_lk_ball_block(
                block_type,
                block_type.hbbt_params,
                block_type.atom_types,
                self._lk_ball_type_params,
                self.tile_size,
            ),
            attr="lk_ball_params",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> LKBallBlockData[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            # The parent setup already populated both atom and H-bond fields.
            prep = pack_lk_ball_blocks(
                (self._lk_ball_block(bt) for bt in pbt.active_block_types),
                pbt.hbpbt_params.tile_donH_inds.shape[1],
                self.tile_size,
            )
            return LKBallBlockData(
                **{k: _dev_tensor(v, pbt.device) for k, v in prep.items()}
            )

        return _get_or_store_annotation(
            pbt,
            "_lk_ball_annotation",
            self._lk_ball_packed_key,
            build,
            attr="lk_ball_params",
            block_fields=("lk_ball_params",),
        )

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._lk_ball_no_lockstep = torch.full_like(pose_stack.block_type_ind, -1)
        blocks = pose_stack.max_n_blocks
        pose_stack._lk_ball_allow_split_backward = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 512
            and block_pair_count(pose_stack.n_poses, blocks) >= 32768
            and int((pose_stack.block_type_ind >= 0).sum()) >= 512
        )

    def _water_parameters(self, pose_stack, hb, global_params=None):
        return (
            pose_stack.inter_residue_connections,
            *water_tables(
                pose_stack.packed_block_types,
                hb,
                (
                    self._lk_ball_water_gen_global_params
                    if global_params is None
                    else global_params
                ),
                _water_torsions(self.ljlk_param_resolver.global_params),
            ),
        )

    def pose_score_lk_ball(self, *args) -> list[torch.Tensor]:
        return self._score_lk_ball_pose(
            *_direct_pair_args(args, self._lk_ball_parameters)
        )

    def rotamer_score_lk_ball(self, *args) -> list[torch.Tensor]:
        return self._prepared_kernels().rotamer(
            *_direct_pair_args(args, self._lk_ball_parameters)
        )

    @classmethod
    def _score_lk_ball_pose(cls, *args):
        common, params, (pairs, neighbors) = args[:13], args[13:-2], args[-2:]
        wargs = _water_inputs(common, params, params[29])
        joint = common[0].is_cuda and common[0].dtype == torch.float32
        with torch.set_grad_enabled(torch.is_grad_enabled() and not joint):
            waters = _load_bridge().water_gen(common[0], wargs)
        return cls._score_ops.pose(
            *_lk_ball_args(common, params, pairs),
            neighbors,
            waters=waters,
            water_meta=wargs if joint else (),
            split_pairs=params[30],
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float | bool]:
        pbt = pose_stack.packed_block_types
        hb = _latest_annotation(pbt, "_hbond_annotation", self._hbond_packed_key)
        lk = _latest_annotation(pbt, "_lk_ball_annotation", self._lk_ball_packed_key)
        if hb is None or lk is None:
            lk = self.setup_packed_block_types(pbt)
            hb = pbt.hbpbt_params
        return self._lk_ball_parameters(pose_stack, hb, lk)

    def _lk_ball_parameters(self, pose_stack, hb, lk):
        pbt = pose_stack.packed_block_types
        sep = pose_stack._ensure_bondsep()
        return _pair_parameters(
            *self._water_parameters(pose_stack, hb),
            sep.near_blocks,
            sep.bondsep,
            *lk_ball_tables(lk, pbt.bond_separation, self._lk_ball_global_params),
            self._max_dis,
            getattr(pose_stack, "_lk_ball_no_lockstep", False),
            getattr(pose_stack, "_lk_ball_allow_split_backward", False),
        )


class DunbrackEnergyTerm(EnergyTerm):
    score_only_in_no_grad = True
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.global_params = DunbrackParamResolver.from_database(
            param_db.scoring.dun, device
        )
        self.dunbrack_db = list(self.global_params.scoring_db.values())
        self.device = device
        self._block_annotation_key = AnnotationKey.from_sources(param_db.scoring.dun)
        self._annotation_key = AnnotationKey.from_sources(self.global_params)

    def get_torsion(
        self, name: str, block_type: RefinedResidueType
    ) -> numpy.ndarray | None:
        return dunbrack_torsion(name, block_type)

    def _create_block_attrs(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        return prepare_dunbrack_block(block_type, *self.global_params.block_parameters)

    def setup_block_type(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_dunbrack_annotation",
            self._block_annotation_key,
            lambda: self._create_block_attrs(block_type),
            attr="dunbrack_attrs",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> list[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            prep = pack_dunbrack_blocks(
                [self.setup_block_type(bt) for bt in pbt.active_block_types]
            )
            return [_dev_tensor(v, self.device, torch.int32) for v in prep.values()]

        return _get_or_store_annotation(
            pbt,
            "_dunbrack_packed_annotation",
            self._annotation_key,
            build,
            block_fields=("dunbrack_attrs",),
            attr="dunbrack_packed_block_data",
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            *self.dunbrack_db,
            *_scoring_annotation(
                self, pbt, "_dunbrack_packed_annotation", self._annotation_key
            ),
        ]

    def pack_data_keyed_on_block_type(
        self,
        active_block_types: Sequence[RefinedResidueType],
        field_getter: Callable[[RefinedResidueType], numpy.ndarray | int | None],
        default_fill: int = -1,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        return torch.as_tensor(
            pack_dunbrack_field(
                [field_getter(bt) for bt in active_block_types], default_fill
            ),
            dtype=torch.int32,
            device=device or self.device,
        )


class _PaletteEnergyTerm(EnergyTerm):
    """Bind shared palette tables with device-aware Torch annotation lifetimes."""

    _block_fields = ()
    score_only_in_no_grad = property(
        lambda self: getattr(self, "value_only_without_gradient", False)
    )

    @staticmethod
    def fit_spline_coefficients(values):
        return BSplineInterpolation._coefficients_from_coordinates(
            torch.from_numpy(numpy.ascontiguousarray(values))
        ).numpy()

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self._init_preparations(param_db)
        name = self._native.pose_name or self._term_key
        self._annotation = f"_{name}_annotation"
        self._host = f"{name}_host"

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        tables = self._tables(packed_block_types)
        return tuple(tables.values()) if isinstance(tables, dict) else tables

    def _tables(self, pbt):
        key = AnnotationKey.from_sources(
            self.param_db, settings=(self.device, *self.preparation_settings)
        )
        cached = _cached_annotation(pbt, self._annotation, key)
        if cached is not None:
            return cached
        host = self.prepare_native(pbt)
        if self._native.lockstep:
            arrays = tuple(_dev_tensor(v, self.device) for v in host)
            return _store_annotation(pbt, self._annotation, key, arrays)
        fields = {k: _dev_tensor(v, self.device) for k, v in host.items()}
        _set_attrs(pbt, fields)
        setattr(pbt, self._host, host)
        return _store_annotation(
            pbt,
            self._annotation,
            key,
            fields,
            fields=(*fields, self._host),
            block_fields=self._block_fields,
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        if not self.applies_to_pose(
            pose_stack.packed_block_types, pose_stack.block_type_ind
        ):
            return True
        if self._native.lockstep:
            return False
        return not self.active(
            pose_stack.block_type_ind64,
            pose_stack.inter_residue_connections,
            self._tables(pose_stack.packed_block_types),
        )

    def _validate_pose(self, pose_stack: PoseStack) -> None:
        self.validate(
            pose_stack.block_type_ind64.detach().cpu().numpy(),
            pose_stack.inter_residue_connections64.detach().cpu().numpy(),
            getattr(pose_stack.packed_block_types, self._host),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        if self._native.family == "bonded":
            return [
                pose_stack.inter_residue_connections,
                pbt.atom_paths_from_conn,
                *self.setup_packed_block_types(pbt),
            ]
        if self._native.family == "backbone_torsion":
            return [
                pose_stack.block_type_ind,
                pose_stack.inter_residue_connections,
                pbt.atom_downstream_of_conn,
                *self.setup_packed_block_types(pbt),
            ]
        tables = self._tables(pbt)
        if self.validate is not None:
            self._validate_pose(pose_stack)
        inputs = self.native_inputs(
            tables,
            connection_atoms=pbt.conn_atom,
            downstream=lambda: pbt.atom_downstream_of_conn,
        )
        return [pose_stack.inter_residue_connections, *inputs]


class DisulfideEnergyTerm(_PaletteEnergyTerm, DisulfidePreparation):
    _block_fields = ("disulfide_connections",)
    device: torch.device

    def setup_native(self, param_db: ParameterDatabase) -> None:
        self.global_params = DisulfideGlobalParams.from_database(
            param_db.scoring.disulfide, self.device
        )
        self._block_annotation_key = AnnotationKey.from_sources()

    score_only_in_no_grad = property(lambda self: self.device.type == "cuda")

    def setup_block_type(self, block_type: RefinedResidueType) -> numpy.ndarray:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_disulfide_annotation",
            self._block_annotation_key,
            lambda: disulfide_connections(block_type),
            attr="disulfide_connections",
        )

    def prepare_native(self, pbt: PackedBlockTypes) -> dict[str, numpy.ndarray]:
        return self._connection_tables(
            pbt, map(self.setup_block_type, pbt.active_block_types)
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._tables(packed_block_types)
        return tables["disulfide_conns"], tables["disulfide_bt_is_mirrored"]

    def _parameter_values(self, tables):
        # Keep edits to the live Torch parameters visible at render time.
        return torch.stack(
            disulfide_parameter_columns(
                self.global_params, torch.ones_like(self.global_params.shift)
            ),
            dim=1,
        )


class MetalCoordinationEnergyTerm(_PaletteEnergyTerm, MetalCoordinationPreparation):
    check_donors = _PaletteEnergyTerm._validate_pose


class _ResidueEnergyTerm(EnergyTerm):
    """Materialize one shared residue value per type and preserve annotation identity."""

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self.setup_residue(param_db)
        self._annotation = f"_{self._term_key}_annotation"
        self._field = f"{self._term_key}_weight"
        self._packed_field = self._field + "s"
        self._padded_values: tuple[torch.Tensor, torch.Tensor] | None = None

    def setup_block_type(self, block_type: RefinedResidueType) -> float:
        value = self.block_type_value(block_type)
        setattr(block_type, self._field, value)
        return value

    @torch.inference_mode(False)
    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> torch.Tensor:
        pbt = packed_block_types
        return _get_or_store_annotation(
            pbt,
            self._annotation,
            self._annotation_key(self.device),
            lambda: torch.as_tensor(
                [self.setup_block_type(bt) for bt in pbt.active_block_types],
                dtype=torch.float32,
                device=self.device,
            ),
            attr=self._packed_field,
            block_fields=(self._field,),
        )

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(
            _eval_residue_energy_for_pose, _eval_residue_energy_for_rotamers
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        values = _scoring_annotation(
            self,
            pose_stack.packed_block_types,
            self._annotation,
            self._annotation_key(self.device),
        )
        bt_ind = pose_stack.block_type_ind64
        if bt_ind.device != self.device:
            bt_ind = bt_ind.to(self.device)
        if bt_ind.is_inference():
            bt_ind = bt_ind.clone()
        cached = self._padded_values
        if cached is not None and cached[0] is values:
            padded = cached[1]
        else:
            padded = torch.cat((values, values.new_zeros((1,))))
            self._padded_values = (values, padded)
        # Index -1 hits the trailing zero sentinel for all negative padding entries.
        block_values = padded[bt_ind.clamp_min(-1)]
        # Accumulate in float64 before rounding once to values.dtype so device
        # reduction trees match host reference_energies across devices.
        pose_values = block_values.sum(dim=1, dtype=torch.float64).to(values.dtype)
        return [
            block_values,
            pose_values.unsqueeze(0),
            values,
        ]


def _eval_residue_energy_for_pose(*args):
    block_values, pose_values, _, output_bp = args[13:17]
    score = torch.diag_embed(block_values).unsqueeze(0) if output_bp else pose_values
    return _coordinate_independent_score(args[0], score), None


def _eval_residue_energy_for_rotamers(*args):
    rot_coords, pose_ind, bt_ind, n_rots = args[0], args[6], args[7], args[8]
    values, output_bp = args[16:18]
    bt64 = bt_ind.to(torch.int64)
    assert rot_coords.dtype == values.dtype
    rot_ref = values[bt64.clamp_min(0)]
    rot_scores = torch.where(bt64 >= 0, rot_ref, torch.zeros_like(rot_ref))
    scores, indices = _diagonal_rotamer_scores(
        rot_scores.unsqueeze(0), pose_ind, n_rots.shape[0], output_bp
    )
    return _coordinate_independent_score(rot_coords, scores), indices


def _constraint_torsion(tensor: torch.Tensor) -> torch.Tensor:
    _load_bridge()
    return torch.ops.tmol_constraint.get_torsion_angle(tensor)


class _WeightedTorsionTransform(torch.autograd.Function):
    """Expose the native angle/plane Jacobian to forward AD and torch.func."""

    @staticmethod
    def forward(atoms):
        # The stable ABI operator owns the coordinate Jacobian and only
        # exposes it via VJPs. Rows are independent across constraints.
        with torch.inference_mode(False), torch.enable_grad():
            x = (
                atoms.clone() if atoms.is_inference() else atoms.detach()
            ).requires_grad_()
            values = torch.ops.tmol_constraint.weighted_torsion(x)
            (angle,) = torch.autograd.grad(values[0].sum(), x, retain_graph=True)
            (plane,) = torch.autograd.grad(values[1].sum(), x)
        return values.detach(), torch.stack((angle, plane))

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, jacobian = output
        ctx.mark_non_differentiable(jacobian)
        ctx.save_for_backward(jacobian)
        ctx.save_for_forward(jacobian)

    @staticmethod
    def backward(ctx, upstream, _unused):
        (jacobian,) = ctx.saved_tensors
        return (jacobian * upstream[..., None, None]).sum(dim=0)

    @staticmethod
    def jvp(ctx, tangent):
        (jacobian,) = ctx.saved_tensors
        return (jacobian * tangent).sum(dim=(-1, -2)), None

    @staticmethod
    def vmap(info, in_dims, atoms):
        # Groups and vmap samples are independent along the native row axis.
        rows = atoms.movedim(in_dims[0], 0)
        values, jacobian = _WeightedTorsionTransform.apply(rows.flatten(0, 1))
        return (
            values.unflatten(1, rows.shape[:2]),
            jacobian.unflatten(1, rows.shape[:2]),
        ), (1, 1)


def _weighted_torsion(tensor: torch.Tensor) -> torch.Tensor:
    _load_bridge()
    if (
        torch._C._functorch.is_functorch_wrapped_tensor(tensor)
        or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    ):
        return _WeightedTorsionTransform.apply(tensor)[0]
    return torch.ops.tmol_constraint.weighted_torsion(tensor)


_CONSTRAINT_OPS = _cphys.ConstraintOps(
    norm=lambda v: torch.linalg.norm(v, dim=-1),
    where=torch.where,
    trunc=torch.trunc,
    sign=torch.sign,
    torsion=_weighted_torsion,
    cross=torch.linalg.cross,
    atan2=torch.atan2,
)


@attr.s(frozen=True, slots=True, auto_attribs=True)
class _ConstraintScoringPlan:
    groups: tuple[tuple[Callable, torch.Tensor], ...]
    atoms: torch.Tensor
    pose_rows: torch.Tensor
    fixed_counts: torch.Tensor

    @classmethod
    def build(cls, pose_stack: PoseStack, cs: ConstraintSet):
        groups, atoms, poses = prepare_geometric_constraint_groups(pose_stack, cs)
        indices = _dev_tensor(atoms, pose_stack.device)
        if indices.numel():
            # Legacy Torch callbacks index (-1, -1, -1) relative to the last block.
            indices = torch.where(
                indices < 0, pose_stack.rot_coord_offset[-1] - 1, indices
            )
        fn_rows = tuple(
            (fn, _dev_tensor(rows, pose_stack.device)) for fn, rows in groups
        )
        # Pad each pose with a sentinel row whose score is zero.
        counts = numpy.bincount(poses, minlength=pose_stack.n_poses)
        width = counts.max(initial=0)
        pose_rows = numpy.full((pose_stack.n_poses, width), len(poses), numpy.int64)
        pose_rows[numpy.arange(width) < counts[:, None]] = numpy.argsort(
            poses, kind="stable"
        )
        return cls(
            fn_rows,
            indices,
            _dev_tensor(pose_rows, pose_stack.device),
            pose_stack.n_rots_for_block,
        )


def _constraint_scores(coords, params, atoms, groups):
    """Gather in input row order so repeated atoms accumulate gradients in that order."""
    xyz = coords[atoms]
    scores = coords.new_zeros(len(params))
    for fn, rows in groups:
        values = _cphys.constraint_scores(fn, xyz[rows], params[rows])
        scores = scores.index_put((rows,), values.to(scores.dtype))
    return scores


def _empty_constraints(coords, shape):
    return (
        _coordinate_independent_score(
            coords, coords.new_zeros(shape), materialize=True
        ),
        torch.empty((3, 0), dtype=torch.int32, device=coords.device),
    )


def _constraint_candidates(
    coords, cs, offsets, counts, starts, *, expanded, groups=None
):
    """Expand a rotamer layout or a direct call without a prepared pose."""
    if cs is None or cs.n_constraints == 0:
        return _empty_constraints(coords, (1, 0))
    dev = coords.device
    exec_dev = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
    inputs = [
        cs.constraint_atoms,
        cs.constraint_num_unique_blocks,
        cs.constraint_unique_blocks,
        offsets,
        counts,
        starts,
    ]
    if groups is not None:
        inputs.append(groups)
    _load_bridge()
    atoms, sources, indices = (
        v.to(dev)
        for v in torch.ops.tmol_constraint.expand_constraint_candidates(
            [v.to(exec_dev) for v in inputs], expanded
        )
    )
    functions = cs.constraint_function_inds[sources]
    callbacks = (
        (fn, rows)
        for i, fn in enumerate(cs.constraint_functions)
        if (rows := torch.nonzero(functions == i).flatten()).numel()
    )
    scores = _constraint_scores(coords, cs.constraint_params[sources], atoms, callbacks)
    return scores.unsqueeze(0), indices.T


class ConstraintEnergyTerm(EnergyTerm, _cphys.ConstraintFunctions):
    """Score coordinate and geometric constraints attached to a pose stack."""

    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.device = device

    _constraint_set_type = ConstraintSet
    _constraint_ops = _CONSTRAINT_OPS
    get_torsion_angle_test = staticmethod(_constraint_torsion)

    def block_pair_score_term_is_invariant_zero_off_diagonal(
        self, pose_stack: PoseStack
    ) -> bool:
        # A distance or angle restraint may connect different blocks.
        return pose_stack.get_constraint_set() is None

    def get_pose_score_term_function(self) -> Callable:
        return self._constraint_pose_scores_positional

    def get_rotamer_score_term_function(self) -> Callable:
        return self.constraint_rotamer_scores

    def constraint_rotamer_scores(self, *args) -> tuple[torch.Tensor, torch.Tensor]:
        coords, *common, cs, _, _ = args
        rot = RotamerScoreInputs(*common)
        return _constraint_candidates(
            coords,
            cs,
            rot.coord_offset_for_rot,
            rot.n_rots_for_block,
            rot.rot_offset_for_block,
            expanded=True,
            groups=rot.group_for_block,
        )

    def _constraint_pose_scores_positional(self, *args):
        *score_args, output_bp = args
        return self.constraint_pose_scores(
            *score_args, output_block_pair_energies=output_bp
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[ConstraintSet | _ConstraintScoringPlan | None]:
        cs = pose_stack.get_constraint_set()
        return [
            cs,
            None if cs is None else _ConstraintScoringPlan.build(pose_stack, cs),
        ]

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[ConstraintSet | None]:
        cs = pose_stack.get_constraint_set()
        if cs is not None:
            prepare_geometric_constraint_groups(pose_stack, cs, rotamers=rotamer_set)
        return [cs, None]

    def constraint_pose_scores(
        self,
        coords: torch.Tensor,
        rot_coord_offset: torch.Tensor,
        pose_ind_for_atom: torch.Tensor,
        rot_offset_for_block: torch.Tensor,
        first_rot_block_type: torch.Tensor,
        block_ind_for_rot: torch.Tensor,
        pose_for_rot: torch.Tensor,
        block_type_ind_for_rot: torch.Tensor,
        n_rots_for_pose: torch.Tensor,
        rot_offset_for_pose: torch.Tensor,
        n_rots_for_block: torch.Tensor,
        rot_offset_for_block______2: torch.Tensor,
        max_n_rots_per_pose: int,
        constraint_set: ConstraintSet | None,
        plan: _ConstraintScoringPlan | None,
        *,
        output_block_pair_energies: bool = False,
        _sparse_rotamers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A rendered pose has exactly one conformer per block. Only direct
        # calls with a different layout need to inspect the device counts.
        has_rotamers = _sparse_rotamers or (
            output_block_pair_energies
            and (plan is None or n_rots_for_block is not plan.fixed_counts)
            and n_rots_for_block.numel()
            and n_rots_for_block.max().item() > 1
        )
        n_poses, max_b = first_rot_block_type.shape
        if constraint_set is None or constraint_set.n_constraints == 0:
            shape = (1, 0) if has_rotamers else (1, n_poses)
            if output_block_pair_energies and not has_rotamers:
                shape += (max_b, max_b)
            return _empty_constraints(coords, shape)

        if plan is None or has_rotamers:
            values, indices = _constraint_candidates(
                coords,
                constraint_set,
                rot_coord_offset,
                n_rots_for_block,
                rot_offset_for_block,
                expanded=has_rotamers,
            )
            if has_rotamers:
                return values, indices
            scores = values[0]
        else:
            scores = _constraint_scores(
                coords, constraint_set.constraint_params, plan.atoms, plan.groups
            )
            indices = constraint_set.constraint_unique_blocks.T
        if not output_block_pair_energies and plan is not None:
            scores = torch.cat((scores, scores.new_zeros(1)))[plan.pose_rows].sum(dim=1)
        else:
            scores = scores.new_zeros((n_poses, max_b, max_b)).index_put_(
                indices.unbind(), scores, accumulate=True
            )
            if not output_block_pair_energies:
                scores = scores.sum(dim=(1, 2))
        return scores.unsqueeze(0), indices


bind_score_terms(globals(), _PaletteEnergyTerm, _ResidueEnergyTerm, _AtomPairEnergyTerm)
