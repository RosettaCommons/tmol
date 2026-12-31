"""Standard native/Torch energy terms over shared ``tmol_core.scoring``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, partial
from operator import attrgetter
from types import SimpleNamespace
from weakref import ref

import attr
import numpy  # noqa: F401
import numpy as np
import torch

from tmol._load_ext import _load_bridge
from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.numeric._bspline import BSplineInterpolation
from tmol.pose._constraint_set import ConstraintSet
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score import _annotation_cache as _ac
from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.score._chemical_database import AtomTypeParamResolver
from tmol.score._energy_term import EnergyTerm, _ScoreKernels
from tmol.score.common import _scoring_module as _sm
from tmol.score.disulfide._params import DisulfideGlobalParams
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.hbond._hbond_dependent_term import HBondDependentTerm
from tmol.score.hbond._params import CompactedHBondDatabase
from tmol.score.ljlk._params import LJLKParamResolver
from tmol.utility import resolve_device
from tmol.utility._device import _dev_tensor
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import block_pair_count
from tmol_core.pose.constraints import prepare_geometric_constraint_groups
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring import constraints as _cphys, disulfide as _ds
from tmol_core.scoring import dunbrack_topology as _dun, hbond as _hb
from tmol_core.scoring import ljlk as _ljlk, lk_ball as _lkb, plan as _plan
from tmol_core.scoring.atom_ids import AtomNames
from tmol_core.scoring.channels import bind_score_terms
from tmol_core.scoring.metal import MetalCoordinationPreparation

_PACK_HBOND_ROTAMER_CANDIDATE_WINDOW = 32 * 1024
_water_torsions = attrgetter(*_lkb.WATER_TORSION_FIELDS)
_DEVICE_TABLES = WeakIdentityLRU(capacity=256)
_HBOND_REACH_CACHE = WeakIdentityLRU(capacity=256)
_ann = _ac._get_or_store_annotation
_latest = _ac._latest_annotation
_akey = _ac.AnnotationKey.from_sources
_cuda_score_only = property(lambda self: self.device.type == "cuda")


def _scoring_annotation(term, pbt, key):
    c = _latest(pbt, term._annotation, key)
    return term.setup_packed_block_types(pbt) if c is None else c


def _cached_dev_table(arr, device):
    return _DEVICE_TABLES.get_or_create(
        arr, (device,), lambda: torch.as_tensor(np.array(arr), device=device)
    )


def _cuda_split_allowed(ps: PoseStack, min_el: int, min_v: int, min_p: int = 0) -> bool:
    bt = ps.block_type_ind
    return (
        ps.device.type == "cuda"
        and bt.numel() >= min_el
        and (not min_p or block_pair_count(ps.n_poses, ps.max_n_blocks) >= min_p)
        and int((bt >= 0).sum()) >= min_v
    )


@_sm._reusable_setup
def _pair_parameters(*args):
    out = []
    for t in args:
        ok = torch.is_tensor(t) and t.is_floating_point() and not t.requires_grad
        out.append(t.clone() if ok else t)
    return out


def _direct_pair_args(args, prepare):
    if isinstance(args[-4], PoseStack):
        args = (*args[:-2], None, *args[-2:])
    if isinstance(args[-5], PoseStack):
        args = (*args[:-5], *prepare(*args[-5:-2]), *args[-2:])
    return _sm._float64_parameters(args) if args[0].dtype == torch.float64 else args


class _PairEnergyTerm(BondDependentTerm, AtomNames):
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis


class _AtomPairEnergyTerm(_PairEnergyTerm):
    """Serve a shared atom-pair preparation with device tables per palette."""

    @classmethod
    def _bind_native(cls):
        super()._bind_native()
        cls._shared_rotamer_dispatch = cls.score_only_in_no_grad = cls._native.charged

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        dev = resolve_device(device)
        super().__init__(param_db=param_db, device=dev)
        self._init_preparations(param_db)
        params, nb = self.parameter_sets(), dev.type == "cuda"
        self._parameter_names = tuple(params)
        for name, flds in params.items():
            tbls = {
                k: torch.as_tensor(v, device="cpu").to(dev, non_blocking=nb)
                for k, v in flds.items()
            }
            setattr(self, name, SimpleNamespace(**tbls))
        self._max_dis = self.reach()
        self._palette_key = _akey(param_db, settings=(dev,))
        self._annotation, self._derived = f"_{self._term_key}_annotation", None

    def setup_block_type(self, block_type: RefinedResidueType) -> None:
        super().setup_block_type(block_type)
        self.validate_block(block_type)

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes) -> dict:
        super().setup_packed_block_types(packed_block_types)
        pbt, b, dev = packed_block_types, self._palette_key, self.device
        key = _ac.AnnotationKey(b.sources, b.settings + self.palette_settings(pbt))
        flds = tuple(self.exports.values())

        def build():
            ts = {
                k: v if k.startswith("_") else _cached_dev_table(v, dev)
                for k, v in self.palette_tables(pbt).items()
            }
            for k, a in self.exports.items():
                setattr(pbt, a, ts[k])
            return ts

        return _ann(pbt, self._annotation, key, build, fields=flds)

    def derived_tables(self, palette: dict) -> dict:
        """Tables derived from live parameter sets, reused until mutated."""
        st, c = self.parameter_settings(), self._derived
        if c and c[0] is palette and c[1] == st and not _sm._parameters_changed(c[2]):
            return c[3]
        sets = {n: vars(getattr(self, n)) for n in self._parameter_names}
        with torch.device(self.device):
            raw = self.parameter_tables(sets, palette, torch)
        out = {k: torch.as_tensor(v, device=self.device) for k, v in raw.items()}
        vers = _sm._parameter_versions(t for f in sets.values() for t in f.values())
        self._derived = (palette, st, vers, out)
        return out

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        pbt, sep = pose_stack.packed_block_types, pose_stack._ensure_bondsep()
        pal = self.setup_packed_block_types(pbt)
        tbls = self.tables(pbt, pal, self.derived_tables(pal))
        args = (sep.near_blocks, sep.bondsep, pbt.n_atoms, *tbls, self._max_dis)
        return _pair_parameters(*args)


@cache
def _hbond_neighbor_reach() -> float:
    return _load_bridge().hbond_neighbor_reach()


def _hbond_reach_for_table(tbl: torch.Tensor, *, store: float | None = None) -> float:
    def compute():
        if store is not None:
            return store
        return max(_hbond_neighbor_reach(), abs(float(tbl[0, 5].item())))

    if tbl.is_inference():
        return compute()
    return _HBOND_REACH_CACHE.get_or_create(tbl, (tbl._version,), compute)


def _hbond_bases(c, conns, tables):
    return _load_bridge().hbond_base_indices(
        c[0].numel() // 3, (c[1], *c[3:7], conns, *_hb.hbond_base_inputs(tables), c[7])
    )


def _hbond_inputs(ps, hb, rotamer_set=None):
    if rotamer_set is None:
        c = (ps.coords, *_plan.pose_score_inputs(ps))
    else:
        idx = _plan.rotamer_score_indices(rotamer_set)
        c = (rotamer_set.coords, *(t.to(torch.int32) for t in idx))
    t = _hb.hbond_tables(ps.packed_block_types, hb)
    return _hbond_bases(c, ps.inter_residue_connections, t), t


def _hbond_base_indices(pose_stack, hb, rotamer_set=None):
    return _hbond_inputs(pose_stack, hb, rotamer_set)[0]


class HBondEnergyTerm(_PairEnergyTerm, HBondDependentTerm):
    _annotation = "_hbond_annotation"
    hb_param_db: CompactedHBondDatabase
    score_only_in_no_grad = _cuda_score_only

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        dev = resolve_device(device)
        super().__init__(param_db=param_db, device=dev)
        hb = param_db.scoring.hbond
        db = CompactedHBondDatabase.from_database(param_db.chemical, hb, dev)
        self.hb_param_db = db
        mx = max(
            (p.xmax for p in hb.polynomial_parameters if p.dimension == "hbgd_AHdist"),
            default=0.0,
        )
        self._max_dis = max(_hbond_neighbor_reach(), abs(float(np.float32(mx))))
        _hbond_reach_for_table(db.global_param_table, store=self._max_dis)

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
        pair, poly, glob = _hb.hbond_parameter_tables(self.hb_param_db)
        return pair.to(coords_dtype), poly, glob.to(coords_dtype)

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        ps = pose_stack
        ps._hbond_allow_split_pairs = _cuda_split_allowed(ps, 4096, 2048)

    @classmethod
    def _bind_prepared(cls, inputs, args, cutoff, *, score_only_in_no_grad=False):
        r = _hbond_reach_for_table(args[20])
        reach = r if cutoff is None else max(float(cutoff), r)
        kw = {"score_only_in_no_grad": score_only_in_no_grad}
        return super()._bind_prepared(inputs, args, reach, **kw)

    @staticmethod
    def _hbond_score_args(c, p, bp):
        bases = _hbond_bases(c, p[0], p[3:18]) if p[22] is None else p[22]
        return (*c, *p[1:6], *p[10:21], bases, _hbond_reach_for_table(p[20]), bp)

    def _direct_hbond_args(self, args, n):
        is_ps = isinstance(args[-4], PoseStack) or isinstance(args[-5], PoseStack)
        tbl = self.hb_param_db.global_param_table if is_ps else args[n + 20]
        prep = _direct_pair_args(args, self._hbond_parameters)
        _hbond_reach_for_table(prep[n + 20], store=_hbond_reach_for_table(tbl))
        return prep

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
        c, p, (bp, nbrs) = args[:13], args[13:-2], args[-2:]
        a = cls._hbond_score_args(c, p, bp)
        return cls._score_ops.pose(*a, nbrs, split_pairs=p[21])

    @classmethod
    def _score_hbond_rotamers(cls, *args):
        c, p, (bp, idx) = args[:14], args[14:-2], args[-2:]
        return cls._score_ops.rotamer(*cls._hbond_score_args(c, p, bp), idx)

    @classmethod
    def _iter_hbond_scores(cls, *args):
        c, p, (bp, topo) = args[:14], args[14:-2], args[-2:]
        prep = None if topo else cls._hbond_score_args(c, p, bp)
        reach, win = _hbond_reach_for_table(p[20]), _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW
        for idx in _sm._iter_rotamer_dispatches(c, p[3], reach, win):
            yield (None, idx) if topo else cls._score_ops.rotamer(*prep, idx)

    def _hbond_attrs(self, ps: PoseStack, rotamer_set=None):
        hb = _scoring_annotation(self, ps.packed_block_types, self._hbond_packed_key)
        return self._hbond_parameters(ps, hb, *_hbond_inputs(ps, hb, rotamer_set))

    def _hbond_parameters(self, ps, hb, bases, tables=None):
        sep, db = ps._ensure_bondsep(), self.hb_param_db
        tbls = _hb.hbond_tables(ps.packed_block_types, hb) if tables is None else tables
        pre = (ps.inter_residue_connections, sep.near_blocks, sep.bondsep)
        post = (getattr(ps, "_hbond_allow_split_pairs", False), bases)
        params = _pair_parameters(*pre, *tbls, *_hb.hbond_parameter_tables(db), *post)
        r = _hbond_reach_for_table(db.global_param_table)
        _hbond_reach_for_table(params[20], store=r)
        return params

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack)

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack, rotamer_set)


def _water_inputs(c, p, groups):
    if groups is False:
        groups = torch.full_like(c[4], -1)
    return (c[1], *c[3:8], c[11], groups, *p[:2], *p[3:20])


def _lk_ball_args(c, p, pairs):
    return (*c, p[0], *p[20:22], *p[1:4], *p[22:29], pairs)


@dataclass
class _LKBallRotamers:
    """Reuse waters across packing pages within one rendered scorer."""

    ops: _ScoreKernels
    _cache = None

    def _discard(self, owner):
        if self._cache is not None and self._cache[0] is owner:
            self._cache = None

    def __call__(self, *args):
        c, p, (pairs, idx) = args[:14], args[14:-2], args[-2:]
        x = c[0]
        keep = not (x.is_inference() or (torch.is_grad_enabled() and x.requires_grad))
        tbls = _sm._parameter_versions(p[16:20]) if keep else None
        keep = keep and not _sm._parameters_changed(tbls)
        hit = self._cache if keep else None
        if hit is not None and hit[0]() is x and hit[1:3] == (x._version, tbls):
            waters = hit[3]
        else:
            waters = _load_bridge().water_gen(x, _water_inputs(c, p, c[12]))
            if keep:
                self._cache = (ref(x, self._discard), x._version, tbls, waters)
        return self.ops.rotamer(*_lk_ball_args(c, p, pairs), idx, waters=waters)


class LKBallEnergyTerm(AtomTypeDependentTerm, _PairEnergyTerm, HBondDependentTerm):
    ljlk_param_resolver: LJLKParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        dev = resolve_device(device)
        super().__init__(param_db=param_db, device=dev)
        ljlk = param_db.scoring.ljlk
        host = _ljlk.ljlk_type_parameters(self.atom_type_index, ljlk)
        pdict = attr.asdict(self.atom_type_resolver.params, recurse=False)
        tp = _lkb.native_lk_ball_type_parameters(host.fields(pdict))
        self._lk_ball_type_params = tp
        atoms = AtomTypeParamResolver.from_database(param_db.chemical, device=dev)
        self.ljlk_param_resolver = LJLKParamResolver._from_host(atoms, ljlk, host)
        srcs, ts = (param_db.chemical, param_db.scoring.hbond, ljlk), self.tile_size
        self._lk_ball_block_key = _akey(*srcs, settings=(ts,))
        self._lk_ball_packed_key = _akey(*srcs, settings=(dev, ts))
        gp = ljlk.global_parameters
        self._max_dis = float(gp.max_dis)
        g1 = _lkb.native_lk_ball_global_parameters(gp)
        g2 = _lkb.native_water_gen_global_parameters(gp)
        self._lk_ball_global_params = _dev_tensor(g1, dev)
        self._lk_ball_water_gen_global_params = _dev_tensor(g2, dev)

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(cls._score_lk_ball_pose, _LKBallRotamers(cls._score_ops))

    def get_pose_score_term_function(self) -> Callable:
        return self.pose_score_lk_ball

    def get_rotamer_score_term_function(self) -> Callable:
        return self.rotamer_score_lk_ball

    def _lk_ball_block(self, bt):
        self.ljlk_param_resolver.validate_block_type(bt)

        def build():
            return _lkb.prepare_lk_ball_block(
                bt,
                bt.hbbt_params,
                bt.atom_types,
                self._lk_ball_type_params,
                self.tile_size,
            )

        k = self._lk_ball_block_key
        return _ann(bt, "_lk_ball_annotation", k, build, attr="lk_ball_params")

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> _lkb.LKBallBlockData[np.ndarray]:
        super().setup_block_type(block_type)
        return self._lk_ball_block(block_type)

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> _lkb.LKBallBlockData[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            blks = map(self._lk_ball_block, pbt.active_block_types)
            n = pbt.hbpbt_params.tile_donH_inds.shape[1]
            prep = _lkb.pack_lk_ball_blocks(blks, n, self.tile_size)
            ts = {k: _dev_tensor(v, pbt.device) for k, v in prep.items()}
            return _lkb.LKBallBlockData(**ts)

        return _ann(
            pbt,
            "_lk_ball_annotation",
            self._lk_ball_packed_key,
            build,
            attr="lk_ball_params",
            block_fields=("lk_ball_params",),
        )

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        ps, bt = pose_stack, pose_stack.block_type_ind
        ex = getattr(ps, "_lk_ball_no_lockstep", None)
        ok = isinstance(ex, torch.Tensor) and ex.shape == bt.shape
        if not (ok and ex.device == bt.device and ex.dtype == bt.dtype):
            ps._lk_ball_no_lockstep = torch.full_like(bt, -1)
        ps._lk_ball_allow_split_backward = _cuda_split_allowed(ps, 512, 512, 32768)

    def _water_parameters(self, ps, hb, gp=None):
        gp = self._lk_ball_water_gen_global_params if gp is None else gp
        tors = _water_torsions(self.ljlk_param_resolver.global_params)
        wt = _lkb.water_tables(ps.packed_block_types, hb, gp, tors)
        return ps.inter_residue_connections, *wt

    def pose_score_lk_ball(self, *args) -> list[torch.Tensor]:
        p = _direct_pair_args(args, self._lk_ball_parameters)
        return self._score_lk_ball_pose(*p)

    def rotamer_score_lk_ball(self, *args) -> list[torch.Tensor]:
        p = _direct_pair_args(args, self._lk_ball_parameters)
        return self._prepared_kernels().rotamer(*p)

    @classmethod
    def _score_lk_ball_pose(cls, *args):
        c, p, (pairs, nbrs) = args[:13], args[13:-2], args[-2:]
        wargs = _water_inputs(c, p, p[29])
        joint = c[0].is_cuda and c[0].dtype == torch.float32
        with torch.set_grad_enabled(torch.is_grad_enabled() and not joint):
            waters = _load_bridge().water_gen(c[0], wargs)
        return cls._score_ops.pose(
            *_lk_ball_args(c, p, pairs),
            nbrs,
            waters=waters,
            water_meta=wargs if joint else (),
            split_pairs=p[30],
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float | bool]:
        pbt = pose_stack.packed_block_types
        hb = _latest(pbt, "_hbond_annotation", self._hbond_packed_key)
        lk = _latest(pbt, "_lk_ball_annotation", self._lk_ball_packed_key)
        if hb is None or lk is None:
            lk, hb = self.setup_packed_block_types(pbt), pbt.hbpbt_params
        return self._lk_ball_parameters(pose_stack, hb, lk)

    def _lk_ball_parameters(self, ps, hb, lk):
        sep, pbt = ps._ensure_bondsep(), ps.packed_block_types
        tbls = _lkb.lk_ball_tables(lk, pbt.bond_separation, self._lk_ball_global_params)
        pre = (*self._water_parameters(ps, hb), sep.near_blocks, sep.bondsep)
        no_ls = getattr(ps, "_lk_ball_no_lockstep", False)
        split = getattr(ps, "_lk_ball_allow_split_backward", False)
        return _pair_parameters(*pre, *tbls, self._max_dis, no_ls, split)


class DunbrackEnergyTerm(EnergyTerm):
    _annotation = "_dunbrack_packed_annotation"
    score_only_in_no_grad = True
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = dev = resolve_device(device)
        super().__init__(param_db=param_db, device=dev)
        gp = DunbrackParamResolver.from_database(param_db.scoring.dun, dev)
        self.global_params = gp
        self.dunbrack_db = list(gp.scoring_db.values())
        self._block_annotation_key = _akey(param_db.scoring.dun)
        self._annotation_key = _akey(gp)

    def get_torsion(
        self, name: str, block_type: RefinedResidueType
    ) -> np.ndarray | None:
        return _dun.dunbrack_torsion(name, block_type)

    def _create_block_attrs(self, bt: RefinedResidueType) -> _dun.DunbrackBlockAttrs:
        return _dun.prepare_dunbrack_block(bt, *self.global_params.block_parameters)

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> _dun.DunbrackBlockAttrs:
        super().setup_block_type(block_type)
        bt, k = block_type, self._block_annotation_key
        fn = partial(self._create_block_attrs, bt)
        return _ann(bt, "_dunbrack_annotation", k, fn, attr="dunbrack_attrs")

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> list[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            blks = [self.setup_block_type(b) for b in pbt.active_block_types]
            packed = _dun.pack_dunbrack_blocks(blks)
            return [_dev_tensor(v, self.device, torch.int32) for v in packed.values()]

        kw = {"block_fields": ("dunbrack_attrs",), "attr": "dunbrack_packed_block_data"}
        return _ann(pbt, self._annotation, self._annotation_key, build, **kw)

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        pk = _scoring_annotation(self, pbt, self._annotation_key)
        conns = pose_stack.inter_residue_connections
        return [conns, pbt.atom_downstream_of_conn, *self.dunbrack_db, *pk]

    def pack_data_keyed_on_block_type(
        self,
        active_block_types: Sequence[RefinedResidueType],
        field_getter: Callable[[RefinedResidueType], np.ndarray | int | None],
        default_fill: int = -1,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        vals = [field_getter(b) for b in active_block_types]
        pk = _dun.pack_dunbrack_field(vals, default_fill)
        return torch.as_tensor(pk, dtype=torch.int32, device=device or self.device)


class _PaletteEnergyTerm(EnergyTerm):
    """Bind shared palette tables with device-aware Torch annotation lifetimes."""

    _block_fields = ()
    score_only_in_no_grad = property(
        lambda self: getattr(self, "value_only_without_gradient", False)
    )

    @staticmethod
    def fit_spline_coefficients(values):
        t = torch.from_numpy(np.ascontiguousarray(values))
        return BSplineInterpolation._coefficients_from_coordinates(t).numpy()

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self._init_preparations(param_db)
        name = self._native.pose_name or self._term_key
        self._annotation, self._host = f"_{name}_annotation", f"{name}_host"

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        tables = self._tables(packed_block_types)
        return tuple(tables.values()) if isinstance(tables, dict) else tables

    def _tables(self, pbt):
        key = _akey(self.param_db, settings=(self.device, *self.preparation_settings))
        if (cached := _ac._cached_annotation(pbt, self._annotation, key)) is not None:
            return cached
        host = self.prepare_native(pbt)
        if self._native.lockstep:
            ts = tuple(_dev_tensor(v, self.device) for v in host)
            return _ac._store_annotation(pbt, self._annotation, key, ts)
        fields = {k: _dev_tensor(v, self.device) for k, v in host.items()}
        for k, v in fields.items():
            setattr(pbt, k, v)
        setattr(pbt, self._host, host)
        kw = {"fields": (*fields, self._host), "block_fields": self._block_fields}
        return _ac._store_annotation(pbt, self._annotation, key, fields, **kw)

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        ps, pbt = pose_stack, pose_stack.packed_block_types
        if not self.applies_to_pose(pbt, ps.block_type_ind):
            return True
        return not self._native.lockstep and not self.active(
            ps.block_type_ind64, ps.inter_residue_connections, self._tables(pbt)
        )

    def _validate_pose(self, pose_stack: PoseStack) -> None:
        bt = pose_stack.block_type_ind64.detach().cpu().numpy()
        conns = pose_stack.inter_residue_connections64.detach().cpu().numpy()
        self.validate(bt, conns, getattr(pose_stack.packed_block_types, self._host))

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        ps, fam = pose_stack, self._native.family
        pbt, conns = ps.packed_block_types, ps.inter_residue_connections
        if fam == "bonded":
            paths = pbt.atom_paths_from_conn
            return [conns, paths, *self.setup_packed_block_types(pbt)]
        if fam == "backbone_torsion":
            bt, ds = ps.block_type_ind, pbt.atom_downstream_of_conn
            return [bt, conns, ds, *self.setup_packed_block_types(pbt)]
        tables = self._tables(pbt)
        if self.validate is not None:
            self._validate_pose(ps)
        connection_atoms = pbt.conn_atom
        return [
            conns,
            *self.native_inputs(
                tables,
                connection_atoms=connection_atoms,
                downstream=lambda: pbt.atom_downstream_of_conn,
            ),
        ]


class DisulfideEnergyTerm(_PaletteEnergyTerm, _ds.DisulfidePreparation):
    _block_fields = ("disulfide_connections",)
    device: torch.device
    score_only_in_no_grad = _cuda_score_only

    def setup_native(self, param_db: ParameterDatabase) -> None:
        db = param_db.scoring.disulfide
        self.global_params = DisulfideGlobalParams.from_database(db, self.device)
        self._block_annotation_key = _akey()

    def setup_block_type(self, block_type: RefinedResidueType) -> np.ndarray:
        super().setup_block_type(block_type)
        bt, k = block_type, self._block_annotation_key
        fn = partial(_ds.disulfide_connections, bt)
        return _ann(bt, "_disulfide_annotation", k, fn, attr="disulfide_connections")

    def prepare_native(self, pbt: PackedBlockTypes) -> dict[str, np.ndarray]:
        blks = map(self.setup_block_type, pbt.active_block_types)
        return self._connection_tables(pbt, blks)

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._tables(packed_block_types)
        return tables["disulfide_conns"], tables["disulfide_bt_is_mirrored"]

    def _parameter_values(self, tables):
        gp = self.global_params
        cols = _ds.disulfide_parameter_columns(gp, torch.ones_like(gp.shift))
        return torch.stack(cols, 1)


class MetalCoordinationEnergyTerm(_PaletteEnergyTerm, MetalCoordinationPreparation):
    check_donors = _PaletteEnergyTerm._validate_pose


class _ResidueEnergyTerm(EnergyTerm):
    """Materialize one shared residue value per type and preserve annotation identity."""

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self.setup_residue(param_db)
        self._reset_residue_cache()
        self._annotation = f"_{self._term_key}_annotation"
        self._field = f"{self._term_key}_weight"
        self._packed_field = f"{self._field}s"

    def _reset_residue_cache(self):
        if isinstance(getattr(self, "ref_weights", None), dict):
            self.ref_weights = dict(self.ref_weights)
        self._padded_values: tuple[torch.Tensor, torch.Tensor] | None = None

    def __copy__(self):
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other._reset_residue_cache()
        return other

    def setup_block_type(self, block_type: RefinedResidueType) -> float:
        val = self.block_type_value(block_type)
        setattr(block_type, self._field, val)
        return val

    @torch.inference_mode(False)
    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> torch.Tensor:
        pbt = packed_block_types

        def build():
            vs = [self.setup_block_type(bt) for bt in pbt.active_block_types]
            return torch.as_tensor(vs, dtype=torch.float32, device=self.device)

        k = self._annotation_key(self.device)
        kw = {"attr": self._packed_field, "block_fields": (self._field,)}
        return _ann(pbt, self._annotation, k, build, **kw)

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(
            _eval_residue_energy_for_pose, _eval_residue_energy_for_rotamers
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        key = self._annotation_key(self.device)
        vals = _scoring_annotation(self, pbt, key)
        bt = pose_stack.block_type_ind64.to(self.device)
        bt = bt.clone() if bt.is_inference() else bt
        if (cached := self._padded_values) is None or cached[0] is not vals:
            cached = self._padded_values = (vals, torch.cat((vals, vals.new_zeros(1))))
        bv = cached[1][bt.clamp_min(-1)]
        pv = bv.sum(dim=1, dtype=torch.float64).to(vals.dtype).unsqueeze(0)
        return [bv, pv, vals]


def _eval_residue_energy_for_pose(*args):
    bv, pv, _, bp = args[13:17]
    score = torch.diag_embed(bv).unsqueeze(0) if bp else pv
    return _sm._coordinate_independent_score(args[0], score, materialize=True), None


def _eval_residue_energy_for_rotamers(*args):
    x, p_ind, bt, n_rots = args[0], args[6], args[7], args[8]
    vals, bp = args[16:18]
    bt64 = bt.to(torch.int64)
    assert x.dtype == vals.dtype
    ref_v = vals[bt64.clamp_min(0)]
    rs = torch.where(bt64 >= 0, ref_v, torch.zeros_like(ref_v)).unsqueeze(0)
    sc, idx = _sm._diagonal_rotamer_scores(rs, p_ind, n_rots.shape[0], bp)
    return _sm._coordinate_independent_score(x, sc, materialize=True), idx


class _WeightedTorsionTransform(torch.autograd.Function):
    """Expose the native angle/plane Jacobian to forward AD and torch.func."""

    @staticmethod
    def forward(atoms):
        with torch.inference_mode(False), torch.enable_grad():
            x = atoms.clone() if atoms.is_inference() else atoms.detach()
            x.requires_grad_()
            vals = torch.ops.tmol_constraint.weighted_torsion(x)
            (ang,) = torch.autograd.grad(vals[0].sum(), x, retain_graph=True)
            (pln,) = torch.autograd.grad(vals[1].sum(), x)
        return vals.detach(), torch.stack((ang, pln))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(jac := output[1])
        ctx.save_for_backward(jac)
        ctx.save_for_forward(jac)

    @staticmethod
    def backward(ctx, upstream, _unused):
        return (ctx.saved_tensors[0] * upstream[..., None, None]).sum(dim=0)

    @staticmethod
    def jvp(ctx, tangent):
        return (ctx.saved_tensors[0] * tangent).sum(dim=(-1, -2)), None

    @staticmethod
    def vmap(info, in_dims, atoms):
        rows = atoms.movedim(in_dims[0], 0)
        v, j = _WeightedTorsionTransform.apply(rows.flatten(0, 1))
        return (v.unflatten(1, sh := rows.shape[:2]), j.unflatten(1, sh)), (1, 1)


def _weighted_torsion(tensor: torch.Tensor) -> torch.Tensor:
    _load_bridge()
    if _sm._has_forward_ad_or_functorch(tensor):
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


@dataclass(frozen=True, slots=True)
class _ConstraintScoringPlan:
    groups: tuple[tuple[Callable, torch.Tensor], ...]
    atoms: torch.Tensor
    pose_rows: torch.Tensor
    fixed_counts: torch.Tensor

    @classmethod
    def build(cls, ps: PoseStack, cs: ConstraintSet):
        groups, atoms, poses = prepare_geometric_constraint_groups(ps, cs)
        dev = ps.device
        idx = _dev_tensor(atoms, dev)
        if idx.numel():
            idx = torch.where(idx < 0, ps.rot_coord_offset[-1] - 1, idx)
        counts = np.bincount(poses, minlength=ps.n_poses)
        w = counts.max(initial=0)
        rows = np.full((ps.n_poses, w), len(poses), np.int64)
        rows[np.arange(w) < counts[:, None]] = np.argsort(poses, kind="stable")
        gs = tuple((fn, _dev_tensor(r, dev)) for fn, r in groups)
        return cls(gs, idx, _dev_tensor(rows, dev), ps.n_rots_for_block)


def _constraint_scores(coords, params, atoms, groups):
    xyz, scores = coords[atoms], coords.new_zeros(len(params))
    for fn, rows in groups:
        vals = _cphys.constraint_scores(fn, xyz[rows], params[rows])
        scores = scores.index_put((rows,), vals.to(scores.dtype))
    return scores


def _empty_constraints(coords, shape):
    z = _sm._coordinate_independent_score(
        coords, coords.new_zeros(shape), materialize=True
    )
    return z, torch.empty((3, 0), dtype=torch.int32, device=coords.device)


def _constraint_candidates(coords, cs, offs, cnts, starts, *, expanded, groups=None):
    if cs is None or cs.n_constraints == 0:
        return _empty_constraints(coords, (1, 0))
    dev = coords.device
    edev = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
    a = (
        cs.constraint_atoms,
        cs.constraint_num_unique_blocks,
        cs.constraint_unique_blocks,
    )
    ins = [*a, offs, cnts, starts, *(() if groups is None else (groups,))]
    _load_bridge()
    op = torch.ops.tmol_constraint.expand_constraint_candidates
    atoms, src, idx = (v.to(dev) for v in op([v.to(edev) for v in ins], expanded))
    funcs = cs.constraint_function_inds[src]
    cbs = (
        (fn, r)
        for i, fn in enumerate(cs.constraint_functions)
        if (r := torch.nonzero(funcs == i).flatten()).numel()
    )
    scores = _constraint_scores(coords, cs.constraint_params[src], atoms, cbs)
    return scores.unsqueeze(0), idx.T


class ConstraintEnergyTerm(EnergyTerm, _cphys.ConstraintFunctions):
    """Score coordinate and geometric constraints attached to a pose stack."""

    device: torch.device
    _constraint_set_type = ConstraintSet
    _constraint_ops = _CONSTRAINT_OPS

    @staticmethod
    def get_torsion_angle_test(tensor: torch.Tensor) -> torch.Tensor:
        _load_bridge()
        return torch.ops.tmol_constraint.get_torsion_angle(tensor)

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        super().__init__(param_db=param_db, device=self.device)

    def block_pair_score_term_is_invariant_zero_off_diagonal(
        self, pose_stack: PoseStack
    ) -> bool:
        return pose_stack.get_constraint_set() is None

    def get_pose_score_term_function(self) -> Callable:
        return self._constraint_pose_scores_positional

    def get_rotamer_score_term_function(self) -> Callable:
        return self.constraint_rotamer_scores

    def constraint_rotamer_scores(self, *args) -> tuple[torch.Tensor, torch.Tensor]:
        coords, *common, cs, _, _ = args
        r = _plan.RotamerScoreInputs(*common)
        a = (r.coord_offset_for_rot, r.n_rots_for_block, r.rot_offset_for_block)
        return _constraint_candidates(
            coords, cs, *a, expanded=True, groups=r.group_for_block
        )

    def _constraint_pose_scores_positional(self, *args):
        return self.constraint_pose_scores(
            *args[:-1], output_block_pair_energies=args[-1]
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[ConstraintSet | _ConstraintScoringPlan | None]:
        ps, cs = pose_stack, pose_stack.get_constraint_set()
        return [cs, None if cs is None else _ConstraintScoringPlan.build(ps, cs)]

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
        bp, cs = output_block_pair_energies, constraint_set
        has_rot = _sparse_rotamers or (
            bp
            and (plan is None or n_rots_for_block is not plan.fixed_counts)
            and n_rots_for_block.numel() > 0
            and n_rots_for_block.max().item() > 1
        )
        n_poses, max_b = first_rot_block_type.shape
        if cs is None or cs.n_constraints == 0:
            sh = (1, 0) if has_rot else (1, n_poses, *((max_b, max_b) if bp else ()))
            return _empty_constraints(coords, sh)
        if plan is None or has_rot:
            a = (rot_coord_offset, n_rots_for_block, rot_offset_for_block)
            vals, idx = _constraint_candidates(coords, cs, *a, expanded=has_rot)
            if has_rot:
                return vals, idx
            scores = vals[0]
        else:
            p = plan
            scores = _constraint_scores(coords, cs.constraint_params, p.atoms, p.groups)
            idx = cs.constraint_unique_blocks.T
        if not bp and plan is not None:
            scores = torch.cat((scores, scores.new_zeros(1)))[plan.pose_rows].sum(dim=1)
        else:
            z = scores.new_zeros((n_poses, max_b, max_b))
            scores = z.index_put_(idx.unbind(), scores, accumulate=True)
            if not bp:
                scores = scores.sum(dim=(1, 2))
        return scores.unsqueeze(0), idx


bind_score_terms(globals(), _PaletteEnergyTerm, _ResidueEnergyTerm, _AtomPairEnergyTerm)
