"""Pluggable scoring and local-minimization backends for docking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext as _nullcontext
import copy
import ctypes as _ctypes
from dataclasses import dataclass, replace
import numbers as _numbers
from typing import Iterator, Optional, Sequence

import attrs
import torch
from torch.utils._mode_utils import no_dispatch as _no_dispatch
from torch.utils._python_dispatch import _len_torch_dispatch_stack as _disp

from tmol.database import ParameterDatabase
from tmol.dock import ligand_dofs as _ld
from tmol.dock._batched_lbfgs import BatchedLBFGS
from tmol.dock._metal_context import (
    ligand_donor_patches,
    ligand_metal_atom_types,
    ligand_variant_atom_maps,
    reachable_metal_blocks,
    released_ligand,
)
from tmol.dock.ligand_dofs import (
    GeneIndex,
    LigandDockingDOFs,
    LigandVariantDOFs,
    build_ligand_docking_dofs,
    merge_ligand_variant_dofs,
    per_pose_fold_forest_and_move_map,
    repeat_docking_dofs,
    select_docking_dofs,
)
from tmol.kinematics import PoseStackKinematicsModule
from tmol.kinematics._kinematics import MinimizerMap, NodeType
from tmol.kinematics.compiled import _compiled_ops as _cops
from tmol.optimization._minimizers import _build_kinforest_network, _run_min
from tmol.pose import repeat_pose_stack
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType
from tmol.score.gridscore import GridScorer, GridSet, build_grid
from tmol.score.gridscore._common import (
    PackedVariantTables,
    _SharedReceptorTerms,
    pack_variant_tables,
    variant_rows,
)
from tmol.score.gridscore._movable import (
    _compact_pose,
    movable_atoms,
    movable_block_mapping,
    resolve_ligand_block,
    sidechain_context_blocks,
    validated_sidechain_blocks,
)
from tmol.score.gridscore.grid import _setup_scoring_parameters
from tmol.score.gridscore.live_hbond import (
    LiveHBondData,
    build_live_hbond_data,
    set_hbond_pose_variants,
)
from tmol.score.gridscore.live_ligand_intra import (
    LiveLigandIntraData,
    build_live_ligand_intra_data,
)
from tmol.score.gridscore.live_lk_ball import (
    LiveLKBallData,
    build_live_lk_ball_data,
    set_lk_ball_pose_variants,
)
from tmol_core.cache import MoveMapSignature, PoseTopologySignature, arrays_equal
from tmol_core.pose.pose_stack import PoseStack

_I64 = torch.int64
_FLOAT_DTYPES = (torch.float32, torch.float64)
_F32_MAX = float(torch.finfo(torch.float32).max)


def _check_weight(value: float, name: str) -> float:
    ok = not isinstance(value, bool) and isinstance(value, _numbers.Real)
    if not ok or not (0.0 <= (v := float(value)) <= _F32_MAX):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return v


def _tver(t: Optional[torch.Tensor]):
    return None if t is None else (id(t), object() if t.is_inference() else t._version)


def _any_inf(*xs) -> bool:
    return torch.is_inference_mode_enabled() or any(
        isinstance(x, torch.Tensor) and x.is_inference() for x in xs
    )


_METAL_ATTRS = (
    "block_type_ind block_type_ind64 "
    "inter_residue_connections inter_residue_connections64"
).split()
_VIEW_SHARED = (
    "grids live_ligand_intra score_function ligand_charges grid_atom_indices "
    "lk_ball_grid kin_dtype cuda_graph ligand_atom_types"
).split()


def _freeze_opt(v, refs: list):
    if isinstance(v, torch.Tensor):
        refs.append(v)
        return ("T", _tver(v), v.dtype, v.shape, v.device)
    if isinstance(v, (int, float, bool, str, bytes, type(None))):
        return (type(v), v)
    if isinstance(v, dict):
        return ("D", frozenset(_freeze_opt(p, refs) for p in v.items()))
    if isinstance(v, (list, tuple, set, frozenset)):
        f = tuple if isinstance(v, (list, tuple)) else frozenset
        return (type(v), f(_freeze_opt(x, refs) for x in v))
    refs.append(v)
    return (type(v), id(v))


def _cpu_contig(t: torch.Tensor) -> torch.Tensor:
    with _no_dispatch() if _disp() else _nullcontext():
        t = t.detach()
        if t.is_neg() or t.is_conj():
            t = t.resolve_neg().resolve_conj()
        return t.contiguous()


def _cpu_bytes(t: torch.Tensor) -> bytes:
    c = _cpu_contig(t)
    n = c.numel() * c.element_size()
    return b"" if n == 0 else _ctypes.string_at(c.data_ptr(), n)


def _tensor_sig(obj, refs: list | None = None, cpu_bytes: bool = False) -> tuple | None:
    T = torch.Tensor
    try:
        items = [(k, v) for k, v in obj.__dict__.items() if isinstance(v, T)]
        if refs is not None:
            refs.extend(v for _, v in items)
        return tuple(
            (k, id(v), v._version, _charges_sig(v) if cpu_bytes else None)
            for k, v in items
        )
    except RuntimeError:
        return None


def _charges_sig(q: torch.Tensor):
    if q.is_inference():
        return object()
    if q.device.type == "cpu" and not isinstance(q, torch._subclasses.FakeTensor):
        try:
            return (q.dtype, q.shape, _cpu_bytes(q))
        except RuntimeError:
            return object()
    return (_tver(q), q.dtype, q.shape, q.device)


def _sf_sig(sf: Optional[ScoreFunction], refs: list):
    if sf is None:
        return None
    twd = getattr(sf, "_trainable_weights", None) or {}
    refs.extend((sf, sf._weights, *twd.values()))
    tw = tuple((k.value, _tver(twd[k])) for k in sorted(twd, key=lambda x: x.value))
    opts = _freeze_opt(sf.term_options, refs) if sf.term_options else ()
    t = (sf._terms_version, sf._options_version, _tver(sf._weights))
    return (id(sf), t, tuple(id(x) for x in sf.all_terms()), tw, opts)


def _intra_sig(d: Optional[LiveLigandIntraData], refs: list):
    if d is None:
        return None
    ps = d.ligand_pose_stack
    ts = (d._weights, d._context_indices, ps.coords, ps.block_coord_offset64)
    ts += (ps.block_type_ind64, ps.inter_residue_connections64)
    refs.extend((d, ps, *ts))
    m = (id(d), id(ps.packed_block_types), d.include_cart_bonded, id(d.param_db))
    vs = tuple(_tver(t) for t in ts)
    return (m, d.context_block_indices, _sf_sig(d.score_function, refs), vs)


def _grid_sig(grids: GridSet) -> tuple | None:
    g, o, c = grids.geometry, grids.geometry.origin, grids.geometry.ligand_com
    if o.is_inference() or c.is_inference() or (ts := _tensor_sig(grids)) is None:
        return None
    h1 = (id(grids), grids.atom_type_names, grids.lk_ball_enabled)
    h2 = (grids.lk_bridge_enabled, g.dims, g.voxel_spacing, g.max_radius)
    return (h1, h2, id(o), o._version, id(c), c._version, ts)


def _has_any_metal(ps: PoseStack, bti: Optional[torch.Tensor] = None) -> bool:
    pbt = ps.packed_block_types
    if (mset := pbt.__dict__.get("_dock_metal_set")) is None:
        mset = frozenset(
            i for i, bt in enumerate(pbt.active_block_types) if bt.metal_sites
        )
        pbt.__dict__["_dock_metal_set"] = mset
    if not mset:
        return False
    b = (ps.block_type_ind64 if bti is None else bti).resolve_neg()
    if b.device.type == "cpu" and not isinstance(b, torch._subclasses.FakeTensor):
        return not mset.isdisjoint(_cpu_contig(b).numpy().ravel().tolist())
    return bool(torch.isin(b, b.new_tensor(sorted(mset))).any())


def _pose_blocks(ps: PoseStack, *, check_conns: bool = False):
    bti, off = ps.block_type_ind64.resolve_neg(), ps.block_coord_offset64.resolve_neg()
    np_, nb = bti.shape if bti.ndim == 2 else (-1, -1)
    sh_ok = off.shape == bti.shape and ps.coords.ndim == 3
    if not (sh_ok and ps.coords.shape[::2] == (np_, 3)):
        raise ValueError("pose coords or block topology shapes do not match")
    pbt, real, dev = ps.packed_block_types, bti >= 0, bti.device
    n_bt, z = len(pbt.active_block_types), bti.new_zeros(1)
    c_bti = bti.clamp(0, max(n_bt - 1, 0))
    blk_n = torch.where(real, (pbt.n_atoms.to(dev) if n_bt else z)[c_bti], 0)
    bad = real & ((off < 0) | (off > ps.coords.shape[1] - blk_n))
    if bool(((bti < -1) | (bti >= n_bt) | bad).any()):
        raise ValueError("pose block types or coordinate offsets are out of range")
    if check_conns:
        c = ps.inter_residue_connections64.resolve_neg()
        if c.shape != (np_, nb, pbt.max_n_conn, 2):
            raise ValueError("inter_residue_connections shape mismatch")
        if c.numel() and not bool((c == -1).all()):
            cb, ci = c[..., 0], c[..., 1]
            n_c = torch.where(real, (pbt.n_conn.to(dev) if n_bt else z)[c_bti], 0)
            slot = torch.arange(c.shape[2], dtype=_I64, device=dev)
            pi = torch.arange(np_, dtype=_I64, device=dev)[:, None, None]
            ok = (cb >= 0) & (cb < nb) & (slot < n_c[..., None])
            dst = n_c[pi, cb.clamp(0, nb - 1)]
            valid = ((cb == -1) & (ci == -1)) | (ok & (ci >= 0) & (ci < dst))
            if not bool(valid.all()):
                raise ValueError("inter_residue_connections out of range")
    return bti, off, real, blk_n


@dataclass(frozen=True)
class MinimizationResult:
    """Minimized pose stack and optimizer-authored freed-DOF genes."""

    pose_stack: PoseStack
    genes: Optional[torch.Tensor]
    masked_dofs: Optional[torch.Tensor] = None
    energies: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class LigandVariantAtoms:
    """One ligand block type's union-slot atom indices, grid types, and charges."""

    local_atom: torch.Tensor
    grid_index: torch.Tensor
    charges: torch.Tensor
    grid_present: torch.Tensor


def _build_gene_index(ps, dofs, forest, mask, dtype, lnodes=None, variants=None):
    fn = GeneIndex.build if variants is None else GeneIndex.build_union
    return fn(ps, dofs if variants is None else variants, forest, mask, dtype, lnodes)


def _live_pose_tables(scorer: GridScorer) -> list[tuple[torch.Tensor, ...]]:
    return [d._pose_tables() for d in (scorer.live_hbond, scorer.live_lk_ball) if d]


def _docking_site(ref_ps, ligand, param_db, flex, metal_ctx, vspace, bpad):
    """Resolve ligand, flexible sidechains, reachable metals, and complete types."""
    if ref_ps.n_poses != 1:
        raise ValueError("a docking backend is built from one reference pose")
    lb = resolve_ligand_block(ref_ps, ligand)
    ref = released_ligand(ref_ps, lb)
    sc = tuple(validated_sidechain_blocks(ref, lb, () if flex is None else flex))
    rm = (
        reachable_metal_blocks(ref, lb, voxel_spacing=vspace, bbox_padding=bpad)
        if metal_ctx
        else ()
    )
    metals, complete = tuple(rm), None
    if metals:
        from tmol.io.details._canonical_details import _with_donor_patches

        patches = ligand_donor_patches(ref, lb, param_db.chemical)
        patched = _with_donor_patches(ref.packed_block_types, patches)
        if patched is not ref.packed_block_types:
            ref, complete = attrs.evolve(ref, packed_block_types=patched), patched
    return ref, lb, sc, metals, complete


def _checked_energies(energies, n_poses, label):
    if energies.shape != (n_poses,):
        raise RuntimeError(f"{label} {tuple(energies.shape)}; expected {(n_poses,)}")
    return energies


class ScoringBackend(ABC):
    """Scoring and local-minimization contract used by the docking loop."""

    ligand_block: int
    sidechain_blocks: tuple[int, ...] = ()
    metal_blocks: tuple[int, ...] = ()
    param_db: Optional[ParameterDatabase] = None
    _rep_scale: float = 1.0

    def _init_common(self, lb, param_db, kin_dtype, sc, metals, complete) -> None:
        self.ligand_block, self.param_db, self.kin_dtype = lb, param_db, kin_dtype
        self.sidechain_blocks = tuple(int(b) for b in sc)
        self.metal_blocks = tuple(int(b) for b in metals)
        self.complete_block_types, self._complete_on = complete, {}
        self._single_variant_dofs, self.ligand_variant_dofs = {}, None
        self._rep_scale = 1.0

    def _on_complete(self, ps: PoseStack) -> PoseStack:
        if self.complete_block_types is None:
            return ps
        if (c := self._complete_on.get(ps.device)) is None:
            c = self._complete_on[ps.device] = self.complete_block_types.to(ps.device)
        return attrs.evolve(ps, packed_block_types=c)

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "ScoringBackend", tuple[int, ...]]:
        """Return ``(search_pose, search_backend, sidechain_blocks)`` for the GA."""
        return pose_stack, self, tuple(self.sidechain_blocks)

    def _apply_rep_scale(self) -> None:
        pass

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block (the GA packing ramp)."""
        val = _check_weight(scale, "rep_scale")
        if type(self)._apply_rep_scale is ScoringBackend._apply_rep_scale:
            yield
            return
        prev = self._rep_scale
        try:
            self._rep_scale = val
            self._apply_rep_scale()
            yield
        finally:
            self._rep_scale = prev
            self._apply_rep_scale()

    def set_ligand_variants(
        self, variants: "LigandVariantDOFs", pose_stack: PoseStack
    ) -> None:
        """Register the ligand block types this search can reach."""

    def apply_pose_variants(self, pose_stack: PoseStack) -> None:
        """Point the scorer at the ligand form each pose holds."""

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Score the ligand's bonds to receptor metals at ``weight``."""

    @abstractmethod
    def score(self, pose_stack: PoseStack) -> torch.Tensor:
        """Return the total energy of each pose as a ``[n_poses]`` tensor."""

    @abstractmethod
    def minimize(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        *,
        maxiter: Optional[int] = None,
        initial_raw_dofs: Optional[torch.Tensor] = None,
    ) -> MinimizationResult:
        """Minimize and return coordinates plus the final freed-DOF gene."""


class ExactBackend(ScoringBackend):
    """Continuous beta2016 scoring and whole-complex minimization."""

    def __init__(
        self,
        ligand_block: int,
        *,
        sidechain_blocks: Sequence[int] = (),
        metal_blocks: Sequence[int] = (),
        complete_block_types: PackedBlockTypes | None = None,
        kin_dtype: Optional[torch.dtype] = None,
        param_db: Optional[ParameterDatabase] = None,
        value_only_line_search: bool = False,
    ) -> None:
        if kin_dtype not in (None, torch.float32, torch.float64):
            raise ValueError("kin_dtype must be torch.float32 or torch.float64")
        args = (ligand_block, param_db, kin_dtype, sidechain_blocks, metal_blocks)
        self._init_common(*args, complete_block_types)
        self.value_only_line_search = value_only_line_search
        self._score_functions: dict[torch.device, ScoreFunction] = {}
        self._base_weights, self._metal_weight = {}, None

    @classmethod
    def from_pose_stack(
        cls,
        reference_pose_stack: PoseStack,
        ligand: int | str | torch.Tensor,
        param_db: ParameterDatabase,
        *,
        flexible_residues: Sequence[int] | None = None,
        voxel_spacing: float = 0.25,
        bbox_padding: float = 4.0,
        kin_dtype: Optional[torch.dtype] = None,
        metal_context: bool = True,
        value_only_line_search: bool = False,
    ) -> "ExactBackend":
        """Build an exact continuous backend for one ligand of a complex."""
        site = (reference_pose_stack, ligand, param_db, flexible_residues)
        _, lb, sc, metals, comp = _docking_site(
            *site, metal_context, voxel_spacing, bbox_padding
        )
        return cls(
            lb,
            param_db=param_db,
            sidechain_blocks=sc,
            metal_blocks=metals,
            complete_block_types=comp,
            kin_dtype=kin_dtype,
            value_only_line_search=value_only_line_search,
        )

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "ExactBackend", tuple[int, ...]]:
        """The whole complex, on the block types every bound form needs."""
        return self._on_complete(pose_stack), self, self.sidechain_blocks

    def _score_function(self, device: torch.device) -> ScoreFunction:
        dev = torch.device(device)
        if (sfxn := self._score_functions.get(dev)) is None:
            pdb = self.param_db or ParameterDatabase.get_default()
            beta = beta2016_score_function(device=dev, param_db=pdb)
            sfxn = ScoreFunction(pdb, device=dev)
            for st in beta.all_score_types():
                if w := float(beta.get_weight(st)):
                    sfxn.set_weight(st, w)
            self._base_weights = {
                st: float(beta.get_weight(st))
                for st in (ScoreType.fa_ljrep, ScoreType.metal_coordination)
            }
            self._apply_weights(sfxn)
            self._score_functions[dev] = sfxn
        return sfxn

    def _apply_weights(self, sfxn: ScoreFunction) -> None:
        bw, mw = self._base_weights, self._metal_weight
        sfxn.set_weight(ScoreType.fa_ljrep, bw[ScoreType.fa_ljrep] * self._rep_scale)
        mc = ScoreType.metal_coordination
        sfxn.set_weight(mc, bw[mc] if mw is None else mw)

    def _apply_rep_scale(self) -> None:
        for sfxn in self._score_functions.values():
            self._apply_weights(sfxn)

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Score the ligand's metal bonds at ``weight``."""
        with torch.inference_mode(False):
            val, prev = _check_weight(weight, "metal weight"), self._metal_weight
            saved = [
                (
                    sf,
                    sf._weights.clone(),
                    dict(sf._trainable_weights),
                    list(sf._by_channel),
                )
                for sf in self._score_functions.values()
            ]
            try:
                self._metal_weight = val
                self._apply_rep_scale()
            except Exception:
                self._metal_weight = prev
                for sf, wb, tw, bc in saved:
                    sf._weights.copy_(wb)
                    sf._trainable_weights = tw
                    if any(a is not b for a, b in zip(sf._by_channel, bc)):
                        sf._by_channel[:] = bc
                        sf._invalidate_terms()
                    sf._weights_tensor = None
                raise

    def set_ligand_variants(
        self, variants: "LigandVariantDOFs", pose_stack: PoseStack
    ) -> None:
        """Record the ligand forms this search can reach."""
        self.ligand_variant_dofs = variants

    def _minimized_variants(
        self, ps: PoseStack, dofs: LigandDockingDOFs
    ) -> Optional[LigandVariantDOFs]:
        if self.ligand_variant_dofs is None:
            return None
        pres = set(ps.block_type_ind64[:, dofs.ligand_block].tolist())
        if len(pres) == 1:
            return None
        if unk := sorted(pres - set(self.ligand_variant_dofs.dofs)):
            raise ValueError(f"ligand block types {unk} have no docking DOFs")
        return self.ligand_variant_dofs

    def score(self, pose_stack: PoseStack) -> torch.Tensor:
        """Score a PoseStack with the weighted continuous beta2016 function."""
        sfxn = self._score_function(pose_stack.device)
        with torch.no_grad():
            e = sfxn.render_whole_pose_scoring_module(pose_stack)(pose_stack.coords)
        return _checked_energies(
            e, pose_stack.n_poses, "continuous whole-pose scorer returned shape"
        )

    def minimize(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        *,
        maxiter: Optional[int] = None,
        initial_raw_dofs: Optional[torch.Tensor] = None,
    ) -> MinimizationResult:
        """Run docking-DOF minimization and return optimizer-authored genes."""
        ps, dofs = pose_stack, docking_dofs
        variants = self._minimized_variants(ps, dofs)
        ff, mm = (
            (dofs.fold_forest, dofs.move_map)
            if variants is None
            else per_pose_fold_forest_and_move_map(
                ps, dofs.ligand_block, sidechain_blocks=dofs.sidechain_blocks
            )
        )
        dt = self.kin_dtype or ps.coords.dtype
        sf = self._score_function(ps.device)
        kf = _build_kinforest_network(ps, sf, ff, mm, kin_dtype=dt)
        if initial_raw_dofs is not None:
            kf._set_initial_dofs(initial_raw_dofs)
        kw = {"value_only_line_search": self.value_only_line_search}
        if maxiter is not None:
            kw["max_iter"] = maxiter
        minimized = _run_min(kf, optimizer_kwargs=kw)
        minimized.coords = minimized.coords.detach()
        raw = kf.full_dofs.detach().clone()
        raw.reshape(-1)[kf._dof_flat_idx] = kf.masked_dofs.detach()
        f = kf.kin_module.kmd.forest
        gi = _build_gene_index(ps, dofs, f, kf.dof_mask, raw.dtype, None, variants)
        genes = gi.genes_from_raw_dofs(raw).to(dtype=ps.coords.dtype).detach()
        return MinimizationResult(minimized, genes, kf.masked_dofs.detach().clone())


class _LightweightGridObjective:
    """Ligand-grid energy and analytic docking-DOF gradient of a population."""

    def __init__(
        self,
        backend: "GridBackend",
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        kin_dtype: torch.dtype,
        initial_raw_dofs: Optional[torch.Tensor],
        variants: Optional[LigandVariantDOFs] = None,
    ) -> None:
        ps, dofs, dev = pose_stack, docking_dofs, pose_stack.device
        self.backend, self.pose_stack, self.docking_dofs = backend, ps, dofs
        self.kin_dtype, self.variants = kin_dtype, variants
        kin = PoseStackKinematicsModule(ps, dofs.fold_forest)
        self.forest = kin.kmd.forest
        self.dof_mask = MinimizerMap(ps, kin.kmd, dofs.move_map).dof_mask
        id2n, lb = _ld._forest_id_to_node(ps, self.forest.id), dofs.ligand_block

        def bnodes(blk, amap=None):
            n = ps.block_type(0, blk).n_atoms
            return _ld._block_kinforest_nodes(
                ps, blk, n, self.forest.id, amap, id_to_node=id2n
            )

        self.ligand_nodes = bnodes(lb, backend.ligand_local_atom_map(ps))
        self.scan_f = (kin.nodes_f, kin.scans_f, kin.gens_f)
        self.scan_b = (kin.nodes_b, kin.scans_b, kin.gens_b)
        self.kintree = kin.kinforest

        self.dof_flat_idx, width = self._freed_dofs(ps)
        if width is None:
            nid = self.dof_flat_idx // self.dof_mask.shape[1]
            self.segment_ids = (self.forest.id[nid] // ps.max_n_pose_atoms).long()
        else:
            self.segment_ids = torch.arange(ps.n_poses, device=dev).repeat_interleave(
                width
            )
        if bool((self.segment_ids < 0).any()):
            raise ValueError("root node DOFs cannot be minimized")
        n_nodes = int(self.forest.id.shape[0])
        self.full_dofs = torch.empty((n_nodes, 9), dtype=kin_dtype, device=dev)
        self.reset_inputs(ps, initial_raw_dofs)

        self.ligand_atom_indices = backend._ligand_atom_indices(ps, lb)
        self.sidechain_nodes, self.sidechain_atom_indices = (
            _ld._sidechain_coordinate_indices(ps, dofs, self.forest, id_to_node=id2n)
        )
        mn = self.ligand_nodes
        if backend.sidechain_blocks or backend.metal_blocks:
            blks = [mn if b == lb else bnodes(b) for b in range(ps.max_n_blocks)]
            mn = torch.cat(blks, dim=1)
        self.movable_nodes, self.movable_present = mn, mn >= 0
        self.movable_all_present = bool(self.movable_present.all())
        self.ligand_all_present = (
            self.movable_all_present
            if mn is self.ligand_nodes
            else bool((self.ligand_nodes >= 0).all())
        )
        self._gene_index: Optional[GeneIndex] = None
        if not self.movable_all_present:
            pf = self.movable_present.flatten().nonzero().view(-1)
            self.movable_present_flat = pf
            self.movable_present_nodes = mn.reshape(-1)[pf]
        self._movable_nodes_clamped = mn.clamp(min=0)
        self._movable_nodes_flat = mn.reshape(-1)
        seq = torch.arange(1, n_nodes, dtype=mn.dtype, device=mn.device)
        contig = (
            self.movable_all_present
            and mn.numel() == n_nodes - 1
            and bool(torch.equal(self._movable_nodes_flat, seq))
        )
        self._movable_contiguous_1_to_n = contig
        self._coord_grad_buf: Optional[torch.Tensor] = (
            torch.zeros((n_nodes, 3), dtype=kin_dtype, device=dev) if contig else None
        )
        tpl = self._build_batched_kin_template(ps)
        fwd, bwd, tail = (self.scan_f, self.scan_b, ()) if tpl is None else tpl
        self._forward, self._deriv = (
            (_cops._forward_with_ht_op, _cops._kin_deriv_op)
            if tpl is None
            else (_cops._forward_with_ht_batched_op, _cops._kin_deriv_batched_op)
        )
        self._forward_args = (*fwd, self.kintree, *tail)
        self._deriv_args = (*bwd, self.kintree, *tail)

    def _build_batched_kin_template(self, ps: PoseStack):
        """Extract verified single-pose scans for warp-per-pose CUDA kinematics."""
        np_, nn = int(ps.n_poses), int(self.full_dofs.shape[0])
        if ps.device.type != "cuda" or np_ < 2 or nn <= 1 or (nn - 1) % np_:
            return None
        app = (nn - 1) // np_
        limit = 128 if self.kin_dtype == torch.float32 else 64
        if not (0 < app <= limit) or int(self.kintree[0, 1]) != int(NodeType.root):
            return None
        if fwd := self._extract_uniform_scan_template(*self.scan_f, np_, app, False):
            bwd = self._extract_uniform_scan_template(*self.scan_b, np_, app, True)
            return None if bwd is None else (fwd, bwd, (np_, app))
        return None

    @staticmethod
    def _extract_uniform_scan_template(
        nodes, scans, gens, n_poses: int, atoms_per_pose: int, is_backward: bool
    ):
        gcpu = gens.to(device="cpu", dtype=torch.int32).tolist()
        pidx = torch.arange(n_poses, dtype=nodes.dtype, device=nodes.device)
        prow = (n_poses - 1) - pidx if is_backward else pidx
        nparts, sparts, grows, cnn, csc = [], [], [[0, 0]], 0, 0
        shift0 = (n_poses - 1) * atoms_per_pose if is_backward else 0
        for (ns, ss), (ne, se) in zip(gcpu, gcpu[1:]):
            nn, nsc = ne - ns, se - ss
            if nn == 0 and nsc == 0:
                continue
            if nn <= 0 or nsc <= 0 or nn % n_poses or nsc % n_poses:
                return None
            pnn, psc = nn // n_poses, nsc // n_poses
            gn = nodes[ns:ne].reshape(n_poses, pnn)
            gs = scans[ss:se].reshape(n_poses, psc)
            s0 = gs[0]
            if int(s0[0]) != 0 or not torch.equal(gs, s0[None] + (pidx * pnn)[:, None]):
                return None
            n0 = torch.where(gn[0] == 0, gn[0], gn[0] - shift0)
            sh = (prow * atoms_per_pose)[:, None]
            exp = torch.where(n0[None] == 0, n0[None], n0[None] + sh)
            bad = (n0 < 0) | (n0 > atoms_per_pose)
            if bool(bad.any()) or not torch.equal(gn, exp):
                return None
            nparts.append(n0)
            sparts.append(s0)
            cnn, csc = cnn + pnn, csc + psc
            grows.append([cnn, csc])
        if not (0 < len(grows) - 1 <= 32):
            return None
        return (
            torch.cat(nparts).to(dtype=torch.int32).contiguous(),
            torch.cat(sparts).to(dtype=torch.int32).contiguous(),
            torch.tensor(grows, dtype=torch.int32, device="cpu"),
        )

    def _freed_dofs(self, pose_stack: PoseStack):
        """Flat freed-DOF indices, padded to equal per-pose width for variant mixes."""
        ncols = self.dof_mask.shape[1]
        flat = self.dof_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if pose_stack.n_poses == 1:
            return flat, None
        pof = (self.forest.id[flat // ncols] // pose_stack.max_n_pose_atoms).long()
        cnt = torch.bincount(pof.clamp(min=0), minlength=pose_stack.n_poses)
        if bool((cnt == cnt[0]).all()):
            return flat, None
        bond = torch.nonzero(self.forest.doftype != int(NodeType.jump))
        if bond.numel() == 0:
            raise ValueError("no bond node to park a padded DOF on")
        dead, w = int(bond[0]) * ncols + ncols - 1, int(cnt.max())
        padded = [
            r if r.numel() == w else torch.cat((r, r.new_full((w - r.numel(),), dead)))
            for p in range(pose_stack.n_poses)
            for r in (flat[pof == p],)
        ]
        return torch.cat(padded), w

    def _forward_kinematics(self, masked_dofs: torch.Tensor):
        exp = self.initial_masked_dofs.shape
        if masked_dofs.shape != exp:
            raise ValueError(
                f"masked DOFs have shape {tuple(masked_dofs.shape)}; expected {tuple(exp)}"
            )
        self.full_dofs.view(-1).index_copy_(0, self.dof_flat_idx, masked_dofs.detach())
        return self._forward(self.full_dofs, *self._forward_args)

    def energy_and_gradient(
        self, masked_dofs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            kc, hts = self._forward_kinematics(masked_dofs)
            mcoords = (
                kc[1:].view(*self.movable_nodes.shape, 3)
                if self._movable_contiguous_1_to_n
                else kc[self._movable_nodes_clamped]
            )
            be = self.backend
            energies, grads = be._score_ligand_coordinates_with_gradients(mcoords)
            fg = grads.reshape(-1, 3)
            if self._movable_contiguous_1_to_n:
                cgrads = self._coord_grad_buf
                cgrads[1:].copy_(fg)
            else:
                cgrads = torch.zeros_like(kc)
                if self.movable_all_present:
                    cgrads[self._movable_nodes_flat] = fg
                else:
                    cgrads[self.movable_present_nodes] = fg[self.movable_present_flat]
            dgrads = self._deriv(cgrads, hts, self.full_dofs, *self._deriv_args)
            return energies, dgrads.reshape(-1)[self.dof_flat_idx]

    def reset_inputs(
        self, pose_stack: PoseStack, initial_raw_dofs: Optional[torch.Tensor]
    ) -> None:
        """Rebind coordinates and starting DOFs on a cached objective."""
        self.pose_stack = pose_stack
        if initial_raw_dofs is not None:
            exp = (self.forest.id.shape[0], 9)
            if initial_raw_dofs.shape != exp:
                raise ValueError(
                    "initial raw DOF shape does not match the minimizer: "
                    f"{tuple(initial_raw_dofs.shape)} != {exp}"
                )
            src = initial_raw_dofs.detach().to(dtype=self.kin_dtype)
        else:
            inv = _ld._inverse_dofs_from_forest(pose_stack, self.forest, self.kin_dtype)
            src = inv.detach()
        self.full_dofs.copy_(src)
        del src
        self.initial_masked_dofs = self.full_dofs.reshape(-1)[self.dof_flat_idx]

    def final_result(self, masked_dofs: torch.Tensor) -> MinimizationResult:
        """Build output coordinates and gene directly from final raw DOFs."""
        ps = self.pose_stack
        with torch.no_grad():
            coords = _ld._scatter_kin_coords(
                ps.coords.detach(),
                self._forward_kinematics(masked_dofs)[0],
                self.ligand_nodes,
                self.ligand_atom_indices,
                all_ligand_present=self.ligand_all_present,
                sidechain_nodes=self.sidechain_nodes,
                sidechain_atom_indices=self.sidechain_atom_indices,
            )
            if self._gene_index is None:
                a = (ps, self.docking_dofs, self.forest, self.dof_mask)
                self._gene_index = _build_gene_index(
                    *a, self.full_dofs.dtype, self.ligand_nodes, self.variants
                )
            genes = self._gene_index.genes_from_raw_dofs(self.full_dofs)
            genes = genes.to(dtype=ps.coords.dtype).detach()
        return MinimizationResult(
            attrs.evolve(ps, coords=coords), genes, masked_dofs.detach().clone()
        )


def variant_docking_dofs(
    backend, pose: PoseStack, ligand_block: int, sidechain_blocks, n_poses: int
) -> LigandDockingDOFs:
    """Repeat cached DOFs for this ligand block type over ``n_poses``."""
    sc = tuple(sidechain_blocks)
    key = (int(pose.block_type_ind64[0, ligand_block]), sc, ligand_block)
    if key not in backend._single_variant_dofs:
        backend._single_variant_dofs[key] = build_ligand_docking_dofs(
            pose, ligand_block, sidechain_blocks=sc
        )
    return repeat_docking_dofs(backend._single_variant_dofs[key], n_poses)


def _same_bufs(buffers: Optional[tuple], values: Optional[tuple]) -> bool:
    if buffers is None or values is None or len(buffers) != len(values):
        return False
    return all(
        (b.shape, b.dtype, b.device) == (v.shape, v.dtype, v.device)
        for b, v in zip(buffers, values)
    )


def _write_into(
    buffers: Optional[tuple], values: Optional[tuple], *, atomic: bool = False
) -> Optional[tuple]:
    """Copy into matching buffers, otherwise return ``values``."""
    if not _same_bufs(buffers, values):
        return values
    done = []
    try:
        for b, v in zip(buffers, values):
            if atomic:
                done.append((b, b.clone()))
            b.copy_(v)
    except Exception:
        for b, o in reversed(done):
            b.copy_(o)
        raise
    return buffers


def _tile_fixed_dofs(dest, fixed_dofs, n_poses, n_trials, pose_major) -> None:
    dest[:1].copy_(fixed_dofs[:1])
    if pose_major:
        pp = fixed_dofs[1:].reshape(n_poses, -1, fixed_dofs.size(1))
        dest[1:].view(n_poses, n_trials, *pp.shape[1:]).copy_(pp[:, None])
    else:
        dest[1:].view(n_trials, *fixed_dofs[1:].shape).copy_(fixed_dofs[1:])


class _PopulationMinimizer:
    """Batched L-BFGS over ``n_trials`` line-search candidates of every pose."""

    def __init__(
        self,
        backend: "GridBackend",
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        kin_dtype: torch.dtype,
        pose_objective: _LightweightGridObjective,
    ) -> None:
        ps, cuda = pose_stack, pose_stack.device.type == "cuda"
        nt, np_ = (4 if cuda else 2), ps.n_poses
        scorer = backend._scorer(ps.device, kin_dtype)
        pm = self.pose_major = backend._use_pose_major(ps, scorer)
        rows = list(range(np_))
        crows = [p for p in rows for _ in range(nt)] if pm else rows * nt
        cands = repeat_pose_stack(ps, nt) if np_ == 1 else ps[crows]
        cvars = None
        if backend.ligand_variant_dofs is not None:
            sc, lb = tuple(docking_dofs.sidechain_blocks), docking_dofs.ligand_block
            ht, pres = _ld._host_block_types(cands, lb)
            cache, dofs = backend._candidate_variant_cache, {}
            for i in pres:
                k = (cands.n_poses, i, sc, lb)
                if k not in cache:
                    cache[k] = variant_docking_dofs(
                        backend, cands.split(ht.index(i)), lb, sc, cands.n_poses
                    )
                dofs[i] = cache[k]
            cvars = merge_ligand_variant_dofs(
                dofs, cands.packed_block_types.active_block_types, cands.device
            )
        dd = docking_dofs
        cdofs = select_docking_dofs(dd, crows) if cvars is None else cvars.reference
        fd = pose_objective.full_dofs
        craw = fd.new_empty((1 + nt * (fd.shape[0] - 1), fd.shape[1]))
        _tile_fixed_dofs(craw, fd, np_, nt, pm)
        obj = self.objective = _LightweightGridObjective(
            backend, cands, cdofs, kin_dtype, craw, variants=cvars
        )
        can_reset = (
            nt > 1
            and np_ % scorer._type_table.size(0) == 0
            and all(np_ % tbls[0].size(0) == 0 for tbls in _live_pose_tables(scorer))
        )
        robj = pose_objective if can_reset else None
        self.reset_objective, self.n_trials = robj, nt
        shp = (np_, nt) if pm else (nt, np_)

        def evaluate(x):
            e, g = obj.energy_and_gradient((x if pm else x.transpose(0, 1)).reshape(-1))
            e, g = e.reshape(shp).to(x.dtype), g.reshape(*shp, -1)
            return (e, g) if pm else (e.transpose(0, 1), g.transpose(0, 1))

        def eval_init(x):
            e, g = robj.energy_and_gradient(x.reshape(-1))
            return e.to(x.dtype), g.reshape(np_, -1)

        init = obj.initial_masked_dofs.reshape(*shp, -1)
        self.lbfgs = BatchedLBFGS(
            evaluate,
            init[:, 0] if pm else init[0],
            n_trials=nt,
            graph=backend.cuda_graph and cuda,
            evaluate_initial=None if robj is None else eval_init,
        )

    def minimize(
        self, fixed_dofs: torch.Tensor, x0: torch.Tensor, max_iter: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minimize freed DOFs ``x0`` given the population’s raw ``fixed_dofs``."""
        args = (x0.size(0), self.n_trials, self.pose_major)
        _tile_fixed_dofs(self.objective.full_dofs, fixed_dofs, *args)
        robj = self.reset_objective
        if robj is not None and robj.full_dofs.data_ptr() != fixed_dofs.data_ptr():
            robj.full_dofs.copy_(fixed_dofs)
        x = self.lbfgs.minimize(x0, max_iter, check_every=32 if x0.is_cuda else 10)
        return x, self.lbfgs.f.clone()


def _scorer_uniform_sig(scorer: GridScorer) -> tuple:
    return (
        scorer._type_table.size(0) == 1,
        scorer._intra_packing is None,
        tuple(
            None if d is None else d._pose_tables()[0].size(0) == 1
            for d in (scorer.live_hbond, scorer.live_lk_ball)
        ),
    )


class GridBackend(ScoringBackend):
    """Rigid-receptor grid plus live hbond, intra, LK-ball, and batched L-BFGS."""

    def __init__(
        self,
        grids: GridSet,
        ligand_block: int,
        ligand_atom_types: tuple[str, ...],
        ligand_charges: torch.Tensor,
        *,
        score_function: Optional[ScoreFunction] = None,
        kin_dtype: Optional[torch.dtype] = None,
        live_hbond: Optional[LiveHBondData] = None,
        live_ligand_intra: Optional[LiveLigandIntraData] = None,
        live_lk_ball: Optional[LiveLKBallData] = None,
        sidechain_blocks: tuple[int, ...] = (),
        context_blocks: tuple[int, ...] = (),
        metal_blocks: tuple[int, ...] = (),
        complete_block_types: PackedBlockTypes | None = None,
        grid_atom_indices: Optional[torch.Tensor] = None,
        movable_n_atoms: Optional[int] = None,
        param_db: Optional[ParameterDatabase] = None,
        lk_ball_grid: bool = False,
        cuda_graph: bool = True,
    ) -> None:
        args = (ligand_block, param_db, kin_dtype, sidechain_blocks, metal_blocks)
        self._init_common(*args, complete_block_types)
        self.grids, self.ligand_atom_types = grids, tuple(ligand_atom_types)
        self.ligand_charges = ligand_charges.detach().to("cpu", torch.float64)
        self.live_hbond, self.live_ligand_intra = live_hbond, live_ligand_intra
        self.live_lk_ball, self.lk_ball_grid = live_lk_ball, lk_ball_grid
        self.score_function, self.cuda_graph = score_function, cuda_graph
        self.context_blocks = tuple(context_blocks)
        self.grid_atom_indices = grid_atom_indices
        self.movable_n_atoms = movable_n_atoms or len(ligand_atom_types)
        self._candidate_variant_cache, self.ligand_variants = {}, {}
        self._minimizers, self._scorers, self._atom_index_cache = {}, {}, {}
        self._pose_atom_state = self._pose_intra_state = self._search_view = None
        self._saved_view_key = self._packed_ligand_variants = None
        self._ligand_variant_rows_cache = self._active_scorer = None
        self._metal_render, self._grids_sig, self._charges_sig = 0, None, None
        with torch.inference_mode(False):
            lp = ((live_hbond, "variant_sites"), (live_lk_ball, "variant_waters"))
            self._base_live_tables = tuple(
                (
                    tuple(t.clone() for t in d._pose_tables())
                    if d and getattr(d, a)
                    else None
                )
                for d, a in lp
            )
        self._clear_metal()

    def _clear_metal(self) -> None:
        self._metal_module = self._metal_stack = self._metal_shape = None
        self._metal_index = self._metal_present = None
        self._metal_n_poses, self._metal_max_atoms, self._metal_weight = 0, 0, 0.0

    def _is_plain_view(self) -> bool:
        return not (self._metal_module or self.ligand_variants or self._pose_atom_state)

    def _live_pair_sig(self, refs: list) -> tuple:
        out = []
        for d in (self.live_hbond, self.live_lk_ball):
            if d is None:
                out.append(None)
                continue
            refs.append(d)
            ts = _tensor_sig(d, refs, cpu_bytes=True)
            out.append(object() if ts is None else (id(d), d.n_ligand_atoms, ts))
        return tuple(out)

    def _view_key(self, refs: list | None = None) -> tuple:
        r = [] if refs is None else refs
        gs, q = _grid_sig(self.grids), self.ligand_charges
        r.extend((self.grids, q, self.grid_atom_indices))
        cfg = (self.lk_ball_grid, self.kin_dtype, self.cuda_graph)
        qsig = (id(q), _charges_sig(q), _tver(self.grid_atom_indices))
        return (
            object() if gs is None else gs,
            *self._live_pair_sig(r),
            _intra_sig(self.live_ligand_intra, r),
            (*cfg, self.ligand_atom_types),
            qsig,
            _sf_sig(self.score_function, r),
        )

    def _cache_search_view(self, sb: "GridBackend") -> None:
        if not (svk := sb._saved_view_key) or torch.is_inference_mode_enabled():
            return
        if any(getattr(sb, a) is not getattr(self, a) for a in _VIEW_SHARED):
            return
        refs, srefs = [], []
        key = self._view_key(refs)
        if svk[:2] == (key, sb._live_pair_sig(srefs)):
            self._search_view = (key, sb, tuple(refs))

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "GridBackend", tuple[int, ...]]:
        """Compact ligand(+flexible sidechain) pose the GA searches over."""
        ps = self._on_complete(pose_stack)
        sources, compact_sc, _ = movable_block_mapping(
            ps, self.ligand_block, self.sidechain_blocks, self.metal_blocks
        )
        refs: list = []
        key, sv = self._view_key(refs), self._search_view
        self._search_view = None
        if (
            sv is not None
            and sv[0] == key
            and sv[1]._is_plain_view()
            and self._is_plain_view()
            and all(getattr(sv[1], a) is getattr(self, a) for a in _VIEW_SHARED)
            and sv[1]._saved_view_key is not None
            and sv[1]._saved_view_key[:2] == (key, sv[1]._live_pair_sig([]))
        ):
            sb = sv[1]
            if sb._rep_scale != self._rep_scale:
                sb._rep_scale = self._rep_scale
                sb._apply_rep_scale()
        else:
            sb, srefs = self.for_ligand_block(0), []
            skey = sb._live_pair_sig(srefs)
            sb._saved_view_key = (key, skey, tuple(refs), tuple(srefs))
        return _compact_pose(ps, sources), sb, compact_sc

    def for_ligand_block(self, ligand_block: int) -> "GridBackend":
        """Return a lightweight view targeting another ligand block index."""
        with torch.inference_mode(False):
            self._check_grids()
            out = copy.copy(self)
            out.ligand_block = ligand_block
            out._search_view = out._saved_view_key = out._active_scorer = None
            out._packed_ligand_variants = out._ligand_variant_rows_cache = None
            out._minimizers, out._scorers = {}, {}
            out._atom_index_cache, out._candidate_variant_cache = {}, {}
            for a in ("live_hbond", "live_lk_ball"):
                if (d := getattr(self, a)) is not None:
                    fs = {n: getattr(d, n).clone() for n in d._variant_fields}
                    setattr(out, a, replace(d, **fs))
            for a in ("_complete_on", "_single_variant_dofs", "ligand_variants"):
                setattr(out, a, dict(getattr(self, a)))
            for a in ("_pose_atom_state", "_pose_intra_state"):
                if (v := getattr(self, a)) is not None:
                    setattr(out, a, tuple(t.clone() for t in v))
            if self._metal_stack and self._metal_module:
                out._clear_metal()
                out.set_metal_term(self._metal_stack, self._metal_weight)
            return out

    @staticmethod
    def pocket_grids(
        pose_stack: PoseStack,
        ligand: int | str | torch.Tensor,
        param_db: ParameterDatabase,
        *,
        score_function: Optional[ScoreFunction] = None,
        atom_types: Sequence[str] | None = None,
        flexible_residues: Sequence[int] | None = None,
        voxel_spacing: float = 0.25,
        bbox_padding: float = 4.0,
        extra_excluded_blocks: Sequence[int] = (),
        lk_ball_grid: bool = True,
        device: str | torch.device | None = None,
        _shared: _SharedReceptorTerms | None = None,
    ) -> GridSet:
        """Build reusable receptor grids around ``ligand``."""
        blk = resolve_ligand_block(pose_stack, ligand)
        flex = validated_sidechain_blocks(
            pose_stack, blk, () if flexible_residues is None else flexible_residues
        )
        bt = pose_stack.block_type(0, blk)
        if atom_types is None:
            atom_types = [a.atom_type for a in bt.atoms[: bt.n_atoms]] + list(
                ligand_metal_atom_types(bt, param_db.chemical)
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ctx = sidechain_context_blocks(pose_stack, blk, flex)
        excl = tuple(sorted({*flex, *ctx, *(int(b) for b in extra_excluded_blocks)}))
        return build_grid(
            pose_stack,
            tuple(sorted(set(atom_types))),
            param_db,
            ligand_name3=bt.name3,
            build_lk_ball=lk_ball_grid,
            score_function=score_function,
            excluded_receptor_blocks=excl,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
            device=device,
            _shared=_shared,
        )

    @classmethod
    @torch.inference_mode(False)
    def from_pose_stack(
        cls,
        reference_pose_stack: PoseStack,
        ligand: int | str | torch.Tensor,
        param_db: ParameterDatabase,
        *,
        score_function: Optional[ScoreFunction] = None,
        flexible_residues: Sequence[int] | None = None,
        grids: GridSet | None = None,
        grid_device: str | torch.device | None = None,
        voxel_spacing: float = 0.25,
        bbox_padding: float = 4.0,
        kin_dtype: Optional[torch.dtype] = None,
        extra_atom_types: Sequence[str] = (),
        lk_ball_grid: bool = True,
        cuda_graph: bool = True,
        metal_context: bool = True,
    ) -> "GridBackend":
        """Build the receptor grid and live terms for one ligand of a complex."""
        site = (reference_pose_stack, ligand, param_db, flexible_residues)
        ref, lb, sc, metals, complete = _docking_site(
            *site, metal_context, voxel_spacing, bbox_padding
        )
        pbt = ref.packed_block_types
        bt = pbt.active_block_types[int(ref.block_type_ind64[0, lb])]
        moving = movable_atoms(ref, lb, sc, metals)
        flex = set(sc)
        ctx = tuple(b for b in moving.source_blocks[1:] if b not in flex)
        query, gatoms = torch.arange(bt.n_atoms, dtype=_I64, device="cpu"), None
        if sc or metals:
            mp = _compact_pose(ref, moving.source_blocks)
            csc = tuple(i for i, b in enumerate(moving.source_blocks) if b in flex)
            mdofs = build_ligand_docking_dofs(mp, 0, sidechain_blocks=csc)
            forest = PoseStackKinematicsModule(mp, mdofs.fold_forest).kmd.forest
            sc_idx = _ld._sidechain_coordinate_indices(mp, mdofs, forest)[1][0].cpu()
            query = gatoms = torch.cat((query, sc_idx)).contiguous()
        stypes = [int(ref.block_type_ind64[0, b]) for b in moving.source_blocks]
        mtypes = [pbt.active_block_types[i] for i in stypes]
        atypes = [a.atom_type for t in mtypes for a in t.atoms[: t.n_atoms]]
        ltypes = tuple(atypes[i] for i in query.tolist())
        met_types = ligand_metal_atom_types(bt, param_db.chemical) if metals else ()
        shared = _SharedReceptorTerms(moving=moving)
        if grids is None:
            at = (*ltypes, *met_types, *extra_atom_types)
            grids = cls.pocket_grids(
                ref,
                lb,
                param_db,
                atom_types=at,
                lk_ball_grid=lk_ball_grid,
                score_function=score_function,
                flexible_residues=sc,
                extra_excluded_blocks=metals,
                device=grid_device,
                voxel_spacing=voxel_spacing,
                bbox_padding=bbox_padding,
                _shared=shared,
            )
        else:
            shared.ljlk_term, shared.elec_term = _setup_scoring_parameters(
                ref, param_db
            )
        if missing := (set(ltypes) | set(met_types)) - set(grids.atom_type_names):
            raise ValueError(f"grids lack the ligand atom types {sorted(missing)}")
        charges = torch.cat(
            [pbt.elec_partial_charge[i, : t.n_atoms] for i, t in zip(stypes, mtypes)]
        )[query.to(pbt.elec_partial_charge.device)]
        lam = None if complete is None else ligand_variant_atom_maps(ref, lb)
        rkw = dict(
            sidechain_blocks=sc,
            extra_blocks=metals,
            movable_atoms=gatoms,
            ligand_atom_maps=lam,
            _shared=shared,
        )
        intra = build_live_ligand_intra_data(
            ref,
            lb,
            param_db,
            score_function=score_function,
            sidechain_blocks=sc,
            extra_blocks=metals,
        )
        hb = build_live_hbond_data(ref, lb, param_db, **rkw)
        lk = build_live_lk_ball_data(ref, lb, param_db, **rkw)
        return cls(
            grids,
            lb,
            ltypes,
            charges,
            live_hbond=hb,
            live_ligand_intra=intra,
            live_lk_ball=lk,
            param_db=param_db,
            kin_dtype=kin_dtype,
            lk_ball_grid=lk_ball_grid,
            score_function=score_function,
            sidechain_blocks=sc,
            cuda_graph=cuda_graph,
            context_blocks=ctx,
            metal_blocks=metals,
            complete_block_types=complete,
            grid_atom_indices=gatoms,
            movable_n_atoms=moving.n_atoms,
        )

    def _sync_scorer(self, scorer: GridScorer, *, sync_live: bool = True) -> GridScorer:
        with torch.inference_mode(False):
            if sync_live:
                hb, lk = self.live_hbond, self.live_lk_ball
                if scorer.live_hbond is not None and hb and hb.variant_sites:
                    scorer.live_hbond._set_variant_tables(hb._pose_tables())
                if scorer.live_lk_ball is not None and lk and lk.variant_waters:
                    scorer.live_lk_ball._set_pose_tables(
                        lk._pose_tables(), scorer._grid_slot_of
                    )
            scorer.set_pose_atom_state(*(self._pose_atom_state or (None,)))
            scorer.set_intra_topology(*(self._pose_intra_state or (None,)))
        return scorer

    def _check_grids(self) -> bool:
        d = self.grids.__dict__
        if (sig := _grid_sig(self.grids)) is None:
            self._scorers.clear()
            for k in ("_device_copies", "_device_copies_sig"):
                d.pop(k, None)
            return False
        if d.get("_device_copies_sig") != sig:
            d.pop("_device_copies", None)
            d["_device_copies_sig"] = sig
        if self._grids_sig is None:
            self._grids_sig = sig
        elif sig != self._grids_sig:
            self._scorers.clear()
            self._grids_sig = sig
        qsig = _charges_sig(self.ligand_charges)
        if self._charges_sig is None:
            self._charges_sig = qsig
        elif qsig != self._charges_sig:
            self._charges_sig = qsig
            with torch.inference_mode(False):
                q = self.ligand_charges.detach()
                for s in self._scorers.values():
                    s._charges = q.to(s.device, s._charges.dtype).clone()
                    self._sync_scorer(s, sync_live=False)
        return True

    def _scorer(self, device: torch.device, dtype: torch.dtype) -> GridScorer:
        """Return the cached grid scorer for ``(device, dtype)``."""
        cache_ok = self._check_grids()
        key = (dev := torch.device(device), dtype)
        if (scorer := self._scorers.get(key)) is None:
            with torch.inference_mode(False):
                g = self.grids if cache_ok else self.grids.to(dev, dtype)
                sf = self.score_function or beta2016_score_function(device=dev)
                scorer = GridScorer(
                    g,
                    self.ligand_atom_types,
                    self.ligand_charges.detach().clone(),
                    live_hbond=self.live_hbond,
                    live_lk_ball=self.live_lk_ball,
                    live_ligand_intra=self.live_ligand_intra,
                    lk_ball_grid=self.lk_ball_grid,
                    grid_atoms=self.grid_atom_indices,
                    device=device,
                    dtype=dtype,
                    score_function=sf,
                )
                scorer.set_rep_scale(self._rep_scale)
            if cache_ok:
                self._scorers[key] = scorer
            return self._sync_scorer(scorer, sync_live=False)
        if self._pose_atom_state or self._pose_intra_state:
            return self._sync_scorer(scorer, sync_live=False)
        return scorer

    def set_ligand_variants(
        self, variants: "LigandVariantDOFs", pose_stack: PoseStack
    ) -> None:
        """Register the block types a search can give this ligand."""
        with torch.inference_mode(False):
            _setup_scoring_parameters(pose_stack, self.param_db)
            pbt, to_grid = pose_stack.packed_block_types, self.grids.atom_type_to_grid
            n_lig = len(variants.atom_names)
            if n_lig > len(self.ligand_atom_types):
                raise ValueError("ligand variants are wider than the grid-scored atoms")
            n_other, dev = len(self.ligand_atom_types) - n_lig, pose_stack.device
            new_vars: dict[int, LigandVariantAtoms] = {}
            for idx in sorted(variants.dofs):
                bt = pbt.active_block_types[idx]
                local = variants.atom_map[idx].to("cpu").clone()
                types = list(self.ligand_atom_types)
                charges = self.ligand_charges.clone()
                for slot, atom in enumerate(local.tolist()):
                    if atom >= 0:
                        types[slot] = bt.atoms[atom].atom_type
                        charges[slot] = pbt.elec_partial_charge[idx, atom]
                if missing := sorted(set(types) - set(to_grid)):
                    raise ValueError(f"grids lack the ligand atom types {missing}")
                ones = torch.ones(n_other, dtype=torch.bool, device=local.device)
                pres = torch.cat((local >= 0, ones))
                new_vars[idx] = LigandVariantAtoms(
                    local.to(dev),
                    torch.tensor([to_grid[t] for t in types], dtype=_I64, device=dev),
                    charges.to(dev),
                    pres.to(dev),
                )
            self.ligand_variant_dofs, self.ligand_variants = variants, new_vars
            self._atom_index_cache, self._candidate_variant_cache = {}, {}
            self._packed_ligand_variants = self._ligand_variant_rows_cache = None

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Point the metal coordination term at this population."""
        with torch.inference_mode(False):
            w, ps = _check_weight(weight, "metal weight"), pose_stack
            if w and ps is None:
                raise ValueError("pose_stack must not be None when metal weight > 0")
            blks = _pose_blocks(ps, check_conns=True) if w else None
            if not w or not _has_any_metal(ps, blks[0]):
                self._metal_render += self._metal_module is not None
                self._clear_metal()
                return

            pbt, off = ps.packed_block_types, blks[1]
            new_idx, new_pres = self._packed_from_union(ps, blks)
            sh = (
                ps.n_poses,
                ps.max_n_blocks,
                ps.max_n_pose_atoms,
                ps.device,
                w,
                id(pbt),
            )
            st, ma = self._metal_stack, _METAL_ATTRS
            st_bufs = None if st is None else tuple(getattr(st, a) for a in ma)
            ps_bufs = tuple(getattr(ps, a) for a in ma)
            same = st and self._metal_shape == sh and _same_bufs(st_bufs, ps_bufs)
            rerender = not (same and torch.equal(st.block_coord_offset64, off))
            if rerender:
                pdb = self.param_db or ParameterDatabase.get_default()
                sfxn = ScoreFunction(pdb, device=ps.device)
                sfxn.set_weight(ScoreType.metal_coordination, w)
                owned = ps.clone()
                mod = sfxn.render_whole_pose_scoring_module(owned)
            mi = self._metal_index
            cur = None if mi is None else (mi, self._metal_present)
            reuse = _same_bufs(cur, (new_idx, new_pres))
            dst = (*(cur if reuse else ()), *(() if rerender else st_bufs))
            src = (
                *((new_idx, new_pres) if reuse else ()),
                *(() if rerender else ps_bufs),
            )
            if dst and _write_into(dst, src, atomic=True) is not dst:
                raise RuntimeError("metal term buffer shapes diverged")
            if rerender:
                self._metal_module, self._metal_stack = mod, owned
                self._metal_shape, self._metal_weight = sh, w
                self._metal_render += 1
            self._metal_n_poses, self._metal_max_atoms = ps.n_poses, ps.max_n_pose_atoms
            self._metal_index, self._metal_present = (
                cur if reuse else (new_idx, new_pres)
            )

    def _packed_from_union(
        self, ps: PoseStack, blocks=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map union movable-vector slots to each pose's packed coordinate indices."""
        if blocks is None:
            return self._layout_cache(
                "union",
                ps,
                self.ligand_block,
                lambda: self._packed_from_union(ps, _pose_blocks(ps)),
            )
        _, off, real, blk_n = blocks
        mns = blk_n.max(0).values.tolist() if ps.n_poses and ps.max_n_blocks else ()
        dev, lmap, idxs, pres = ps.device, self.ligand_local_atom_map(ps), [], []
        for blk, max_n in enumerate(mns):
            if not max_n:
                continue
            boff = off[:, blk : blk + 1]
            if blk == self.ligand_block and lmap is not None:
                p, loc = real[:, blk : blk + 1] & (lmap >= 0), lmap.clamp(min=0)
            else:
                loc = torch.arange(max_n, dtype=_I64, device=dev)[None, :]
                p = loc < blk_n[:, blk : blk + 1]
            idxs.append(torch.where(p, boff + loc, 0))
            pres.append(p)
        if not idxs:
            return off.new_empty((ps.n_poses, 0)), real.new_empty((ps.n_poses, 0))
        return torch.cat(idxs, 1), torch.cat(pres, 1)

    @torch.inference_mode(False)
    def _metal_energy_and_gradient(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._metal_module is None:
            raise ValueError("metal term is not configured")
        if not isinstance(coords, torch.Tensor) or coords.dtype not in _FLOAT_DTYPES:
            raise TypeError("metal coordinates must be a float32 or float64 Tensor")
        idx, pres, np_ = self._metal_index, self._metal_present, self._metal_n_poses
        ok = coords.ndim == 3 and coords.shape[1:] == (idx.shape[1], 3)
        ok = ok and coords.device == idx.device and coords.shape[0] > 0
        if not (ok and coords.shape[0] % np_ == 0):
            raise ValueError(
                f"metal term ({np_} poses) cannot score {tuple(coords.shape)}"
            )
        safe = torch.where(pres, idx, 0)

        def _chunk(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            rows = torch.arange(c.shape[0], dtype=_I64, device=c.device)[:, None]
            rows = rows.expand_as(idx)
            with torch.enable_grad():
                tr = c.detach().clone().requires_grad_(True)
                vals = torch.where(pres[..., None], tr, 0.0)
                packed = tr.new_zeros((c.shape[0], self._metal_max_atoms, 3)).index_put(
                    (rows, safe), vals, accumulate=True
                )
                energies = self._metal_module(packed)
                if energies.dim() > 1:
                    energies = energies.sum(dim=tuple(range(energies.dim() - 1)))
                (grad,) = torch.autograd.grad(energies.sum(), tr, allow_unused=True)
            return energies.detach(), torch.zeros_like(c) if grad is None else grad

        if coords.shape[0] == np_:
            return _chunk(coords)
        scored = [_chunk(c) for c in coords.split(np_, dim=0)]
        return torch.cat([e for e, _ in scored]), torch.cat([g for _, g in scored])

    def apply_pose_variants(self, pose_stack: PoseStack) -> None:
        """Give the scorer this population's per-pose atom types and charges."""
        with torch.inference_mode(False):
            if not self.ligand_variants:
                had = self._pose_atom_state or self._pose_intra_state
                self._pose_atom_state = self._pose_intra_state = None
                if had:
                    lp = zip(
                        (self.live_hbond, self.live_lk_ball), self._base_live_tables
                    )
                    for d, b in lp:
                        if d is not None and b is not None:
                            d._set_variant_tables(b)
                    for scorer in self._scorers.values():
                        self._sync_scorer(scorer)
                if getattr(self, "_metal_module", None) is not None:
                    if had or pose_stack is None:
                        self.set_metal_term(None, 0.0)
                    elif (
                        pose_stack.n_poses != self._metal_n_poses
                        or self._metal_index.shape[1] != self.movable_n_atoms
                    ):
                        self.set_metal_term(pose_stack, self._metal_weight)
                return
            bts = pose_stack.block_type_ind64[:, self.ligand_block]
            packed, rows = self._ligand_variant_rows(pose_stack)
            local, gidx, chg, gpres = (
                col[rows.to(col.device)] for col in packed.columns
            )
            self._pose_atom_state = _write_into(
                self._pose_atom_state, (gidx, chg, gpres)
            )
            w, np_, dev = local.shape[1], pose_stack.n_poses, pose_stack.device
            iidx = (
                torch.arange(self.movable_n_atoms, device=dev).expand(np_, -1).clone()
            )
            ipres = torch.ones(
                (np_, self.movable_n_atoms), dtype=torch.bool, device=dev
            )
            iidx[:, :w], ipres[:, :w] = local.clamp(min=0), local >= 0
            bti_c = pose_stack.block_type_ind64.clone()
            conn_c = pose_stack.inter_residue_connections64.clone()
            self._pose_intra_state = _write_into(
                self._pose_intra_state, (bti_c, conn_c, iidx, ipres)
            )
            known = set(packed.block_types)
            for data, setter, attr in (
                (self.live_hbond, set_hbond_pose_variants, "variant_sites"),
                (self.live_lk_ball, set_lk_ball_pose_variants, "variant_waters"),
            ):
                if data is not None:
                    setter(data, bts, validate=not known <= getattr(data, attr).keys())
            for scorer in self._scorers.values():
                self._sync_scorer(scorer)
            if (
                getattr(self, "_metal_module", None) is not None
                and pose_stack.n_poses != self._metal_n_poses
            ):
                self.set_metal_term(pose_stack, self._metal_weight)

    def _ligand_variant_rows(
        self, pose_stack: PoseStack
    ) -> tuple[PackedVariantTables, torch.Tensor]:
        raw = {
            i: (v.local_atom, v.grid_index, v.charges, v.grid_present)
            for i, v in self.ligand_variants.items()
        }
        packed = pack_variant_tables(raw, self._packed_ligand_variants)
        if not _any_inf(packed.lookup, *packed.columns):
            self._packed_ligand_variants = packed
        bts, lb = pose_stack.block_type_ind64, self.ligand_block
        c, ok = self._ligand_variant_rows_cache, not bts.is_inference()
        if ok and c and c[0] is bts and c[3] is packed and c[1:3] == (bts._version, lb):
            return packed, c[4]
        rows = variant_rows(packed, bts[:, lb], "variant atoms")
        if ok and not _any_inf(rows):
            val = (bts, bts._version, lb, packed, rows)
            self._ligand_variant_rows_cache = val
        return packed, rows

    def _apply_rep_scale(self) -> None:
        for scorer in self._scorers.values():
            scorer.set_rep_scale(self._rep_scale)

    def ligand_local_atom_map(self, pose_stack: PoseStack) -> Optional[torch.Tensor]:
        """Local ligand indices by pose and slot (-1 if absent), or ``None``."""
        if not self.ligand_variants:
            return None
        packed, rows = self._ligand_variant_rows(pose_stack)
        local = packed.columns[0]
        return local[rows.to(local.device)]

    def _layout_cache(self, tag: str, ps: PoseStack, lb: int, build):
        bti, off = ps.block_type_ind64, ps.block_coord_offset64
        pbt = ps.packed_block_types
        ck = (tag, torch.device(ps.device), ps.coords.shape, bti.shape, off.shape, lb)
        vmaps = tuple((i, v.local_atom) for i, v in self.ligand_variants.items())
        tv = (id(pbt), _tver(off), _tver(bti), tuple((i, _tver(m)) for i, m in vmaps))
        if (c := self._atom_index_cache.get(ck)) is not None and c[0] == tv:
            return c[1]
        res = build()
        ts = (off, bti, *(m for _, m in vmaps))
        if not _any_inf(*ts):
            self._atom_index_cache[ck] = (tv, res, pbt, ts)
        return res

    def _ligand_atom_indices(self, ps: PoseStack, lb: int) -> torch.Tensor:
        if lb != self.ligand_block:
            raise ValueError(
                f"backend was built for ligand block {self.ligand_block}, not {lb}"
            )

        def _build() -> torch.Tensor:
            _pose_blocks(ps)
            bts = _ld._validated_block_types(
                ps, lb, "ligand block is absent from at least one pose"
            )
            if (lmap := self.ligand_local_atom_map(ps)) is not None:
                return _ld._local_atom_offsets(ps, lb, local_atoms=lmap.clamp(min=0))
            if not bool(torch.all(bts == bts[0])):
                raise ValueError("GridBackend requires one homogeneous ligand type")
            n_atoms = ps.packed_block_types.active_block_types[int(bts[0])].n_atoms
            if not self.sidechain_blocks and n_atoms != len(self.ligand_atom_types):
                raise ValueError(
                    "pose ligand atom count does not match the grid backend"
                )
            return _ld._local_atom_offsets(ps, lb, n_atoms=n_atoms)

        return self._layout_cache("lig", ps, lb, _build)

    def _score_ligand_coordinates(self, coords: torch.Tensor) -> torch.Tensor:
        e = self._scorer(coords.device, coords.dtype)(coords)
        if self._metal_module is not None:
            e = e + self._metal_energy_and_gradient(coords)[0]
        return e

    def _score_ligand_coordinates_with_gradients(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self._active_scorer
        if s is None or s.device != coords.device or s._charges.dtype != coords.dtype:
            s = self._scorer(coords.device, coords.dtype)
        e, g = s.value_and_grad(coords)
        if self._metal_module is not None:
            me, mg = self._metal_energy_and_gradient(coords)
            e, g = e + me.to(e.dtype), g + mg.to(g.dtype)
        return e, g

    def _gather_movable_coords(self, ps: PoseStack) -> torch.Tensor:
        if self.ligand_variants:
            aidx, pres = self._packed_from_union(ps)
            c = ps.coords[torch.arange(ps.n_poses, device=ps.device)[:, None], aidx]
            return torch.where(pres[..., None], c, 0.0)
        if self.sidechain_blocks or self.metal_blocks:
            self._layout_cache("flex", ps, 0, lambda: _pose_blocks(ps) and None)
            exp = 1 + len(self.sidechain_blocks) + len(self.context_blocks)
            if self.ligand_block != 0 or ps.max_n_blocks != exp:
                raise ValueError(
                    "flexible GridBackend requires a compact ligand-plus-sidechains pose"
                )
            if ps.max_n_pose_atoms != self.movable_n_atoms:
                raise ValueError(
                    "movable pose atom count does not match the grid backend topology"
                )
            return ps.coords.contiguous()
        aidx = self._ligand_atom_indices(ps, self.ligand_block)
        return ps.coords[torch.arange(ps.n_poses, device=ps.device)[:, None], aidx]

    def score(self, pose_stack: PoseStack) -> torch.Tensor:
        """Return one grid GA objective energy per pose."""
        with torch.no_grad():
            e = self._score_ligand_coordinates(self._gather_movable_coords(pose_stack))
        return _checked_energies(e, pose_stack.n_poses, "grid scorer returned")

    def block_pair_energies(self, pose_stack: PoseStack) -> torch.Tensor:
        """Upper-triangular movable pair energies, ``[pose, block, block]``."""
        c = self._gather_movable_coords(pose_stack)
        return self._scorer(c.device, c.dtype).block_pair_energies(c)

    @contextmanager
    def receptor_terms_only(self) -> Iterator[None]:
        """Score movable atoms against the fixed receptor only."""
        saved = {k: (s, s.live_ligand_intra) for k, s in self._scorers.items()}
        backend_data, self.live_ligand_intra = self.live_ligand_intra, None
        for s, _ in saved.values():
            s.live_ligand_intra = None
        try:
            yield
        finally:
            self.live_ligand_intra = backend_data
            for k in [
                k for k, s in self._scorers.items() if saved.get(k, (None,))[0] is not s
            ]:
                del self._scorers[k]
            for k, (s, data) in saved.items():
                s.live_ligand_intra = data
                if self._scorers.get(k) is s:
                    s.set_rep_scale(self._rep_scale)
                    self._sync_scorer(s)

    def minimize(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        *,
        maxiter: Optional[int] = None,
        initial_raw_dofs: Optional[torch.Tensor] = None,
    ) -> MinimizationResult:
        """Minimize with direct analytic grid and kinematic derivatives."""
        if docking_dofs.ligand_block != self.ligand_block:
            raise ValueError("docking DOFs target a different ligand block")
        dt = self.kin_dtype or pose_stack.coords.dtype
        obj, minimizer = self._objective_and_minimizer_for(
            pose_stack, docking_dofs, dt, initial_raw_dofs
        )
        x0 = obj.initial_masked_dofs.reshape(pose_stack.n_poses, -1)
        self._active_scorer = self._scorer(pose_stack.device, dt)
        try:
            x, energies = minimizer.minimize(
                obj.full_dofs, x0, 200 if maxiter is None else maxiter
            )
        finally:
            self._active_scorer = None
        return replace(
            obj.final_result(x.reshape(-1)),
            energies=energies.to(pose_stack.coords.dtype),
        )

    def _use_pose_major(self, ps: PoseStack, scorer: GridScorer) -> bool:
        if self.ligand_variants or self._metal_module or self._pose_intra_state:
            return False
        t1, no_intra, live_1 = _scorer_uniform_sig(scorer)
        if not (t1 and no_intra and all(v is not False for v in live_1)):
            return False
        types = ps.block_type_ind
        return ps.n_poses <= 1 or bool(torch.equal(types, types[:1].expand_as(types)))

    def _minimizer_key(self, ps, dofs, kin_dtype) -> tuple:
        self._check_grids()
        scorer = self._scorers.get((ps.device, kin_dtype))
        tables = [self._metal_index, self._metal_present]
        for s in self._scorers.values():
            tables += [s._type_table, s._charge_table, s._polar_type_table]
            tables += [*(s._lk_tables or ()), *(s._intra_packing or ())]
            tables += [t for tbls in _live_pose_tables(s) for t in tbls]
        sh = (ps.n_poses, ps.max_n_blocks, ps.max_n_pose_atoms, ps.device, kin_dtype)
        vmaps = tuple((i, _tver(v.local_atom)) for i, v in self.ligand_variants.items())
        vi = (id(ps.packed_block_types), vmaps, id(self.ligand_variant_dofs))
        sig = None if scorer is None else _scorer_uniform_sig(scorer)
        ptrs = tuple(None if t is None else t.data_ptr() for t in tables)
        intra, mr = self._pose_intra_state is not None, self._metal_render
        return (dofs.ligand_block, dofs.sidechain_blocks, sh, vi, intra, sig, mr, ptrs)

    def _objective_and_minimizer_for(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        kin_dtype: torch.dtype,
        initial_raw_dofs: Optional[torch.Tensor],
    ) -> tuple[_LightweightGridObjective, "_PopulationMinimizer"]:
        """Return cached ``(_LightweightGridObjective, _PopulationMinimizer)``."""
        ps, dofs = pose_stack, docking_dofs
        bk, key = ps._backend(), self._minimizer_key(ps, dofs, kin_dtype)
        ff_bytes: bytes | None = None

        def remember(layout, minimizer, obj, variants):
            nonlocal ff_bytes
            v_refs = tuple(v.local_atom for v in self.ligand_variants.values())
            if _any_inf(*v_refs):
                return
            ff_bytes = ff_bytes or dofs.fold_forest.edges.tobytes()
            topo = PoseTopologySignature.from_pose(ps, allow_unversioned=True)
            mm = MoveMapSignature.from_move_map(dofs.move_map, bk)
            meta = (dofs, ff_bytes, mm, variants, v_refs)
            self._minimizers[key] = (layout, minimizer, obj, topo, meta)

        cached = self._minimizers.get(key)
        same_var = cached is not None and cached[4][3] is self.ligand_variant_dofs
        if same_var:
            layout, minimizer, obj, topo, (c_dofs, c_ff, mm, v_ref, _) = cached
            fast = (
                c_dofs is dofs
                and mm.matches_fast(dofs.move_map, bk)
                and topo.matches(ps, check_metadata=False)
            )
            value = not fast and (
                (ff_bytes := dofs.fold_forest.edges.tobytes()) == c_ff
                and mm.matches_values(dofs.move_map, bk)
                and topo.matches(ps, check_values=True, check_metadata=False)
            )
            if value:
                remember(layout, minimizer, obj, v_ref)
            if fast or value:
                obj.reset_inputs(ps, initial_raw_dofs)
                return obj, minimizer

        obj = _LightweightGridObjective(
            self, ps, dofs, kin_dtype, initial_raw_dofs, self.ligand_variant_dofs
        )
        nodes = (obj.kintree, obj.dof_flat_idx, obj.segment_ids)
        layout = (*obj.scan_f, *obj.scan_b, *nodes, obj.movable_nodes, obj.ligand_nodes)
        scorer = self._scorers.get((ps.device, kin_dtype))
        if (
            same_var
            and scorer is not None
            and arrays_equal(
                bk, (*cached[0], cached[3].block_type_ind), (*layout, ps.block_type_ind)
            )
            and cached[1].pose_major == self._use_pose_major(ps, scorer)
        ):
            minimizer = cached[1]
        else:
            self._minimizers.clear()
            minimizer = _PopulationMinimizer(self, ps, dofs, kin_dtype, obj)
            key = self._minimizer_key(ps, dofs, kin_dtype)
        remember(layout, minimizer, obj, self.ligand_variant_dofs)
        return obj, minimizer
