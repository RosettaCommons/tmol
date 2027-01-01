"""PyTorch scoring networks and Cartesian/kinematic minimizers."""

from __future__ import annotations

from copy import deepcopy
from itertools import chain as _chain
import time

import attrs
import numpy
import torch

from tmol.kinematics import _kinematics as _kin
from tmol.kinematics._kinematics import MoveMap, PoseStackKinematicsModule
from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op, _kin_deriv_op
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo, _CLOSURE_DEFAULTS
from tmol.score import _score_function as _sf, _standard_terms as _st
from tmol.score._energy_term import EnergyTerm
from tmol.score._score_function import ScoreFunction
from tmol.score._whole_pose_plan import _stock_constraint_opcode
from tmol.score.common import _cuda_graph as _cg, _scoring_module as _sm
from tmol.score.na_torsion._na_torsion_energy_term import _eval_na_torsion_for_pose
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.cache import MoveMapSignature, same_move_map
from tmol_core.kinematics.fold_forest import FoldForest
from tmol_core.optimization.setup import LBFGS_DEFAULTS
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.pose.constraints import ConstraintSet
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.channels import TERM_KEY_BY_NAME

_STOCK_FNS = {
    "ref": _st._eval_residue_energy_for_pose,
    "na_torsion": _eval_na_torsion_for_pose,
}
_CS_ATTRS = ("constraint_params", "constraint_atoms", "constraint_function_inds")
_SCORER_ROOTS = (("weights", "weights", False), ("_term_offsets", "offset", True))
_SCORER_GUARDS = (
    ("_has_forward_ad_or_functorch_state", False),
    ("_can_replay_cuda_graph", True),
    ("_cuda_graph_eligible", True),
    ("_graph_replay_eligible", True),
)
_STATE_TOKEN_ATTRS = tuple(
    "_graph_state_token _live_state_token graph_state_token _cuda_graph_state_token".split()
)
_LBFGS_LAYOUT = ("segment_ids", "n_segments")
_LBFGS_OPTIONS = frozenset(LBFGS_DEFAULTS).union(_LBFGS_LAYOUT)


def _is_stock_term(term):
    if isinstance(
        term, (_sm.ZeroTermPoseScoringModule, _sf._FusedLJLKAndElecWholePoseModule)
    ):
        return True
    if (
        type(term) is not _sm.TermWholePoseScoringModule
        or "_custom_score_term" in term.__dict__
        or not isinstance(cname := getattr(term, "classname", None), str)
        or (key := TERM_KEY_BY_NAME.get(cname)) is None
    ):
        return False
    fn = term.term_score_poses
    if EnergyTerm._registered_term_class(key)._native:
        return _sf._uses_registered_op(term, key)
    if key == "constraint":
        ce = _st.ConstraintEnergyTerm
        return (
            getattr(fn, "__func__", None) is ce._constraint_pose_scores_positional
            and type(getattr(fn, "__self__", None)) is ce
        )
    return fn is _STOCK_FNS.get(key)


def _has_hooks(t, check_grad=False):
    return bool(
        (check_grad and t.requires_grad)
        or getattr(t, "_backward_hooks", None)
        or getattr(t, "_post_accumulate_grad_hooks", None)
        or _sm._has_forward_ad_or_functorch(t)
    )


def _tensor_token(t, with_ver=True):
    dual = _sm._has_forward_ad_or_functorch(t)
    ptr = () if dual else (t.data_ptr(), tuple(t.stride()), t.storage_offset())
    ver = None if dual or not with_ver or t.is_inference() else t._version
    return (id(t), ptr, ver, tuple(t.shape), t.dtype, t.device, t.requires_grad, dual)


def _is_stock_net(net, *, unhooked=False):
    if (
        type(net) not in (CartesianSfxnNetwork, KinForestSfxnNetwork)
        or "forward" in net.__dict__
    ):
        return False
    return not unhooked or (
        not _sf._global_score_hooks()
        and not any(_sf._score_module_has_custom_call(m) for m in net.modules())
        and not any(_has_hooks(p) for p in net.parameters())
    )


def _flat_nz(mask):
    return mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)


def _scorer_constraints(scorer):
    for term in getattr(scorer, "term_modules", ()):
        params = getattr(term, "term_parameters", ())
        for p in params:
            if isinstance(p, ConstraintSet):
                yield p, params


def _term_needs_eager(term):
    if not _is_stock_term(term):
        return True
    mod_t = (
        _chain(term.parameters(), term.buffers())
        if isinstance(term, torch.nn.Module)
        else ()
    )
    p_t = (
        p for p in getattr(term, "term_parameters", ()) if isinstance(p, torch.Tensor)
    )
    return any(_has_hooks(t, True) for t in _chain(mod_t, p_t))


def _cs_needs_eager(cs, params):
    fns = cs.constraint_functions
    if cs.n_constraints > 0:
        cp = next(
            (p for p in params if isinstance(p, _st._ConstraintScoringPlan)), None
        )
        if cp is None:
            return True
        fns = (*fns, *(fn for fn, _ in cp.groups))
    bad_fn = any(_stock_constraint_opcode(f) is None for f in fns)
    return bad_fn or any(_has_hooks(getattr(cs, a), True) for a in _CS_ATTRS)


def _requires_eager(scorer):
    terms = getattr(scorer, "term_modules", None)
    if (
        getattr(scorer, "_requires_eager_terms", lambda: True)()
        or getattr(scorer, "_has_trainable_term_parameters", False)
        or terms is None
    ):
        return True
    for a, exp in _SCORER_GUARDS:
        if (g := getattr(scorer, a, None)) is not None:
            if bool(g() if callable(g) else g) is not exp:
                return True
    roots = (
        t
        for a, _, _ in _SCORER_ROOTS
        if isinstance(t := getattr(scorer, a, None), torch.Tensor)
    )
    return (
        any(_has_hooks(t, True) for t in roots)
        or any(_term_needs_eager(t) for t in terms)
        or any(_cs_needs_eager(cs, p) for cs, p in _scorer_constraints(scorer))
    )


def _state_token(scorer):
    toks = [
        (a, g() if callable(g) else g)
        for a in _STATE_TOKEN_ATTRS
        if (g := getattr(scorer, a, None)) is not None
    ]
    for a, k, ver in _SCORER_ROOTS:
        if isinstance(t := getattr(scorer, a, None), torch.Tensor):
            toks.append((k, _tensor_token(t, ver)))
    for cs, _ in _scorer_constraints(scorer):
        fns = tuple(
            (id(getattr(f, "__self__", None)), id(getattr(f, "__func__", f)))
            for f in cs.constraint_functions
        )
        ctoks = (_tensor_token(getattr(cs, a)) for a in _CS_ATTRS)
        toks.append(("cs", id(cs), fns, *ctoks))
    return tuple(toks)


def _outer_capturable(scorer):
    return hasattr(scorer, "_graph_capturable_module") and not (
        torch.is_autocast_enabled() and torch.is_autocast_cache_enabled()
    )


def _set_graph_weights(mod, weights):
    if mod.weights is not weights or "weights" in mod._parameters:
        mod._parameters.pop("weights", None)
        object.__setattr__(mod, "weights", weights)


def _ts(dev):
    if dev is None:
        return 0.0
    _synchronize_device(dev)
    return time.perf_counter()


def _has_empty_vmap_dim(*tensors: torch.Tensor) -> bool:
    for t in tensors:
        cur = t
        while torch._C._functorch.is_functorch_wrapped_tensor(cur):
            bdim = torch._C._functorch.maybe_get_bdim(cur)
            cur = torch._C._functorch.get_unwrapped(cur)
            if bdim is not None and bdim >= 0 and cur.shape[bdim] == 0:
                return True
    return False


def _span_layout(
    coords: torch.Tensor,
    bti: torch.Tensor,
    offsets: torch.Tensor,
    n_atoms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = coords.device
    n_poses, max_atoms = coords.shape[:2]
    n_bt = n_atoms.numel()
    valid = bti >= 0
    invalid_neg = (bti < -1).any()
    if n_bt == 0 or bti.numel() == 0:
        missing_bt = invalid_neg | valid.any()
        counts = torch.zeros_like(bti)
    else:
        in_range = valid & (bti < n_bt)
        missing_bt = invalid_neg | (bti >= n_bt).any()
        counts = torch.where(in_range, n_atoms[bti.clamp(0, n_bt - 1)], 0)
    active = valid & (counts > 0)
    safe_counts = counts.clamp(0, max_atoms)
    safe_starts = offsets.clamp(0, max_atoms)
    keys = torch.where(active, safe_starts, max_atoms + 1)
    if bti.shape[1] > 0:
        s_starts, order = keys.sort(dim=1)
        s_active = active.gather(1, order)
        s_ends = torch.where(
            s_active, s_starts + safe_counts.gather(1, order), max_atoms + 1
        )
        overlap = (
            (
                s_active[:, :-1] & s_active[:, 1:] & (s_ends[:, :-1] > s_starts[:, 1:])
            ).any()
            if bti.shape[1] > 1
            else torch.zeros((), dtype=torch.bool, device=dev)
        )
    else:
        s_starts = s_ends = order = keys
        overlap = torch.zeros((), dtype=torch.bool, device=dev)
    if bti.shape[1] > 0 and max_atoms > 0 and n_poses > 0:
        atom_idx = torch.arange(max_atoms, dtype=torch.int64, device=dev).repeat(
            n_poses, 1
        )
        idx = (
            torch.searchsorted(s_starts.contiguous(), atom_idx.contiguous(), right=True)
            - 1
        )
        clamped = idx.clamp(min=0)
        real = (idx >= 0) & (atom_idx < s_ends.gather(1, clamped))
        owner = order.gather(1, clamped)
    else:
        real = torch.zeros((n_poses, max_atoms), dtype=torch.bool, device=dev)
        owner = torch.zeros((n_poses, max_atoms), dtype=torch.int64, device=dev)
    oob = (
        (valid & (counts < 0)).any()
        | (
            active
            & (
                (offsets < 0)
                | (counts > max_atoms)
                | (offsets > max_atoms - safe_counts)
            )
        ).any()
        | overlap
    )
    return missing_bt, oob, real, owner


def _span_real_atoms(pose: PoseStack) -> tuple[torch.Tensor, torch.Tensor]:
    dev = pose.coords.device
    bti, _ = _as_i64_tensor(pose.block_type_ind, dev)
    offsets, _ = _as_i64_tensor(pose.block_coord_offset, dev)
    n_atoms, _ = _as_i64_tensor(pose.packed_block_types.n_atoms, dev)
    _, _, real, owner = _span_layout(pose.coords, bti, offsets, n_atoms)
    return real, owner


def _as_i64_tensor(val, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(val, torch.Tensor):
        if val.device != dev:
            raise ValueError(
                f"pose topology tensor device {val.device} does not match coords device {dev}"
            )
        if val.is_floating_point() or val.is_complex() or val.dtype == torch.bool:
            raise TypeError(
                f"pose topology tensor must have integer dtype, got {val.dtype}"
            )
        ovf = (val.view(torch.int64) < 0).any() if val.dtype == torch.uint64 else None
        return val.to(dtype=torch.int64), ovf
    raw = numpy.asarray(val)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"pose topology array must have integer dtype, got {raw.dtype}")
    if (
        raw.dtype.kind == "u"
        and raw.dtype.itemsize >= 8
        and bool((raw > numpy.iinfo(numpy.int64).max).any())
    ):
        raise ValueError("pose topology index exceeds int64 range")
    arr = numpy.array(raw, dtype=numpy.int64, order="C", copy=True)
    return torch.from_numpy(arr).to(dev), None


def _check_finite_real_coords(pose_stack: PoseStack) -> None:
    """Reject out-of-bounds block ranges and non-finite real-atom coordinates."""
    coords = pose_stack.coords
    dev = coords.device
    bti, ovf_bti = _as_i64_tensor(pose_stack.block_type_ind, dev)
    offsets, ovf_off = _as_i64_tensor(pose_stack.block_coord_offset, dev)
    n_atoms, ovf_na = _as_i64_tensor(pose_stack.packed_block_types.n_atoms, dev)
    if (
        coords.ndim != 3
        or coords.shape[2] != 3
        or bti.ndim != 2
        or offsets.ndim != 2
        or n_atoms.ndim != 1
    ):
        raise ValueError(
            "expected (n_poses, max_atoms, 3) coords, 2-D topology arrays, and 1-D "
            f"n_atoms, got {tuple(coords.shape)}, {tuple(bti.shape)}, "
            f"{tuple(offsets.shape)}, {tuple(n_atoms.shape)}"
        )
    n_poses, max_atoms = coords.shape[:2]
    if bti.shape[0] != n_poses or offsets.shape != bti.shape:
        raise ValueError(
            f"pose topology shape mismatch: coords={tuple(coords.shape)}, "
            f"block_type_ind={tuple(bti.shape)}, "
            f"block_coord_offset={tuple(offsets.shape)}"
        )
    if _has_empty_vmap_dim(coords, bti, offsets, n_atoms):
        return
    ovf_flags = [f for f in (ovf_bti, ovf_off, ovf_na) if f is not None]
    u64_ovf = (
        torch.stack(ovf_flags).any()
        if ovf_flags
        else torch.zeros((), dtype=torch.bool, device=dev)
    )
    missing_bt, oob, real, _ = _span_layout(coords, bti, offsets, n_atoms)
    real_nonfinite = (~torch.isfinite(coords).all(dim=-1) & real).any()
    flags = torch.stack((u64_ovf, missing_bt, oob, real_nonfinite))
    while torch._C._functorch.is_functorch_wrapped_tensor(flags):
        bdim = torch._C._functorch.maybe_get_bdim(flags)
        flags = torch._C._functorch.get_unwrapped(flags)
        if bdim is not None and bdim >= 0:
            flags = flags.any(dim=bdim)
    has_u64_ovf, has_missing_bt, has_oob, has_nonfinite = flags.tolist()
    if has_u64_ovf:
        raise ValueError("pose topology index exceeds int64 range")
    if has_missing_bt:
        raise IndexError("block_type_ind references missing packed block types")
    if has_oob:
        raise ValueError("inconsistent or out-of-bounds block coordinate offsets")
    if has_nonfinite:
        raise ValueError("pose coordinates must be finite for all real atoms")


class _ReusableSfxnNetwork(torch.nn.Module):
    """Shared topology-reuse predicates and weight updates for score networks."""

    @staticmethod
    def _pose_refs(pose):
        p = pose
        return (p.constraint_set, p.inter_residue_connections, p.inter_block_bondsep)

    def _init_score_tracking(
        self, sfxn, pose, movable_mask, *, movable_atoms=None, **render_kwargs
    ):
        wpsm = sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=movable_mask, **render_kwargs
        )
        self.whole_pose_scoring_module = wpsm
        object.__setattr__(self, "_graph_scoring", None)
        self._score_function = sfxn
        self._score_function_versions = (sfxn._terms_version, sfxn._options_version)
        self.pose_stack, self.n_segments = pose, pose.n_poses
        self._topology_refs = self._pose_refs(pose)
        self._coord_dtype = pose.coords.dtype
        bsep, dists = pose.inter_block_bondsep, ()
        if isinstance(bsep, InterBlockBondsep):
            dists = ("near_blocks", "bondsep")
        elif bsep is not None:
            nbr = any(
                getattr(t, "block_neighbor_cutoff", None) is not None
                for t in wpsm.term_modules
            )
            extra = ("near_blocks", "bondsep") if nbr else ()
            dists = ("inter_block_bondsep", *extra)
        self._layout = _sf._RenderedTopology(pose, distances=dists)
        self._frozen_indices = None
        if movable_atoms is not None:
            mask = torch.as_tensor(movable_atoms, device=pose.device, dtype=torch.bool)
            real, _ = _span_real_atoms(pose)
            self._frozen_indices = _flat_nz(~mask & real)
        elif movable_mask is not None:
            mask = torch.as_tensor(movable_mask, device=pose.device, dtype=torch.bool)
            real, owner = _span_real_atoms(pose)
            if mask.shape == pose.block_type_ind.shape:
                frozen = (
                    real & (~mask).gather(1, owner)
                    if mask.shape[1] > 0
                    else torch.zeros_like(real)
                )
            else:
                frozen = ~mask & real
            self._frozen_indices = _flat_nz(frozen)
        get_plan = getattr(wpsm, "_get_whole_pose_plan", None)
        plan = None if get_plan is None else get_plan(pose.coords)
        if plan is not None:
            plan.precise_gradient = pose.coords.dtype == torch.float32
        return wpsm, plan

    def _has_compatible_topology(self, sfxn, pose):
        vers = (sfxn._terms_version, sfxn._options_version)
        return (
            sfxn is self._score_function
            and self._score_function_versions == vers
            and pose.coords.dtype == self._coord_dtype
            and all(a is b for a, b in zip(self._pose_refs(pose), self._topology_refs))
            and self._layout.matches(pose)
        )

    def _release_graph_caches(self) -> None:
        scorer = self.whole_pose_scoring_module
        if type(scorer) not in (
            _sf.WholePoseScoringModule,
            _sf.FrozenContextScoringModule,
        ):
            return
        # Drop *our* references to captures. A pending autograd backward may
        # still own its replay graph and must be able to run after release.
        if scorer._cuda_graphs or scorer._cuda_term_streams is not None:
            scorer._reset_cuda_state()
        plan = scorer._whole_pose_plan
        if plan is not None and plan._vg_graphs:
            plan._reset_caches()

    def direct_value_and_grad(self, *, copy_grad: bool = True) -> torch.Tensor | None:
        return self._direct_value_and_grad(copy_grad=copy_grad)

    def _direct_scorer(self, *, check_outer=False, unhooked=False):
        if unhooked and not _is_stock_net(self, unhooked=True):
            return None
        sc = self.whole_pose_scoring_module
        w = getattr(sc, "weights", None)
        if _requires_eager(sc) or w is None or w.is_inference():
            return None
        if (
            check_outer
            and self._graph_scoring is not None
            and not _outer_capturable(sc)
        ):
            return None
        return sc, w

    def _try_init_outer_graph(self, plan, mode, coords):
        el = (
            self._direct_scorer()
            if plan is not None and mode == "forward_backward"
            else None
        )
        if el is None or not _outer_capturable(el[0]):
            return False
        gs = el[0]._graph_capturable_module(coords)
        _set_graph_weights(gs, el[1])
        object.__setattr__(self, "_graph_scoring", gs)
        return True

    def _cg_mode(self, param, wpsm, cuda_graph, require_cuda):
        if not cuda_graph or param.numel() == 0 or (require_cuda and not param.is_cuda):
            return None
        if not _is_stock_net(self) or (param.is_cuda and _requires_eager(wpsm)):
            return None
        return cuda_graph if isinstance(cuda_graph, str) else "forward_backward"

    def _graph_run_meta(self):
        sc = self.whole_pose_scoring_module
        unhooked = _is_stock_net(self, unhooked=True)
        el = self._direct_scorer(check_outer=True) if unhooked else None
        has_cg = any(
            (
                getattr(self, "_use_direct_plan_cuda_graph", False),
                getattr(self, "_direct_cg", None) is not None,
                getattr(self, "_use_outer_graph", False),
                getattr(sc, "_use_plan_cuda_graph", False),
            )
        )
        gobj = el is not None and has_cg
        return {
            "_graph_objective": gobj,
            "_batched_poll": unhooked and (el is not None or not _requires_eager(sc)),
            "_graph_owner": self,
            "_graph_weights": el[1] if el else getattr(sc, "weights", None),
            "_graph_state_token": _state_token(sc) if gobj else None,
        }

    def _eval_score_grad(
        self, coords, *, copy_grad=True, use_graph=None, for_outer=False
    ):
        sc = self.whole_pose_scoring_module
        if (vg := getattr(sc, "value_and_grad", None)) is not None:
            kw = {} if use_graph is None else {"use_graph": use_graph}
            if not copy_grad or use_graph is not None:
                kw["copy_grad"] = copy_grad
            if (res := vg(coords, **kw)) is not None:
                return res
        gs = self._graph_scoring
        if gs is None or (el := self._direct_scorer(check_outer=True)) is None:
            return None
        _set_graph_weights(gs, el[1])
        if for_outer and (plan := getattr(gs, "_plan", None)) is not None:
            plan._ag_hits.clear()
        with torch.enable_grad():
            c_in = coords.detach().requires_grad_(True)
            energy = gs(c_in)
            grad = None
            if energy.requires_grad:
                grad = torch.autograd.grad(energy.sum(), (c_in,), allow_unused=True)[0]
            g_out = torch.zeros_like(c_in) if grad is None else grad.detach()
        return energy.detach(), g_out

    def _begin_reset(self, sfxn, pose, prev_coords, param):
        idx = self._frozen_indices
        if idx is not None and idx.numel() > 0:
            old_f = prev_coords.reshape(-1, 3).index_select(0, idx)
            new_f = pose.coords.reshape(-1, 3).index_select(0, idx)
            if not torch.equal(old_f, new_f):
                return False
        self.pose_stack = pose
        with torch.no_grad():
            self.whole_pose_scoring_module.weights.copy_(
                sfxn.weights_tensor().unsqueeze(1)
            )
        param.grad = None
        return True


class CartesianSfxnNetwork(_ReusableSfxnNetwork):
    """Differentiable score network over selected Cartesian coordinates."""

    def __init__(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        coord_mask=None,
        cuda_graph: bool | str = False,
    ):
        super().__init__()
        if coord_mask is not None and coord_mask.shape != pose_stack.coords.shape[:2]:
            raise ValueError(
                f"coord_mask must select atoms with shape {tuple(pose_stack.coords.shape[:2])}, "
                f"got {tuple(coord_mask.shape)}"
            )
        real, owner = _span_real_atoms(pose_stack)
        eff = None if coord_mask is None else coord_mask.to(dtype=torch.bool) & real
        if eff is None:
            movable_blocks = None
        else:
            counts = torch.zeros(
                pose_stack.block_type_ind.shape, dtype=torch.int32, device=eff.device
            )
            if counts.shape[1] > 0 and eff.numel() > 0:
                counts.scatter_add_(1, owner, eff.to(torch.int32))
            movable_blocks = counts > 0
        wpsm, plan = self._init_score_tracking(
            score_function,
            pose_stack,
            movable_blocks,
            movable_atoms=eff,
            cuda_graph=False,
        )
        coords = pose_stack.coords
        self.full_coords = coords.clone().detach()
        self._uses_default_coord_mask = eff is None
        cm = self.coord_mask = real if eff is None else eff.clone()
        idx = _flat_nz(cm)
        self._coord_flat_idx = idx
        all_mov = self._all_coords_movable = idx.numel() == cm.numel()
        flat = self.full_coords.view(-1, coords.shape[-1])
        self.masked_coords = torch.nn.Parameter(flat if all_mov else flat[idx])
        if all_mov:
            self.full_coords = self.masked_coords.view_as(self.full_coords)
        self._use_outer_graph = False
        mode = self._cg_mode(self.masked_coords, wpsm, cuda_graph, True)
        if mode is not None:
            enable_plan = getattr(wpsm, "enable_plan_cuda_graph", None)
            if not (enable_plan is not None and enable_plan(coords)):
                self._use_outer_graph = self._try_init_outer_graph(plan, mode, coords)
                if not self._use_outer_graph:
                    wpsm.enable_cuda_graphs(coords, mode=mode)
        self.segment_ids = torch.div(
            idx, coords.shape[1], rounding_mode="floor"
        ).repeat_interleave(coords.shape[-1])

    def _reusable_for(self, sfxn, pose, coord_mask=None):
        if not self._has_compatible_topology(sfxn, pose):
            return False
        if (coord_mask is None) != self._uses_default_coord_mask:
            return False
        if coord_mask is None or coord_mask is self.coord_mask:
            return True
        real, _ = _span_real_atoms(pose)
        return coord_mask.shape == pose.coords.shape[:2] and torch.equal(
            coord_mask.to(dtype=torch.bool) & real, self.coord_mask
        )

    def _reset(self, sfxn, pose, coord_mask=None):
        if not self._reusable_for(sfxn, pose, coord_mask):
            return False
        if not self._begin_reset(sfxn, pose, self.full_coords, self.masked_coords):
            return False
        with torch.no_grad():
            self.full_coords.copy_(pose.coords)
            if not self._all_coords_movable:
                src = pose.coords.reshape(-1, 3)[self._coord_flat_idx]
                self.masked_coords.copy_(src)
        return True

    def _current_coords(self, *, detach=False, clone=False):
        if self._all_coords_movable:
            c = self.full_coords.detach() if detach else self.full_coords
            return c.clone() if clone else c
        masked = self.masked_coords.detach() if detach else self.masked_coords
        target = self.full_coords.detach()
        if clone:
            target = target.clone()
        else:
            self.full_coords = target
        target.view(-1, target.shape[-1])[self._coord_flat_idx] = masked
        return target

    def _direct_value_and_grad(self, *, copy_grad=True, use_graph=None):
        if self._direct_scorer(unhooked=True) is None:
            return None
        with torch.no_grad():
            c = self._current_coords(detach=True)
            res = self._eval_score_grad(
                c,
                copy_grad=copy_grad,
                use_graph=use_graph,
                for_outer=use_graph is False,
            )
        if res is None:
            return None
        energy, grad = res
        if self._all_coords_movable:
            self.masked_coords.grad = grad.view_as(self.masked_coords)
        else:
            self.masked_coords.grad = grad.view(-1, grad.shape[-1])[
                self._coord_flat_idx
            ]
        return energy

    def forward(self) -> torch.Tensor:
        return self.whole_pose_scoring_module(self._current_coords())

    def pose_stack_from_dofs(self) -> PoseStack:
        return attrs.evolve(
            self.pose_stack, coords=self._current_coords(detach=True, clone=True)
        )


class _KinematicScoringModule(torch.nn.Module):
    """Out-of-place DOF-to-score module suitable for eager or CUDA-graph execution."""

    def __init__(self, kin_mod, score_mod, base_dofs, base_coords, dof_idx, atom_idx):
        super().__init__()
        self.kin_module, self.scoring_module = kin_mod, score_mod
        self.base_dofs, self.base_coords = base_dofs, base_coords
        self.dof_flat_idx, self.atom_idx = dof_idx, atom_idx

    def dofs(self, masked):
        flat = self.base_dofs.view(-1).index_put((self.dof_flat_idx,), masked)
        return flat.view_as(self.base_dofs)

    def coords(self, masked):
        bc = self.base_coords
        if masked.numel() == 0:
            return torch.cat((bc.reshape(-1), masked.to(bc.dtype))).view_as(bc)
        kc = self.kin_module(self.dofs(masked))[1:].to(bc.dtype)
        return bc.view(-1, 3).index_put((self.atom_idx,), kc).view_as(bc)

    def forward(self, masked):
        return self.scoring_module(self.coords(masked))

    def with_scorer(self, score_mod: torch.nn.Module) -> "_KinematicScoringModule":
        rest = (self.base_dofs, self.base_coords, self.dof_flat_idx, self.atom_idx)
        return type(self)(self.kin_module, score_mod, *rest)


class KinForestSfxnNetwork(_ReusableSfxnNetwork):
    """Differentiable score network over selected kinematic degrees of freedom."""

    def __init__(
        self,
        pose_stack: PoseStack,
        score_function: ScoreFunction,
        kin_module: PoseStackKinematicsModule,
        dof_mask: torch.Tensor | None = None,
        fold_forest: FoldForest | None = None,
        move_map: MoveMap | None = None,
        kin_dtype: torch.dtype | None = None,
        *,
        movable_blocks: torch.Tensor | None = None,
        cuda_graph: bool | str = False,
    ):
        super().__init__()
        kin_dtype = pose_stack.coords.dtype if kin_dtype is None else kin_dtype
        _check_same_device(
            ("pose_stack", pose_stack),
            ("score_function", score_function),
            ("kin_module", kin_module.kmd.forest.id.device),
            ("dof_mask", dof_mask),
            ("move_map", move_map),
        )
        dev = pose_stack.device
        wpsm, plan = self._init_score_tracking(
            score_function, pose_stack, movable_blocks
        )
        coords = pose_stack.coords
        kmd = kin_module.kmd
        self._movable_blocks = None
        if movable_blocks is not None:
            self._movable_blocks = torch.as_tensor(movable_blocks, device=dev).clone()
        self.fold_forest_copy = deepcopy(fold_forest)
        self.move_map_copy = deepcopy(move_map)
        self._move_map_sig = None
        if move_map is not None:
            self._move_map_sig = MoveMapSignature.from_move_map(
                move_map, pose_stack._backend()
            )
        self.kin_module, self.kin_dtype = kin_module, kin_dtype
        self.orig_coords_shape, self.id = coords.shape, kmd.forest.id
        self._atom_idx = self.id[1:].to(torch.int64)
        base_coords = coords.clone().detach()
        raw_dofs = self._dofs_from_coords(base_coords)
        if dof_mask is None:
            dof_mask = torch.zeros(raw_dofs.shape, dtype=torch.bool, device=dev)
            dt = kmd.forest.doftype
            dof_mask[dt == _kin.NodeType.bond, _kin.BondDOFTypes.phi_c] = True
            rb_end = int(_kin.JumpDOFTypes.RBdel_gamma) + 1
            dof_mask[dt == _kin.NodeType.jump, :rb_end] = True
        self.dof_mask, self._dof_flat_idx = dof_mask, _flat_nz(dof_mask)
        self.masked_dofs = torch.nn.Parameter(
            raw_dofs.reshape(-1).index_select(0, self._dof_flat_idx)
        )
        self.segment_ids = (
            self.id[self._dof_flat_idx // raw_dofs.shape[1]] // coords.shape[1]
        ).long()
        assert bool((self.segment_ids >= 0).all()), "root node dofs cannot be minimized"
        self._kinematic_scoring = _KinematicScoringModule(
            kin_module, wpsm, raw_dofs, base_coords, self._dof_flat_idx, self._atom_idx
        )
        self._work_dofs, self._work_coords = raw_dofs.clone(), base_coords.clone()
        self._work_kin_grad = torch.zeros(
            (self.id.shape[0], 3), dtype=kin_dtype, device=coords.device
        )
        self._direct_cg, self._use_direct_plan_cuda_graph = None, False
        self._plan, self._cuda_graphs = plan, {}
        mode = self._cg_mode(self.masked_dofs, wpsm, cuda_graph, False)
        if mode is not None:
            if (
                mode == "forward_backward"
                and self.masked_dofs.is_cuda
                and plan is not None
                and (
                    (
                        not plan._extra_terms
                        and getattr(wpsm, "value_and_grad", None) is not None
                    )
                    or self._try_init_outer_graph(plan, mode, base_coords)
                )
            ):
                self._use_direct_plan_cuda_graph = True
            else:
                self.enable_cuda_graphs(mode)

    def _release_graph_caches(self) -> None:
        self._direct_cg = None
        self._cuda_graphs.clear()
        super()._release_graph_caches()

    def _dofs_from_coords(self, coords):
        forest = self.kin_module.kmd.forest
        kc = torch.zeros(
            (forest.id.shape[0], 3), dtype=self.kin_dtype, device=coords.device
        )
        kc[1:] = coords.view(-1, 3)[self._atom_idx].to(self.kin_dtype)
        return forest.inverse(kc)

    def _direct_eval_body(self, masked_dofs, *, for_graph_capture=False):
        if masked_dofs.numel() == 0 or (
            getattr(self.whole_pose_scoring_module, "value_and_grad", None) is None
            and self._graph_scoring is None
        ):
            return None
        km, wc = self.kin_module, self._work_coords
        self._work_dofs.view(-1)[self._dof_flat_idx] = masked_dofs
        kin_c, hts = _forward_with_ht_op(
            self._work_dofs, km.nodes_f, km.scans_f, km.gens_f, km.kinforest
        )
        wc.view(-1, 3)[self._atom_idx] = kin_c[1:].to(wc.dtype)
        ug = False if for_graph_capture else None
        res = self._eval_score_grad(
            wc, copy_grad=False, use_graph=ug, for_outer=for_graph_capture
        )
        if res is None:
            return None
        energy, cgrad = res
        self._work_kin_grad[1:] = cgrad.view(-1, 3)[self._atom_idx].to(self.kin_dtype)
        dgrad = _kin_deriv_op(
            self._work_kin_grad,
            hts,
            self._work_dofs,
            km.nodes_b,
            km.scans_b,
            km.gens_b,
            km.kinforest,
        )
        return energy, dgrad.view(-1)[self._dof_flat_idx]

    def _enable_direct_plan_cuda_graph(self, plan=None):
        if not self._use_direct_plan_cuda_graph:
            return False
        if self._direct_cg is not None:
            return True
        if (el := self._direct_scorer(check_outer=True, unhooked=True)) is None:
            return False
        sc, w = el
        with torch.no_grad():
            s_in, st = self.masked_dofs.detach().clone(), _state_token(sc)
            with _cg._capture_stream(s_in.device):
                if self._direct_eval_body(s_in, for_graph_capture=True) is None:
                    return False
                graph = torch.cuda.CUDAGraph()
                rec = _cg._record(graph, capture_error_mode="thread_local")
                with _cg.capture_guard(), rec:
                    res = self._direct_eval_body(s_in, for_graph_capture=True)
                assert res is not None
            self._direct_cg = (graph, s_in, *res, w, st)
        return True

    def _direct_value_and_grad(self, *, copy_grad=True, use_graph=None):
        if self._cuda_graphs or not _is_stock_net(self, unhooked=True):
            return None
        if (el := self._direct_scorer(check_outer=True)) is None:
            self._direct_cg = None
            return None
        sc, w = el
        want = self._use_direct_plan_cuda_graph if use_graph is None else use_graph
        with torch.no_grad():
            capturing = False
            if self.masked_dofs.is_cuda:
                with torch.cuda.device(self.masked_dofs.device):
                    capturing = torch.cuda.is_current_stream_capturing()
            if not capturing and want and self._use_direct_plan_cuda_graph:
                cg = self._direct_cg
                if cg is not None and (w is not cg[4] or _state_token(sc) != cg[5]):
                    self._direct_cg = cg = None
                if cg is None and self._enable_direct_plan_cuda_graph(self._plan):
                    cg = self._direct_cg
                if cg is not None:
                    graph, s_in, s_e, s_g, _, _ = cg
                    s_in.copy_(self.masked_dofs.detach())
                    graph.replay()
                    self.masked_dofs.grad = s_g.clone() if copy_grad else s_g
                    return s_e.clone()
            res = self._direct_eval_body(
                self.masked_dofs.detach(),
                for_graph_capture=capturing or (use_graph is False),
            )
            if res is None:
                return None
            energy, self.masked_dofs.grad = res
            return energy

    def enable_cuda_graphs(
        self, mode: str = "forward_backward"
    ) -> "KinForestSfxnNetwork":
        """Capture DOF-to-score evaluation for this fixed topology."""
        if not self.masked_dofs.is_cuda:
            raise ValueError("CUDA graphs require CUDA degrees of freedom")
        if self.masked_dofs.numel() == 0:
            return self
        ks, sc = self._kinematic_scoring, self.whole_pose_scoring_module
        gmod = ks.with_scorer(sc._graph_capturable_module(ks.base_coords))
        _cg.capture_scoring_graphs(
            self._cuda_graphs,
            sc.weights,
            self.masked_dofs,
            mode,
            forward=gmod,
            autograd=gmod,
        )
        return self

    @property
    def full_dofs(self) -> torch.Tensor:
        """All degrees of freedom, with the current values for movable ones."""
        return self._kinematic_scoring.dofs(self.masked_dofs.detach())

    @property
    def full_coords(self) -> torch.Tensor:
        """Pose coordinates at the current degrees of freedom, without gradients."""
        with torch.no_grad():
            return self._kinematic_scoring.coords(self.masked_dofs)

    @property
    def flat_coords(self) -> torch.Tensor:
        return self.full_coords.view(-1, 3)

    def _reusable_for(self, sfxn, pose, ff, mm):
        ff0, mm0 = self.fold_forest_copy, self.move_map_copy
        if ff0 is None or mm0 is None or not self._has_compatible_topology(sfxn, pose):
            return False
        if ff is not ff0 and not (
            ff.max_n_edges == ff0.max_n_edges
            and numpy.array_equal(ff.n_edges, ff0.n_edges)
            and numpy.array_equal(ff.edges, ff0.edges)
        ):
            return False
        bk, sig = pose._backend(), self._move_map_sig
        if sig is not None and sig.matches_fast(mm, bk):
            return True
        return same_move_map(bk, mm, mm0)

    def _load_dofs(self, dofs):
        self._kinematic_scoring.base_dofs.copy_(dofs)
        self._work_dofs.copy_(dofs)
        self.masked_dofs.copy_(dofs.reshape(-1)[self._dof_flat_idx])

    def _reset(self, sfxn, pose, ff, mm, *, movable_blocks=None):
        sc, mb = self._kinematic_scoring, self._movable_blocks
        if mb is None or movable_blocks is None:
            if mb is not movable_blocks:
                return False
        elif not torch.equal(mb, torch.as_tensor(movable_blocks, device=pose.device)):
            return False
        if not self._reusable_for(sfxn, pose, ff, mm):
            return False
        if not self._begin_reset(sfxn, pose, sc.base_coords, self.masked_dofs):
            return False
        with torch.no_grad():
            sc.base_coords.copy_(pose.coords)
            self._work_coords.copy_(sc.base_coords)
            self._load_dofs(self._dofs_from_coords(pose.coords))
        return True

    def _set_initial_dofs(self, dofs):
        base = self._kinematic_scoring.base_dofs
        for label, got, exp in (
            ("shape", tuple(dofs.shape), tuple(base.shape)),
            ("device", dofs.device, base.device),
        ):
            if got != exp:
                raise ValueError(
                    f"initial raw DOF {label} does not match the minimizer: {got} != {exp}"
                )
        with torch.no_grad():
            self._load_dofs(dofs.to(dtype=self.kin_dtype).detach())
        self.masked_dofs.grad = None

    def forward(self) -> torch.Tensor:
        scores = _cg.replay_scoring_graph(
            self._cuda_graphs, self.whole_pose_scoring_module, self.masked_dofs
        )
        return self._kinematic_scoring(self.masked_dofs) if scores is None else scores

    def pose_stack_from_dofs(self) -> PoseStack:
        return attrs.evolve(self.pose_stack, coords=self.full_coords)


def _build_kinforest_network(
    pose_stack,
    sfxn,
    ff,
    mm,
    verbose=False,
    cuda_graph=False,
    kin_dtype=None,
    movable_blocks=None,
):
    """Build a differentiable kinematic scoring network for a pose stack."""
    dev = pose_stack.device if verbose else None
    t0 = _ts(dev)
    km = PoseStackKinematicsModule(pose_stack, ff)
    t1 = _ts(dev)
    mmap = _kin.MinimizerMap(pose_stack, km.kmd, mm)
    t2 = _ts(dev)
    net = KinForestSfxnNetwork(
        pose_stack,
        sfxn,
        km,
        mmap.dof_mask,
        ff,
        mm,
        kin_dtype,
        movable_blocks=movable_blocks,
        cuda_graph=cuda_graph,
    )
    if verbose:
        t3 = _ts(dev)
        print(
            f"build_kinforest_network {t3 - t0: .2f}"
            f" s1: {t1 - t0: .2f} s2: {t2 - t1: .2f} s3: {t3 - t2: .2f}"
        )
    return net


def _run_min(
    sfxn_module,
    optimizer_cls=LBFGS_Armijo,
    optimizer_kwargs=None,
    verbose=False,
    per_pose=True,
):
    """Run minimization on a Cartesian or KinForest scoring network."""
    opt_kw = {} if optimizer_kwargs is None else dict(optimizer_kwargs)
    if all(p.numel() == 0 for p in sfxn_module.parameters()):
        return sfxn_module.pose_stack_from_dofs()
    tdev = next(sfxn_module.parameters()).device if verbose else None
    t0 = _ts(tdev)
    seg_ids = getattr(sfxn_module, "segment_ids", None)
    segmented = (
        per_pose
        and seg_ids is not None
        and getattr(optimizer_cls, "supports_segments", False)
    )
    if segmented:
        opt_kw["segment_ids"] = seg_ids
        ns = getattr(sfxn_module, "n_segments", None)
        if ns is not None and getattr(optimizer_cls, "supports_segment_count", False):
            opt_kw["n_segments"] = ns
    opt = optimizer_cls(sfxn_module.parameters(), **opt_kw)
    is_stock, is_lbfgs = _is_stock_net(sfxn_module), isinstance(opt, LBFGS_Armijo)
    direct_vg = sfxn_module._direct_value_and_grad if is_stock else None
    meta = (
        sfxn_module._graph_run_meta()
        if is_stock
        else {**_CLOSURE_DEFAULTS, "_graph_owner": sfxn_module}
    )
    use_outer = is_lbfgs and opt._will_capture_outer_graph(
        graph_objective=meta["_graph_objective"], segmented=segmented
    )
    copy_grad, aliased, ug = not is_lbfgs, False, False if use_outer else None

    def closure():
        nonlocal aliased
        if direct_vg is not None and (
            (E := direct_vg(copy_grad=copy_grad, use_graph=ug)) is not None
        ):
            aliased = not copy_grad
            return E if segmented else E.sum()
        aliased = False
        opt.zero_grad()
        E = sfxn_module()
        total = E.sum()
        total.backward()
        return E if segmented else total

    for attr, val in meta.items():
        setattr(closure, attr, val)

    def val_closure():
        with torch.no_grad():
            E = sfxn_module()
        return E if segmented else E.sum()

    t1 = _ts(tdev)
    val_only = getattr(opt, "value_only_line_search", False)
    try:
        opt.step(closure, val_closure) if val_only else opt.step(closure)
    finally:
        if aliased:
            for p in sfxn_module.parameters():
                if p.grad is not None:
                    p.grad = p.grad.clone()
    t2 = _ts(tdev)
    result = sfxn_module.pose_stack_from_dofs()
    if tdev is not None:
        t3 = _ts(tdev)
        print(
            f"run_min {t3 - t0: .2f} setup: {t1 - t0: .2f}"
            f" opt {t2 - t1: .2f} stack-ctor: {t3 - t2: .2f}"
        )
    return result


class _ReusableLBFGSFactory:
    """Construct once, then reset LBFGS while the segment layout is unchanged."""

    supports_segments = supports_segment_count = True

    def __init__(self):
        self.optimizer = None
        self.clear()

    def __call__(self, params, **options):
        plist = list(params)
        if len(plist) != 1:
            return LBFGS_Armijo(plist, **options)
        param, prev = plist[0], self.options
        same_layout = prev is not None and all(
            (
                lv is rv
                if isinstance(lv, torch.Tensor) or isinstance(rv, torch.Tensor)
                else lv == rv
            )
            for k in _LBFGS_LAYOUT
            for lv, rv in ((prev.get(k), options.get(k)),)
        )
        self.last_reused = (
            self.optimizer is not None
            and param is self.parameter
            and options.keys() <= _LBFGS_OPTIONS
            and same_layout
        )
        if self.last_reused:
            opt = self.optimizer
            opt._configure({**LBFGS_DEFAULTS, **options})
            g, p = opt.param_groups[0], opt._params[0]
            hist = opt.state.get(p, {}).get("old_dirs_mat")
            cap = min(g["history_size"], max(1, g["max_iter"] - 1))
            if hist is not None and hist.shape[0] != cap:
                del opt.state[p]
                opt._sy_cache = opt._outer_graph_cache = None
            opt.reset()
        else:
            self.optimizer, self.parameter = LBFGS_Armijo(plist, **options), param
        self.options = options
        return self.optimizer

    def clear(self):
        if self.optimizer is not None:
            self.optimizer.release()
        self.optimizer = self.parameter = self.options = None
        self.last_reused = False


class _ReusableMinimizer:
    """Base for topology-reusing minimizers holding a network and L-BFGS factory."""

    def __init__(self, cuda_graph=False):
        self.cuda_graph = cuda_graph
        self._lbfgs_factory = _ReusableLBFGSFactory()
        self.network = self.optimizer = None
        self.last_optimizer_reused = False

    def _clear_optimizer_state(self):
        self._lbfgs_factory.clear()
        self.optimizer, self.last_optimizer_reused = None, False

    def release_retained_state(self) -> None:
        """Release topology-specific scoring and optimizer state."""
        self._replace_network(None)

    def _replace_network(self, network: _ReusableSfxnNetwork | None) -> None:
        self._clear_optimizer_state()
        if type(self.network) in (CartesianSfxnNetwork, KinForestSfxnNetwork):
            self.network._release_graph_caches()
        self.network = network

    def _cg_arg(self):
        return "forward_backward" if self.cuda_graph else False

    def _run_network(self, opt_cls, opt_kw, verbose):
        if all(p.numel() == 0 for p in self.network.parameters()):
            self._clear_optimizer_state()
            return self.network.pose_stack_from_dofs()
        is_lbfgs = opt_cls is LBFGS_Armijo
        if verbose and is_lbfgs:
            opt_kw = {"verbose": True, **(opt_kw or {})}
        res = _run_min(
            self.network,
            self._lbfgs_factory if is_lbfgs else opt_cls,
            opt_kw,
            verbose,
        )
        self.optimizer = self._lbfgs_factory.optimizer
        self.last_optimizer_reused = self._lbfgs_factory.last_reused
        return res


class KinematicMinimizer(_ReusableMinimizer):
    """Reusable kinematic minimizer for pose stacks with stable topology."""

    def __init__(
        self,
        cuda_graph: bool | str = False,
        kin_dtype: torch.dtype | None = None,
        movable_blocks=None,
    ):
        super().__init__(cuda_graph=cuda_graph)
        self.kin_dtype, self.movable_blocks = kin_dtype, movable_blocks

    def __call__(
        self,
        pose_stack: PoseStack,
        sfxn: ScoreFunction,
        fold_forest: FoldForest,
        move_map: MoveMap,
        optimizer_cls: type[torch.optim.Optimizer] = LBFGS_Armijo,
        optimizer_kwargs: dict[str, object] | None = None,
        verbose: bool = False,
    ) -> PoseStack:
        _check_same_device(
            ("pose_stack", pose_stack), ("sfxn", sfxn), ("move_map", move_map)
        )
        _check_finite_real_coords(pose_stack)
        kdt = pose_stack.coords.dtype if self.kin_dtype is None else self.kin_dtype
        mb = self.movable_blocks
        reused = (
            self.network is not None
            and self.network.kin_dtype == kdt
            and self.network._reset(
                sfxn, pose_stack, fold_forest, move_map, movable_blocks=mb
            )
        )
        if not reused:
            network = _build_kinforest_network(
                pose_stack,
                sfxn,
                fold_forest,
                move_map,
                verbose,
                self._cg_arg(),
                kdt,
                mb,
            )
            self._replace_network(network)
        return self._run_network(optimizer_cls, optimizer_kwargs, verbose)


class CartesianMinimizer(_ReusableMinimizer):
    """Reusable Cartesian minimizer for pose stacks with stable topology."""

    def __init__(self, cuda_graph: bool = False):
        super().__init__(cuda_graph=cuda_graph)

    def __call__(
        self,
        pose_stack: PoseStack,
        sfxn: ScoreFunction,
        coord_mask: Tensor[torch.bool][:, :] | None = None,
        optimizer_cls: type[torch.optim.Optimizer] = LBFGS_Armijo,
        optimizer_kwargs: dict[str, object] | None = None,
        verbose: bool = False,
    ) -> PoseStack:
        _check_same_device(
            ("pose_stack", pose_stack), ("sfxn", sfxn), ("coord_mask", coord_mask)
        )
        _check_finite_real_coords(pose_stack)
        if not (
            self.network is not None
            and self.network._reset(sfxn, pose_stack, coord_mask)
        ):
            network = CartesianSfxnNetwork(
                sfxn, pose_stack, coord_mask, cuda_graph=self._cg_arg()
            )
            self._replace_network(network)
        return self._run_network(optimizer_cls, optimizer_kwargs, verbose)


def _default_cg(pose_stack, optimizer_cls, cuda_graph):
    if cuda_graph is not None:
        return cuda_graph
    return pose_stack.device.type == "cuda" and optimizer_cls is LBFGS_Armijo


def run_kin_min(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    fold_forest: FoldForest,
    move_map: MoveMap,
    optimizer_cls: type[torch.optim.Optimizer] = LBFGS_Armijo,
    optimizer_kwargs: dict[str, object] | None = None,
    kin_dtype: torch.dtype | None = None,
    *,
    movable_blocks: torch.Tensor | None = None,
    verbose: bool = False,
    cuda_graph: bool | None = None,
) -> PoseStack:
    """Minimize the internal degrees of freedom selected by ``move_map``.

    ``fold_forest`` determines how changing a torsion or jump moves downstream
    atoms. A new move map starts with all degrees of freedom fixed. If you
    supply ``movable_blocks`` to limit scoring, include every block that can
    move as a result. Pass optimizer settings through ``optimizer_kwargs``.
    """
    cg = _default_cg(pose_stack, optimizer_cls, cuda_graph)
    km = KinematicMinimizer(cg, kin_dtype, movable_blocks)
    return km(
        pose_stack,
        sfxn,
        fold_forest,
        move_map,
        optimizer_cls,
        optimizer_kwargs,
        verbose,
    )


def run_cart_min(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    coord_mask: Tensor[torch.bool][:, :] | None = None,
    optimizer_cls: type[torch.optim.Optimizer] = LBFGS_Armijo,
    optimizer_kwargs: dict[str, object] | None = None,
    *,
    verbose: bool = False,
    cuda_graph: bool | None = None,
) -> PoseStack:
    """Minimize Cartesian coordinates, optionally moving only selected atoms.

    Set ``coord_mask`` to a boolean array shaped ``[pose, atom]`` on the
    pose's device. Each true entry allows all three coordinates to move.
    Without a mask all atoms can move. Pass optimizer settings through
    ``optimizer_kwargs``. The default L-BFGS optimizer uses CUDA graphs on
    CUDA unless you set ``cuda_graph=False``.
    """
    return CartesianMinimizer(_default_cg(pose_stack, optimizer_cls, cuda_graph))(
        pose_stack, sfxn, coord_mask, optimizer_cls, optimizer_kwargs, verbose
    )
