"""PyTorch scoring networks and Cartesian/kinematic minimizers."""

from __future__ import annotations

from copy import deepcopy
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

_STOCK_PYTHON_TERM_FNS = {
    "ref": _st._eval_residue_energy_for_pose,
    "na_torsion": _eval_na_torsion_for_pose,
}
_CONSTRAINT_ATTRS = (
    "constraint_params",
    "constraint_atoms",
    "constraint_function_inds",
)


def _is_stock_term(term: object) -> bool:
    if isinstance(
        term, (_sm.ZeroTermPoseScoringModule, _sf._FusedLJLKAndElecWholePoseModule)
    ):
        return True
    if (
        type(term) is not _sm.TermWholePoseScoringModule
        or "_custom_score_term" in term.__dict__
    ):
        return False
    classname = getattr(term, "classname", None)
    key = TERM_KEY_BY_NAME.get(classname) if isinstance(classname, str) else None
    if key is None:
        return False
    fn = term.term_score_poses
    if EnergyTerm._registered_term_class(key)._native:
        return _sf._uses_registered_op(term, key)
    if key == "constraint":
        return (
            getattr(fn, "__func__", None)
            is _st.ConstraintEnergyTerm._constraint_pose_scores_positional
            and type(getattr(fn, "__self__", None)) is _st.ConstraintEnergyTerm
        )
    return fn is _STOCK_PYTHON_TERM_FNS.get(key)


def _tensor_has_hooks_or_dual(
    tensor: torch.Tensor, *, check_grad: bool = False
) -> bool:
    return bool(
        (check_grad and tensor.requires_grad)
        or getattr(tensor, "_backward_hooks", None)
        or getattr(tensor, "_post_accumulate_grad_hooks", None)
        or _sm._has_forward_ad_or_functorch(tensor)
    )


def _tensor_state_token(tensor: torch.Tensor, *, include_version: bool = True) -> tuple:
    is_dual = _sm._has_forward_ad_or_functorch(tensor)
    ver = (
        None
        if is_dual or not include_version or tensor.is_inference()
        else tensor._version
    )
    layout = (
        ()
        if is_dual
        else (tensor.data_ptr(), tuple(tensor.stride()), tensor.storage_offset())
    )
    return (
        id(tensor),
        layout,
        ver,
        tuple(tensor.shape),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
        is_dual,
    )


def _is_stock_minimizer_network(network: object) -> bool:
    return (
        type(network) in (CartesianSfxnNetwork, KinForestSfxnNetwork)
        and "forward" not in network.__dict__
    )


def _is_stock_unhooked_network(network: object) -> bool:
    return (
        _is_stock_minimizer_network(network)
        and not _sf._global_score_hooks()
        and not any(_sf._score_module_has_custom_call(m) for m in network.modules())
        and not any(_tensor_has_hooks_or_dual(p) for p in network.parameters())
    )


def _flat_nonzero(mask: torch.Tensor) -> torch.Tensor:
    return mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)


def _same_optional_tensor(stored, incoming, device: torch.device) -> bool:
    if stored is None or incoming is None:
        return stored is incoming
    return torch.equal(stored, torch.as_tensor(incoming, device=device))


def _iter_scorer_roots(scorer: object):
    for attr, key, with_ver in (
        ("weights", "weights", False),
        ("_term_offsets", "offset", True),
    ):
        if isinstance(t := getattr(scorer, attr, None), torch.Tensor):
            yield key, t, with_ver


def _iter_scorer_constraints(scorer: object):
    for term in getattr(scorer, "term_modules", ()):
        params = getattr(term, "term_parameters", ())
        for param in params:
            if isinstance(param, ConstraintSet):
                yield param, params


def _has_live_tensor_hooks_or_dual(tensors) -> bool:
    return any(_tensor_has_hooks_or_dual(t, check_grad=True) for t in tensors)


def _requires_eager_scoring(scorer: object) -> bool:
    terms = getattr(scorer, "term_modules", None)
    if (
        getattr(scorer, "_requires_eager_terms", lambda: True)()
        or getattr(scorer, "_has_trainable_term_parameters", False)
        or terms is None
    ):
        return True
    fwd_guard = getattr(scorer, "_has_forward_ad_or_functorch_state", None)
    if fwd_guard is not None and (fwd_guard() if callable(fwd_guard) else fwd_guard):
        return True
    for attr in (
        "_can_replay_cuda_graph",
        "_cuda_graph_eligible",
        "_graph_replay_eligible",
    ):
        guard = getattr(scorer, attr, None)
        if guard is not None and not (guard() if callable(guard) else guard):
            return True
    if _has_live_tensor_hooks_or_dual(t for _, t, _ in _iter_scorer_roots(scorer)):
        return True
    for term in terms:
        if not _is_stock_term(term):
            return True
        if isinstance(term, torch.nn.Module) and (
            _has_live_tensor_hooks_or_dual(term.parameters())
            or _has_live_tensor_hooks_or_dual(term.buffers())
        ):
            return True
        if _has_live_tensor_hooks_or_dual(
            p
            for p in getattr(term, "term_parameters", ())
            if isinstance(p, torch.Tensor)
        ):
            return True
    for cs, params in _iter_scorer_constraints(scorer):
        cplan = next(
            (p for p in params if isinstance(p, _st._ConstraintScoringPlan)), None
        )
        if cs.n_constraints > 0 and cplan is None:
            return True
        if any(_stock_constraint_opcode(f) is None for f in cs.constraint_functions):
            return True
        if cs.n_constraints > 0 and any(
            _stock_constraint_opcode(fn) is None for fn, _ in cplan.groups
        ):
            return True
        if _has_live_tensor_hooks_or_dual(getattr(cs, a) for a in _CONSTRAINT_ATTRS):
            return True
    return False


def _scorer_live_state_token(scorer: object) -> tuple:
    tokens: list[object] = []
    for attr in (
        "_graph_state_token",
        "_live_state_token",
        "graph_state_token",
        "_cuda_graph_state_token",
    ):
        guard = getattr(scorer, attr, None)
        if guard is not None:
            tokens.append((attr, guard() if callable(guard) else guard))
    tokens.extend(
        (key, _tensor_state_token(t, include_version=with_ver))
        for key, t, with_ver in _iter_scorer_roots(scorer)
    )
    for cs, _ in _iter_scorer_constraints(scorer):
        fns = tuple(
            (id(getattr(fn, "__self__", None)), id(getattr(fn, "__func__", fn)))
            for fn in cs.constraint_functions
        )
        tokens.append(
            (
                "cs",
                id(cs),
                fns,
                *(_tensor_state_token(getattr(cs, a)) for a in _CONSTRAINT_ATTRS),
            )
        )
    return tuple(tokens)


def _outer_graph_capturable(scorer: object) -> bool:
    return hasattr(scorer, "_graph_capturable_module") and not (
        torch.is_autocast_enabled() and torch.is_autocast_cache_enabled()
    )


def _set_graph_scoring_weights(graph_scoring, weights: torch.Tensor) -> None:
    if graph_scoring.weights is not weights or "weights" in graph_scoring._parameters:
        graph_scoring._parameters.pop("weights", None)
        object.__setattr__(graph_scoring, "weights", weights)


class _ReusableSfxnNetwork(torch.nn.Module):
    """Shared topology-reuse predicates and weight updates for score networks."""

    @staticmethod
    def _pose_topology_refs(pose_stack: PoseStack) -> tuple:
        return (
            pose_stack.constraint_set,
            pose_stack.inter_residue_connections,
            pose_stack.inter_block_bondsep,
        )

    def _init_score_tracking(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        movable_mask,
        **render_kwargs,
    ):
        wpsm = score_function.render_whole_pose_scoring_module(
            pose_stack, movable_blocks=movable_mask, **render_kwargs
        )
        self.whole_pose_scoring_module = wpsm
        object.__setattr__(self, "_graph_scoring", None)
        self._score_function = score_function
        self._score_function_versions = (
            score_function._terms_version,
            score_function._options_version,
        )
        self.pose_stack, self.n_segments = pose_stack, pose_stack.n_poses
        self._topology_refs = self._pose_topology_refs(pose_stack)
        self._coord_dtype = pose_stack.coords.dtype
        distances: tuple[str, ...] = ()
        if isinstance(bondsep := pose_stack.inter_block_bondsep, InterBlockBondsep):
            distances = ("near_blocks", "bondsep")
        elif bondsep is not None:
            has_nbr = any(
                getattr(t, "block_neighbor_cutoff", None) is not None
                for t in wpsm.term_modules
            )
            distances = (
                "inter_block_bondsep",
                *(("near_blocks", "bondsep") if has_nbr else ()),
            )
        self._layout = _sf._RenderedTopology(pose_stack, distances=distances)
        if movable_mask is None:
            self._frozen_indices = None
        else:
            mask = torch.as_tensor(
                movable_mask, device=pose_stack.device, dtype=torch.bool
            )
            real = pose_stack.real_atoms
            if mask.shape == pose_stack.block_type_ind.shape:
                frozen = torch.zeros_like(real)
                frozen[real] = (
                    (~mask)
                    .reshape(-1)
                    .repeat_interleave(pose_stack.n_ats_per_block.reshape(-1))
                )
            else:
                frozen = ~mask & real
            self._frozen_indices = _flat_nonzero(frozen)
        # Configure precise gradients on this minimizer's plan before graph capture.
        get_plan = getattr(wpsm, "_get_whole_pose_plan", None)
        plan = None if get_plan is None else get_plan(pose_stack.coords)
        if plan is not None:
            plan.precise_gradient = pose_stack.coords.dtype == torch.float32
        return wpsm, plan

    def _has_compatible_topology(
        self, score_function: ScoreFunction, pose_stack: PoseStack
    ) -> bool:
        return (
            score_function is self._score_function
            and self._score_function_versions
            == (score_function._terms_version, score_function._options_version)
            and pose_stack.coords.dtype == self._coord_dtype
            and all(
                a is b
                for a, b in zip(
                    self._pose_topology_refs(pose_stack), self._topology_refs
                )
            )
            and self._layout.matches(pose_stack)
        )

    def direct_value_and_grad(self, *, copy_grad: bool = True) -> torch.Tensor | None:
        return self._direct_value_and_grad(copy_grad=copy_grad)

    def _direct_scorer(
        self, *, check_outer_graph: bool = False, unhooked: bool = False
    ):
        if unhooked and not _is_stock_unhooked_network(self):
            return None
        scorer = self.whole_pose_scoring_module
        weights = getattr(scorer, "weights", None)
        if (
            _requires_eager_scoring(scorer)
            or weights is None
            or weights.is_inference()
            or (
                check_outer_graph
                and self._graph_scoring is not None
                and not _outer_graph_capturable(scorer)
            )
        ):
            return None
        return scorer, weights

    def _try_init_outer_graph_scoring(
        self, plan, mode: str, coords: torch.Tensor
    ) -> bool:
        if (
            plan is None
            or mode != "forward_backward"
            or (eligible := self._direct_scorer()) is None
            or not _outer_graph_capturable(eligible[0])
        ):
            return False
        scorer, weights = eligible
        graph_scoring = scorer._graph_capturable_module(coords)
        _set_graph_scoring_weights(graph_scoring, weights)
        object.__setattr__(self, "_graph_scoring", graph_scoring)
        return True

    def _cuda_graph_mode(
        self, param: torch.Tensor, wpsm, cuda_graph: bool | str, *, require_cuda: bool
    ) -> str | None:
        if not (
            cuda_graph
            and param.numel() > 0
            and (not require_cuda or param.is_cuda)
            and _is_stock_minimizer_network(self)
            and not (param.is_cuda and _requires_eager_scoring(wpsm))
        ):
            return None
        return cuda_graph if isinstance(cuda_graph, str) else "forward_backward"

    def _graph_run_meta(self) -> dict[str, object]:
        scorer = self.whole_pose_scoring_module
        unhooked = _is_stock_unhooked_network(self)
        eligible = self._direct_scorer(check_outer_graph=True) if unhooked else None
        has_graph = any(
            (
                getattr(self, "_use_direct_plan_cuda_graph", False),
                getattr(self, "_direct_cg", None) is not None,
                getattr(self, "_use_outer_graph", False),
                getattr(scorer, "_use_plan_cuda_graph", False),
            )
        )
        graph_objective = eligible is not None and has_graph
        return {
            "_graph_objective": graph_objective,
            "_batched_poll": unhooked
            and (eligible is not None or not _requires_eager_scoring(scorer)),
            "_graph_owner": self,
            "_graph_weights": (
                eligible[1] if eligible else getattr(scorer, "weights", None)
            ),
            "_graph_state_token": (
                _scorer_live_state_token(scorer) if graph_objective else None
            ),
        }

    def _eval_score_and_coord_grad(
        self,
        coords: torch.Tensor,
        *,
        copy_grad: bool = True,
        use_graph: bool | None = None,
        for_outer_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        scorer = self.whole_pose_scoring_module
        if (vg_fn := getattr(scorer, "value_and_grad", None)) is not None:
            kw: dict[str, object] = (
                {} if use_graph is None else {"use_graph": use_graph}
            )
            if not copy_grad or use_graph is not None:
                kw["copy_grad"] = copy_grad
            if (res := vg_fn(coords, **kw)) is not None:
                return res
        if (
            self._graph_scoring is None
            or (eligible := self._direct_scorer(check_outer_graph=True)) is None
        ):
            return None
        _set_graph_scoring_weights(self._graph_scoring, eligible[1])
        if (
            for_outer_graph
            and (plan := getattr(self._graph_scoring, "_plan", None)) is not None
        ):
            # Avoid capturing a throwaway inner plan graph during outer warmup.
            plan._ag_hits.clear()
        with torch.enable_grad():
            coords_in = coords.detach().requires_grad_(True)
            energy = self._graph_scoring(coords_in)
            grad = (
                torch.autograd.grad(energy.sum(), (coords_in,), allow_unused=True)[0]
                if energy.requires_grad
                else None
            )
            grad = torch.zeros_like(coords_in) if grad is None else grad.detach()
        return energy.detach(), grad

    def _begin_reset(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        prev_coords: torch.Tensor,
        param: torch.nn.Parameter,
    ) -> bool:
        idx = self._frozen_indices
        if (
            idx is not None
            and idx.numel() > 0
            and not torch.equal(
                prev_coords.reshape(-1, 3).index_select(0, idx),
                pose_stack.coords.reshape(-1, 3).index_select(0, idx),
            )
        ):
            return False
        self.pose_stack = pose_stack
        with torch.no_grad():
            self.whole_pose_scoring_module.weights.copy_(
                score_function.weights_tensor().unsqueeze(1)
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
        effective_mask = (
            None
            if coord_mask is None
            else coord_mask.to(dtype=torch.bool) & pose_stack.real_atoms
        )
        wpsm, plan = self._init_score_tracking(
            score_function, pose_stack, effective_mask, cuda_graph=False
        )
        self.full_coords = pose_stack.coords.clone().detach()
        self._uses_default_coord_mask = effective_mask is None
        self.coord_mask = (
            pose_stack.real_atoms if effective_mask is None else effective_mask.clone()
        )
        # Reuse the default movable-atom index tensor on the same pose topology.
        self._coord_flat_idx = (
            pose_stack._cached(
                "_cart_movable_atoms",
                lambda: _flat_nonzero(self.coord_mask),
                self.coord_mask,
            )
            if effective_mask is None
            else _flat_nonzero(self.coord_mask)
        )
        self._all_coords_movable = (
            self._coord_flat_idx.numel() == self.coord_mask.numel()
        )
        flat = self.full_coords.view(-1, self.full_coords.shape[-1])
        self.masked_coords = torch.nn.Parameter(
            flat if self._all_coords_movable else flat[self._coord_flat_idx]
        )
        if self._all_coords_movable:
            self.full_coords = self.masked_coords.view_as(self.full_coords)
        self._use_outer_graph = False
        if (
            mode := self._cuda_graph_mode(
                self.masked_coords, wpsm, cuda_graph, require_cuda=True
            )
        ) is not None:
            enable_plan = getattr(wpsm, "enable_plan_cuda_graph", None)
            if not (enable_plan is not None and enable_plan(pose_stack.coords)):
                self._use_outer_graph = self._try_init_outer_graph_scoring(
                    plan, mode, pose_stack.coords
                )
                if not self._use_outer_graph:
                    wpsm.enable_cuda_graphs(pose_stack.coords, mode=mode)
        self.segment_ids = torch.div(
            self._coord_flat_idx, self.full_coords.shape[1], rounding_mode="floor"
        ).repeat_interleave(self.full_coords.shape[-1])

    def _reusable_for(
        self, score_function: ScoreFunction, pose_stack: PoseStack, coord_mask=None
    ) -> bool:
        if not self._has_compatible_topology(score_function, pose_stack) or (
            (coord_mask is None) != self._uses_default_coord_mask
        ):
            return False
        if coord_mask is None or coord_mask is self.coord_mask:
            return True
        return coord_mask.shape == pose_stack.coords.shape[:2] and torch.equal(
            coord_mask.to(dtype=torch.bool) & pose_stack.real_atoms, self.coord_mask
        )

    def _reset(
        self, score_function: ScoreFunction, pose_stack: PoseStack, coord_mask=None
    ) -> bool:
        if not self._reusable_for(
            score_function, pose_stack, coord_mask
        ) or not self._begin_reset(
            score_function, pose_stack, self.full_coords, self.masked_coords
        ):
            return False
        with torch.no_grad():
            self.full_coords.copy_(pose_stack.coords)
            if not self._all_coords_movable:
                self.masked_coords.copy_(
                    pose_stack.coords.reshape(-1, 3)[self._coord_flat_idx]
                )
        return True

    def _current_coords(
        self, *, detach: bool = False, clone: bool = False
    ) -> torch.Tensor:
        if self._all_coords_movable:
            coords = self.full_coords.detach() if detach else self.full_coords
            return coords.clone() if clone else coords
        masked = self.masked_coords.detach() if detach else self.masked_coords
        target = self.full_coords.detach()
        if clone:
            target = target.clone()
        else:
            self.full_coords = target
        target.view(-1, target.shape[-1])[self._coord_flat_idx] = masked
        return target

    def _direct_value_and_grad(
        self, *, copy_grad: bool = True, use_graph: bool | None = None
    ) -> torch.Tensor | None:
        if self._direct_scorer(unhooked=True) is None:
            return None
        with torch.no_grad():
            res = self._eval_score_and_coord_grad(
                self._current_coords(detach=True),
                copy_grad=copy_grad,
                use_graph=use_graph,
                for_outer_graph=use_graph is False,
            )
        if res is None:
            return None
        energy, grad = res
        self.masked_coords.grad = (
            grad.view_as(self.masked_coords)
            if self._all_coords_movable
            else grad.view(-1, grad.shape[-1])[self._coord_flat_idx]
        )
        return energy

    def forward(self) -> torch.Tensor:
        return self.whole_pose_scoring_module(self._current_coords())

    def pose_stack_from_dofs(self) -> PoseStack:
        return attrs.evolve(
            self.pose_stack, coords=self._current_coords(detach=True, clone=True)
        )


class _KinematicScoringModule(torch.nn.Module):
    """Out-of-place DOF-to-score module suitable for eager or CUDA-graph execution."""

    def __init__(
        self, kin_module, scoring_module, base_dofs, base_coords, dof_flat_idx, atom_idx
    ):
        super().__init__()
        self.kin_module, self.scoring_module = kin_module, scoring_module
        self.base_dofs, self.base_coords = base_dofs, base_coords
        self.dof_flat_idx, self.atom_idx = dof_flat_idx, atom_idx

    def dofs(self, masked_dofs: torch.Tensor) -> torch.Tensor:
        return (
            self.base_dofs.view(-1)
            .index_put((self.dof_flat_idx,), masked_dofs)
            .view_as(self.base_dofs)
        )

    def coords(self, masked_dofs: torch.Tensor) -> torch.Tensor:
        if masked_dofs.numel() == 0:
            return torch.cat(
                (self.base_coords.reshape(-1), masked_dofs.to(self.base_coords.dtype))
            ).view_as(self.base_coords)
        kin_coords = self.kin_module(self.dofs(masked_dofs))
        return (
            self.base_coords.view(-1, 3)
            .index_put((self.atom_idx,), kin_coords[1:].to(self.base_coords.dtype))
            .view_as(self.base_coords)
        )

    def forward(self, masked_dofs: torch.Tensor) -> torch.Tensor:
        return self.scoring_module(self.coords(masked_dofs))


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
        torch_device = pose_stack.device
        wpsm, plan = self._init_score_tracking(
            score_function, pose_stack, movable_blocks
        )
        kmd = kin_module.kmd
        self._movable_blocks = (
            None
            if movable_blocks is None
            else torch.as_tensor(movable_blocks, device=torch_device).clone()
        )
        self.fold_forest_copy, self.move_map_copy = (
            deepcopy(fold_forest),
            deepcopy(move_map),
        )
        self._move_map_sig = (
            None
            if move_map is None
            else MoveMapSignature.from_move_map(move_map, pose_stack._backend())
        )
        self.kin_module, self.kin_dtype = kin_module, kin_dtype
        self.orig_coords_shape = pose_stack.coords.shape
        self.id = kmd.forest.id
        self._atom_idx = self.id[1:].to(torch.int64)

        base_coords = pose_stack.coords.clone().detach()
        raw_dofs = self._dofs_from_coords(base_coords)
        if dof_mask is None:
            dof_mask = torch.zeros(
                raw_dofs.shape, dtype=torch.bool, device=torch_device
            )
            dt = kmd.forest.doftype
            dof_mask[dt == _kin.NodeType.bond, _kin.BondDOFTypes.phi_c] = True
            dof_mask[
                dt == _kin.NodeType.jump, : int(_kin.JumpDOFTypes.RBdel_gamma) + 1
            ] = True
        self.dof_mask = dof_mask
        self._dof_flat_idx = _flat_nonzero(dof_mask)
        self.masked_dofs = torch.nn.Parameter(
            raw_dofs.reshape(-1).index_select(0, self._dof_flat_idx)
        )
        self.segment_ids = (
            self.id[self._dof_flat_idx // raw_dofs.shape[1]]
            // pose_stack.coords.shape[1]
        ).long()
        assert bool((self.segment_ids >= 0).all()), "root node dofs cannot be minimized"

        self._kinematic_scoring = _KinematicScoringModule(
            kin_module, wpsm, raw_dofs, base_coords, self._dof_flat_idx, self._atom_idx
        )
        self._work_dofs, self._work_coords = raw_dofs.clone(), base_coords.clone()
        self._work_kin_grad = torch.zeros(
            (self.id.shape[0], 3), dtype=kin_dtype, device=torch_device
        )
        self._direct_cg: tuple | None = None
        self._use_direct_plan_cuda_graph = False
        self._plan = plan
        self._cuda_graphs: dict[str, object] = {}
        if (
            mode := self._cuda_graph_mode(
                self.masked_dofs, wpsm, cuda_graph, require_cuda=False
            )
        ) is not None:
            if (
                mode == "forward_backward"
                and self.masked_dofs.is_cuda
                and plan is not None
                and (
                    (
                        not plan._extra_terms
                        and getattr(wpsm, "value_and_grad", None) is not None
                    )
                    or self._try_init_outer_graph_scoring(plan, mode, base_coords)
                )
            ):
                self._use_direct_plan_cuda_graph = True
            else:
                self.enable_cuda_graphs(mode)

    def _dofs_from_coords(self, coords: torch.Tensor) -> torch.Tensor:
        forest = self.kin_module.kmd.forest
        kincoords = torch.zeros(
            (forest.id.shape[0], 3), dtype=self.kin_dtype, device=coords.device
        )
        kincoords[1:] = coords.view(-1, 3)[self._atom_idx].to(self.kin_dtype)
        return forest.inverse(kincoords)

    def _direct_eval_body(
        self, masked_dofs: torch.Tensor, *, for_graph_capture: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if masked_dofs.numel() == 0 or (
            getattr(self.whole_pose_scoring_module, "value_and_grad", None) is None
            and self._graph_scoring is None
        ):
            return None
        km = self.kin_module
        self._work_dofs.view(-1)[self._dof_flat_idx] = masked_dofs
        kin_coords, hts = _forward_with_ht_op(
            self._work_dofs, km.nodes_f, km.scans_f, km.gens_f, km.kinforest
        )
        self._work_coords.view(-1, 3)[self._atom_idx] = kin_coords[1:].to(
            self._work_coords.dtype
        )
        res = self._eval_score_and_coord_grad(
            self._work_coords,
            copy_grad=False,
            use_graph=False if for_graph_capture else None,
            for_outer_graph=for_graph_capture,
        )
        if res is None:
            return None
        energy, coord_grad = res
        self._work_kin_grad[1:] = coord_grad.view(-1, 3)[self._atom_idx].to(
            self.kin_dtype
        )
        dof_grad = _kin_deriv_op(
            self._work_kin_grad,
            hts,
            self._work_dofs,
            km.nodes_b,
            km.scans_b,
            km.gens_b,
            km.kinforest,
        )
        return energy, dof_grad.view(-1)[self._dof_flat_idx]

    def _enable_direct_plan_cuda_graph(self, plan=None) -> bool:
        if not self._use_direct_plan_cuda_graph:
            return False
        if self._direct_cg is not None:
            return True
        if (
            eligible := self._direct_scorer(check_outer_graph=True, unhooked=True)
        ) is None:
            return False
        scorer, weights = eligible
        with torch.no_grad():
            static_in = self.masked_dofs.detach().clone()
            state = _scorer_live_state_token(scorer)
            with _cg._capture_stream(static_in.device):
                if self._direct_eval_body(static_in, for_graph_capture=True) is None:
                    return False
                graph = torch.cuda.CUDAGraph()
                with (
                    _cg.capture_guard(),
                    _cg._record(graph, capture_error_mode="thread_local"),
                ):
                    res = self._direct_eval_body(static_in, for_graph_capture=True)
                assert res is not None
            self._direct_cg = (graph, static_in, *res, weights, state)
        return True

    def _direct_value_and_grad(
        self, *, copy_grad: bool = True, use_graph: bool | None = None
    ) -> torch.Tensor | None:
        if self._cuda_graphs or not _is_stock_unhooked_network(self):
            return None
        if (eligible := self._direct_scorer(check_outer_graph=True)) is None:
            self._direct_cg = None
            return None
        scorer, weights = eligible
        want_graph = (
            self._use_direct_plan_cuda_graph if use_graph is None else use_graph
        )
        with torch.no_grad():
            capturing = False
            if self.masked_dofs.is_cuda:
                if self.masked_dofs.device.index == torch.cuda.current_device():
                    capturing = torch.cuda.is_current_stream_capturing()
                else:
                    with torch.cuda.device(self.masked_dofs.device):
                        capturing = torch.cuda.is_current_stream_capturing()
            if not capturing and want_graph and self._use_direct_plan_cuda_graph:
                if (cg := self._direct_cg) is not None and (
                    weights is not cg[4] or _scorer_live_state_token(scorer) != cg[5]
                ):
                    self._direct_cg = cg = None
                if cg is None and self._enable_direct_plan_cuda_graph(self._plan):
                    cg = self._direct_cg
                if cg is not None:
                    graph, static_in, static_e, static_g, _, _ = cg
                    static_in.copy_(self.masked_dofs.detach())
                    graph.replay()
                    self.masked_dofs.grad = static_g.clone() if copy_grad else static_g
                    return static_e.clone()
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
        ks = self._kinematic_scoring
        graph_module = _KinematicScoringModule(
            ks.kin_module,
            self.whole_pose_scoring_module._graph_capturable_module(ks.base_coords),
            ks.base_dofs,
            ks.base_coords,
            ks.dof_flat_idx,
            ks.atom_idx,
        )
        _cg.capture_scoring_graphs(
            self._cuda_graphs,
            self.whole_pose_scoring_module.weights,
            self.masked_dofs,
            mode,
            forward=graph_module,
            autograd=graph_module,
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

    def _reusable_for(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        fold_forest: FoldForest,
        move_map: MoveMap,
    ) -> bool:
        ff, mm = self.fold_forest_copy, self.move_map_copy
        if (
            ff is None
            or mm is None
            or not self._has_compatible_topology(score_function, pose_stack)
        ):
            return False
        if fold_forest is not ff and not (
            fold_forest.max_n_edges == ff.max_n_edges
            and numpy.array_equal(fold_forest.n_edges, ff.n_edges)
            and numpy.array_equal(fold_forest.edges, ff.edges)
        ):
            return False
        backend = pose_stack._backend()
        return (
            self._move_map_sig is not None
            and self._move_map_sig.matches_fast(move_map, backend)
        ) or same_move_map(backend, move_map, mm)

    def _load_dofs(self, dofs: torch.Tensor) -> None:
        self._kinematic_scoring.base_dofs.copy_(dofs)
        self._work_dofs.copy_(dofs)
        self.masked_dofs.copy_(dofs.reshape(-1)[self._dof_flat_idx])

    def _reset(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        fold_forest: FoldForest,
        move_map: MoveMap,
        *,
        movable_blocks=None,
    ) -> bool:
        scoring = self._kinematic_scoring
        if (
            not _same_optional_tensor(
                self._movable_blocks, movable_blocks, pose_stack.device
            )
            or not self._reusable_for(score_function, pose_stack, fold_forest, move_map)
            or not self._begin_reset(
                score_function, pose_stack, scoring.base_coords, self.masked_dofs
            )
        ):
            return False
        with torch.no_grad():
            scoring.base_coords.copy_(pose_stack.coords)
            # Refresh fixed DOFs and padding once. Each evaluation overwrites
            # every movable DOF, real coordinate and non-root gradient.
            self._work_coords.copy_(scoring.base_coords)
            self._load_dofs(self._dofs_from_coords(pose_stack.coords))
        return True

    def _set_initial_dofs(self, initial_raw_dofs: torch.Tensor) -> None:
        base_dofs = self._kinematic_scoring.base_dofs
        for label, got, expected in (
            ("shape", tuple(initial_raw_dofs.shape), tuple(base_dofs.shape)),
            ("device", initial_raw_dofs.device, base_dofs.device),
        ):
            if got != expected:
                raise ValueError(
                    f"initial raw DOF {label} does not match the minimizer: "
                    f"{got} != {expected}"
                )
        with torch.no_grad():
            self._load_dofs(initial_raw_dofs.to(dtype=self.kin_dtype).detach())
        self.masked_dofs.grad = None

    def forward(self) -> torch.Tensor:
        scores = _cg.replay_scoring_graph(
            self._cuda_graphs, self.whole_pose_scoring_module, self.masked_dofs
        )
        return (
            scores if scores is not None else self._kinematic_scoring(self.masked_dofs)
        )

    def pose_stack_from_dofs(self) -> PoseStack:
        return attrs.evolve(self.pose_stack, coords=self.full_coords)


def _timestamp(device: torch.device | None) -> float:
    if device is None:
        return 0.0
    _synchronize_device(device)
    return time.perf_counter()


def _build_kinforest_network(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    ff: FoldForest,
    mm: MoveMap,
    verbose: bool = False,
    cuda_graph: bool | str = False,
    kin_dtype: torch.dtype | None = None,
    movable_blocks=None,
) -> KinForestSfxnNetwork:
    """Build a differentiable kinematic scoring network for a pose stack."""
    dev = pose_stack.device if verbose else None
    t0 = _timestamp(dev)
    kin_module = PoseStackKinematicsModule(pose_stack, ff)
    t1 = _timestamp(dev)
    minimizer_map = _kin.MinimizerMap(pose_stack, kin_module.kmd, mm)
    t2 = _timestamp(dev)
    kf_network = KinForestSfxnNetwork(
        pose_stack,
        sfxn,
        kin_module,
        minimizer_map.dof_mask,
        ff,
        mm,
        kin_dtype,
        movable_blocks=movable_blocks,
        cuda_graph=cuda_graph,
    )
    if verbose:
        t3 = _timestamp(dev)
        print(
            f"build_kinforest_network {t3 - t0: .2f}"
            f" s1: {t1 - t0: .2f} s2: {t2 - t1: .2f} s3: {t3 - t2: .2f}"
        )
    return kf_network


def _run_min(
    sfxn_module: CartesianSfxnNetwork | KinForestSfxnNetwork,
    optimizer_cls: type[torch.optim.Optimizer] = LBFGS_Armijo,
    optimizer_kwargs: dict[str, object] | None = None,
    verbose: bool = False,
    per_pose: bool = True,
) -> PoseStack:
    """Run minimization on a Cartesian or KinForest scoring network."""
    optimizer_kwargs = {} if optimizer_kwargs is None else dict(optimizer_kwargs)
    if all(p.numel() == 0 for p in sfxn_module.parameters()):
        return sfxn_module.pose_stack_from_dofs()
    timing_device = next(sfxn_module.parameters()).device if verbose else None
    t0 = _timestamp(timing_device)

    segment_ids = getattr(sfxn_module, "segment_ids", None)
    segmented = (
        per_pose
        and segment_ids is not None
        and getattr(optimizer_cls, "supports_segments", False)
    )
    if segmented:
        optimizer_kwargs["segment_ids"] = segment_ids
        if (n_seg := getattr(sfxn_module, "n_segments", None)) is not None and getattr(
            optimizer_cls, "supports_segment_count", False
        ):
            optimizer_kwargs["n_segments"] = n_seg

    optimizer = optimizer_cls(sfxn_module.parameters(), **optimizer_kwargs)
    is_stock = _is_stock_minimizer_network(sfxn_module)
    is_lbfgs = isinstance(optimizer, LBFGS_Armijo)
    direct_vg = sfxn_module._direct_value_and_grad if is_stock else None
    meta = (
        sfxn_module._graph_run_meta()
        if is_stock
        else {**_CLOSURE_DEFAULTS, "_graph_owner": sfxn_module}
    )
    use_outer_graph = is_lbfgs and optimizer._will_capture_outer_graph(
        graph_objective=meta["_graph_objective"], segmented=segmented
    )
    # SegmentedLBFGSPolicy always copies flat_grad into owned prev_flat_grad
    # before invoking closure() again, so avoiding the CUDA-graph grad clone is safe.
    copy_grad, used_aliased_grad = not is_lbfgs, False

    def closure() -> torch.Tensor:
        nonlocal used_aliased_grad
        if (
            direct_vg is not None
            and (
                E := direct_vg(
                    copy_grad=copy_grad, use_graph=False if use_outer_graph else None
                )
            )
            is not None
        ):
            used_aliased_grad = not copy_grad
            return E if segmented else E.sum()
        used_aliased_grad = False
        optimizer.zero_grad()
        E = sfxn_module()
        total = E.sum()
        total.backward()
        return E if segmented else total

    for attr, val in meta.items():
        setattr(closure, attr, val)

    def value_only_closure() -> torch.Tensor:
        with torch.no_grad():
            E = sfxn_module()
        return E if segmented else E.sum()

    t1 = _timestamp(timing_device)
    try:
        if getattr(optimizer, "value_only_line_search", False):
            optimizer.step(closure, value_only_closure)
        else:
            optimizer.step(closure)
    finally:
        if used_aliased_grad:
            # Detach final grads from any static CUDA-graph output buffer.
            for param in sfxn_module.parameters():
                if param.grad is not None:
                    param.grad = param.grad.clone()
    t2 = _timestamp(timing_device)
    new_pose_stack = sfxn_module.pose_stack_from_dofs()
    if timing_device is not None:
        t3 = _timestamp(timing_device)
        print(
            f"run_min {t3 - t0: .2f} setup: {t1 - t0: .2f}"
            f" opt {t2 - t1: .2f} stack-ctor: {t3 - t2: .2f}"
        )
    return new_pose_stack


_LBFGS_LAYOUT_OPTIONS = ("segment_ids", "n_segments")
_LBFGS_OPTIONS = frozenset(LBFGS_DEFAULTS).union(_LBFGS_LAYOUT_OPTIONS)


class _ReusableLBFGSFactory:
    """Construct once, then reset LBFGS while the segment layout is unchanged."""

    supports_segments = True
    supports_segment_count = True

    def __init__(self):
        self.optimizer: LBFGS_Armijo | None = None
        self.clear()

    @staticmethod
    def _same_layout(left: dict[str, object], right: dict[str, object]) -> bool:
        return all(
            (
                lv is rv
                if isinstance(lv, torch.Tensor) or isinstance(rv, torch.Tensor)
                else lv == rv
            )
            for lv, rv in ((left.get(k), right.get(k)) for k in _LBFGS_LAYOUT_OPTIONS)
        )

    @staticmethod
    def _reconfigure(optimizer: LBFGS_Armijo, options: dict[str, object]) -> None:
        """Apply scalar settings exactly as ``LBFGS_Armijo.__init__`` would."""
        optimizer._configure({**LBFGS_DEFAULTS, **options})
        group, param = optimizer.param_groups[0], optimizer._params[0]
        history = optimizer.state.get(param, {}).get("old_dirs_mat")
        capacity = min(group["history_size"], max(1, group["max_iter"] - 1))
        if history is not None and history.shape[0] != capacity:
            # A different ring size changes wrap order. Reallocate like a fresh run.
            del optimizer.state[param]
            optimizer._sy_cache = optimizer._outer_graph_cache = None
        optimizer.reset()

    def __call__(self, params, **options) -> LBFGS_Armijo:
        parameters = list(params)
        if len(parameters) != 1:
            return LBFGS_Armijo(parameters, **options)
        parameter = parameters[0]
        self.last_reused = (
            self.optimizer is not None
            and parameter is self.parameter
            and self.options is not None
            and options.keys() <= _LBFGS_OPTIONS
            and self._same_layout(self.options, options)
        )
        if self.last_reused:
            assert self.optimizer is not None
            self._reconfigure(self.optimizer, options)
        else:
            self.optimizer = LBFGS_Armijo(parameters, **options)
            self.parameter = parameter
        self.options = options
        return self.optimizer

    def clear(self) -> None:
        if self.optimizer is not None:
            self.optimizer.release()
        self.optimizer = self.parameter = self.options = None
        self.last_reused = False


class _ReusableMinimizer:
    """Base for topology-reusing minimizers holding a network and L-BFGS factory."""

    def __init__(self, cuda_graph: bool | str = False):
        self.cuda_graph = cuda_graph
        self._lbfgs_factory = _ReusableLBFGSFactory()
        self.network = None
        self.optimizer = None
        self.last_optimizer_reused = False

    def _clear_optimizer_state(self) -> None:
        self._lbfgs_factory.clear()
        self.optimizer, self.last_optimizer_reused = None, False

    def release_retained_state(self) -> None:
        """Release topology-specific scoring and optimizer state."""
        self._clear_optimizer_state()
        self.network = None

    def _run_or_build(
        self,
        can_reuse: bool,
        build,
        optimizer_cls: type[torch.optim.Optimizer],
        optimizer_kwargs: dict[str, object] | None,
        verbose: bool,
    ) -> PoseStack:
        if not can_reuse:
            self.network = build("forward_backward" if self.cuda_graph else False)
        if all(p.numel() == 0 for p in self.network.parameters()):
            self._clear_optimizer_state()
            return self.network.pose_stack_from_dofs()
        is_lbfgs = optimizer_cls is LBFGS_Armijo
        if verbose and is_lbfgs:
            optimizer_kwargs = {"verbose": True, **(optimizer_kwargs or {})}
        result = _run_min(
            self.network,
            optimizer_cls=self._lbfgs_factory if is_lbfgs else optimizer_cls,
            optimizer_kwargs=optimizer_kwargs,
            verbose=verbose,
        )
        self.optimizer = self._lbfgs_factory.optimizer
        self.last_optimizer_reused = self._lbfgs_factory.last_reused
        return result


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
        kin_dtype = (
            pose_stack.coords.dtype if self.kin_dtype is None else self.kin_dtype
        )
        reused = (
            self.network is not None
            and self.network.kin_dtype == kin_dtype
            and self.network._reset(
                sfxn,
                pose_stack,
                fold_forest,
                move_map,
                movable_blocks=self.movable_blocks,
            )
        )
        return self._run_or_build(
            reused,
            lambda cg: _build_kinforest_network(
                pose_stack,
                sfxn,
                fold_forest,
                move_map,
                verbose,
                cg,
                kin_dtype,
                self.movable_blocks,
            ),
            optimizer_cls,
            optimizer_kwargs,
            verbose,
        )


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
        reused = self.network is not None and self.network._reset(
            sfxn, pose_stack, coord_mask
        )
        return self._run_or_build(
            reused,
            lambda cg: CartesianSfxnNetwork(
                sfxn, pose_stack, coord_mask, cuda_graph=cg
            ),
            optimizer_cls,
            optimizer_kwargs,
            verbose,
        )


def _default_cuda_graph(
    pose_stack: PoseStack,
    optimizer_cls: type[torch.optim.Optimizer],
    cuda_graph: bool | None,
) -> bool:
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
    return KinematicMinimizer(
        _default_cuda_graph(pose_stack, optimizer_cls, cuda_graph),
        kin_dtype,
        movable_blocks,
    )(pose_stack, sfxn, fold_forest, move_map, optimizer_cls, optimizer_kwargs, verbose)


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
    return CartesianMinimizer(
        _default_cuda_graph(pose_stack, optimizer_cls, cuda_graph)
    )(pose_stack, sfxn, coord_mask, optimizer_cls, optimizer_kwargs, verbose)
