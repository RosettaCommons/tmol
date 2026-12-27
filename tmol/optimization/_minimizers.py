"""PyTorch scoring networks and Cartesian/kinematic minimizers."""

from __future__ import annotations

from copy import deepcopy
import time

import attrs
import numpy
import torch
import torch.nn.modules.module as _nn_module

from tmol.kinematics._kinematics import (
    BondDOFTypes,
    JumpDOFTypes,
    MinimizerMap,
    MoveMap,
    NodeType,
    PoseStackKinematicsModule,
)
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.score._energy_term import EnergyTerm
from tmol.score._score_function import (
    ScoreFunction,
    _FusedLJLKAndElecWholePoseModule,
    _RenderedTopology,
)
from tmol.score._standard_terms import (
    ConstraintEnergyTerm,
    _ConstraintScoringPlan,
    _eval_residue_energy_for_pose,
)
from tmol.score.common._cuda_graph import (
    _capture_stream,
    _record,
    capture_guard,
    capture_scoring_graphs,
    replay_scoring_graph,
)
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol.score.na_torsion._na_torsion_energy_term import _eval_na_torsion_for_pose
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.cache import MoveMapSignature, same_move_map
from tmol_core.kinematics.fold_forest import FoldForest
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.pose.constraints import ConstraintSet
from tmol_core.optimization.setup import LBFGS_DEFAULTS, validate_settings
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.channels import TERM_KEY_BY_NAME

_BUILTIN_CONSTRAINT_FUNCS = frozenset(
    cb.__func__
    for cb in (
        ConstraintEnergyTerm.harmonic,
        ConstraintEnergyTerm.harmonic_angle,
        ConstraintEnergyTerm.harmonic_coordinate,
        ConstraintEnergyTerm.bounded,
        ConstraintEnergyTerm.circularharmonic,
        ConstraintEnergyTerm.coordinate_flatbottom,
    )
)


def _scorer_requires_eager_terms(scorer: object) -> bool:
    return bool(getattr(scorer, "_requires_eager_terms", lambda: True)())


def _is_builtin_constraint_callback(fn: object) -> bool:
    return (
        getattr(fn, "__self__", None) is ConstraintEnergyTerm
        and getattr(fn, "__func__", None) in _BUILTIN_CONSTRAINT_FUNCS
    )


def _is_stock_term_scoring_module(term: TermWholePoseScoringModule) -> bool:
    key = TERM_KEY_BY_NAME.get(term.classname)
    if key is None:
        return False
    score_fn = term.term_score_poses
    cls = EnergyTerm._registered_term_class(key)
    if cls._native:
        return score_fn == cls._prepared_kernels().pose
    if key == "constraint":
        return (
            getattr(score_fn, "__func__", None)
            is ConstraintEnergyTerm._constraint_pose_scores_positional
            and type(getattr(score_fn, "__self__", None)) is ConstraintEnergyTerm
        )
    if key == "ref":
        return score_fn is _eval_residue_energy_for_pose
    if key == "na_torsion":
        return score_fn is _eval_na_torsion_for_pose
    return False


def _scorer_has_custom_callbacks(scorer: object) -> bool:
    terms = getattr(scorer, "term_modules", None)
    if terms is None:
        return True
    for term in terms:
        if isinstance(
            term, (ZeroTermPoseScoringModule, _FusedLJLKAndElecWholePoseModule)
        ):
            continue
        if type(term) is not TermWholePoseScoringModule:
            return True
        if "_custom_score_term" in term.__dict__:
            return True
        if not _is_stock_term_scoring_module(term):
            return True
        constraint_set = None
        constraint_plan = None
        for param in getattr(term, "term_parameters", ()):
            if isinstance(param, ConstraintSet):
                constraint_set = param
            elif isinstance(param, _ConstraintScoringPlan):
                constraint_plan = param
        if constraint_set is not None:
            if any(
                not _is_builtin_constraint_callback(fn)
                for fn in constraint_set.constraint_functions
            ):
                return True
            if constraint_set.n_constraints > 0 and (
                constraint_plan is None
                or any(
                    not _is_builtin_constraint_callback(fn)
                    for fn, _ in constraint_plan.groups
                )
            ):
                return True
    return False


def _module_has_custom_hooks(module: object) -> bool:
    return bool(
        getattr(module, "_compiled_call_impl", None) is not None
        or "forward" in getattr(module, "__dict__", ())
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


def _tensor_has_hooks(tensor: torch.Tensor) -> bool:
    return bool(
        getattr(tensor, "_backward_hooks", None)
        or getattr(tensor, "_post_accumulate_grad_hooks", None)
    )


def _tensor_is_dual(tensor: torch.Tensor) -> bool:
    if torch.autograd.forward_ad.unpack_dual(tensor)[1] is not None:
        return True
    functorch = getattr(torch._C, "_functorch", None)
    return bool(functorch is not None and functorch.is_functorch_wrapped_tensor(tensor))


def _tensor_state_token(tensor: torch.Tensor, *, include_version: bool = True) -> tuple:
    is_dual = _tensor_is_dual(tensor)
    if is_dual:
        return (
            id(tensor),
            None,
            None,
            tuple(tensor.shape),
            None,
            None,
            tensor.dtype,
            tensor.device,
            tensor.requires_grad,
            True,
        )
    return (
        id(tensor),
        tensor.data_ptr(),
        None if not include_version or tensor.is_inference() else tensor._version,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
        False,
    )


def _is_stock_minimizer_network(network: object) -> bool:
    return (
        type(network) in (CartesianSfxnNetwork, KinForestSfxnNetwork)
        and "forward" not in network.__dict__
    )


def _network_has_custom_hooks(network: object) -> bool:
    if (
        _nn_module._global_forward_pre_hooks
        or _nn_module._global_forward_hooks
        or _nn_module._global_backward_pre_hooks
        or _nn_module._global_backward_hooks
    ):
        return True
    if isinstance(network, torch.nn.Module):
        for module in network.modules():
            if _module_has_custom_hooks(module):
                return True
        for param in network.parameters():
            if _tensor_has_hooks(param) or _tensor_is_dual(param):
                return True
    return False


def _iter_scorer_live_tensors(scorer: object):
    weights = getattr(scorer, "weights", None)
    if isinstance(weights, torch.Tensor):
        yield weights
    term_offsets = getattr(scorer, "_term_offsets", None)
    if isinstance(term_offsets, torch.Tensor):
        yield term_offsets
    for term in getattr(scorer, "term_modules", ()):
        if isinstance(term, torch.nn.Module):
            yield from term.parameters()
            yield from term.buffers()
        for param in getattr(term, "term_parameters", ()):
            if isinstance(param, torch.Tensor):
                yield param
            elif isinstance(param, ConstraintSet):
                yield param.constraint_params
                yield param.constraint_atoms
                yield param.constraint_function_inds


def _scorer_has_live_grad_or_hooks(scorer: object) -> bool:
    if getattr(scorer, "_has_trainable_term_parameters", False):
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
    for tensor in _iter_scorer_live_tensors(scorer):
        if tensor.requires_grad or _tensor_has_hooks(tensor) or _tensor_is_dual(tensor):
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
    weights = getattr(scorer, "weights", None)
    if isinstance(weights, torch.Tensor):
        tokens.append(("weights", _tensor_state_token(weights, include_version=False)))
    term_offsets = getattr(scorer, "_term_offsets", None)
    if isinstance(term_offsets, torch.Tensor):
        tokens.append(("offset", _tensor_state_token(term_offsets)))
    for term in getattr(scorer, "term_modules", ()):
        for param in getattr(term, "term_parameters", ()):
            if isinstance(param, ConstraintSet):
                tokens.append(
                    (
                        "cs",
                        id(param),
                        tuple(
                            (
                                id(getattr(fn, "__self__", None)),
                                id(getattr(fn, "__func__", fn)),
                            )
                            for fn in param.constraint_functions
                        ),
                        _tensor_state_token(param.constraint_params),
                        _tensor_state_token(param.constraint_atoms),
                        _tensor_state_token(param.constraint_function_inds),
                    )
                )
    return tuple(tokens)


def _can_use_outer_graph_scoring(scorer: object) -> bool:
    weights = getattr(scorer, "weights", None)
    return (
        not _scorer_requires_eager_terms(scorer)
        and not _scorer_has_custom_callbacks(scorer)
        and not _scorer_has_live_grad_or_hooks(scorer)
        and weights is not None
        and not weights.is_inference()
        and hasattr(scorer, "_graph_capturable_module")
        and not (torch.is_autocast_enabled() and torch.is_autocast_cache_enabled())
    )


def _set_graph_scoring_weights(graph_scoring, weights: torch.Tensor) -> None:
    if graph_scoring.weights is not weights or "weights" in graph_scoring._parameters:
        graph_scoring._parameters.pop("weights", None)
        object.__setattr__(graph_scoring, "weights", weights)


def _eval_graph_scoring_value_and_grad(
    graph_scoring,
    weights: torch.Tensor,
    coords_in: torch.Tensor,
    wrt_tensor: torch.Tensor,
    *,
    for_outer_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _set_graph_scoring_weights(graph_scoring, weights)
    if for_outer_graph:
        plan = getattr(graph_scoring, "_plan", None)
        if plan is not None:
            # Avoid capturing a throwaway inner plan graph during outer warmup.
            plan._ag_hits.clear()
    energy = graph_scoring(coords_in)
    if energy.requires_grad:
        (grad,) = torch.autograd.grad(energy.sum(), (wrt_tensor,), allow_unused=True)
        grad = torch.zeros_like(wrt_tensor) if grad is None else grad.detach()
    else:
        grad = torch.zeros_like(wrt_tensor)
    return energy.detach(), grad


class _ReusableSfxnNetwork(torch.nn.Module):
    """Shared topology-reuse predicates and weight updates for score networks."""

    def _init_score_tracking(
        self, score_function: ScoreFunction, pose_stack: PoseStack, wpsm
    ):
        self.whole_pose_scoring_module = wpsm
        self._score_function = score_function
        self._score_function_versions = (
            score_function._terms_version,
            score_function._options_version,
        )
        self.pose_stack = pose_stack
        # A reset may replace the pose, but the scorer still reads the tensors
        # from this render. Packing can replace the two block arrays by equal copies.
        self._constraints = pose_stack.constraint_set
        self._connections = pose_stack.inter_residue_connections
        self._bondsep = pose_stack.inter_block_bondsep
        self._coord_dtype = pose_stack.coords.dtype
        distances = ()
        if isinstance(self._bondsep, InterBlockBondsep):
            distances = ("near_blocks", "bondsep")
        elif self._bondsep is not None:
            distances = ("inter_block_bondsep",)
            # Pair terms also hold the compact tables derived from dense input.
            if any(
                getattr(t, "block_neighbor_cutoff", None) is not None
                for t in wpsm.term_modules
            ):
                distances += ("near_blocks", "bondsep")
        self._layout = _RenderedTopology(pose_stack, distances=distances)

        # Line searches amplify rounding in the sum of atomic forces.
        # Configure this minimizer's plan before either CUDA graph is captured.
        get_plan = getattr(wpsm, "_get_whole_pose_plan", None)
        plan = get_plan(pose_stack.coords) if get_plan is not None else None
        if plan is not None:
            plan.precise_gradient = pose_stack.coords.dtype == torch.float32
        return plan

    def _has_compatible_topology(
        self, score_function: ScoreFunction, pose_stack: PoseStack
    ) -> bool:
        return (
            score_function is self._score_function
            and self._score_function_versions
            == (
                self._score_function._terms_version,
                self._score_function._options_version,
            )
            and pose_stack.constraint_set is self._constraints
            and pose_stack.coords.dtype == self._coord_dtype
            and pose_stack.inter_residue_connections is self._connections
            and pose_stack.inter_block_bondsep is self._bondsep
            and self._layout.matches(pose_stack)
        )

    def direct_value_and_grad(self, *, copy_grad: bool = True) -> torch.Tensor | None:
        return self._direct_value_and_grad(copy_grad=copy_grad)

    def _copy_score_weights(self, score_function: ScoreFunction) -> None:
        self.whole_pose_scoring_module.weights.copy_(
            score_function.weights_tensor().unsqueeze(1)
        )


def _frozen_atom_indices(pose, mask):
    if mask is None:
        return None
    mask = torch.as_tensor(mask, device=pose.device, dtype=torch.bool)
    real = pose.real_atoms
    if mask.shape == pose.block_type_ind.shape:
        frozen = torch.zeros_like(real)
        frozen[real] = (
            (~mask).reshape(-1).repeat_interleave(pose.n_ats_per_block.reshape(-1))
        )
    else:
        frozen = ~mask & real
    return frozen.reshape(-1).nonzero().flatten()


def _same_frozen_coords(indices, previous, current):
    if indices is None or indices.numel() == 0:
        return True
    return torch.equal(
        previous.reshape(-1, 3).index_select(0, indices),
        current.reshape(-1, 3).index_select(0, indices),
    )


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
        # Scoring also accepts block masks, but the optimizer indexes atoms.
        if coord_mask is not None:
            if coord_mask.shape != pose_stack.coords.shape[:2]:
                raise ValueError(
                    f"coord_mask must select atoms with shape {tuple(pose_stack.coords.shape[:2])}, "
                    f"got {tuple(coord_mask.shape)}"
                )
            effective_mask = coord_mask.to(dtype=torch.bool) & pose_stack.real_atoms
        else:
            effective_mask = None
        wpsm = score_function.render_whole_pose_scoring_module(
            pose_stack, cuda_graph=False, movable_blocks=effective_mask
        )
        plan = self._init_score_tracking(score_function, pose_stack, wpsm)
        self.full_coords = pose_stack.coords.clone().detach()
        self._frozen_indices = _frozen_atom_indices(pose_stack, effective_mask)
        self._uses_default_coord_mask = effective_mask is None
        self.coord_mask = (
            pose_stack.real_atoms if effective_mask is None else effective_mask.clone()
        )

        def movable_atom_indices():
            return self.coord_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)

        # The default mask follows the pose topology. Repeated constructors on
        # the same pose can reuse the index tensor without another CUDA nonzero.
        self._coord_flat_idx = (
            pose_stack._cached(
                "_cart_movable_atoms", movable_atom_indices, self.coord_mask
            )
            if effective_mask is None
            else movable_atom_indices()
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
        object.__setattr__(self, "_graph_scoring", None)
        self._use_outer_graph = False
        if (
            cuda_graph
            and self.masked_coords.numel() > 0
            and pose_stack.device.type == "cuda"
            and _is_stock_minimizer_network(self)
            and not _scorer_requires_eager_terms(wpsm)
            and not _scorer_has_custom_callbacks(wpsm)
            and not _scorer_has_live_grad_or_hooks(wpsm)
        ):
            enable_plan = getattr(wpsm, "enable_plan_cuda_graph", None)
            if not (enable_plan is not None and enable_plan(pose_stack.coords)):
                mode = cuda_graph if isinstance(cuda_graph, str) else "forward_backward"
                if (
                    plan is not None
                    and mode == "forward_backward"
                    and _can_use_outer_graph_scoring(wpsm)
                ):
                    graph_scoring = wpsm._graph_capturable_module(pose_stack.coords)
                    _set_graph_scoring_weights(graph_scoring, wpsm.weights)
                    object.__setattr__(self, "_graph_scoring", graph_scoring)
                    self._use_outer_graph = True
                else:
                    wpsm.enable_cuda_graphs(pose_stack.coords, mode=mode)
        pose_for_atom = torch.div(
            self._coord_flat_idx, self.full_coords.shape[1], rounding_mode="floor"
        )
        self.n_segments = pose_stack.n_poses
        self.segment_ids = pose_for_atom.repeat_interleave(self.full_coords.shape[-1])

    def _reusable_for(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        coord_mask=None,
    ) -> bool:
        if not self._has_compatible_topology(score_function, pose_stack):
            return False
        if (coord_mask is None) != self._uses_default_coord_mask:
            return False
        if coord_mask is None:
            return True
        if coord_mask is self.coord_mask:
            return True
        if coord_mask.shape != pose_stack.coords.shape[:2]:
            return False
        return torch.equal(
            coord_mask.to(dtype=torch.bool) & pose_stack.real_atoms, self.coord_mask
        )

    def _reset(
        self, score_function: ScoreFunction, pose_stack: PoseStack, coord_mask=None
    ) -> bool:
        if not self._reusable_for(
            score_function, pose_stack, coord_mask
        ) or not _same_frozen_coords(
            self._frozen_indices, self.full_coords, pose_stack.coords
        ):
            return False
        self.pose_stack = pose_stack
        with torch.no_grad():
            self._copy_score_weights(score_function)
            if self._all_coords_movable:
                self.masked_coords.copy_(pose_stack.coords.reshape(-1, 3))
            else:
                self.full_coords.copy_(pose_stack.coords)
                self.masked_coords.copy_(
                    pose_stack.coords.reshape(-1, 3)[self._coord_flat_idx]
                )
        self.masked_coords.grad = None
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
        if not _is_stock_minimizer_network(self) or _network_has_custom_hooks(self):
            return None
        scorer = self.whole_pose_scoring_module
        weights = getattr(scorer, "weights", None)
        if (
            _scorer_requires_eager_terms(scorer)
            or _scorer_has_custom_callbacks(scorer)
            or _scorer_has_live_grad_or_hooks(scorer)
            or weights is None
            or weights.is_inference()
        ):
            return None
        vg_fn = getattr(scorer, "value_and_grad", None)
        if vg_fn is not None:
            with torch.no_grad():
                coords = self._current_coords(detach=True)
                if use_graph is None:
                    res = vg_fn(coords) if copy_grad else vg_fn(coords, copy_grad=False)
                else:
                    res = vg_fn(coords, copy_grad=copy_grad, use_graph=use_graph)
                if res is not None:
                    energy, grad = res
                    self.masked_coords.grad = (
                        grad.view_as(self.masked_coords)
                        if self._all_coords_movable
                        else grad.view(-1, grad.shape[-1])[self._coord_flat_idx]
                    )
                    return energy
        if self._graph_scoring is None or not _can_use_outer_graph_scoring(scorer):
            return None
        with torch.enable_grad():
            masked_in = self.masked_coords.detach().requires_grad_(True)
            if self._all_coords_movable:
                coords_in = masked_in.view_as(self.full_coords)
            else:
                coords_in = (
                    self.full_coords.detach()
                    .view(-1, self.full_coords.shape[-1])
                    .index_put((self._coord_flat_idx,), masked_in)
                    .view_as(self.full_coords)
                )
            energy, grad = _eval_graph_scoring_value_and_grad(
                self._graph_scoring,
                weights,
                coords_in,
                masked_in,
                for_outer_graph=use_graph is False,
            )
        self.masked_coords.grad = grad
        return energy

    def forward(self) -> torch.Tensor:
        return self.whole_pose_scoring_module(self._current_coords())

    def pose_stack_from_dofs(self) -> PoseStack:
        return attrs.evolve(
            self.pose_stack, coords=self._current_coords(detach=True, clone=True)
        )


def _same_fold_forest(left: FoldForest, right: FoldForest) -> bool:
    if left is right:
        return True
    return (
        left.max_n_edges == right.max_n_edges
        and numpy.array_equal(left.n_edges, right.n_edges)
        and numpy.array_equal(left.edges, right.edges)
    )


class _KinematicScoringModule(torch.nn.Module):
    """Out-of-place DOF-to-score module suitable for eager or CUDA-graph execution."""

    def __init__(
        self,
        kin_module: PoseStackKinematicsModule,
        scoring_module,
        base_dofs: torch.Tensor,
        base_coords: torch.Tensor,
        dof_flat_idx: torch.Tensor,
        atom_idx: torch.Tensor,
    ):
        super().__init__()
        self.kin_module = kin_module
        self.scoring_module = scoring_module
        self.base_dofs = base_dofs
        self.base_coords = base_coords
        self.dof_flat_idx = dof_flat_idx
        self.atom_idx = atom_idx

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
        flat_coords = self.base_coords.view(-1, 3).index_put(
            (self.atom_idx,), kin_coords[1:].to(self.base_coords.dtype)
        )
        return flat_coords.view_as(self.base_coords)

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
        if kin_dtype is None:
            kin_dtype = pose_stack.coords.dtype
        _check_same_device(
            ("pose_stack", pose_stack),
            ("score_function", score_function),
            ("kin_module", kin_module.kmd.forest.id.device),
            ("dof_mask", dof_mask),
            ("move_map", move_map),
        )
        torch_device = pose_stack.device
        wpsm = score_function.render_whole_pose_scoring_module(
            pose_stack, movable_blocks=movable_blocks
        )
        plan = self._init_score_tracking(score_function, pose_stack, wpsm)
        kmd = kin_module.kmd
        self._movable_blocks = (
            None
            if movable_blocks is None
            else torch.as_tensor(movable_blocks, device=torch_device).clone()
        )
        self._frozen_indices = _frozen_atom_indices(pose_stack, movable_blocks)
        self.fold_forest_copy = None if fold_forest is None else deepcopy(fold_forest)
        self.move_map_copy = None if move_map is None else deepcopy(move_map)
        self._move_map_sig = (
            None
            if move_map is None
            else MoveMapSignature.from_move_map(move_map, pose_stack._backend())
        )
        self.kin_module = kin_module
        self.kin_dtype = kin_dtype
        self.orig_coords_shape = pose_stack.coords.shape
        self.id = kmd.forest.id
        self._atom_idx = self.id[1:].to(torch.int64)

        base_coords = pose_stack.coords.clone().detach()
        raw_dofs = self._dofs_from_coords(base_coords)
        if dof_mask is None:
            dof_mask = torch.zeros(
                raw_dofs.shape, dtype=torch.bool, device=torch_device
            )
            dof_mask[kmd.forest.doftype == NodeType.bond, BondDOFTypes.phi_c] = True
            dof_mask[
                kmd.forest.doftype == NodeType.jump, : int(JumpDOFTypes.RBdel_gamma) + 1
            ] = True
        self.dof_mask = dof_mask
        self._dof_flat_idx = (
            self.dof_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        )
        self.masked_dofs = torch.nn.Parameter(
            raw_dofs.reshape(-1).index_select(0, self._dof_flat_idx)
        )

        self.n_segments = pose_stack.n_poses
        node_idx = self._dof_flat_idx // raw_dofs.shape[1]
        self.segment_ids = (self.id[node_idx] // pose_stack.coords.shape[1]).long()
        assert bool((self.segment_ids >= 0).all()), "root node dofs cannot be minimized"

        self._kinematic_scoring = _KinematicScoringModule(
            kin_module, wpsm, raw_dofs, base_coords, self._dof_flat_idx, self._atom_idx
        )
        self._work_dofs = raw_dofs.clone()
        self._work_coords = base_coords.clone()
        self._work_kin_grad = torch.zeros(
            (kmd.forest.id.shape[0], 3), dtype=kin_dtype, device=torch_device
        )
        self._direct_cg: (
            tuple[
                torch.cuda.CUDAGraph,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                tuple,
            ]
            | None
        ) = None
        self._use_direct_plan_cuda_graph = False
        object.__setattr__(self, "_graph_scoring", None)
        self._plan = plan
        self._cuda_graphs: dict[str, object] = {}
        if (
            cuda_graph
            and self.masked_dofs.numel() > 0
            and _is_stock_minimizer_network(self)
            and not (
                self.masked_dofs.is_cuda
                and (
                    _scorer_requires_eager_terms(wpsm)
                    or _scorer_has_custom_callbacks(wpsm)
                    or _scorer_has_live_grad_or_hooks(wpsm)
                )
            )
        ):
            mode = "forward_backward" if cuda_graph is True else cuda_graph
            if mode == "forward_backward" and self._can_use_direct_plan_cuda_graph(
                plan
            ):
                self._use_direct_plan_cuda_graph = True
            elif (
                plan is not None
                and mode == "forward_backward"
                and self.masked_dofs.is_cuda
                and _can_use_outer_graph_scoring(wpsm)
            ):
                graph_scoring = wpsm._graph_capturable_module(
                    self._kinematic_scoring.base_coords
                )
                _set_graph_scoring_weights(graph_scoring, wpsm.weights)
                object.__setattr__(self, "_graph_scoring", graph_scoring)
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
        vg_fn = getattr(self.whole_pose_scoring_module, "value_and_grad", None)
        if masked_dofs.numel() == 0 or (vg_fn is None and self._graph_scoring is None):
            return None
        from tmol.kinematics.compiled._compiled_ops import (
            _forward_with_ht_op,
            _kin_deriv_op,
        )

        km = self.kin_module
        self._work_dofs.view(-1)[self._dof_flat_idx] = masked_dofs
        kin_coords, hts = _forward_with_ht_op(
            self._work_dofs, km.nodes_f, km.scans_f, km.gens_f, km.kinforest
        )
        self._work_coords.view(-1, 3)[self._atom_idx] = kin_coords[1:].to(
            self._work_coords.dtype
        )
        res = None
        if vg_fn is not None:
            res = (
                vg_fn(self._work_coords, copy_grad=False, use_graph=False)
                if for_graph_capture
                else vg_fn(self._work_coords, copy_grad=False)
            )
        if res is None:
            if self._graph_scoring is None or not _can_use_outer_graph_scoring(
                self.whole_pose_scoring_module
            ):
                return None
            with torch.enable_grad():
                coords_in = self._work_coords.detach().requires_grad_(True)
                energy, coord_grad = _eval_graph_scoring_value_and_grad(
                    self._graph_scoring,
                    self.whole_pose_scoring_module.weights,
                    coords_in,
                    coords_in,
                    for_outer_graph=for_graph_capture,
                )
        else:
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

    def _can_use_direct_plan_cuda_graph(self, plan) -> bool:
        return (
            self.masked_dofs.is_cuda
            and self.masked_dofs.numel() > 0
            and plan is not None
            and not plan._extra_terms
            and getattr(self.whole_pose_scoring_module, "value_and_grad", None)
            is not None
        )

    def _enable_direct_plan_cuda_graph(self, plan) -> bool:
        if not self._use_direct_plan_cuda_graph:
            return False
        if self._direct_cg is not None:
            return True
        scorer = self.whole_pose_scoring_module
        if (
            not _is_stock_minimizer_network(self)
            or _network_has_custom_hooks(self)
            or _scorer_requires_eager_terms(scorer)
            or _scorer_has_custom_callbacks(scorer)
            or _scorer_has_live_grad_or_hooks(scorer)
            or scorer.weights is None
            or scorer.weights.is_inference()
            or (
                self._graph_scoring is not None
                and not _can_use_outer_graph_scoring(scorer)
            )
        ):
            return False
        with torch.no_grad():
            static_in = self.masked_dofs.detach().clone()
            captured_weights = scorer.weights
            captured_state = _scorer_live_state_token(scorer)
            with _capture_stream(static_in.device):
                if self._direct_eval_body(static_in, for_graph_capture=True) is None:
                    return False
                graph = torch.cuda.CUDAGraph()
                with (
                    capture_guard(),
                    _record(graph, capture_error_mode="thread_local"),
                ):
                    res = self._direct_eval_body(static_in, for_graph_capture=True)
                    assert res is not None
                    static_e, static_g = res
            self._direct_cg = (
                graph,
                static_in,
                static_e,
                static_g,
                captured_weights,
                captured_state,
            )
        return True

    def _direct_value_and_grad(
        self, *, copy_grad: bool = True, use_graph: bool | None = None
    ) -> torch.Tensor | None:
        if (
            self._cuda_graphs
            or not _is_stock_minimizer_network(self)
            or _network_has_custom_hooks(self)
        ):
            return None
        scorer = self.whole_pose_scoring_module
        weights = getattr(scorer, "weights", None)
        if (
            _scorer_requires_eager_terms(scorer)
            or _scorer_has_custom_callbacks(scorer)
            or _scorer_has_live_grad_or_hooks(scorer)
            or weights is None
            or weights.is_inference()
            or (
                self._graph_scoring is not None
                and not _can_use_outer_graph_scoring(scorer)
            )
        ):
            self._direct_cg = None
            return None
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
                if self._direct_cg is not None and (
                    weights is not self._direct_cg[4]
                    or _scorer_live_state_token(scorer) != self._direct_cg[5]
                ):
                    self._direct_cg = None
                if self._direct_cg is None:
                    self._enable_direct_plan_cuda_graph(self._plan)
                if self._direct_cg is not None:
                    graph, static_in, static_e, static_g, _, _ = self._direct_cg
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
            energy, grad = res
            self.masked_dofs.grad = grad
            return energy

    def enable_cuda_graphs(
        self, mode: str = "forward_backward"
    ) -> "KinForestSfxnNetwork":
        """Capture DOF-to-score evaluation for this fixed topology."""
        if not self.masked_dofs.is_cuda:
            raise ValueError("CUDA graphs require CUDA degrees of freedom")
        if self.masked_dofs.numel() == 0:
            return self
        graph_module = _KinematicScoringModule(
            self.kin_module,
            self.whole_pose_scoring_module._graph_capturable_module(
                self._kinematic_scoring.base_coords
            ),
            self._kinematic_scoring.base_dofs,
            self._kinematic_scoring.base_coords,
            self._dof_flat_idx,
            self._atom_idx,
        )
        capture_scoring_graphs(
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
        backend = pose_stack._backend()
        return (
            self._has_compatible_topology(score_function, pose_stack)
            and self.fold_forest_copy is not None
            and self.move_map_copy is not None
            and _same_fold_forest(fold_forest, self.fold_forest_copy)
            and (
                (
                    self._move_map_sig is not None
                    and self._move_map_sig.matches_fast(move_map, backend)
                )
                or same_move_map(backend, move_map, self.move_map_copy)
            )
        )

    def _reset(
        self,
        score_function: ScoreFunction,
        pose_stack: PoseStack,
        fold_forest: FoldForest,
        move_map: MoveMap,
        *,
        movable_blocks=None,
    ) -> bool:
        if (self._movable_blocks is None) != (movable_blocks is None):
            return False
        if self._movable_blocks is not None and not torch.equal(
            self._movable_blocks,
            torch.as_tensor(movable_blocks, device=pose_stack.device),
        ):
            return False
        if not self._reusable_for(
            score_function, pose_stack, fold_forest, move_map
        ) or not _same_frozen_coords(
            self._frozen_indices, self._kinematic_scoring.base_coords, pose_stack.coords
        ):
            return False
        self.pose_stack = pose_stack
        scoring = self._kinematic_scoring
        with torch.no_grad():
            self._copy_score_weights(score_function)
            scoring.base_coords.copy_(pose_stack.coords)
            scoring.base_dofs.copy_(self._dofs_from_coords(pose_stack.coords))
            # Refresh fixed DOFs and padding once. Each evaluation overwrites
            # every movable DOF, real coordinate and non-root gradient.
            self._work_dofs.copy_(scoring.base_dofs)
            self._work_coords.copy_(scoring.base_coords)
            self.masked_dofs.copy_(scoring.base_dofs.view(-1)[self._dof_flat_idx])
        self.masked_dofs.grad = None
        return True

    def _set_initial_dofs(self, initial_raw_dofs: torch.Tensor) -> None:
        base_dofs = self._kinematic_scoring.base_dofs
        if initial_raw_dofs.shape != base_dofs.shape:
            raise ValueError(
                "initial raw DOF shape does not match the minimizer: "
                f"{tuple(initial_raw_dofs.shape)} != {tuple(base_dofs.shape)}"
            )
        if initial_raw_dofs.device != base_dofs.device:
            raise ValueError(
                "initial raw DOF device does not match the minimizer: "
                f"{initial_raw_dofs.device} != {base_dofs.device}"
            )
        initial = initial_raw_dofs.to(dtype=self.kin_dtype).detach()
        with torch.no_grad():
            base_dofs.copy_(initial)
            self._work_dofs.copy_(initial)
            self.masked_dofs.copy_(initial.reshape(-1)[self._dof_flat_idx])
        self.masked_dofs.grad = None

    def forward(self) -> torch.Tensor:
        scores = replay_scoring_graph(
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
    timing_device = pose_stack.device if verbose else None
    t0 = _timestamp(timing_device)
    kin_module = PoseStackKinematicsModule(pose_stack, ff)
    t1 = _timestamp(timing_device)
    minimizer_map = MinimizerMap(pose_stack, kin_module.kmd, mm)
    t2 = _timestamp(timing_device)
    kf_network = KinForestSfxnNetwork(
        pose_stack=pose_stack,
        score_function=sfxn,
        kin_module=kin_module,
        dof_mask=minimizer_map.dof_mask,
        kin_dtype=kin_dtype,
        fold_forest=ff,
        move_map=mm,
        cuda_graph=cuda_graph,
        movable_blocks=movable_blocks,
    )
    if verbose:
        t3 = _timestamp(timing_device)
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
        n_segments = getattr(sfxn_module, "n_segments", None)
        if n_segments is not None and getattr(
            optimizer_cls, "supports_segment_count", False
        ):
            optimizer_kwargs["n_segments"] = n_segments

    optimizer = optimizer_cls(sfxn_module.parameters(), **optimizer_kwargs)
    is_stock_network = _is_stock_minimizer_network(sfxn_module)
    direct_vg_internal = (
        getattr(sfxn_module, "_direct_value_and_grad", None)
        if is_stock_network
        else None
    )
    direct_vg = (
        direct_vg_internal
        if direct_vg_internal is not None
        else (
            getattr(sfxn_module, "direct_value_and_grad", None)
            if is_stock_network
            else None
        )
    )
    scorer = getattr(sfxn_module, "whole_pose_scoring_module", None)
    use_graph_scoring = getattr(sfxn_module, "_graph_scoring", None) is not None
    has_hooks = _network_has_custom_hooks(sfxn_module)
    eager_scorer = scorer is not None and _scorer_requires_eager_terms(scorer)
    custom_callbacks = scorer is not None and _scorer_has_custom_callbacks(scorer)
    weights = None if scorer is None else getattr(scorer, "weights", None)
    live_grad_or_hooks = scorer is not None and _scorer_has_live_grad_or_hooks(scorer)
    stock_eligible = (
        is_stock_network
        and scorer is not None
        and not has_hooks
        and not eager_scorer
        and not custom_callbacks
        and not live_grad_or_hooks
    )
    graph_objective = (
        stock_eligible
        and not (use_graph_scoring and not _can_use_outer_graph_scoring(scorer))
        and (
            getattr(sfxn_module, "_use_direct_plan_cuda_graph", False)
            or getattr(sfxn_module, "_direct_cg", None) is not None
            or getattr(sfxn_module, "_use_outer_graph", False)
            or getattr(scorer, "_use_plan_cuda_graph", False)
        )
    )
    batched_poll = stock_eligible
    use_outer_graph = isinstance(
        optimizer, LBFGS_Armijo
    ) and optimizer._will_capture_outer_graph(
        graph_objective=graph_objective, segmented=segmented
    )
    # SegmentedLBFGSPolicy always copies flat_grad into owned prev_flat_grad
    # before invoking closure() again, so avoiding the CUDA-graph grad clone is safe.
    copy_grad = not isinstance(optimizer, LBFGS_Armijo)
    used_aliased_grad = False

    def closure() -> torch.Tensor:
        nonlocal used_aliased_grad
        if direct_vg is not None:
            E = (
                direct_vg_internal(
                    copy_grad=copy_grad,
                    use_graph=False if use_outer_graph else None,
                )
                if direct_vg_internal is not None
                else direct_vg(copy_grad=copy_grad)
            )
            if E is not None:
                used_aliased_grad = not copy_grad
                return E if segmented else E.sum()
        used_aliased_grad = False
        optimizer.zero_grad()
        E = sfxn_module()
        total = E.sum()
        total.backward()
        return E if segmented else total

    closure._graph_objective = graph_objective
    closure._batched_poll = batched_poll
    closure._graph_owner = sfxn_module
    closure._graph_weights = weights
    closure._graph_state_token = (
        None
        if not graph_objective or scorer is None
        else _scorer_live_state_token(scorer)
    )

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
    """Construct once, then reset LBFGS while the segment layout is unchanged.

    Only the parameter tensor and segment layout are fixed at construction.
    Scalar settings are rewritten in place, and history buffers are dropped
    when their capacity, ``min(history_size, max_iter - 1)``, would differ.
    """

    supports_segments = True
    supports_segment_count = True

    def __init__(self):
        self.optimizer: LBFGS_Armijo | None = None
        self.parameter: torch.Tensor | None = None
        self.options: dict[str, object] | None = None
        self.last_reused = False

    @staticmethod
    def _same_layout(left: dict[str, object], right: dict[str, object]) -> bool:
        for name in _LBFGS_LAYOUT_OPTIONS:
            lv, rv = left.get(name), right.get(name)
            if isinstance(lv, torch.Tensor) or isinstance(rv, torch.Tensor):
                if lv is not rv:
                    return False
            elif lv != rv:
                return False
        return True

    @staticmethod
    def _reconfigure(optimizer: LBFGS_Armijo, options: dict[str, object]) -> None:
        """Apply scalar settings exactly as ``LBFGS_Armijo.__init__`` would."""
        settings = {**LBFGS_DEFAULTS, **options}
        group = optimizer.param_groups[0]
        values = {name: settings[name] for name in optimizer.defaults}
        validate_settings(
            {**group, **values},
            settings["value_only_line_search"],
            minstep=settings["minstep"],
        )
        group.update(values)
        optimizer.defaults.update(values)
        optimizer._minstep = float(settings["minstep"])
        optimizer.verbose = settings["verbose"]
        optimizer.value_only_line_search = settings["value_only_line_search"]

        param = optimizer._params[0]
        history = optimizer.state.get(param, {}).get("old_dirs_mat")
        capacity = min(values["history_size"], max(1, values["max_iter"] - 1))
        if history is not None and history.shape[0] != capacity:
            # A different ring size changes wrap order. Reallocate like a fresh run.
            del optimizer.state[param]
            optimizer._sy_cache = None
            optimizer._outer_graph_cache = None
        optimizer.reset()

    def __call__(self, params, **options) -> LBFGS_Armijo:
        parameters = list(params)
        if len(parameters) != 1:
            return LBFGS_Armijo(parameters, **options)
        parameter = parameters[0]
        reusable = (
            self.optimizer is not None
            and parameter is self.parameter
            and self.options is not None
            and options.keys() <= _LBFGS_OPTIONS
            and self._same_layout(self.options, options)
        )
        self.last_reused = reusable
        if reusable:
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
        self.optimizer = None
        self.parameter = None
        self.options = None
        self.last_reused = False


class _ReusableMinimizer:
    """Base for topology-reusing minimizers holding a network and L-BFGS factory."""

    def __init__(self, cuda_graph: bool | str = False):
        self.cuda_graph = cuda_graph
        self.network = None
        self.optimizer: LBFGS_Armijo | None = None
        self.last_optimizer_reused = False
        self._lbfgs_factory = _ReusableLBFGSFactory()

    def release_retained_state(self) -> None:
        """Release topology-specific scoring and optimizer state."""
        self._lbfgs_factory.clear()
        self.network = None
        self.optimizer = None
        self.last_optimizer_reused = False

    def _run_network(
        self,
        optimizer_cls: type[torch.optim.Optimizer],
        optimizer_kwargs: dict[str, object] | None,
        verbose: bool,
    ) -> PoseStack:
        if all(p.numel() == 0 for p in self.network.parameters()):
            self._lbfgs_factory.clear()
            self.optimizer = None
            self.last_optimizer_reused = False
            return self.network.pose_stack_from_dofs()
        selected = (
            self._lbfgs_factory if optimizer_cls is LBFGS_Armijo else optimizer_cls
        )
        if verbose and optimizer_cls is LBFGS_Armijo:
            optimizer_kwargs = {"verbose": True, **(optimizer_kwargs or {})}
        result = _run_min(
            self.network,
            optimizer_cls=selected,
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
        self.kin_dtype = kin_dtype
        self.movable_blocks = movable_blocks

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
        resolved_kin_dtype = (
            pose_stack.coords.dtype if self.kin_dtype is None else self.kin_dtype
        )
        if (
            self.network is None
            or self.network.kin_dtype != resolved_kin_dtype
            or not self.network._reset(
                sfxn,
                pose_stack,
                fold_forest,
                move_map,
                movable_blocks=self.movable_blocks,
            )
        ):
            self.network = _build_kinforest_network(
                pose_stack,
                sfxn,
                fold_forest,
                move_map,
                verbose=verbose,
                cuda_graph="forward_backward" if self.cuda_graph else False,
                kin_dtype=resolved_kin_dtype,
                movable_blocks=self.movable_blocks,
            )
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
        if self.network is None or not self.network._reset(
            sfxn, pose_stack, coord_mask
        ):
            self.network = CartesianSfxnNetwork(
                sfxn,
                pose_stack,
                coord_mask,
                cuda_graph="forward_backward" if self.cuda_graph else False,
            )
        return self._run_network(optimizer_cls, optimizer_kwargs, verbose)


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
    use_graph = (
        pose_stack.device.type == "cuda" and optimizer_cls is LBFGS_Armijo
        if cuda_graph is None
        else cuda_graph
    )
    return KinematicMinimizer(
        cuda_graph=use_graph, kin_dtype=kin_dtype, movable_blocks=movable_blocks
    )(
        pose_stack,
        sfxn,
        fold_forest,
        move_map,
        optimizer_cls=optimizer_cls,
        optimizer_kwargs=optimizer_kwargs,
        verbose=verbose,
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
    use_graph = (
        pose_stack.device.type == "cuda" and optimizer_cls is LBFGS_Armijo
        if cuda_graph is None
        else cuda_graph
    )
    return CartesianMinimizer(cuda_graph=use_graph)(
        pose_stack,
        sfxn,
        coord_mask=coord_mask,
        optimizer_cls=optimizer_cls,
        optimizer_kwargs=optimizer_kwargs,
        verbose=verbose,
    )
