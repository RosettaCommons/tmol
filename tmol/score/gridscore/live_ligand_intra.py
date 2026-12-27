"""Live ligand-intramolecular energy for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

import attr
import torch

from tmol.database import ParameterDatabase
from tmol.pose import repeat_pose_stack
from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType
from tmol_core.pose.pose_stack import PoseStack

from ._common import validate_ligand_coords
from ._movable import _compact_pose, movable_block_mapping

_LJLK_ELEC_SCORE_TYPES = (
    ScoreType.fa_ljatr,
    ScoreType.fa_ljrep,
    ScoreType.fa_lk,
    ScoreType.fa_elec,
)
_CART_SCORE_TYPES = (
    ScoreType.cart_lengths,
    ScoreType.cart_angles,
    ScoreType.cart_torsions,
    ScoreType.cart_impropers,
    ScoreType.cart_hxltorsions,
)


def _intra_score_function(
    param_db: ParameterDatabase,
    device: torch.device,
    include_cart_bonded: bool,
    whole_movable: bool = False,
    score_function: ScoreFunction | None = None,
) -> ScoreFunction:
    """Build the tmol equivalent of Rosetta GridScorer's ``sf1b_``."""
    beta = score_function or beta2016_score_function(device=torch.device("cpu"))
    if whole_movable:
        # Exclude metal coordination: docking scores ligand-metal sites separately.
        score_types = tuple(
            st for st in beta.all_score_types() if st != ScoreType.metal_coordination
        )
    else:
        score_types = _LJLK_ELEC_SCORE_TYPES + (ScoreType.gen_torsions,)
        if include_cart_bonded:
            score_types += _CART_SCORE_TYPES

    result = ScoreFunction(param_db, device=device)
    result.set_options(dict(beta.term_options))
    if score_types:
        weights = torch.stack([beta.get_weight(st) for st in score_types]).tolist()
        for score_type, weight in zip(score_types, weights, strict=True):
            result.set_weight(score_type, weight)
    return result


def _ligand_pose_to(
    pose_stack: PoseStack, device: torch.device, dtype: torch.dtype
) -> PoseStack:
    """Move a compact movable PoseStack and rebuild its device-local PBT."""
    moved = pose_stack.to(device)
    return attr.evolve(
        moved, coords=moved.coords.to(dtype=dtype).contiguous(), constraint_set=None
    )


@dataclass(frozen=True)
class LiveLigandIntraData:
    """A compact movable/context topology and compiled-scorer cache."""

    ligand_pose_stack: PoseStack
    score_function: ScoreFunction
    param_db: ParameterDatabase
    include_cart_bonded: bool
    context_block_indices: tuple[int, ...] = ()
    _context_indices: torch.Tensor = field(init=False, compare=False, repr=False)
    _weights: torch.Tensor = field(init=False, compare=False, repr=False)
    _scorer_cache: dict[tuple[int, bool], tuple] = field(
        default_factory=dict, compare=False, repr=False
    )
    _pose_topology: object = field(default=None, compare=False, repr=False)

    @torch.inference_mode(False)
    def __post_init__(self) -> None:
        pose_stack = self.ligand_pose_stack
        if pose_stack.n_poses != 1 or pose_stack.max_n_blocks < 1:
            raise ValueError("live ligand-intra data requires one movable pose")
        if pose_stack.max_n_pose_atoms < 1:
            raise ValueError("live ligand-intra data requires ligand atoms")
        if pose_stack.device != pose_stack.coords.device:
            raise ValueError("live ligand-intra PoseStack device is inconsistent")
        if pose_stack.packed_block_types.device != pose_stack.device:
            raise ValueError(
                "live ligand-intra packed block types are on another device"
            )
        if any(
            block < 0 or block >= pose_stack.max_n_blocks
            for block in self.context_block_indices
        ):
            raise ValueError("context block index is out of range")
        object.__setattr__(
            self,
            "_context_indices",
            torch.tensor(
                self.context_block_indices, dtype=torch.int64, device=pose_stack.device
            ),
        )
        object.__setattr__(
            self, "_weights", self.score_function.weights_tensor().detach().clone()
        )

    @property
    def n_ligand_atoms(self) -> int:
        return self.ligand_pose_stack.max_n_pose_atoms

    @torch.no_grad()
    def set_rep_scale(self, scale: float) -> None:
        """Scale the repulsive weight of every movable interaction."""
        order = self.score_function.all_score_types()
        if ScoreType.fa_ljrep in order:
            rep = order.index(ScoreType.fa_ljrep)
            self._weights[rep] = self.score_function.weights_tensor()[rep] * float(
                scale
            )

    def _topology_fits(self, n_poses: int) -> bool:
        if self._pose_topology is None:
            return True
        rows = self._pose_topology[0].shape[0]
        return rows > 0 and n_poses % rows == 0

    def _apply_topology(self, pose_stack: PoseStack) -> None:
        ref = self.ligand_pose_stack
        types, connections = self._pose_topology or (ref.block_type_ind64, None)
        if connections is None:
            connections = ref.inter_residue_connections64
        rows = types.shape[0]
        for dest, source in (
            (pose_stack.block_type_ind64, types),
            (pose_stack.inter_residue_connections64, connections),
        ):
            dest.view(pose_stack.n_poses // rows, rows, *dest.shape[1:]).copy_(source)
        pose_stack.block_type_ind.copy_(pose_stack.block_type_ind64)
        pose_stack.inter_residue_connections.copy_(
            pose_stack.inter_residue_connections64
        )

    def set_pose_topology(self, block_types, connections) -> None:
        """Update cached stacks in place, or restore the reference on reset."""
        if block_types is None and self._pose_topology is None:
            return
        object.__setattr__(
            self,
            "_pose_topology",
            None if block_types is None else (block_types, connections),
        )
        for stack, _, _ in self._scorer_cache.values():
            if self._topology_fits(stack.n_poses):
                self._apply_topology(stack)

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype,
        *,
        score_function: ScoreFunction | None = None,
    ) -> "LiveLigandIntraData":
        """Return ligand topology and scoring machinery on a device/dtype."""
        device = torch.device(device)
        ligand_pose_stack = _ligand_pose_to(self.ligand_pose_stack, device, dtype)
        score_function = _intra_score_function(
            self.param_db,
            device,
            self.include_cart_bonded,
            whole_movable=ligand_pose_stack.max_n_blocks > 1,
            score_function=score_function or self.score_function,
        )
        return LiveLigandIntraData(
            ligand_pose_stack=ligand_pose_stack,
            score_function=score_function,
            param_db=self.param_db,
            include_cart_bonded=self.include_cart_bonded,
            context_block_indices=self.context_block_indices,
        )


@torch.inference_mode(False)
def build_live_ligand_intra_data(
    reference_pose_stack: PoseStack,
    ligand_block: int,
    param_db: ParameterDatabase,
    *,
    sidechain_blocks: tuple[int, ...] = (),
    extra_blocks: tuple[int, ...] = (),
    score_function: ScoreFunction | None = None,
) -> LiveLigandIntraData:
    """Build live scoring data for movable blocks and peptide context."""
    if reference_pose_stack.n_poses != 1:
        raise ValueError("live ligand-intra construction requires one reference pose")
    blocks, _, context_block_indices = movable_block_mapping(
        reference_pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    ligand_pose_stack = _compact_pose(reference_pose_stack, blocks)
    include_cart_bonded = any(
        any(ligand_pose_stack.block_type(0, block).bond_to_ringness.values())
        for block in range(ligand_pose_stack.max_n_blocks)
    )
    score_function = _intra_score_function(
        param_db,
        reference_pose_stack.device,
        include_cart_bonded,
        whole_movable=ligand_pose_stack.max_n_blocks > 1,
        score_function=score_function,
    )
    return LiveLigandIntraData(
        ligand_pose_stack=ligand_pose_stack,
        score_function=score_function,
        param_db=param_db,
        include_cart_bonded=include_cart_bonded,
        context_block_indices=context_block_indices,
    )


def _movable_block_mask(
    data: LiveLigandIntraData, pose_stack: PoseStack
) -> torch.Tensor | None:
    """Blocks whose coordinates move; context blocks are frozen."""
    if not data.context_block_indices:
        return None
    mask = torch.ones(
        (pose_stack.n_poses, pose_stack.max_n_blocks),
        dtype=torch.bool,
        device=pose_stack.device,
    )
    mask[:, data._context_indices] = False
    return mask


@torch.inference_mode(False)
@torch.no_grad()
def _render_intra(data: LiveLigandIntraData, n_poses: int, block_pairs: bool):
    """Render on the reference before applying any population overrides."""
    reference = data.ligand_pose_stack
    stack = repeat_pose_stack(reference, n_poses)
    mask = _movable_block_mask(data, stack)
    score = data.score_function
    constant = None
    if block_pairs:
        scorer = score.render_block_pair_scoring_module(stack, movable_blocks=mask)
        scorer.weights = data._weights[:, None, None, None]
    else:
        scorer = score.render_whole_pose_scoring_module(
            stack, movable_blocks=mask, include_frozen_energy=False
        )
        scorer.weights = data._weights[:, None]
        if mask is not None:
            pairs = score.render_block_pair_scoring_module(
                reference, movable_blocks=mask[:1]
            )
            unweighted = pairs(reference.coords, sum_terms=False, apply_weights=False)
            context = data._context_indices
            frozen = unweighted[:, :, context][:, :, :, context].sum(dim=(2, 3))
            movable = unweighted.sum(dim=(2, 3)) - frozen
            constant = scorer.unweighted_scores(stack.coords)[:, 0] - movable[:, 0]
    if data._pose_topology is not None:
        data._apply_topology(stack)
    return stack, scorer, constant


def _intra_scorer(data, n_poses, *, block_pairs=False):
    if not data._topology_fits(n_poses):
        raise ValueError("per-pose ligand topology does not divide the batch")
    key = (n_poses, block_pairs)
    cached = data._scorer_cache.get(key)
    if cached is None:
        cached = data._scorer_cache[key] = _render_intra(data, *key)
    return cached[1], cached[2]


def _score_intra(data, coords, *, need_gradient):
    validate_ligand_coords(coords, data.n_ligand_atoms, "intra")
    if not data._weights.numel():
        return coords.sum(dim=(1, 2)) * 0, (
            torch.zeros_like(coords) if need_gradient else None
        )

    scorer, constant = _intra_scorer(data, coords.shape[0])
    coords = coords.contiguous()
    direct = scorer.value_and_grad(coords.detach()) if need_gradient else None
    if direct is None:
        energy = scorer(coords)
        gradient = (
            torch.autograd.grad(energy.sum(), coords)[0] if need_gradient else None
        )
    else:
        energy, gradient = direct
    if constant is not None:
        energy = energy - (data._weights * constant).sum()
    return energy, gradient


def score_ligand_intra(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    """Return weighted ligand-intramolecular energy for every ligand pose."""
    return _score_intra(data, ligand_coords, need_gradient=False)[0]


def score_ligand_intra_with_gradients(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached weighted energies and coordinate gradients."""
    return _evaluate_ligand_intra(data, ligand_coords, need_gradient=True)


def _evaluate_ligand_intra(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor, *, need_gradient: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    validate_ligand_coords(ligand_coords, data.n_ligand_atoms, "intra")
    if not data._weights.numel():
        zeros = ligand_coords.new_zeros((ligand_coords.shape[0],))
        return zeros, (torch.zeros_like(ligand_coords) if need_gradient else None)

    # Prefer the native value_and_grad path: it preserves the exact differentiable
    # reduction order without building an autograd graph or toggling grad mode.
    in_inference = torch.is_inference_mode_enabled() or ligand_coords.is_inference()
    if not in_inference:
        scorer, constant = _intra_scorer(data, ligand_coords.shape[0])
        coords = ligand_coords.detach().contiguous()
        direct = scorer.value_and_grad(coords)
        if direct is not None:
            energy, gradient = direct
            if constant is not None:
                energy = energy - (data._weights * constant).sum()
            return energy, (gradient if need_gradient else None)

    with torch.inference_mode(False), torch.enable_grad():
        coords = ligand_coords.detach()
        if coords.is_inference():
            coords = coords.clone()
        energy, gradient = _score_intra(
            data, coords.requires_grad_(True), need_gradient=need_gradient
        )
    return energy.detach(), gradient
