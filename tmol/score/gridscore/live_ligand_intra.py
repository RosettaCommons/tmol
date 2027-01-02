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
from .grid import GRID_SCORE_TYPES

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
    beta = score_function or beta2016_score_function(device=torch.device("cpu"))
    if whole_movable:
        sts = tuple(
            st for st in beta.all_score_types() if st != ScoreType.metal_coordination
        )
    else:
        sts = (
            *GRID_SCORE_TYPES,
            ScoreType.gen_torsions,
            *(_CART_SCORE_TYPES if include_cart_bonded else ()),
        )
    res = ScoreFunction(param_db, device=device, offload=beta.offload)
    res.set_options(dict(beta.term_options))
    if sts:
        for st, w in zip(
            sts, torch.stack([beta.get_weight(st) for st in sts]).tolist(), strict=True
        ):
            res.set_weight(st, w)
    return res


def _build_intra_data(
    ps: PoseStack,
    param_db: ParameterDatabase,
    include_cart_bonded: bool,
    ctx_blocks: tuple[int, ...],
    sfxn: ScoreFunction | None,
) -> LiveLigandIntraData:
    return LiveLigandIntraData(
        ligand_pose_stack=ps,
        score_function=_intra_score_function(
            param_db, ps.device, include_cart_bonded, ps.max_n_blocks > 1, sfxn
        ),
        param_db=param_db,
        include_cart_bonded=include_cart_bonded,
        context_block_indices=ctx_blocks,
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
        ps = self.ligand_pose_stack
        if ps.n_poses != 1 or ps.max_n_blocks < 1:
            raise ValueError("live ligand-intra data requires one movable pose")
        if ps.max_n_pose_atoms < 1:
            raise ValueError("live ligand-intra data requires ligand atoms")
        if ps.device != ps.coords.device:
            raise ValueError("live ligand-intra PoseStack device is inconsistent")
        if ps.packed_block_types.device != ps.device:
            raise ValueError(
                "live ligand-intra packed block types are on another device"
            )
        if any(b < 0 or b >= ps.max_n_blocks for b in self.context_block_indices):
            raise ValueError("context block index is out of range")
        ctx = torch.tensor(
            self.context_block_indices, dtype=torch.int64, device=ps.device
        )
        object.__setattr__(self, "_context_indices", ctx)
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
        types, conns = self._pose_topology or (ref.block_type_ind64, None)
        conns = ref.inter_residue_connections64 if conns is None else conns
        rows = types.shape[0]
        for dest, src in (
            (pose_stack.block_type_ind64, types),
            (pose_stack.inter_residue_connections64, conns),
        ):
            dest.view(pose_stack.n_poses // rows, rows, *dest.shape[1:]).copy_(src)
        pose_stack.block_type_ind.copy_(pose_stack.block_type_ind64)
        pose_stack.inter_residue_connections.copy_(
            pose_stack.inter_residue_connections64
        )

    def set_pose_topology(self, block_types, connections) -> None:
        """Update cached stacks in place, or restore the reference on reset."""
        if block_types is None and self._pose_topology is None:
            return
        topo = None if block_types is None else (block_types, connections)
        object.__setattr__(self, "_pose_topology", topo)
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
        ps = self.ligand_pose_stack.to(torch.device(device))
        ps = attr.evolve(
            ps, coords=ps.coords.to(dtype=dtype).contiguous(), constraint_set=None
        )
        return _build_intra_data(
            ps,
            self.param_db,
            self.include_cart_bonded,
            self.context_block_indices,
            score_function or self.score_function,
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
    blocks, _, ctx = movable_block_mapping(
        reference_pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    ps = _compact_pose(reference_pose_stack, blocks)
    cart = any(
        any(ps.block_type(0, b).bond_to_ringness.values())
        for b in range(ps.max_n_blocks)
    )
    return _build_intra_data(ps, param_db, cart, ctx, score_function)


@torch.inference_mode(False)
@torch.no_grad()
def _render_intra(data: LiveLigandIntraData, n_poses: int, block_pairs: bool):
    ref = data.ligand_pose_stack
    stack = repeat_pose_stack(ref, n_poses)
    mask = None
    if data.context_block_indices:
        mask = torch.ones(
            (stack.n_poses, stack.max_n_blocks), dtype=torch.bool, device=stack.device
        )
        mask[:, data._context_indices] = False
    score, constant = data.score_function, None
    if block_pairs:
        scorer = score.render_block_pair_scoring_module(stack, movable_blocks=mask)
        scorer.weights = data._weights[:, None, None, None]
    else:
        scorer = score.render_whole_pose_scoring_module(
            stack, movable_blocks=mask, include_frozen_energy=False
        )
        scorer.weights = data._weights[:, None]
        if mask is not None:
            pairs = score.render_block_pair_scoring_module(ref, movable_blocks=mask[:1])
            uw = pairs(ref.coords, sum_terms=False, apply_weights=False)
            ctx = data._context_indices
            frozen = uw[:, :, ctx][:, :, :, ctx].sum(dim=(2, 3))
            movable = uw.sum(dim=(2, 3)) - frozen
            constant = scorer.unweighted_scores(stack.coords)[:, 0] - movable[:, 0]
    if data._pose_topology is not None:
        data._apply_topology(stack)
    return stack, scorer, constant


def _intra_scorer(data, n_poses, *, block_pairs=False):
    if not data._topology_fits(n_poses):
        raise ValueError("per-pose ligand topology does not divide the batch")
    key = (n_poses, block_pairs)
    if (cached := data._scorer_cache.get(key)) is None:
        cached = data._scorer_cache[key] = _render_intra(data, *key)
    return cached[1], cached[2]


def _apply_const(
    e: torch.Tensor, data: LiveLigandIntraData, c: torch.Tensor | None
) -> torch.Tensor:
    return e - (data._weights * c).sum() if c is not None else e


def _score_intra(
    data: LiveLigandIntraData, coords: torch.Tensor, *, need_gradient: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    validate_ligand_coords(coords, data.n_ligand_atoms, "intra")
    if not data._weights.numel():
        return coords.sum(dim=(1, 2)) * 0, (
            torch.zeros_like(coords) if need_gradient else None
        )
    scorer, constant = _intra_scorer(data, coords.shape[0])
    coords = coords.contiguous()
    direct = scorer.value_and_grad(coords.detach()) if need_gradient else None
    if direct is None:
        e = scorer(coords)
        g = torch.autograd.grad(e.sum(), coords)[0] if need_gradient else None
    else:
        e, g = direct
    return _apply_const(e, data, constant), g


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
        return ligand_coords.new_zeros((ligand_coords.shape[0],)), (
            torch.zeros_like(ligand_coords) if need_gradient else None
        )
    if not (torch.is_inference_mode_enabled() or ligand_coords.is_inference()):
        scorer, constant = _intra_scorer(data, ligand_coords.shape[0])
        direct = scorer.value_and_grad(ligand_coords.detach().contiguous())
        if direct is not None:
            energy, gradient = direct
            return (
                _apply_const(energy, data, constant),
                gradient if need_gradient else None,
            )
    with torch.inference_mode(False), torch.enable_grad():
        c = ligand_coords.detach()
        if c.is_inference():
            c = c.clone()
        e, g = _score_intra(data, c.requires_grad_(True), need_gradient=need_gradient)
    return e.detach(), g
