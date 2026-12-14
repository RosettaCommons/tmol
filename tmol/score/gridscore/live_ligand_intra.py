"""Live ligand-intramolecular energy for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

import attr
import torch

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol.pose import repeat_pose_stack
from tmol.score import beta2016_score_function
from tmol.score import ScoreFunction
from tmol.score._score_types import ScoreType

from ._common import validate_ligand_coords
from ._movable import movable_block_mapping, movable_pose_stack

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
    """Build the tmol equivalent of Rosetta GridScorer's ``sf1b_``.

    Rosetta's ligand ``fa_intra_atr_xover4``, ``fa_intra_rep_xover4``,
    ``fa_intra_sol_xover4``, and ``fa_intra_elec`` map to tmol's ordinary
    ``fa_ljatr``, ``fa_ljrep``, ``fa_lk``, and ``fa_elec`` score types. Their
    intra-block branches apply the ligand CP_CROSSOVER_3FULL count-pair rule.
    Rosetta ``gen_bonded`` maps to ``gen_torsions``; ligand ``cart_bonded`` is
    represented by tmol's five ``cart_*`` channels for cyclic ligands.

    Rosetta ``GridScorer.cc:338-343`` defines the full one-body terms.
    """

    beta = score_function or beta2016_score_function(device=device, param_db=param_db)
    if whole_movable:
        # Metal coordination is excluded: docking declares and scores the
        # ligand's bonds through the backend, and counting them here too would
        # double every site the search forms.
        whole = ScoreFunction(param_db, device=device)
        whole.set_options(dict(beta.term_options))
        for score_type in beta.all_score_types():
            weight = float(beta.get_weight(score_type))
            if score_type == ScoreType.metal_coordination:
                weight = 0.0
            if weight:
                whole.set_weight(score_type, weight)
        return whole
    result = ScoreFunction(param_db, device=device)
    result.set_options(dict(beta.term_options))
    score_types = _LJLK_ELEC_SCORE_TYPES + (ScoreType.gen_torsions,)
    if include_cart_bonded:
        score_types += _CART_SCORE_TYPES
    for score_type in score_types:
        result.set_weight(score_type, float(beta.get_weight(score_type)))
    return result


def _ligand_pose_to(
    pose_stack: PoseStack,
    device: torch.device,
    dtype: torch.dtype,
) -> PoseStack:
    """Move a compact movable PoseStack and rebuild its device-local PBT."""

    # Keep the complete type palette and the compact pose's constraint-free
    # scoring semantics. PoseStack.to() handles topology and device resolution.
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
    _rep_scale: torch.Tensor = field(init=False, compare=False, repr=False)
    _scorer_cache: dict[object, object] = field(
        default_factory=dict, compare=False, repr=False
    )
    _weight_cache: dict[tuple, tuple] = field(
        default_factory=dict, compare=False, repr=False
    )
    #: Every stack a rendered module reads, by batch size; its block types and
    #: connections are written in place when detection moves the ligand's bonds.
    _rendered_stacks: dict[int, list] = field(
        default_factory=dict, compare=False, repr=False
    )
    #: Per-pose ligand topology to apply to each of those, or None for one
    #: molecule; set by the backend after each detection.
    _pose_topology: object = field(default=None, compare=False, repr=False)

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
        # Prepare host topology before scoring, including CUDA graph capture.
        object.__setattr__(
            self,
            "_context_indices",
            torch.tensor(
                self.context_block_indices, dtype=torch.int64, device=pose_stack.device
            ),
        )
        object.__setattr__(
            self,
            "_rep_scale",
            torch.ones((), dtype=torch.float64, device=pose_stack.device),
        )

    @property
    def n_ligand_atoms(self) -> int:
        return self.ligand_pose_stack.max_n_pose_atoms

    def set_rep_scale(self, scale: float) -> None:
        """Scale the repulsive weight of every movable interaction."""
        self._rep_scale.fill_(float(scale))

    def _register(
        self, pose_stack: PoseStack, column: int | None = None, apply: bool = True
    ) -> PoseStack:
        """Record a stack a module is rendered on, and give it this population's
        ligand topology.

        ``column`` names the movable-pose block a single-block stack holds;
        ``None`` means the stack mirrors the whole movable layout.
        """
        self._rendered_stacks.setdefault(pose_stack.n_poses, []).append(
            (pose_stack, column)
        )
        if apply:
            self._apply_topology(pose_stack, column)
        return pose_stack

    def _apply_topology(self, pose_stack: PoseStack, column: int | None) -> None:
        if self._pose_topology is None:
            return
        block_types, connections = self._pose_topology
        rows = block_types.shape[0]
        if pose_stack.n_poses % rows:
            raise ValueError("per-pose ligand topology does not divide the batch")
        repeats = pose_stack.n_poses // rows
        if column is not None:
            # A block scored alone: only its own type, and no realized bond.
            types = block_types[:, column : column + 1]
        else:
            types = block_types
        pose_stack.block_type_ind64.copy_(types.repeat(repeats, 1))
        pose_stack.block_type_ind.copy_(pose_stack.block_type_ind64)
        if column is None and connections is not None:
            pose_stack.inter_residue_connections64.copy_(
                connections.repeat(repeats, 1, 1, 1)
            )
            pose_stack.inter_residue_connections.copy_(
                pose_stack.inter_residue_connections64
            )

    def set_pose_topology(self, block_types, connections) -> None:
        """Give every rendered stack this population's per-pose ligand block
        types and connections, written in place so captures stay valid."""
        object.__setattr__(
            self,
            "_pose_topology",
            None if block_types is None else (block_types, connections),
        )
        for stacks in self._rendered_stacks.values():
            for stack, column in stacks:
                self._apply_topology(stack, column)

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
    """Build CPU live scoring data for movable blocks and peptide context.

    Context-only block diagonals are omitted because a context residue's own
    backbone-dependent one-body terms can require its next, intentionally
    omitted peptide neighbor. All off-diagonal context interactions remain.
    """

    if reference_pose_stack.n_poses != 1:
        raise ValueError("live ligand-intra construction requires one reference pose")

    ligand_pose_stack = movable_pose_stack(
        reference_pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    context_block_indices: tuple[int, ...] = ()
    if sidechain_blocks or extra_blocks:
        _, _, context_block_indices = movable_block_mapping(
            reference_pose_stack, ligand_block, sidechain_blocks, extra_blocks
        )
    ligand_pose_stack = _ligand_pose_to(
        ligand_pose_stack,
        reference_pose_stack.device,
        reference_pose_stack.coords.dtype,
    )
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


def _validate_ligand_coords(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor
) -> None:
    validate_ligand_coords(
        ligand_coords, data.n_ligand_atoms, data.ligand_pose_stack.coords, "intra"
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


def _scorer_for(data: LiveLigandIntraData, n_poses: int, register: bool = True):
    cached = data._scorer_cache.get((n_poses, register))
    if cached is None:
        pose_stack = repeat_pose_stack(data.ligand_pose_stack, n_poses)
        if register:
            data._register(pose_stack)
        if data.ligand_pose_stack.max_n_blocks > 1:
            scorer = data.score_function.render_block_pair_scoring_module(
                pose_stack,
                movable_blocks=_movable_block_mask(data, pose_stack),
            )
        else:
            scorer = data.score_function.render_whole_pose_scoring_module(pose_stack)
        cached = (pose_stack, scorer)
        data._scorer_cache[(n_poses, register)] = cached
    return cached[1]


class _WholeMovableScorer:
    """The movable block-pair energy, evaluated as whole-pose scores.

    Equal to :func:`_movable_block_pair_energy` while the context blocks and
    the movable residues' backbones hold their reference coordinates, as they
    do throughout docking, but without block-pair autograd: the whole-pose
    scorer accumulates coordinate derivatives in its forward pass. The energy
    is the masked whole-pose beta2016 (fa_ljrep scaled by the repulsive ramp)
    less a constant: the frozen context's own energy, which the block-pair
    form omits.
    """

    def __init__(self, data: LiveLigandIntraData, n_poses: int) -> None:
        reference = data.ligand_pose_stack
        device, dtype = reference.device, reference.coords.dtype
        self._data = data
        # A rendered scorer's weights alias its score function's, and the
        # repulsive ramp rewrites them in place; data.score_function may be
        # the memoized beta2016 every other scorer shares, so score with a
        # private copy.
        sfxn = ScoreFunction(data.param_db, device=device)
        sfxn.set_options(dict(data.score_function.term_options))
        for score_type in data.score_function.all_score_types():
            sfxn.set_weight(
                score_type, float(data.score_function.get_weight(score_type))
            )
        pose_stack = data._register(repeat_pose_stack(reference, n_poses), apply=False)
        self._whole = sfxn.render_whole_pose_scoring_module(
            pose_stack,
            movable_blocks=_movable_block_mask(data, pose_stack),
            include_frozen_energy=False,
        )
        order = tuple(sfxn.all_score_types())
        self._base_weights = (
            sfxn.weights_tensor().to(device=device, dtype=dtype).clone()
        )
        self._rep_index = (
            order.index(ScoreType.fa_ljrep) if ScoreType.fa_ljrep in order else None
        )

        coords = reference.coords.expand(n_poses, -1, -1).contiguous()
        with torch.no_grad():
            # Keep one unweighted constant per term so the repulsive ramp also
            # reweights the frozen context removed from the whole-pose score.
            expected = _movable_block_pair_scores(
                data, reference.coords, register=False
            )[:, 0]
            self._constant = (
                self._whole(coords, sum_terms=False, apply_weights=False)[:, 0]
                - expected
            ).detach()
        # Both sides of the constant are now measured on the reference ligand;
        # give these stacks the population's own topology.
        data.set_pose_topology(*(data._pose_topology or (None, None)))

    def _set_weights(self) -> None:
        # Tensor ops and in-place copies only, so a captured CUDA graph keeps
        # following the repulsive ramp.
        scale = self._data._rep_scale.to(self._base_weights.dtype)
        weights = self._base_weights.clone()
        if self._rep_index is not None:
            weights[self._rep_index] = weights[self._rep_index] * scale
        with torch.no_grad():
            self._whole.weights.copy_(weights.unsqueeze(1))

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        self._set_weights()
        return self._whole(coords) - (self._whole.weights[:, 0] * self._constant).sum()


def _whole_movable_scorer_for(data: LiveLigandIntraData, n_poses: int):
    key = ("whole", n_poses)
    scorer = data._scorer_cache.get(key)
    if scorer is None:
        scorer = _WholeMovableScorer(data, n_poses)
        data._scorer_cache[key] = scorer
    return scorer


def _pair_weights(
    data: LiveLigandIntraData, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Per-term block-pair weights, with fa_ljrep on the repulsive ramp.

    Everything but the repulsive ramp is fixed for the life of the data, so it
    is built once per device and dtype.
    """

    key = (device, dtype)
    cached = data._weight_cache.get(key)
    if cached is None:
        base = data.score_function.weights_tensor().to(device=device, dtype=dtype)
        order = tuple(data.score_function.all_score_types())
        rep_index = (
            order.index(ScoreType.fa_ljrep) if ScoreType.fa_ljrep in order else None
        )
        cached = (base, rep_index)
        data._weight_cache[key] = cached

    base, rep_index = cached
    if rep_index is None:
        return base
    weights = base.clone()
    weights[rep_index] = base[rep_index] * data._rep_scale.to(dtype)
    return weights


def _movable_block_pair_energy(
    data: LiveLigandIntraData,
    ligand_coords: torch.Tensor,
    register: bool = True,
) -> torch.Tensor:
    """Weighted movable block-pair energy of every pose.

    A pair's weight depends only on its term and on whether it is a block with
    itself, so the block axes are reduced before weighting rather than after:
    the full ``[term, pose, block, block]`` product is never materialized.
    """

    pair_sum = _movable_block_pair_scores(data, ligand_coords, register)
    weights = _pair_weights(data, ligand_coords.device, ligand_coords.dtype)
    return (weights[:, None] * pair_sum).sum(dim=0)


def _movable_block_pair_scores(data, ligand_coords, register=True):
    """Unweighted per-term energies, excluding pairs of frozen context blocks."""
    scorer = _scorer_for(data, ligand_coords.shape[0], register)
    unweighted = scorer(
        ligand_coords.contiguous(), sum_terms=False, apply_weights=False
    )
    pair_sum = unweighted.sum(dim=(2, 3))
    # Context blocks are frozen, so the scorer skips them and every pair of
    # two of them is both constant and incomplete here.
    if data.context_block_indices:
        context = data._context_indices
        pair_sum = pair_sum - unweighted[:, :, context][:, :, :, context].sum(
            dim=(2, 3)
        )
    return pair_sum


def score_ligand_intra(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    """Return weighted ligand-intramolecular energy for every ligand pose."""

    _validate_ligand_coords(data, ligand_coords)
    if not data.score_function.all_score_types():
        # Preserve a coordinate dependency so an empty score has zero gradients.
        return ligand_coords.sum(dim=(1, 2)) * 0
    if data.ligand_pose_stack.max_n_blocks > 1:
        scorer = _whole_movable_scorer_for(data, ligand_coords.shape[0])
    else:
        scorer = _scorer_for(data, ligand_coords.shape[0])
    energies = scorer(ligand_coords.contiguous())
    expected_shape = (ligand_coords.shape[0],)
    if energies.shape != expected_shape:
        raise RuntimeError(
            f"ligand-intra scorer returned {tuple(energies.shape)}; "
            f"expected {expected_shape}"
        )
    return energies


def score_ligand_intra_with_gradients(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached weighted energies and compiled-autograd gradients."""

    return _evaluate_ligand_intra(data, ligand_coords, need_gradient=True)


def _evaluate_ligand_intra(
    data: LiveLigandIntraData, ligand_coords: torch.Tensor, *, need_gradient: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Both entry points use the differentiable forward's reduction order.
    # Cached scorers must also support backward after an inference-mode call.
    with torch.inference_mode(False), torch.enable_grad():
        coords = ligand_coords.detach()
        if coords.is_inference():
            coords = coords.clone()
        coords.requires_grad_(True)
        energies = score_ligand_intra(data, coords)
        gradients = (
            torch.autograd.grad(energies.sum(), coords)[0].detach()
            if need_gradient
            else None
        )
    return energies.detach(), gradients
