"""RosettaVS-style exact refinement and binding-score finalization."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import attr
import numpy
import torch

from tmol.dock.ga import (
    GAResult,
    SearchLayout,
    _place_ligand_in_reference,
    search_layout,
)
from tmol.dock.scoring_backend import ScoringBackend
from tmol.dock.ligand_dofs import (
    _sidechain_block_local_atoms,
    build_ligand_docking_dofs,
    per_pose_fold_forest_and_move_map,
)
from tmol.optimization._minimizers import (
    CartesianMinimizer,
    KinematicMinimizer,
    run_cart_min,
)
from tmol.kinematics._kinematics import CartesianMoveMap
from tmol.relax._fast_relax import (
    CartesianRelaxMinimizer,
    default_relax_task_operation,
    fast_relax,
)
from tmol.io._pose_stack_construction import redetect_metal_coordination
from tmol.pose._constraint_set import ConstraintSet

from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.builder import PoseStackBuilder
from tmol.pose import repeat_pose_stack, select_blocks, select_poses
from tmol.database import ParameterDatabase
from tmol.score import beta2016_score_function
from tmol.score._standard_terms import ConstraintEnergyTerm
from tmol.score._score_types import ScoreType
from tmol.score.gridscore._movable import movable_pose_stack

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefineProtocol:
    """Exact-stage refinement, in the vocabulary of Rosetta's relax scripts.

    ``steps`` are ``fast_relax`` schedule entries: each repacks the movable
    sidechains at ``fa_rep_pack_frac`` and minimizes at ``fa_rep_min_frac``,
    one entry per Rosetta ``ramp_repack_min`` line. ``cycles`` is its
    ``repeat``, and the best-scoring state across cycles is kept.

    ``sidechains`` chooses what moves: ``"backend"`` takes the set the backend
    declared, ``()`` holds the receptor rigid, and an explicit sequence of
    block indices overrides both -- the relax stage need not use the same
    freedom the search did. ``space`` selects Cartesian or torsion minimization;
    both spaces support repacking. Hydrogen optimization and
    neighboring-backbone motion are not implemented and are rejected explicitly.
    """

    steps: tuple[dict[str, float], ...]
    cycles: int = field(default=1, kw_only=True)
    max_iter: int = field(default=50, kw_only=True)
    top_k: int = field(default=20, kw_only=True)
    space: str = field(default="cartesian", kw_only=True)
    opt_h: bool = field(default=False, kw_only=True)
    backbone_neighbors: int = field(default=0, kw_only=True)
    sidechains: str | tuple[int, ...] = field(default="backend", kw_only=True)
    #: Rebuild the movable sidechains from the rotamer library at each step;
    #: off leaves them at the conformation the search produced.
    repack: bool = field(default=False, kw_only=True)
    #: Redeclare metal coordination from each promoted candidate's own
    #: coordinates before refining it, so a ligand that reached an open site
    #: coordinates it.
    redetect_metal: bool = field(default=True, kw_only=True)

    def __post_init__(self):
        if self.space not in ("cartesian", "torsion"):
            raise ValueError("refinement space must be 'cartesian' or 'torsion'")
        if self.opt_h or self.backbone_neighbors != 0:
            raise ValueError(
                "refinement does not yet support opt_h or backbone_neighbors"
            )
        if isinstance(self.sidechains, str) and self.sidechains != "backend":
            raise ValueError(
                "sidechains must be 'backend' or a sequence of block indices"
            )

    def ramp(self) -> tuple[tuple[float, float, int], ...]:
        """(fa_rep multiplier, tolerance, iterations) per step."""
        return tuple(
            (
                float(step["fa_rep_min_frac"]),
                float(step.get("min_rtol", 1e-5)),
                self.max_iter,
            )
            for step in self.steps
        )


# Rosetta dockrigid: the default FastRelax script, torsion space, no receptor
# sidechain repacking because its movemap frees none.
RIGID_REFINE = RefineProtocol(
    steps=(
        {"fa_rep_pack_frac": 0.02, "fa_rep_min_frac": 0.02, "min_rtol": 0.01},
        {"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 1e-5},
    ),
    cycles=3,
    max_iter=50,
    space="torsion",
    sidechains=(),
)

# Cartesian sidechain refinement: one ramp_repack_min at full fa_rep.
FLEX_REFINE = RefineProtocol(
    steps=({"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 1e-5},),
    cycles=1,
    max_iter=200,
    repack=True,
)


@dataclass(frozen=True)
class DockingFinalization:
    """Exact-refined candidates and their RosettaVS ranking components.

    Candidate tensors have shape ``[1, top_k]`` and are sorted by the selected
    metric (exact complex energy by default, Rosetta's ``top_pose_metric="score"``)
    for the single input ligand. ``pose_stack`` uses
    the same candidate order.
    """

    pose_stack: PoseStack
    genes: torch.Tensor
    pre_refine_energies: torch.Tensor
    complex_energies: torch.Tensor
    free_ligand_energies: torch.Tensor
    free_receptor_energies: torch.Tensor
    nchi: torch.Tensor
    dH: torch.Tensor
    TdS: torch.Tensor
    dG: torch.Tensor


def _score_pose_stack(pose_stack: PoseStack, sfxn) -> torch.Tensor:
    scorer = sfxn.render_whole_pose_scoring_module(pose_stack)
    with torch.no_grad():
        return scorer(pose_stack.coords)


def _soft_hard_refine(
    promoted, minimize, *, param_db, device, exact_sfxn, schedule, cycles
):
    """Run soft-to-hard cycles, accepting each pose's best exact-energy state."""
    # Resolve an explicit database so each ramp stage gets an independent ScoreFunction.
    if param_db is None:
        param_db = ParameterDatabase.get_default()
    base_fa_ljrep = float(exact_sfxn.get_weight(ScoreType.fa_ljrep))
    step_sfxns = []
    for rep_mult, tol, max_iter in schedule:
        sfxn = beta2016_score_function(device=device, param_db=param_db)
        sfxn.set_weight(ScoreType.fa_ljrep, base_fa_ljrep * float(rep_mult))
        step_sfxns.append((sfxn, tol, max_iter))
    exact_scorer = exact_sfxn.render_whole_pose_scoring_module(promoted)

    def exact_energy(pose):
        with torch.no_grad():
            return exact_scorer(pose.coords)

    best_coords = promoted.coords.clone()
    best_energy = exact_energy(promoted)
    best_energy = torch.where(
        torch.isfinite(best_energy),
        best_energy,
        torch.full_like(best_energy, float("inf")),
    )
    current = promoted
    for _ in range(cycles):
        for step_sfxn, tol, max_iter in step_sfxns:
            current = minimize(current, step_sfxn, tol, max_iter)
        energy = exact_energy(current)
        improved = torch.isfinite(energy) & (energy < best_energy)
        best_coords = torch.where(improved[:, None, None], current.coords, best_coords)
        best_energy = torch.where(improved, energy, best_energy)
        current = attr.evolve(current, coords=best_coords.clone())
    return attr.evolve(promoted, coords=best_coords), best_energy


def _ligand_atom_indices(pose_stack: PoseStack, ligand_block: int) -> torch.Tensor:
    bt_inds = pose_stack.block_type_ind64[:, ligand_block]
    if bool((bt_inds < 0).any()):
        raise ValueError("ligand block is absent from at least one pose")
    if not bool((bt_inds == bt_inds[0]).all()):
        raise ValueError("finalization requires one homogeneous ligand type")
    n_atoms = pose_stack.packed_block_types.active_block_types[int(bt_inds[0])].n_atoms
    local = torch.arange(n_atoms, dtype=torch.int64, device=pose_stack.device)
    return pose_stack.block_coord_offset64[:, ligand_block, None] + local


def _ligand_atom_mask(pose_stack: PoseStack, ligand_block: int) -> torch.Tensor:
    """[pose, atom] mask of the ligand block across possibly heterogeneous forms."""
    bt_inds = pose_stack.block_type_ind64[:, ligand_block]
    if bool((bt_inds < 0).any()):
        raise ValueError("ligand block is absent from at least one pose")
    start = pose_stack.block_coord_offset64[:, ligand_block, None]
    end = start + pose_stack.packed_block_types.n_atoms[bt_inds, None]
    atoms = torch.arange(pose_stack.coords.shape[1], device=pose_stack.device)
    return (atoms >= start) & (atoms < end)


def _stack_poses(poses: list[PoseStack]) -> PoseStack:
    stacked = PoseStackBuilder.from_poses(poses, device=poses[0].device)
    coords = torch.zeros_like(stacked.coords, dtype=poses[0].coords.dtype)
    for i, pose in enumerate(poses):
        coords[i, : pose.coords.shape[1]] = pose.coords[0]
    return attr.evolve(stacked, coords=coords)


def _reordered_poses(pose_stack: PoseStack, order: torch.Tensor) -> PoseStack:
    types, conns = pose_stack.block_type_ind64, pose_stack.inter_residue_connections64
    if bool((types == types[:1]).all()) and bool((conns == conns[:1]).all()):
        return attr.evolve(pose_stack, coords=pose_stack.coords[order].detach().clone())
    return _stack_poses([pose_stack.split(int(i)) for i in order])


def _free_ligand_pose_stack(pose_stack: PoseStack, ligand_block: int) -> PoseStack:
    if not bool(
        (pose_stack.inter_residue_connections64[:, ligand_block, :, 0] >= 0).any()
    ):
        return movable_pose_stack(pose_stack, ligand_block)
    return _stack_poses(
        [
            select_blocks(pose_stack.split(i), [ligand_block])
            for i in range(pose_stack.n_poses)
        ]
    )


def _promote_top_candidates(
    reference_pose_stack: PoseStack,
    ga_result: GAResult,
    top_k: int,
    layout: SearchLayout,
) -> tuple[PoseStack, torch.Tensor]:
    """Copy the top ``top_k`` pool poses' moving atoms into full complexes."""
    if reference_pose_stack.n_poses != 1:
        raise ValueError("finalization requires one reference pose")
    pool = ga_result.pool.pose_stack
    if pool.max_n_blocks != layout.pose_stack.max_n_blocks:
        raise ValueError("GA pool topology does not match the backend's search view")
    flat = torch.argsort(ga_result.pool.energies)[:top_k]
    amap = ga_result.pool_ligand_atoms
    promoted = _place_ligand_in_reference(
        repeat_pose_stack(reference_pose_stack, int(flat.numel())),
        select_poses(pool, flat),
        layout,
        ligand_atom_map=None if amap is None else amap[flat.to(amap.device)],
    )
    return promoted, ga_result.pool.genes[flat].unsqueeze(0)


def _sidechain_block_atoms(
    layout: SearchLayout,
) -> tuple[tuple[int, torch.Tensor], ...]:
    return tuple((block, atoms) for _, block, atoms in layout.sidechain_atoms)


def _refinement_sidechain_atoms(reference, ligand_block, blocks):
    """Block-local moving atoms for an explicit refinement sidechain selection."""
    if not blocks:
        return ()
    dofs = build_ligand_docking_dofs(reference, ligand_block, sidechain_blocks=blocks)
    return _sidechain_block_local_atoms(reference, dofs, blocks)


def _mapped_atom_indices(
    pose_stack: PoseStack,
    block_local_atoms: tuple[tuple[int, torch.Tensor], ...],
) -> torch.Tensor:
    """Return per-pose absolute atom indices for block-local atom selections."""

    return torch.cat(
        [
            pose_stack.block_coord_offset64[:, block, None]
            + local_atoms.to(device=pose_stack.device)[None, :]
            for block, local_atoms in block_local_atoms
        ],
        dim=1,
    )


def _receptor_only_pose_stack(pose_stack: PoseStack, ligand_block: int) -> PoseStack:
    """Delete one disconnected ligand block while preserving receptor topology."""

    if bool(
        torch.any(pose_stack.inter_residue_connections64[:, ligand_block, :, 0] >= 0)
    ):
        raise ValueError("the finalized ligand must be disconnected from the receptor")
    real_blocks = torch.nonzero(pose_stack.block_type_ind64[0] >= 0).flatten().tolist()
    return select_blocks(pose_stack, [b for b in real_blocks if b != ligand_block])


def _with_coordinate_constraints(pose_stack: PoseStack) -> PoseStack:
    """Constrain every ligand atom to its current coordinate with sigma 1 A."""

    n_poses, n_atoms = pose_stack.coords.shape[:2]
    pose = torch.arange(n_poses, device=pose_stack.device)[:, None].expand(-1, n_atoms)
    atom = torch.arange(n_atoms, device=pose_stack.device)[None, :].expand(n_poses, -1)
    block = torch.zeros_like(atom)
    constraint_atoms = (
        torch.stack((pose, block, atom), dim=2).reshape(-1, 1, 3).to(torch.int32)
    )
    params = torch.zeros(
        (n_poses * n_atoms, 5), dtype=torch.float32, device=pose_stack.device
    )
    params[:, 1:4] = pose_stack.coords.reshape(-1, 3)
    params[:, 4] = 1.0
    constraints = ConstraintSet.create_empty(device=pose_stack.device, n_poses=n_poses)
    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate, constraint_atoms, params
    )
    return attr.evolve(pose_stack, constraint_set=constraints)


def count_non_proton_ligand_chis(pose_stack: PoseStack, ligand_block: int) -> int:
    """Count named ligand chis whose outer atoms are not polar hydrogens."""
    bt_idx = int(pose_stack.block_type_ind64[0, ligand_block])
    pbt = pose_stack.packed_block_types
    block_type = pbt.active_block_types[bt_idx]
    is_h = pbt.host_data.atom_is_hydrogen[bt_idx].astype(bool)
    nchi = 0
    for torsion_index in range(block_type.n_torsions):
        atoms = block_type.ordered_torsions[torsion_index, :, 0]
        if numpy.any(atoms < 0):
            raise ValueError("ligand chi atoms must be local to the ligand block")
        if not (bool(is_h[int(atoms[0])]) or bool(is_h[int(atoms[3])])):
            nchi += 1
    return nchi


def _refine_cartesian(
    promoted, exact_sfxn, param_db, coord_mask, protocol, pack_blocks
):
    return _refine_packed(promoted, exact_sfxn, coord_mask, protocol, pack_blocks)


def _refine_packed(
    promoted, exact_sfxn, coord_mask, protocol, pack_blocks, *, ligand_block=None
):
    """Run FastRelax ramp_repack_min while keeping atoms outside ``coord_mask`` fixed."""
    minimizer = (
        CartesianRelaxMinimizer(
            CartesianMoveMap(coord_mask=coord_mask), max_iter=protocol.max_iter
        )
        if ligand_block is None
        else KinematicMinimizer(
            kin_dtype=promoted.coords.dtype, movable_blocks=coord_mask
        )
    )

    class PreserveFixedAtoms:
        def __call__(self, pose, sfxn, *, verbose=False, rtol=None):
            pose = attr.evolve(
                pose,
                coords=torch.where(
                    coord_mask.unsqueeze(-1), pose.coords, promoted.coords
                ),
            )
            if ligand_block is None:
                return minimizer(pose, sfxn, verbose=verbose, rtol=rtol)
            forest, moves = per_pose_fold_forest_and_move_map(
                pose, ligand_block, pack_blocks
            )
            options = {"max_iter": protocol.max_iter}
            if rtol is not None:
                options["rtol"] = rtol
            refined = minimizer(
                pose, sfxn, forest, moves, optimizer_kwargs=options, verbose=verbose
            )
            return attr.evolve(
                refined,
                coords=torch.where(
                    coord_mask.unsqueeze(-1), refined.coords, pose.coords
                ),
            )

        def release_retained_state(self):
            minimizer.release_retained_state()

    operations = refine_task_operations(
        promoted, exact_sfxn, pack_blocks, protocol.repack
    )
    refined = fast_relax(
        promoted,
        exact_sfxn,
        minimizer=PreserveFixedAtoms(),
        num_repeats=protocol.cycles,
        schedule=list(protocol.steps),
        task_operations=operations or None,
    )
    return refined, _score_pose_stack(refined, exact_sfxn)


def refine_task_operations(pose_stack, sfxn, pack_blocks, repack):
    """Packer task operations for the refinement stage."""
    if pack_blocks is None:
        return []
    operations = [default_relax_task_operation(pose_stack, sfxn)] if repack else []

    def restrict_blocks(task):
        mask = torch.zeros(
            (pose_stack.n_poses, pose_stack.max_n_blocks),
            dtype=torch.bool,
            device=pose_stack.device,
        )
        if len(pack_blocks):
            mask[:, torch.as_tensor(list(pack_blocks), device=pose_stack.device)] = True
        task.restrict_to_repacking()
        task.disable_packing_by_block_mask(~mask)

    operations.append(restrict_blocks)
    return operations


def _refine_torsion(
    promoted,
    exact_sfxn,
    param_db,
    ligand_block,
    coord_mask,
    protocol,
    sidechain_blocks,
):
    """Torsion refinement, optionally packing sidechains at each ramp step."""
    if protocol.repack:
        return _refine_packed(
            promoted,
            exact_sfxn,
            coord_mask,
            protocol,
            sidechain_blocks,
            ligand_block=ligand_block,
        )
    reference_coords = promoted.coords
    cartesian = CartesianMinimizer()
    cart_kwargs = {"max_iter": 50, "rtol": 1e-4}
    torsion_minimizers: dict[int, KinematicMinimizer] = {}

    promoted = cartesian(promoted, exact_sfxn, coord_mask, optimizer_kwargs=cart_kwargs)
    fold_forest, move_map = per_pose_fold_forest_and_move_map(
        promoted, ligand_block, sidechain_blocks
    )

    def torsion_step(pose, step_sfxn, tol, max_iter):
        minimizer = torsion_minimizers.get(id(step_sfxn))
        if minimizer is None:
            minimizer = KinematicMinimizer(
                kin_dtype=pose.coords.dtype, movable_blocks=coord_mask
            )
            torsion_minimizers[id(step_sfxn)] = minimizer
        return minimizer(
            pose,
            step_sfxn,
            fold_forest,
            move_map,
            optimizer_kwargs={"max_iter": max_iter, "rtol": tol},
        )

    promoted, _ = _soft_hard_refine(
        promoted,
        torsion_step,
        param_db=param_db,
        device=promoted.device,
        exact_sfxn=exact_sfxn,
        schedule=protocol.ramp(),
        cycles=protocol.cycles,
    )
    refined = cartesian(promoted, exact_sfxn, coord_mask, optimizer_kwargs=cart_kwargs)
    refined = attr.evolve(
        refined,
        coords=torch.where(coord_mask.unsqueeze(-1), refined.coords, reference_coords),
    )
    return refined, _score_pose_stack(refined, exact_sfxn)


def _free_state_energies(
    refined, reference, exact_sfxn, param_db, ligand_block, block_local_atoms
):
    """Energies of the relaxed free ligand and of the (flex-relaxed) receptor."""
    # Constraint weights belong to the minimizer, not the memoized exact scorer.
    if param_db is None:
        param_db = ParameterDatabase.get_default()
    constrained_sfxn = beta2016_score_function(device=refined.device, param_db=param_db)
    constrained_sfxn.set_weight(ScoreType.constraint, 1.0)
    relaxed_ligand = run_cart_min(
        _with_coordinate_constraints(_free_ligand_pose_stack(refined, ligand_block)),
        constrained_sfxn,
        optimizer_kwargs={"max_iter": 30},
    )
    free_ligand_energy = _score_pose_stack(relaxed_ligand, exact_sfxn)

    receptor = _receptor_only_pose_stack(reference, ligand_block)
    if block_local_atoms:
        kept = torch.nonzero(reference.block_type_ind64[0] >= 0).flatten().tolist()
        kept = [block for block in kept if block != ligand_block]
        receptor_block = {source: index for index, source in enumerate(kept)}
        mask = torch.zeros(
            receptor.coords.shape[:2], dtype=torch.bool, device=receptor.device
        )
        mask.scatter_(
            1,
            _mapped_atom_indices(
                receptor,
                tuple((receptor_block[b], atoms) for b, atoms in block_local_atoms),
            ),
            True,
        )
        receptor = run_cart_min(
            receptor,
            exact_sfxn,
            coord_mask=mask,
            optimizer_kwargs={"max_iter": 50},
        )
    return free_ligand_energy, _score_pose_stack(receptor, exact_sfxn)[0]


def finalize_ga_docking(
    reference_pose_stack: PoseStack,
    backend: ScoringBackend,
    ga_result: GAResult,
    *,
    refine: RefineProtocol | None = None,
    top_k: int | None = None,
    top_pose_metric: str = "score",
) -> DockingFinalization:
    """Refine the top candidates and rank them by dG or exact complex score.

    ``refine`` defaults to the protocol matching the backend's mode:
    :data:`FLEX_REFINE` when it declares flexible sidechains, else
    :data:`RIGID_REFINE`. ``top_k`` overrides the protocol's own count.
    ``top_pose_metric`` selects ``"dG"`` (``dH + 0.4*nchi``) or ``"score"``.
    """

    if reference_pose_stack.n_poses != 1:
        raise ValueError("finalization requires one reference pose")
    if top_pose_metric not in ("dG", "score"):
        raise ValueError('top_pose_metric must be "dG" or "score"')
    npool = ga_result.ranked_energies.shape[1]
    if top_k is not None and top_k > npool:
        raise ValueError(f"top_k ({top_k}) cannot exceed GA pool size ({npool})")
    if refine is None:
        refine = FLEX_REFINE if backend.sidechain_blocks else RIGID_REFINE
    if top_k is None:
        top_k = min(refine.top_k, npool)

    layout = search_layout(reference_pose_stack, backend)
    promoted, genes = _promote_top_candidates(
        reference_pose_stack, ga_result, top_k, layout
    )
    return _finalize_promoted(
        reference_pose_stack, backend, refine, top_pose_metric, promoted, genes, layout
    )


def _finalize_promoted(
    reference_pose_stack: PoseStack,
    backend: ScoringBackend,
    refine: RefineProtocol,
    top_pose_metric: str,
    promoted: PoseStack,
    genes: torch.Tensor,
    layout: SearchLayout,
) -> DockingFinalization:
    """Refine complexes laid out as the reference, score dH and dG, and rank them."""
    ligand_block = backend.ligand_block
    sidechain_blocks = (
        tuple(backend.sidechain_blocks)
        if refine.sidechains == "backend"
        else tuple(refine.sidechains)
    )
    block_local_atoms = (
        _sidechain_block_atoms(layout)
        if sidechain_blocks == tuple(backend.sidechain_blocks)
        else _refinement_sidechain_atoms(
            reference_pose_stack, ligand_block, sidechain_blocks
        )
    )
    if refine.redetect_metal:
        try:
            promoted = redetect_metal_coordination(promoted)
        except Exception as error:
            # A complex that cannot be rebuilt from its canonical form keeps the
            # coordination it was built with; losing the candidate is worse.
            logger.warning("metal coordination not redetected: %s", error)
    exact_sfxn = beta2016_score_function(
        device=promoted.device, param_db=backend.param_db
    )
    pre_refine = _score_pose_stack(promoted, exact_sfxn)
    coord_mask = _ligand_atom_mask(promoted, ligand_block)
    if block_local_atoms:
        coord_mask.scatter_(1, _mapped_atom_indices(promoted, block_local_atoms), True)
    if refine.space == "cartesian":
        refined, complex_energy = _refine_cartesian(
            promoted, exact_sfxn, backend.param_db, coord_mask, refine, sidechain_blocks
        )
    else:
        refined, complex_energy = _refine_torsion(
            promoted,
            exact_sfxn,
            backend.param_db,
            ligand_block,
            coord_mask,
            refine,
            sidechain_blocks,
        )
    free_ligand_energy, free_receptor_energy = _free_state_energies(
        refined,
        reference_pose_stack,
        exact_sfxn,
        backend.param_db,
        ligand_block,
        block_local_atoms,
    )
    free_receptor_energies = free_receptor_energy.expand_as(complex_energy)

    nchi_value = count_non_proton_ligand_chis(reference_pose_stack, ligand_block)
    nchi = torch.full(
        complex_energy.shape,
        nchi_value,
        dtype=torch.int64,
        device=promoted.device,
    )
    TdS = 0.4 * nchi.to(complex_energy.dtype)
    dH = complex_energy - free_ligand_energy - free_receptor_energies
    dG = dH + TdS

    n_poses = promoted.n_poses
    sort_key = dG if top_pose_metric == "dG" else complex_energy
    sort_order = torch.argsort(sort_key.reshape(1, n_poses), dim=1)

    def rank(values: torch.Tensor) -> torch.Tensor:
        matrix = values.reshape(1, n_poses)
        return matrix.gather(1, sort_order)

    ranked_genes = genes.gather(
        1, sort_order[:, :, None].expand(-1, -1, genes.shape[2])
    )
    ranked_pose_stack = _reordered_poses(refined, sort_order.reshape(-1))
    return DockingFinalization(
        pose_stack=ranked_pose_stack,
        genes=ranked_genes,
        pre_refine_energies=rank(pre_refine),
        complex_energies=rank(complex_energy),
        free_ligand_energies=rank(free_ligand_energy),
        free_receptor_energies=rank(free_receptor_energies),
        nchi=rank(nchi),
        dH=rank(dH),
        TdS=rank(TdS),
        dG=rank(dG),
    )


__all__ = [
    "DockingFinalization",
    "count_non_proton_ligand_chis",
    "finalize_ga_docking",
]
