"""RosettaVS-style exact refinement and binding-score finalization."""

from __future__ import annotations

import logging
from dataclasses import KW_ONLY, dataclass

import attr
import torch

from tmol.dock.ga import (
    GAResult,
    SearchLayout,
    _place_ligand_in_reference,
    search_layout,
)
from tmol.dock.scoring_backend import ScoringBackend
from tmol.dock.ligand_dofs import (
    _local_atom_offsets,
    _sidechain_block_local_atoms,
    _validated_block_types,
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
from tmol.score import beta2016_score_function
from tmol.score._standard_terms import ConstraintEnergyTerm
from tmol.score._score_types import ScoreType
from tmol.score.gridscore._movable import movable_pose_stack

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefineProtocol:
    """Exact-stage refinement schedule (``fast_relax`` steps, space, and sidechains)."""

    steps: tuple[dict[str, float], ...]
    _: KW_ONLY
    cycles: int = 1
    max_iter: int = 50
    top_k: int = 20
    space: str = "cartesian"
    opt_h: bool = False
    backbone_neighbors: int = 0
    sidechains: str | tuple[int, ...] = "backend"
    repack: bool = False
    redetect_metal: bool = True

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
            (float(s["fa_rep_min_frac"]), float(s.get("min_rtol", 1e-5)), self.max_iter)
            for s in self.steps
        )


RIGID_REFINE = RefineProtocol(
    (
        {"fa_rep_pack_frac": 0.02, "fa_rep_min_frac": 0.02, "min_rtol": 0.01},
        {"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 1e-5},
    ),
    cycles=3,
    max_iter=50,
    space="torsion",
    sidechains=(),
)
FLEX_REFINE = RefineProtocol(
    ({"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 1e-5},),
    cycles=1,
    max_iter=200,
    repack=True,
)


@dataclass(frozen=True)
class DockingFinalization:
    """Exact-refined candidates and their RosettaVS ranking components."""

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


def _exact_score_function(device, param_db):
    return beta2016_score_function(device=device, param_db=param_db)


def _ligand_is_connected(pose_stack: PoseStack, ligand_block: int) -> bool:
    return bool(
        (pose_stack.inter_residue_connections64[:, ligand_block, :, 0] >= 0).any()
    )


def _score_pose_stack(pose_stack: PoseStack, sfxn) -> torch.Tensor:
    scorer = sfxn.render_whole_pose_scoring_module(pose_stack)
    with torch.no_grad():
        return scorer(pose_stack.coords)


def _soft_hard_refine(
    promoted, minimize, *, param_db, device, exact_sfxn, schedule, cycles
):
    """Run soft-to-hard cycles, accepting each pose's best exact-energy state."""
    base_rep = float(exact_sfxn.get_weight(ScoreType.fa_ljrep))
    step_sfxns = []
    for rep_mult, tol, max_iter in schedule:
        sfxn = _exact_score_function(device, param_db)
        sfxn.set_weight(ScoreType.fa_ljrep, base_rep * float(rep_mult))
        step_sfxns.append((sfxn, tol, max_iter))
    exact_scorer = exact_sfxn.render_whole_pose_scoring_module(promoted)
    best_coords = promoted.coords.clone()
    with torch.no_grad():
        best_energy = exact_scorer(promoted.coords)
    best_energy = torch.where(torch.isfinite(best_energy), best_energy, float("inf"))
    current = promoted
    for _ in range(cycles):
        for step_sfxn, tol, max_iter in step_sfxns:
            current = minimize(current, step_sfxn, tol, max_iter)
        with torch.no_grad():
            energy = exact_scorer(current.coords)
        improved = torch.isfinite(energy) & (energy < best_energy)
        best_coords = torch.where(improved[:, None, None], current.coords, best_coords)
        best_energy = torch.where(improved, energy, best_energy)
        current = attr.evolve(current, coords=best_coords.clone())
    return attr.evolve(promoted, coords=best_coords), best_energy


def _ligand_atom_indices(pose_stack: PoseStack, ligand_block: int) -> torch.Tensor:
    bt_inds = _validated_block_types(
        pose_stack,
        ligand_block,
        "ligand block is absent from at least one pose",
        "finalization requires one homogeneous ligand type",
    )
    n_atoms = pose_stack.packed_block_types.active_block_types[int(bt_inds[0])].n_atoms
    return _local_atom_offsets(pose_stack, ligand_block, n_atoms=n_atoms)


def _ligand_atom_mask(pose_stack: PoseStack, ligand_block: int) -> torch.Tensor:
    """[pose, atom] mask of the ligand block across possibly heterogeneous forms."""
    bt_inds = _validated_block_types(
        pose_stack, ligand_block, "ligand block is absent from at least one pose"
    )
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
    if not _ligand_is_connected(pose_stack, ligand_block):
        return movable_pose_stack(pose_stack, ligand_block)
    splits = (pose_stack.split(i) for i in range(pose_stack.n_poses))
    return _stack_poses([select_blocks(p, [ligand_block]) for p in splits])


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
    ref = repeat_pose_stack(reference_pose_stack, int(flat.numel()))
    lmap = None if amap is None else amap[flat.to(amap.device)]
    promoted = _place_ligand_in_reference(
        ref, select_poses(pool, flat), layout, ligand_atom_map=lmap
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
    pose_stack: PoseStack, block_local_atoms: tuple[tuple[int, torch.Tensor], ...]
) -> torch.Tensor:
    """Return per-pose absolute atom indices for block-local atom selections."""
    dev, offs = pose_stack.device, pose_stack.block_coord_offset64
    return torch.cat(
        [offs[:, b, None] + a.to(device=dev)[None, :] for b, a in block_local_atoms],
        dim=1,
    )


def _receptor_blocks(pose_stack, ligand_block):
    valid = torch.nonzero(pose_stack.block_type_ind64[0] >= 0).flatten().tolist()
    return [b for b in valid if b != ligand_block]


def _receptor_only_pose_stack(pose_stack: PoseStack, ligand_block: int) -> PoseStack:
    """Delete one disconnected ligand block while preserving receptor topology."""
    if _ligand_is_connected(pose_stack, ligand_block):
        raise ValueError("the finalized ligand must be disconnected from the receptor")
    return select_blocks(pose_stack, _receptor_blocks(pose_stack, ligand_block))


def _with_coordinate_constraints(pose_stack: PoseStack) -> PoseStack:
    """Constrain every ligand atom to its current coordinate with sigma 1 A."""
    (n_poses, n_atoms), dev = pose_stack.coords.shape[:2], pose_stack.device
    pose = torch.arange(n_poses, device=dev)[:, None].expand(-1, n_atoms)
    atom = torch.arange(n_atoms, device=dev)[None, :].expand(n_poses, -1)
    catoms = torch.stack((pose, torch.zeros_like(atom), atom), dim=2).reshape(-1, 1, 3)
    params = torch.zeros((n_poses * n_atoms, 5), dtype=torch.float32, device=dev)
    params[:, 1:4], params[:, 4] = pose_stack.coords.reshape(-1, 3), 1.0
    cs = ConstraintSet.create_empty(device=dev, n_poses=n_poses).add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate, catoms.to(torch.int32), params
    )
    return attr.evolve(pose_stack, constraint_set=cs)


def count_non_proton_ligand_chis(pose_stack: PoseStack, ligand_block: int) -> int:
    """Count named ligand chis whose outer atoms are not polar hydrogens."""
    pbt = pose_stack.packed_block_types
    bt_idx = int(pose_stack.block_type_ind64[0, ligand_block])
    bt = pbt.active_block_types[bt_idx]
    is_h = pbt.host_data.atom_is_hydrogen[bt_idx].astype(bool)
    nchi = 0
    for torsion_index in range(bt.n_torsions):
        atoms = bt.ordered_torsions[torsion_index, :, 0]
        if (atoms < 0).any():
            raise ValueError("ligand chi atoms must be local to the ligand block")
        nchi += not (bool(is_h[int(atoms[0])]) or bool(is_h[int(atoms[3])]))
    return int(nchi)


def _restore_fixed_atoms(pose, coord_mask, reference_coords):
    coords = torch.where(coord_mask.unsqueeze(-1), pose.coords, reference_coords)
    return attr.evolve(pose, coords=coords)


def _refine_cartesian(
    promoted, exact_sfxn, param_db, coord_mask, protocol, pack_blocks
):
    return _refine_packed(promoted, exact_sfxn, coord_mask, protocol, pack_blocks)


def _refine_packed(
    promoted, exact_sfxn, coord_mask, protocol, pack_blocks, *, ligand_block=None
):
    """Run FastRelax ramp_repack_min with atoms outside ``coord_mask`` fixed."""
    if ligand_block is None:
        minimizer = CartesianRelaxMinimizer(
            CartesianMoveMap(coord_mask=coord_mask), max_iter=protocol.max_iter
        )
    else:
        minimizer = KinematicMinimizer(
            kin_dtype=promoted.coords.dtype, movable_blocks=coord_mask
        )

    class PreserveFixedAtoms:
        release_retained_state = staticmethod(minimizer.release_retained_state)

        def __call__(self, pose, sfxn, *, verbose=False, rtol=None):
            pose = _restore_fixed_atoms(pose, coord_mask, promoted.coords)
            if ligand_block is None:
                return minimizer(pose, sfxn, verbose=verbose, rtol=rtol)
            ff, mm = per_pose_fold_forest_and_move_map(pose, ligand_block, pack_blocks)
            opts = {"max_iter": protocol.max_iter}
            if rtol is not None:
                opts["rtol"] = rtol
            out = minimizer(pose, sfxn, ff, mm, optimizer_kwargs=opts, verbose=verbose)
            return _restore_fixed_atoms(out, coord_mask, pose.coords)

    ops = refine_task_operations(promoted, exact_sfxn, pack_blocks, protocol.repack)
    refined = fast_relax(
        promoted,
        exact_sfxn,
        minimizer=PreserveFixedAtoms(),
        num_repeats=protocol.cycles,
        schedule=list(protocol.steps),
        task_operations=ops or None,
    )
    return refined, _score_pose_stack(refined, exact_sfxn)


def refine_task_operations(pose_stack, sfxn, pack_blocks, repack):
    """Packer task operations for the refinement stage."""
    if pack_blocks is None:
        return []
    ops = [default_relax_task_operation(pose_stack, sfxn)] if repack else []

    def restrict_blocks(task):
        dev = pose_stack.device
        shape = (pose_stack.n_poses, pose_stack.max_n_blocks)
        mask = torch.zeros(shape, dtype=torch.bool, device=dev)
        if len(pack_blocks):
            mask[:, torch.as_tensor(list(pack_blocks), device=dev)] = True
        task.restrict_to_repacking()
        task.disable_packing_by_block_mask(~mask)

    return [*ops, restrict_blocks]


def _refine_torsion(
    promoted, exact_sfxn, param_db, ligand_block, coord_mask, protocol, sidechain_blocks
):
    """Torsion refinement, optionally packing sidechains at each ramp step."""
    if protocol.repack:
        args = (promoted, exact_sfxn, coord_mask, protocol, sidechain_blocks)
        return _refine_packed(*args, ligand_block=ligand_block)
    ref_coords, cartesian = promoted.coords, CartesianMinimizer()
    cart_kw = {"max_iter": 50, "rtol": 1e-4}
    torsion_mins: dict[int, KinematicMinimizer] = {}

    promoted = cartesian(promoted, exact_sfxn, coord_mask, optimizer_kwargs=cart_kw)
    ff, mm = per_pose_fold_forest_and_move_map(promoted, ligand_block, sidechain_blocks)

    def torsion_step(pose, step_sfxn, tol, max_iter):
        if (m := torsion_mins.get(id(step_sfxn))) is None:
            m = torsion_mins[id(step_sfxn)] = KinematicMinimizer(
                kin_dtype=pose.coords.dtype, movable_blocks=coord_mask
            )
        opts = {"max_iter": max_iter, "rtol": tol}
        return m(pose, step_sfxn, ff, mm, optimizer_kwargs=opts)

    promoted, _ = _soft_hard_refine(
        promoted,
        torsion_step,
        param_db=param_db,
        device=promoted.device,
        exact_sfxn=exact_sfxn,
        schedule=protocol.ramp(),
        cycles=protocol.cycles,
    )
    refined = cartesian(promoted, exact_sfxn, coord_mask, optimizer_kwargs=cart_kw)
    refined = _restore_fixed_atoms(refined, coord_mask, ref_coords)
    return refined, _score_pose_stack(refined, exact_sfxn)


def _free_state_energies(
    refined, reference, exact_sfxn, param_db, ligand_block, block_local_atoms
):
    """Energies of the relaxed free ligand and of the (flex-relaxed) receptor."""
    csfxn = _exact_score_function(refined.device, param_db)
    csfxn.set_weight(ScoreType.constraint, 1.0)
    lig_pose = _with_coordinate_constraints(
        _free_ligand_pose_stack(refined, ligand_block)
    )
    lig_min = run_cart_min(lig_pose, csfxn, optimizer_kwargs={"max_iter": 30})
    free_lig = _score_pose_stack(lig_min, exact_sfxn)

    rec = _receptor_only_pose_stack(reference, ligand_block)
    if block_local_atoms:
        rb = {s: i for i, s in enumerate(_receptor_blocks(reference, ligand_block))}
        mask = torch.zeros(rec.coords.shape[:2], dtype=torch.bool, device=rec.device)
        sel = tuple((rb[b], atoms) for b, atoms in block_local_atoms)
        mask.scatter_(1, _mapped_atom_indices(rec, sel), True)
        rec = run_cart_min(
            rec, exact_sfxn, coord_mask=mask, optimizer_kwargs={"max_iter": 50}
        )
    return free_lig, _score_pose_stack(rec, exact_sfxn)[0]


def finalize_ga_docking(
    reference_pose_stack: PoseStack,
    backend: ScoringBackend,
    ga_result: GAResult,
    *,
    refine: RefineProtocol | None = None,
    top_k: int | None = None,
    top_pose_metric: str = "score",
) -> DockingFinalization:
    """Refine the top candidates and rank them by dG or exact complex score."""
    if reference_pose_stack.n_poses != 1:
        raise ValueError("finalization requires one reference pose")
    if top_pose_metric not in ("dG", "score"):
        raise ValueError('top_pose_metric must be "dG" or "score"')
    npool = ga_result.ranked_energies.shape[1]
    if top_k is not None and top_k > npool:
        raise ValueError(f"top_k ({top_k}) cannot exceed GA pool size ({npool})")
    if refine is None:
        refine = FLEX_REFINE if backend.sidechain_blocks else RIGID_REFINE
    top_k = min(refine.top_k, npool) if top_k is None else top_k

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
    lig, b_sc = backend.ligand_block, tuple(backend.sidechain_blocks)
    sc_blocks = b_sc if refine.sidechains == "backend" else tuple(refine.sidechains)
    local_atoms = (
        _sidechain_block_atoms(layout)
        if sc_blocks == b_sc
        else _refinement_sidechain_atoms(reference_pose_stack, lig, sc_blocks)
    )
    if refine.redetect_metal:
        try:
            promoted = redetect_metal_coordination(promoted)
        except Exception as error:
            logger.warning("metal coordination not redetected: %s", error)
    exact_sfxn = _exact_score_function(promoted.device, backend.param_db)
    pre_refine = _score_pose_stack(promoted, exact_sfxn)
    coord_mask = _ligand_atom_mask(promoted, lig)
    if local_atoms:
        coord_mask.scatter_(1, _mapped_atom_indices(promoted, local_atoms), True)
    args = (coord_mask, refine, sc_blocks)
    if refine.space == "cartesian":
        refined, c_e = _refine_cartesian(promoted, exact_sfxn, backend.param_db, *args)
    else:
        refined, c_e = _refine_torsion(
            promoted, exact_sfxn, backend.param_db, lig, *args
        )
    fl_e, fr_e = _free_state_energies(
        refined, reference_pose_stack, exact_sfxn, backend.param_db, lig, local_atoms
    )
    fr_es = fr_e.expand_as(c_e)
    nchi_val = count_non_proton_ligand_chis(reference_pose_stack, lig)
    nchi = torch.full(c_e.shape, nchi_val, dtype=torch.int64, device=promoted.device)
    TdS, dH = 0.4 * nchi.to(c_e.dtype), c_e - fl_e - fr_es
    dG = dH + TdS

    n_poses = promoted.n_poses
    key = dG if top_pose_metric == "dG" else c_e
    order = torch.argsort(key.reshape(1, n_poses), dim=1)
    vals = (pre_refine, c_e, fl_e, fr_es, nchi, dH, TdS, dG)
    return DockingFinalization(
        _reordered_poses(refined, order.reshape(-1)),
        genes.gather(1, order[:, :, None].expand(-1, -1, genes.shape[2])),
        *[v.reshape(1, n_poses).gather(1, order) for v in vals],
    )


__all__ = ["DockingFinalization", "count_non_proton_ligand_chis", "finalize_ga_docking"]
