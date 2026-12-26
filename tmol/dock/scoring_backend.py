"""Pluggable scoring and local-minimization backends for docking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import copy
from dataclasses import dataclass, replace
from typing import Iterator, Optional, Sequence

import attrs
import torch

from tmol.database import ParameterDatabase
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
    _block_kinforest_nodes,
    _forest_id_to_node,
    _inverse_dofs_from_forest,
    _ligand_kinforest_nodes,
    _scatter_kin_coords,
    _sidechain_coordinate_indices,
    build_ligand_docking_dofs,
    merge_ligand_variant_dofs,
    per_pose_fold_forest_and_move_map,
    repeat_docking_dofs,
    select_docking_dofs,
)
from tmol.kinematics._kinematics import KinForest, MinimizerMap, NodeType
from tmol.kinematics.compiled._compiled_ops import (
    _forward_with_ht_batched_op,
    _forward_with_ht_op,
    _kin_deriv_batched_op,
    _kin_deriv_op,
)
from tmol.kinematics import PoseStackKinematicsModule
from tmol.optimization._minimizers import _build_kinforest_network, _run_min
from tmol_core.cache import MoveMapSignature, PoseTopologySignature, arrays_equal
from tmol_core.pose.pose_stack import PoseStack
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.pose import repeat_pose_stack
from tmol.score import beta2016_score_function
from tmol.score.gridscore import GridScorer, GridSet, build_grid
from tmol.score.gridscore._common import (
    PackedVariantTables,
    _SharedReceptorTerms,
    pack_variant_tables,
    variant_rows,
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
from tmol.score import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.score.gridscore._movable import (
    movable_block_mapping,
    movable_atoms,
    movable_pose_stack,
    resolve_ligand_block,
    sidechain_context_blocks,
    validated_sidechain_blocks,
)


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


def _build_gene_index(
    pose_stack: PoseStack,
    docking_dofs: LigandDockingDOFs,
    forest: KinForest,
    dof_mask: torch.Tensor,
    dtype: torch.dtype,
    ligand_nodes: Optional[torch.Tensor] = None,
    variants: Optional[LigandVariantDOFs] = None,
) -> GeneIndex:
    if variants is None:
        return GeneIndex.build(
            pose_stack, docking_dofs, forest, dof_mask, dtype, ligand_nodes
        )
    return GeneIndex.build_union(
        pose_stack, variants, forest, dof_mask, dtype, ligand_nodes
    )


def _genes_from_kinforest_dofs(
    pose_stack: PoseStack,
    docking_dofs: LigandDockingDOFs,
    kf_network,
    variants: Optional[LigandVariantDOFs] = None,
) -> torch.Tensor:
    """Map final optimizer DOFs to six jump DOFs plus logical torsions."""
    raw_dofs = kf_network.full_dofs.detach().clone()
    raw_dofs.reshape(-1)[kf_network._dof_flat_idx] = kf_network.masked_dofs.detach()
    index = _build_gene_index(
        pose_stack,
        docking_dofs,
        kf_network.kin_module.kmd.forest,
        kf_network.dof_mask,
        raw_dofs.dtype,
        variants=variants,
    )
    return index.genes_from_raw_dofs(raw_dofs).to(dtype=pose_stack.coords.dtype)


@attrs.frozen
class _DockingSite:
    """Resolved ligand, flexible sidechains, and reachable metals of one complex."""

    pose_stack: PoseStack
    ligand_block: int
    sidechain_blocks: tuple[int, ...]
    metal_blocks: tuple[int, ...]
    complete_block_types: object


def _docking_site(
    reference_pose_stack: PoseStack,
    ligand,
    param_db: ParameterDatabase,
    *,
    flexible_residues: Sequence[int] | None,
    metal_context: bool,
    voxel_spacing: float,
    bbox_padding: float,
) -> _DockingSite:
    """Resolve what a backend docks, the same way for every backend."""
    if reference_pose_stack.n_poses != 1:
        raise ValueError("a docking backend is built from one reference pose")
    ligand_block = resolve_ligand_block(reference_pose_stack, ligand)
    reference_pose_stack = released_ligand(reference_pose_stack, ligand_block)
    sidechain_blocks = validated_sidechain_blocks(
        reference_pose_stack,
        ligand_block,
        () if flexible_residues is None else flexible_residues,
    )
    metal_blocks = (
        reachable_metal_blocks(
            reference_pose_stack,
            ligand_block,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
        )
        if metal_context
        else ()
    )
    complete_block_types = None
    if metal_blocks:
        from tmol.io.details._canonical_details import _with_donor_patches

        pbt = reference_pose_stack.packed_block_types
        complete = _with_donor_patches(
            pbt,
            ligand_donor_patches(reference_pose_stack, ligand_block, param_db.chemical),
        )
        if complete is not pbt:
            reference_pose_stack = attrs.evolve(
                reference_pose_stack, packed_block_types=complete
            )
            complete_block_types = complete
    return _DockingSite(
        pose_stack=reference_pose_stack,
        ligand_block=ligand_block,
        sidechain_blocks=tuple(sidechain_blocks),
        metal_blocks=tuple(metal_blocks),
        complete_block_types=complete_block_types,
    )


def _on_complete_block_types(backend, pose_stack: PoseStack) -> PoseStack:
    """Rebind ``pose_stack`` onto the pre-enumerated bound-form block types."""
    if backend.complete_block_types is None:
        return pose_stack
    complete = backend._complete_on.get(pose_stack.device)
    if complete is None:
        complete = backend.complete_block_types.to(pose_stack.device)
        backend._complete_on[pose_stack.device] = complete
    return attrs.evolve(pose_stack, packed_block_types=complete)


@contextmanager
def _scoped_rep_scale(backend, scale: float) -> Iterator[None]:
    previous = backend._rep_scale
    backend._rep_scale = float(scale)
    backend._apply_rep_scale()
    try:
        yield
    finally:
        backend._rep_scale = previous
        backend._apply_rep_scale()


class ScoringBackend(ABC):
    """Scoring and local-minimization contract used by the docking loop."""

    ligand_block: int
    sidechain_blocks: tuple[int, ...] = ()
    metal_blocks: tuple[int, ...] = ()
    param_db: Optional[ParameterDatabase] = None

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "ScoringBackend", tuple[int, ...]]:
        """Return ``(search_pose, search_backend, sidechain_blocks)`` for the GA."""
        return pose_stack, self, tuple(self.sidechain_blocks)

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block (the GA packing ramp)."""
        yield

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
    """Full continuous beta2016 scoring and kinematic minimization on the whole complex."""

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
        self.ligand_block = ligand_block
        self.param_db = param_db
        self.sidechain_blocks = tuple(int(b) for b in sidechain_blocks)
        self.metal_blocks = tuple(int(b) for b in metal_blocks)
        self.complete_block_types = complete_block_types
        self._complete_on: dict = {}
        self.kin_dtype = kin_dtype
        self.value_only_line_search = value_only_line_search
        self._score_functions: dict[torch.device, ScoreFunction] = {}
        self._base_weights: dict = {}
        self._rep_scale = 1.0
        self._metal_weight: Optional[float] = None
        self.ligand_variant_dofs: Optional[LigandVariantDOFs] = None
        self._single_variant_dofs: dict = {}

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
        site = _docking_site(
            reference_pose_stack,
            ligand,
            param_db,
            flexible_residues=flexible_residues,
            metal_context=metal_context,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
        )
        return cls(
            site.ligand_block,
            param_db=param_db,
            sidechain_blocks=site.sidechain_blocks,
            metal_blocks=site.metal_blocks,
            complete_block_types=site.complete_block_types,
            kin_dtype=kin_dtype,
            value_only_line_search=value_only_line_search,
        )

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "ExactBackend", tuple[int, ...]]:
        """The whole complex, on the block types every bound form needs."""
        return _on_complete_block_types(self, pose_stack), self, self.sidechain_blocks

    def _score_function(self, device: torch.device) -> ScoreFunction:
        device = torch.device(device)
        sfxn = self._score_functions.get(device)
        if sfxn is None:
            param_db = self.param_db or ParameterDatabase.get_default()
            beta = beta2016_score_function(device=device, param_db=param_db)
            sfxn = ScoreFunction(param_db, device=device)
            for score_type in beta.all_score_types():
                if weight := float(beta.get_weight(score_type)):
                    sfxn.set_weight(score_type, weight)
            self._base_weights = {
                st: float(beta.get_weight(st))
                for st in (ScoreType.fa_ljrep, ScoreType.metal_coordination)
            }
            self._score_functions[device] = sfxn
            self._apply_weights(sfxn)
        return sfxn

    def _apply_weights(self, sfxn: ScoreFunction) -> None:
        sfxn.set_weight(
            ScoreType.fa_ljrep, self._base_weights[ScoreType.fa_ljrep] * self._rep_scale
        )
        sfxn.set_weight(
            ScoreType.metal_coordination,
            (
                self._base_weights[ScoreType.metal_coordination]
                if self._metal_weight is None
                else self._metal_weight
            ),
        )

    def _apply_rep_scale(self) -> None:
        for sfxn in self._score_functions.values():
            self._apply_weights(sfxn)

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block."""
        with _scoped_rep_scale(self, scale):
            yield

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Score the ligand's metal bonds at ``weight``."""
        self._metal_weight = float(weight)
        self._apply_rep_scale()

    def set_ligand_variants(
        self, variants: "LigandVariantDOFs", pose_stack: PoseStack
    ) -> None:
        """Record the ligand forms this search can reach."""
        self.ligand_variant_dofs = variants

    def _minimized_variants(
        self, pose_stack: PoseStack, docking_dofs: LigandDockingDOFs
    ) -> Optional[LigandVariantDOFs]:
        if self.ligand_variant_dofs is None:
            return None
        present = set(
            pose_stack.block_type_ind64[:, docking_dofs.ligand_block].tolist()
        )
        if len(present) == 1:
            return None
        unknown = sorted(present - set(self.ligand_variant_dofs.dofs))
        if unknown:
            raise ValueError(f"ligand block types {unknown} have no docking DOFs")
        return self.ligand_variant_dofs

    def score(self, pose_stack: PoseStack) -> torch.Tensor:
        """Score a PoseStack with the weighted continuous beta2016 function."""
        scorer = self._score_function(
            pose_stack.device
        ).render_whole_pose_scoring_module(pose_stack)
        with torch.no_grad():
            energies = scorer(pose_stack.coords)
        if energies.shape != (pose_stack.n_poses,):
            raise RuntimeError(
                "continuous whole-pose scorer returned shape "
                f"{tuple(energies.shape)}; expected {(pose_stack.n_poses,)}"
            )
        return energies

    def minimize(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        *,
        maxiter: Optional[int] = None,
        initial_raw_dofs: Optional[torch.Tensor] = None,
    ) -> MinimizationResult:
        """Run docking-DOF minimization and return optimizer-authored genes."""
        kin_dtype = self.kin_dtype or pose_stack.coords.dtype
        variants = self._minimized_variants(pose_stack, docking_dofs)
        fold_forest, move_map = (
            (docking_dofs.fold_forest, docking_dofs.move_map)
            if variants is None
            else per_pose_fold_forest_and_move_map(
                pose_stack,
                docking_dofs.ligand_block,
                sidechain_blocks=docking_dofs.sidechain_blocks,
            )
        )
        kf_network = _build_kinforest_network(
            pose_stack,
            self._score_function(pose_stack.device),
            fold_forest,
            move_map,
            kin_dtype=kin_dtype,
        )
        if initial_raw_dofs is not None:
            base_dofs = kf_network._kinematic_scoring.base_dofs
            if initial_raw_dofs.shape != base_dofs.shape:
                raise ValueError(
                    "initial raw DOF shape does not match the minimizer: "
                    f"{tuple(initial_raw_dofs.shape)} != {tuple(base_dofs.shape)}"
                )
            initial = initial_raw_dofs.to(dtype=kin_dtype).detach()
            with torch.no_grad():
                base_dofs.copy_(initial)
                kf_network.masked_dofs.copy_(initial[kf_network.dof_mask])
        optimizer_kwargs = {"value_only_line_search": self.value_only_line_search}
        if maxiter is not None:
            optimizer_kwargs["max_iter"] = maxiter
        minimized = _run_min(kf_network, optimizer_kwargs=optimizer_kwargs)
        minimized.coords = minimized.coords.detach()
        genes = _genes_from_kinforest_dofs(
            pose_stack, docking_dofs, kf_network, variants=variants
        ).detach()
        return MinimizationResult(
            pose_stack=minimized,
            genes=genes,
            masked_dofs=kf_network.masked_dofs.detach().clone(),
        )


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
        self.backend, self.pose_stack = backend, pose_stack
        self.docking_dofs, self.kin_dtype, self.variants = (
            docking_dofs,
            kin_dtype,
            variants,
        )
        kin_module = PoseStackKinematicsModule(pose_stack, docking_dofs.fold_forest)
        self.forest = kin_module.kmd.forest
        self.dof_mask = MinimizerMap(
            pose_stack, kin_module.kmd, docking_dofs.move_map
        ).dof_mask
        id_to_node = _forest_id_to_node(pose_stack, self.forest.id)
        self.ligand_nodes = _ligand_kinforest_nodes(
            pose_stack,
            docking_dofs.ligand_block,
            pose_stack.block_type(0, docking_dofs.ligand_block).n_atoms,
            self.forest.id,
            backend.ligand_local_atom_map(pose_stack),
            id_to_node=id_to_node,
        )
        self.nodes_f, self.scans_f, self.gens_f = (
            kin_module.nodes_f,
            kin_module.scans_f,
            kin_module.gens_f,
        )
        self.nodes_b, self.scans_b, self.gens_b = (
            kin_module.nodes_b,
            kin_module.scans_b,
            kin_module.gens_b,
        )
        self.kintree = kin_module.kinforest

        self.dof_flat_idx, self.dof_pad_width = self._freed_dofs(pose_stack)
        self.full_dofs = torch.empty(
            (self.forest.id.shape[0], 9), dtype=kin_dtype, device=pose_stack.device
        )
        self.reset_inputs(pose_stack, initial_raw_dofs)

        self.ligand_atom_indices = backend._ligand_atom_indices(
            pose_stack, docking_dofs.ligand_block
        )
        self.sidechain_nodes, self.sidechain_atom_indices = (
            _sidechain_coordinate_indices(
                pose_stack, docking_dofs, self.forest, id_to_node=id_to_node
            )
        )
        if backend.sidechain_blocks or backend.metal_blocks:
            self.movable_nodes = torch.cat(
                [
                    (
                        self.ligand_nodes
                        if block == docking_dofs.ligand_block
                        else _block_kinforest_nodes(
                            pose_stack,
                            block,
                            pose_stack.block_type(0, block).n_atoms,
                            self.forest.id,
                            id_to_node=id_to_node,
                        )
                    )
                    for block in range(pose_stack.max_n_blocks)
                ],
                dim=1,
            )
        else:
            self.movable_nodes = self.ligand_nodes
        self.movable_present = self.movable_nodes >= 0
        self.movable_all_present = bool(self.movable_present.all())
        self.ligand_all_present = (
            self.movable_all_present
            if self.movable_nodes is self.ligand_nodes
            else bool((self.ligand_nodes >= 0).all())
        )
        self._gene_index: Optional[GeneIndex] = None
        self.movable_present_flat = (
            self.movable_present.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        )
        self.movable_present_nodes = self.movable_nodes.reshape(-1)[
            self.movable_present_flat
        ]

        if self.dof_pad_width is None:
            pose_for_node = torch.div(
                self.forest.id, pose_stack.max_n_pose_atoms, rounding_mode="floor"
            )
            pose_for_dof = pose_for_node[:, None].expand_as(self.full_dofs).reshape(-1)
            self.segment_ids = pose_for_dof[self.dof_flat_idx].to(torch.int64)
        else:
            self.segment_ids = torch.arange(
                pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
            ).repeat_interleave(self.dof_pad_width)
        if bool(torch.any(self.segment_ids < 0)):
            raise ValueError("root node DOFs cannot be minimized")

        self._movable_nodes_clamped = self.movable_nodes.clamp(min=0)
        self._movable_nodes_flat = self.movable_nodes.reshape(-1)
        num_nodes = int(self.full_dofs.shape[0])
        self._movable_contiguous_1_to_n = (
            self.movable_all_present
            and int(self.movable_nodes.numel()) == num_nodes - 1
            and bool(
                torch.equal(
                    self._movable_nodes_flat,
                    torch.arange(
                        1,
                        num_nodes,
                        dtype=self.movable_nodes.dtype,
                        device=self.movable_nodes.device,
                    ),
                )
            )
        )
        self._coord_grad_buf: Optional[torch.Tensor] = (
            torch.zeros((num_nodes, 3), dtype=self.kin_dtype, device=pose_stack.device)
            if self._movable_contiguous_1_to_n
            else None
        )
        self._batched_kin = self._build_batched_kin_template(pose_stack)

    def _build_batched_kin_template(self, pose_stack: PoseStack):
        """Extract verified single-pose scan templates for warp-per-pose CUDA kinematics."""
        n_poses, num_nodes = int(pose_stack.n_poses), int(self.full_dofs.shape[0])
        if (
            pose_stack.device.type != "cuda"
            or n_poses < 2
            or num_nodes <= 1
            or (num_nodes - 1) % n_poses != 0
        ):
            return None
        atoms_per_pose = (num_nodes - 1) // n_poses
        max_atoms = 128 if self.kin_dtype == torch.float32 else 64
        if (
            atoms_per_pose <= 0
            or atoms_per_pose > max_atoms
            or int(self.kintree[0, 1].item()) != int(NodeType.root)
        ):
            return None
        fwd = self._extract_uniform_scan_template(
            self.nodes_f, self.scans_f, self.gens_f, n_poses, atoms_per_pose, False
        )
        bwd = (
            None
            if fwd is None
            else self._extract_uniform_scan_template(
                self.nodes_b, self.scans_b, self.gens_b, n_poses, atoms_per_pose, True
            )
        )
        return None if bwd is None else (n_poses, atoms_per_pose, *fwd, *bwd)

    @staticmethod
    def _extract_uniform_scan_template(
        nodes: torch.Tensor,
        scans: torch.Tensor,
        gens: torch.Tensor,
        n_poses: int,
        atoms_per_pose: int,
        is_backward: bool,
    ):
        gens_cpu = gens.to(device="cpu", dtype=torch.int32)
        pose_idx = torch.arange(n_poses, dtype=nodes.dtype, device=nodes.device)
        pose_for_row = (n_poses - 1) - pose_idx if is_backward else pose_idx
        node_parts, scan_parts, gen_rows = [], [], [[0, 0]]
        cum_nn = cum_sc = 0
        shift0 = (n_poses - 1) * atoms_per_pose if is_backward else 0
        for g in range(int(gens_cpu.shape[0]) - 1):
            ns, ss = int(gens_cpu[g, 0]), int(gens_cpu[g, 1])
            ne, se = int(gens_cpu[g + 1, 0]), int(gens_cpu[g + 1, 1])
            nn, nsc = ne - ns, se - ss
            if nn == 0 and nsc == 0:
                continue
            if nn <= 0 or nsc <= 0 or nn % n_poses or nsc % n_poses:
                return None
            per_nn, per_sc = nn // n_poses, nsc // n_poses
            gn, gs = nodes[ns:ne].reshape(n_poses, per_nn), scans[ss:se].reshape(
                n_poses, per_sc
            )
            s0 = gs[0]
            if int(s0[0].item()) != 0 or not torch.equal(
                gs, s0[None] + (pose_idx * per_nn)[:, None]
            ):
                return None
            n0_local = torch.where(gn[0] == 0, gn[0], gn[0] - shift0)
            if bool((n0_local < 0).any()) or bool((n0_local > atoms_per_pose).any()):
                return None
            expected_gn = torch.where(
                n0_local[None] == 0,
                n0_local[None],
                n0_local[None] + (pose_for_row * atoms_per_pose)[:, None],
            )
            if not torch.equal(gn, expected_gn):
                return None
            node_parts.append(n0_local)
            scan_parts.append(s0)
            cum_nn, cum_sc = cum_nn + per_nn, cum_sc + per_sc
            gen_rows.append([cum_nn, cum_sc])
        if not (0 < len(gen_rows) - 1 <= 32):
            return None
        return (
            torch.cat(node_parts).to(dtype=torch.int32).contiguous(),
            torch.cat(scan_parts).to(dtype=torch.int32).contiguous(),
            torch.tensor(gen_rows, dtype=torch.int32, device="cpu"),
        )

    def _freed_dofs(self, pose_stack: PoseStack):
        """Flat freed-DOF indices, padded to equal per-pose width for variant mixes."""
        n_cols = self.dof_mask.shape[1]
        flat = self.dof_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        pose_of = (
            torch.div(
                self.forest.id, pose_stack.max_n_pose_atoms, rounding_mode="floor"
            )
            .to(torch.int64)
            .repeat_interleave(n_cols)[flat]
        )
        counts = torch.bincount(pose_of.clamp(min=0), minlength=pose_stack.n_poses)[
            : pose_stack.n_poses
        ]
        if pose_stack.n_poses < 2 or bool((counts == counts[0]).all()):
            return flat, None
        bond = torch.nonzero(self.forest.doftype != int(NodeType.jump))
        if bond.numel() == 0:
            raise ValueError("no bond node to park a padded DOF on")
        dead, width = int(bond[0]) * n_cols + n_cols - 1, int(counts.max())
        runs = [flat[pose_of == p] for p in range(pose_stack.n_poses)]
        padded = [
            (
                r
                if r.numel() == width
                else torch.cat((r, r.new_full((width - r.numel(),), dead)))
            )
            for r in runs
        ]
        return torch.cat(padded), width

    def _set_masked_dofs(self, masked_dofs: torch.Tensor) -> None:
        if masked_dofs.shape != self.initial_masked_dofs.shape:
            raise ValueError(
                f"masked DOFs have shape {tuple(masked_dofs.shape)}; "
                f"expected {tuple(self.initial_masked_dofs.shape)}"
            )
        self.full_dofs.reshape(-1).index_copy_(
            0, self.dof_flat_idx, masked_dofs.detach()
        )

    def _forward_kinematics(
        self, masked_dofs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._set_masked_dofs(masked_dofs)
        if self._batched_kin is not None:
            n_poses, atoms_per_pose, nf0, sf0, gf0, _, _, _ = self._batched_kin
            return _forward_with_ht_batched_op(
                self.full_dofs, nf0, sf0, gf0, self.kintree, n_poses, atoms_per_pose
            )
        return _forward_with_ht_op(
            self.full_dofs, self.nodes_f, self.scans_f, self.gens_f, self.kintree
        )

    def energy_and_gradient(
        self, masked_dofs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            kin_coords, hts = self._forward_kinematics(masked_dofs)
            if self._movable_contiguous_1_to_n:
                movable_coords = kin_coords[1:].view(*self.movable_nodes.shape, 3)
            else:
                movable_coords = kin_coords[self._movable_nodes_clamped]
            energies, movable_gradients = (
                self.backend._score_ligand_coordinates_with_gradients(movable_coords)
            )
            if self._movable_contiguous_1_to_n:
                coordinate_gradients = self._coord_grad_buf
                coordinate_gradients[1:].copy_(movable_gradients.reshape(-1, 3))
            else:
                coordinate_gradients = torch.zeros_like(kin_coords)
                flat_grads = movable_gradients.reshape(-1, 3)
                if self.movable_all_present:
                    coordinate_gradients[self._movable_nodes_flat] = flat_grads
                else:
                    coordinate_gradients[self.movable_present_nodes] = flat_grads[
                        self.movable_present_flat
                    ]
            if self._batched_kin is not None:
                n_poses, atoms_per_pose, _, _, _, nb0, sb0, gb0 = self._batched_kin
                dof_gradients = _kin_deriv_batched_op(
                    coordinate_gradients,
                    hts,
                    self.full_dofs,
                    nb0,
                    sb0,
                    gb0,
                    self.kintree,
                    n_poses,
                    atoms_per_pose,
                )
            else:
                dof_gradients = _kin_deriv_op(
                    coordinate_gradients,
                    hts,
                    self.full_dofs,
                    self.nodes_b,
                    self.scans_b,
                    self.gens_b,
                    self.kintree,
                )
            return energies, dof_gradients.reshape(-1)[self.dof_flat_idx]

    def reset_inputs(
        self,
        pose_stack: PoseStack,
        initial_raw_dofs: Optional[torch.Tensor],
    ) -> None:
        """Rebind coordinates and starting DOFs on a cached objective."""
        self.pose_stack = pose_stack
        if initial_raw_dofs is not None:
            expected_shape = (self.forest.id.shape[0], 9)
            if initial_raw_dofs.shape != expected_shape:
                raise ValueError(
                    "initial raw DOF shape does not match the minimizer: "
                    f"{tuple(initial_raw_dofs.shape)} != {expected_shape}"
                )
            src = initial_raw_dofs.detach().to(dtype=self.kin_dtype)
            self.full_dofs.copy_(src)
        else:
            self.full_dofs.copy_(
                _inverse_dofs_from_forest(
                    pose_stack, self.forest, self.kin_dtype
                ).detach()
            )
        self.initial_masked_dofs = self.full_dofs.reshape(-1)[self.dof_flat_idx].clone()

    def final_result(self, masked_dofs: torch.Tensor) -> MinimizationResult:
        """Build output coordinates and gene directly from final raw DOFs."""
        with torch.no_grad():
            kin_coords = self._forward_kinematics(masked_dofs)[0]
            full_coords = _scatter_kin_coords(
                self.pose_stack.coords.detach(),
                kin_coords,
                self.ligand_nodes,
                self.ligand_atom_indices,
                all_ligand_present=self.ligand_all_present,
                sidechain_nodes=self.sidechain_nodes,
                sidechain_atom_indices=self.sidechain_atom_indices,
            )
            if self._gene_index is None:
                self._gene_index = _build_gene_index(
                    self.pose_stack,
                    self.docking_dofs,
                    self.forest,
                    self.dof_mask,
                    self.full_dofs.dtype,
                    self.ligand_nodes,
                    self.variants,
                )
            genes = (
                self._gene_index.genes_from_raw_dofs(self.full_dofs)
                .to(dtype=self.pose_stack.coords.dtype)
                .detach()
            )
        return MinimizationResult(
            pose_stack=attrs.evolve(self.pose_stack, coords=full_coords),
            genes=genes,
            masked_dofs=masked_dofs.detach().clone(),
        )


def variant_docking_dofs(
    backend, pose: PoseStack, ligand_block: int, sidechain_blocks, n_poses: int
) -> LigandDockingDOFs:
    """DOFs of ``pose``'s ligand block type for ``n_poses`` poses, cached per block type."""
    index = int(pose.block_type_ind64[0, ligand_block])
    key = (index, tuple(sidechain_blocks), ligand_block)
    if key not in backend._single_variant_dofs:
        backend._single_variant_dofs[key] = build_ligand_docking_dofs(
            pose, ligand_block, sidechain_blocks=tuple(sidechain_blocks)
        )
    return repeat_docking_dofs(backend._single_variant_dofs[key], n_poses)


def _candidate_variants(
    backend, candidates: PoseStack, ligand_block: int, sidechain_blocks
) -> Optional[LigandVariantDOFs]:
    """Union DOFs resolved against the line-search batch stack."""
    if backend.ligand_variant_dofs is None:
        return None
    block_types = candidates.block_type_ind64[:, ligand_block]
    sidechain_blocks = tuple(sidechain_blocks)
    dofs = {}
    for index in sorted(set(block_types.tolist())):
        key = (candidates.n_poses, index, sidechain_blocks, ligand_block)
        if key not in backend._candidate_variant_cache:
            pose = int(torch.nonzero(block_types == index)[0])
            backend._candidate_variant_cache[key] = variant_docking_dofs(
                backend,
                candidates.split(pose),
                ligand_block,
                sidechain_blocks,
                candidates.n_poses,
            )
        dofs[index] = backend._candidate_variant_cache[key]
    return merge_ligand_variant_dofs(
        dofs, candidates.packed_block_types.active_block_types, candidates.device
    )


def _write_into(buffers: Optional[tuple], values: Optional[tuple]) -> Optional[tuple]:
    """Copy ``values`` into ``buffers`` in place when shapes/dtypes match, else return ``values``."""
    if (
        values is None
        or buffers is None
        or len(buffers) != len(values)
        or any(
            b.shape != v.shape or b.dtype != v.dtype for b, v in zip(buffers, values)
        )
    ):
        return values
    for b, v in zip(buffers, values):
        b.copy_(v)
    return buffers


def _kinematic_layout(objective: _LightweightGridObjective) -> tuple:
    return (
        objective.nodes_f,
        objective.scans_f,
        objective.gens_f,
        objective.nodes_b,
        objective.scans_b,
        objective.gens_b,
        objective.kintree,
        objective.dof_flat_idx,
        objective.segment_ids,
        objective.movable_nodes,
        objective.ligand_nodes,
    )


def _docking_dofs_sig(docking_dofs: LigandDockingDOFs, backend) -> tuple:
    return (
        docking_dofs,
        docking_dofs.fold_forest.edges.tobytes(),
        MoveMapSignature.from_move_map(docking_dofs.move_map, backend),
    )


def _tile_fixed_dofs(
    dest: torch.Tensor,
    fixed_dofs: torch.Tensor,
    n_poses: int,
    n_trials: int,
    pose_major: bool,
) -> None:
    dest[:1].copy_(fixed_dofs[:1])
    if pose_major:
        per_pose = fixed_dofs[1:].reshape(n_poses, -1, fixed_dofs.size(1))
        dest[1:].view(n_poses, n_trials, *per_pose.shape[1:]).copy_(per_pose[:, None])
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
        pose_objective: Optional[_LightweightGridObjective] = None,
    ) -> None:
        cuda = pose_stack.device.type == "cuda"
        n_trials, n_poses = (4 if cuda else 2), pose_stack.n_poses
        scorer = backend._scorer(pose_stack.device, kin_dtype)
        self.pose_major = backend._use_pose_major(pose_stack, scorer)
        rows = list(range(n_poses))
        candidate_rows = (
            [p for p in rows for _ in range(n_trials)]
            if self.pose_major
            else rows * n_trials
        )
        candidates = (
            repeat_pose_stack(pose_stack, n_trials)
            if n_poses == 1
            else pose_stack[candidate_rows]
        )
        candidate_variants = _candidate_variants(
            backend,
            candidates,
            docking_dofs.ligand_block,
            docking_dofs.sidechain_blocks,
        )
        candidate_dofs = (
            candidate_variants.reference
            if candidate_variants is not None
            else select_docking_dofs(docking_dofs, candidate_rows)
        )
        candidate_raw_dofs = None
        if pose_objective is not None:
            fixed_dofs = pose_objective.full_dofs
            candidate_raw_dofs = fixed_dofs.new_empty(
                (1 + n_trials * (fixed_dofs.shape[0] - 1), fixed_dofs.shape[1])
            )
            _tile_fixed_dofs(
                candidate_raw_dofs, fixed_dofs, n_poses, n_trials, self.pose_major
            )
        self.objective = _LightweightGridObjective(
            backend,
            candidates,
            candidate_dofs,
            kin_dtype,
            candidate_raw_dofs,
            variants=candidate_variants,
        )
        can_single_reset = (
            n_trials > 1
            and n_poses % scorer._type_table.size(0) == 0
            and all(
                data is None or n_poses % data._pose_tables()[0].size(0) == 0
                for data in (scorer.live_hbond, scorer.live_lk_ball)
            )
        )
        if not can_single_reset:
            self.reset_objective = None
        elif pose_objective is not None:
            self.reset_objective = pose_objective
        else:
            self.reset_objective = _LightweightGridObjective(
                backend,
                pose_stack,
                docking_dofs,
                kin_dtype,
                None,
                variants=backend.ligand_variant_dofs,
            )
        self.n_trials = n_trials
        pose_major, objective, reset_objective = (
            self.pose_major,
            self.objective,
            self.reset_objective,
        )
        shape = (n_poses, n_trials) if pose_major else (n_trials, n_poses)

        def evaluate(x):
            ordered = x if pose_major else x.transpose(0, 1)
            energy, gradient = objective.energy_and_gradient(ordered.reshape(-1))
            energy, gradient = energy.reshape(shape).to(x.dtype), gradient.reshape(
                *shape, -1
            )
            return (
                (energy, gradient)
                if pose_major
                else (energy.transpose(0, 1), gradient.transpose(0, 1))
            )

        def _evaluate_initial(x):
            energy, gradient = reset_objective.energy_and_gradient(x.reshape(-1))
            return energy.to(x.dtype), gradient.reshape(n_poses, -1)

        initial = objective.initial_masked_dofs.reshape(*shape, -1)
        x0 = initial[:, 0] if pose_major else initial[0]
        self.lbfgs = BatchedLBFGS(
            evaluate,
            x0.clone(),
            n_trials=n_trials,
            graph=backend.cuda_graph and cuda,
            evaluate_initial=None if reset_objective is None else _evaluate_initial,
        )

    def minimize(
        self, fixed_dofs: torch.Tensor, x0: torch.Tensor, max_iter: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minimize ``x0`` (freed DOFs); ``fixed_dofs`` are the population's raw DOFs."""
        _tile_fixed_dofs(
            self.objective.full_dofs,
            fixed_dofs,
            x0.size(0),
            self.n_trials,
            self.pose_major,
        )
        if (
            self.reset_objective is not None
            and self.reset_objective.full_dofs.data_ptr() != fixed_dofs.data_ptr()
        ):
            self.reset_objective.full_dofs.copy_(fixed_dofs)
        x = self.lbfgs.minimize(x0, max_iter, check_every=32 if x0.is_cuda else 10)
        return x, self.lbfgs.f.clone()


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
        self.grids = grids
        self.ligand_block = ligand_block
        self.ligand_atom_types = tuple(ligand_atom_types)
        self.ligand_charges = ligand_charges.detach().to("cpu", torch.float64)
        self.param_db, self.kin_dtype = param_db, kin_dtype
        self.live_hbond, self.live_ligand_intra, self.live_lk_ball = (
            live_hbond,
            live_ligand_intra,
            live_lk_ball,
        )
        self.lk_ball_grid, self.score_function, self.cuda_graph = (
            lk_ball_grid,
            score_function,
            cuda_graph,
        )
        self.sidechain_blocks = tuple(sidechain_blocks)
        self.context_blocks = tuple(context_blocks)
        self.metal_blocks = tuple(metal_blocks)
        self.complete_block_types = complete_block_types
        self.grid_atom_indices = grid_atom_indices
        self.movable_n_atoms = movable_n_atoms or len(ligand_atom_types)
        self._complete_on: dict = {}
        self._candidate_variant_cache: dict = {}
        self._single_variant_dofs: dict = {}
        self.ligand_variants: dict[int, LigandVariantAtoms] = {}
        self.ligand_variant_dofs: Optional[LigandVariantDOFs] = None
        self._pose_atom_state: Optional[tuple[torch.Tensor, ...]] = None
        self._pose_intra_state: Optional[tuple] = None
        self._packed_ligand_variants: Optional[PackedVariantTables] = None
        self._ligand_variant_rows_cache: Optional[tuple] = None
        self._metal_module = None
        self._metal_n_poses = 0
        self._metal_index: Optional[torch.Tensor] = None
        self._metal_present: Optional[torch.Tensor] = None
        self._metal_render = 0
        self._metal_stack: Optional[PoseStack] = None
        self._metal_shape = None
        self._rep_scale = 1.0
        self._minimizers: dict = {}
        self._scorers: dict[tuple[torch.device, torch.dtype], GridScorer] = {}
        self._atom_index_cache: dict = {}

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "GridBackend", tuple[int, ...]]:
        """Compact ligand(+flexible sidechain) pose the GA searches over."""
        pose_stack = _on_complete_block_types(self, pose_stack)
        compact_sidechains: tuple[int, ...] = ()
        if self.sidechain_blocks:
            _, compact_sidechains, _ = movable_block_mapping(
                pose_stack, self.ligand_block, self.sidechain_blocks, self.metal_blocks
            )
        compact = movable_pose_stack(
            pose_stack, self.ligand_block, self.sidechain_blocks, self.metal_blocks
        )
        return compact, self.for_ligand_block(0), compact_sidechains

    def for_ligand_block(self, ligand_block: int) -> "GridBackend":
        """Return a lightweight view targeting another ligand block index."""
        result = copy.copy(self)
        result.ligand_block = ligand_block
        return result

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
        """Build receptor grids of the box around ``ligand`` for reuse across ligands."""
        block = resolve_ligand_block(pose_stack, ligand)
        flexible = validated_sidechain_blocks(
            pose_stack, block, () if flexible_residues is None else flexible_residues
        )
        block_type = pose_stack.block_type(0, block)
        if atom_types is None:
            atom_types = [a.atom_type for a in block_type.atoms[: block_type.n_atoms]]
            atom_types += list(ligand_metal_atom_types(block_type, param_db.chemical))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        excluded = tuple(
            sorted(
                set(flexible)
                | set(sidechain_context_blocks(pose_stack, block, flexible))
                | {int(b) for b in extra_excluded_blocks}
            )
        )
        return build_grid(
            pose_stack,
            tuple(sorted(set(atom_types))),
            param_db,
            ligand_name3=block_type.name3,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
            build_lk_ball=lk_ball_grid,
            score_function=score_function,
            excluded_receptor_blocks=excluded,
            device=device,
            **({"_shared": _shared} if _shared is not None else {}),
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
        site = _docking_site(
            reference_pose_stack,
            ligand,
            param_db,
            flexible_residues=flexible_residues,
            metal_context=metal_context,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
        )
        ref = site.pose_stack
        ligand_block, sidechain_blocks, metal_blocks = (
            site.ligand_block,
            site.sidechain_blocks,
            site.metal_blocks,
        )
        pbt = ref.packed_block_types
        block_type = pbt.active_block_types[int(ref.block_type_ind64[0, ligand_block])]
        context_blocks = tuple(
            sorted(
                (
                    set(sidechain_context_blocks(ref, ligand_block, sidechain_blocks))
                    | set(metal_blocks)
                )
                - {ligand_block}
                - set(sidechain_blocks)
            )
        )
        moving = movable_atoms(ref, ligand_block, sidechain_blocks, metal_blocks)

        grid_atom_indices = None
        if sidechain_blocks or metal_blocks:
            movable_pose = movable_pose_stack(
                ref, ligand_block, sidechain_blocks, metal_blocks
            )
            _, compact_sidechains, _ = movable_block_mapping(
                ref, ligand_block, sidechain_blocks, metal_blocks
            )
            movable_dofs = build_ligand_docking_dofs(
                movable_pose, 0, sidechain_blocks=compact_sidechains
            )
            _, sc_atom_indices = _sidechain_coordinate_indices(
                movable_pose,
                movable_dofs,
                PoseStackKinematicsModule(
                    movable_pose, movable_dofs.fold_forest
                ).kmd.forest,
            )
            grid_atom_indices = torch.cat(
                (
                    torch.arange(block_type.n_atoms, dtype=torch.int64, device="cpu"),
                    sc_atom_indices[0].to(device="cpu"),
                )
            ).contiguous()
        query = (
            torch.arange(block_type.n_atoms, dtype=torch.int64, device="cpu")
            if grid_atom_indices is None
            else grid_atom_indices
        )
        source_types = [
            int(ref.block_type_ind64[0, block]) for block in moving.source_blocks
        ]
        atom_types = [
            atom.atom_type
            for index in source_types
            for atom in pbt.active_block_types[index].atoms[
                : pbt.active_block_types[index].n_atoms
            ]
        ]
        ligand_atom_types = tuple(atom_types[i] for i in query.tolist())
        metal_atom_types = (
            ligand_metal_atom_types(block_type, param_db.chemical)
            if metal_blocks
            else ()
        )

        shared = _SharedReceptorTerms(moving=moving)
        if grids is None:
            grids = cls.pocket_grids(
                ref,
                ligand_block,
                param_db,
                atom_types=(
                    tuple(ligand_atom_types)
                    + tuple(metal_atom_types)
                    + tuple(extra_atom_types)
                ),
                flexible_residues=sidechain_blocks,
                extra_excluded_blocks=metal_blocks,
                device=grid_device,
                voxel_spacing=voxel_spacing,
                bbox_padding=bbox_padding,
                lk_ball_grid=lk_ball_grid,
                score_function=score_function,
                _shared=shared,
            )
        else:
            shared.ljlk_term, shared.elec_term = _setup_scoring_parameters(
                ref, param_db
            )
        missing = (set(ligand_atom_types) | set(metal_atom_types)) - set(
            grids.atom_type_names
        )
        if missing:
            raise ValueError(f"grids lack the ligand atom types {sorted(missing)}")
        ligand_charges = torch.cat(
            [
                pbt.elec_partial_charge[i, : pbt.active_block_types[i].n_atoms]
                for i in source_types
            ]
        )[query.to(pbt.elec_partial_charge.device)]
        ligand_atom_maps = (
            ligand_variant_atom_maps(ref, ligand_block)
            if site.complete_block_types is not None
            else None
        )
        common_live = dict(sidechain_blocks=sidechain_blocks, extra_blocks=metal_blocks)
        receptor_live = dict(
            **common_live,
            movable_atoms=grid_atom_indices,
            ligand_atom_maps=ligand_atom_maps,
            _shared=shared,
        )
        return cls(
            grids,
            ligand_block,
            ligand_atom_types,
            ligand_charges,
            param_db=param_db,
            kin_dtype=kin_dtype,
            live_hbond=build_live_hbond_data(
                ref, ligand_block, param_db, **receptor_live
            ),
            live_ligand_intra=build_live_ligand_intra_data(
                ref,
                ligand_block,
                param_db,
                score_function=score_function,
                **common_live,
            ),
            live_lk_ball=build_live_lk_ball_data(
                ref, ligand_block, param_db, **receptor_live
            ),
            lk_ball_grid=lk_ball_grid,
            score_function=score_function,
            sidechain_blocks=sidechain_blocks,
            context_blocks=context_blocks,
            metal_blocks=metal_blocks,
            complete_block_types=site.complete_block_types,
            grid_atom_indices=grid_atom_indices,
            movable_n_atoms=moving.n_atoms,
            cuda_graph=cuda_graph,
        )

    def _scorer(self, device: torch.device, dtype: torch.dtype) -> GridScorer:
        """Return the cached grid scorer for ``(device, dtype)``."""
        key = (torch.device(device), dtype)
        if key not in self._scorers:
            scorer = GridScorer(
                self.grids,
                self.ligand_atom_types,
                self.ligand_charges,
                device=device,
                dtype=dtype,
                score_function=self.score_function
                or beta2016_score_function(device=torch.device(device)),
                live_hbond=self.live_hbond,
                live_lk_ball=self.live_lk_ball,
                live_ligand_intra=self.live_ligand_intra,
                lk_ball_grid=self.lk_ball_grid,
                grid_atoms=self.grid_atom_indices,
            )
            scorer.set_rep_scale(self._rep_scale)
            self._scorers[key] = scorer
        scorer = self._scorers[key]
        scorer.set_pose_atom_state(*(self._pose_atom_state or (None,)))
        scorer.set_intra_topology(*(self._pose_intra_state or (None,)))
        return scorer

    def set_ligand_variants(
        self, variants: "LigandVariantDOFs", pose_stack: PoseStack
    ) -> None:
        """Register the block types a search can give this ligand."""
        _setup_scoring_parameters(pose_stack, self.param_db)
        self.ligand_variant_dofs = variants
        pbt, to_grid = pose_stack.packed_block_types, self.grids.atom_type_to_grid
        n_ligand = len(variants.atom_names)
        if n_ligand > len(self.ligand_atom_types):
            raise ValueError("ligand variants are wider than the grid-scored atoms")
        n_other = len(self.ligand_atom_types) - n_ligand
        self.ligand_variants.clear()
        device = pose_stack.device
        for index in sorted(variants.dofs):
            block_type = pbt.active_block_types[index]
            local = variants.atom_map[index].to("cpu")
            types = list(self.ligand_atom_types)
            charges = self.ligand_charges.clone()
            for slot, atom in enumerate(local.tolist()):
                if atom >= 0:
                    types[slot] = block_type.atoms[atom].atom_type
                    charges[slot] = pbt.elec_partial_charge[index, atom]
            if missing := sorted(set(types) - set(to_grid)):
                raise ValueError(f"grids lack the ligand atom types {missing}")
            present = torch.cat(
                (local >= 0, torch.ones(n_other, dtype=torch.bool, device=local.device))
            )
            self.ligand_variants[index] = LigandVariantAtoms(
                local_atom=local.to(device),
                grid_index=torch.tensor(
                    [to_grid[t] for t in types], dtype=torch.int64, device=device
                ),
                charges=charges.to(device),
                grid_present=present.to(device),
            )

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Point the metal coordination term at this population."""
        pbt = pose_stack.packed_block_types
        has_metal = any(bt.metal_sites for bt in pbt.active_block_types) and any(
            pbt.active_block_types[i].metal_sites
            for i in pose_stack.block_type_ind64[0].tolist()
            if i >= 0
        )
        if weight == 0.0 or not has_metal:
            if self._metal_module is not None:
                self._metal_render += 1
            self._metal_module = self._metal_stack = None
            self._metal_n_poses = 0
            return

        shape = (pose_stack.n_poses, pose_stack.max_n_pose_atoms, pose_stack.device)
        if self._metal_stack is None or self._metal_shape != shape:
            score_function = ScoreFunction(self.param_db, device=pose_stack.device)
            score_function.set_weight(ScoreType.metal_coordination, weight)
            owned = pose_stack.clone()
            self._metal_module = score_function.render_whole_pose_scoring_module(owned)
            self._metal_stack, self._metal_shape = owned, shape
            self._metal_render += 1
        else:
            owned = self._metal_stack
            for name in (
                "block_type_ind64",
                "block_type_ind",
                "inter_residue_connections64",
                "inter_residue_connections",
            ):
                getattr(owned, name).copy_(getattr(pose_stack, name))
        self._metal_n_poses = pose_stack.n_poses
        self._metal_max_atoms = pose_stack.max_n_pose_atoms
        index, present = self._packed_from_union(pose_stack)
        if self._metal_index is None or self._metal_index.shape != index.shape:
            self._metal_index, self._metal_present = index, present
        else:
            self._metal_index.copy_(index)
            self._metal_present.copy_(present)

    def _packed_from_union(
        self, pose_stack: PoseStack
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map union movable-vector slots to each pose's packed coordinate indices."""
        ligand_map = self.ligand_local_atom_map(pose_stack)
        indices, present = [], []
        for block in range(pose_stack.max_n_blocks):
            if int(pose_stack.block_type_ind64[0, block]) < 0:
                continue
            local = (
                ligand_map
                if block == self.ligand_block and ligand_map is not None
                else torch.arange(
                    pose_stack.block_type(0, block).n_atoms,
                    dtype=torch.int64,
                    device=pose_stack.device,
                ).expand(pose_stack.n_poses, -1)
            )
            indices.append(
                pose_stack.block_coord_offset64[:, block, None] + local.clamp(min=0)
            )
            present.append(local >= 0)
        return torch.cat(indices, dim=1), torch.cat(present, dim=1)

    def _metal_energy_and_gradient(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_poses = self._metal_n_poses
        if coords.shape[0] == n_poses:
            return self._metal_chunk(coords)
        if coords.shape[0] % n_poses:
            raise ValueError(
                f"metal term rendered for {n_poses} poses cannot score {coords.shape[0]}"
            )
        scored = [self._metal_chunk(c) for c in coords.split(n_poses, dim=0)]
        return torch.cat([e for e, _ in scored]), torch.cat([g for _, g in scored])

    def _metal_chunk(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        index, present = self._metal_index, self._metal_present
        rows = torch.arange(coords.shape[0], dtype=torch.int64, device=coords.device)[
            :, None
        ].expand_as(index)
        safe_index = torch.where(present, index, index.new_zeros(()))
        with torch.enable_grad():
            tracked = coords.detach().clone().requires_grad_(True)
            packed = tracked.new_zeros((coords.shape[0], self._metal_max_atoms, 3))
            packed = packed.index_put(
                (rows, safe_index),
                torch.where(present[..., None], tracked, tracked.new_zeros(())),
                accumulate=True,
            )
            energies = self._metal_module(packed)
            if energies.dim() > 1:
                energies = energies.sum(dim=tuple(range(energies.dim() - 1)))
            (gradient,) = torch.autograd.grad(
                energies.sum(), tracked, allow_unused=True
            )
        return energies.detach(), (
            torch.zeros_like(coords) if gradient is None else gradient
        )

    def apply_pose_variants(self, pose_stack: PoseStack) -> None:
        """Give the scorer this population's per-pose atom types and charges."""
        if not self.ligand_variants:
            self._pose_atom_state = self._pose_intra_state = None
            return
        block_types = pose_stack.block_type_ind64[:, self.ligand_block]
        packed, rows = self._ligand_variant_rows(pose_stack)
        local, grid_index, charges, grid_present = (
            col[rows.to(col.device)] for col in packed.columns
        )
        self._pose_atom_state = _write_into(
            self._pose_atom_state, (grid_index, charges, grid_present)
        )
        self._pose_intra_state = _write_into(
            self._pose_intra_state, self._intra_topology(pose_stack, local)
        )
        known = set(packed.block_types)
        if self.live_hbond is not None:
            set_hbond_pose_variants(
                self.live_hbond,
                block_types,
                validate=not known <= self.live_hbond.variant_sites.keys(),
            )
        if self.live_lk_ball is not None:
            set_lk_ball_pose_variants(
                self.live_lk_ball,
                block_types,
                validate=not known <= self.live_lk_ball.variant_waters.keys(),
            )
        for scorer in self._scorers.values():
            if scorer.live_hbond is not None and self.live_hbond.variant_sites:
                scorer.live_hbond._set_variant_tables(self.live_hbond._pose_tables())
            if scorer.live_lk_ball is not None and self.live_lk_ball.variant_waters:
                scorer.live_lk_ball._set_pose_tables(
                    self.live_lk_ball._pose_tables(), scorer._grid_slot_of
                )
            scorer.set_pose_atom_state(*self._pose_atom_state)
            scorer.set_intra_topology(*(self._pose_intra_state or (None,)))

    def _ligand_variant_rows(
        self, pose_stack: PoseStack
    ) -> tuple[PackedVariantTables, torch.Tensor]:
        packed = self._packed_ligand_variants = pack_variant_tables(
            {
                i: (v.local_atom, v.grid_index, v.charges, v.grid_present)
                for i, v in self.ligand_variants.items()
            },
            self._packed_ligand_variants,
        )
        block_types = pose_stack.block_type_ind64
        cacheable = not block_types.is_inference()
        cached = self._ligand_variant_rows_cache
        if (
            cacheable
            and cached is not None
            and cached[0] is block_types
            and cached[1] == block_types._version
            and cached[2] == self.ligand_block
            and cached[3] is packed
        ):
            return packed, cached[4]
        rows = variant_rows(packed, block_types[:, self.ligand_block], "variant atoms")
        self._ligand_variant_rows_cache = (
            (block_types, block_types._version, self.ligand_block, packed, rows)
            if cacheable
            else None
        )
        return packed, rows

    def _intra_topology(self, pose_stack: PoseStack, local: torch.Tensor):
        width, n_poses, device = local.shape[1], pose_stack.n_poses, pose_stack.device
        index = (
            torch.arange(self.movable_n_atoms, device=device)
            .expand(n_poses, -1)
            .clone()
        )
        present = torch.ones(
            (n_poses, self.movable_n_atoms), dtype=torch.bool, device=device
        )
        index[:, :width] = local.clamp(min=0)
        present[:, :width] = local >= 0
        return (
            pose_stack.block_type_ind64.clone(),
            pose_stack.inter_residue_connections64.clone(),
            index,
            present,
        )

    def _apply_rep_scale(self) -> None:
        for scorer in self._scorers.values():
            scorer.set_rep_scale(self._rep_scale)

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block."""
        with _scoped_rep_scale(self, scale):
            yield

    def ligand_local_atom_map(self, pose_stack: PoseStack) -> Optional[torch.Tensor]:
        """Per-pose ``[pose, slot]`` ligand-block-local atom index (-1 absent), or ``None``."""
        if not self.ligand_variants:
            return None
        packed, rows = self._ligand_variant_rows(pose_stack)
        local = packed.columns[0]
        return local[rows.to(local.device)]

    def _ligand_atom_indices(
        self, pose_stack: PoseStack, ligand_block: int
    ) -> torch.Tensor:
        if ligand_block != self.ligand_block:
            raise ValueError(
                f"backend was built for ligand block {self.ligand_block}, not {ligand_block}"
            )
        cache_key = (
            torch.device(pose_stack.device),
            pose_stack.n_poses,
            pose_stack.max_n_pose_atoms,
            pose_stack.max_n_blocks,
            ligand_block,
            id(pose_stack.packed_block_types),
        )
        layout = (
            pose_stack.packed_block_types,
            pose_stack.block_coord_offset64,
            pose_stack.block_type_ind64,
        )
        versions = (
            None
            if any(t.is_inference() for t in layout[1:])
            else tuple(t._version for t in layout[1:])
        )
        cached = self._atom_index_cache.get(cache_key)
        if (
            versions is not None
            and cached is not None
            and all(a is b for a, b in zip(layout, cached[0]))
            and versions == cached[1]
        ):
            return cached[2]

        block_types = pose_stack.block_type_ind64[:, ligand_block]
        if bool(torch.any(block_types < 0)):
            raise ValueError("ligand block is absent from at least one pose")
        ligand_map = self.ligand_local_atom_map(pose_stack)
        offsets = pose_stack.block_coord_offset64[:, ligand_block, None]
        if ligand_map is not None:
            atom_indices = offsets + ligand_map.clamp(min=0)
        else:
            first_type = block_types[0]
            if not bool(torch.all(block_types == first_type)):
                raise ValueError("GridBackend requires one homogeneous ligand type")
            block_type = pose_stack.packed_block_types.active_block_types[
                int(first_type)
            ]
            if not self.sidechain_blocks and block_type.n_atoms != len(
                self.ligand_atom_types
            ):
                raise ValueError(
                    "pose ligand atom count does not match the grid backend"
                )
            atom_indices = (
                offsets
                + torch.arange(
                    block_type.n_atoms, dtype=torch.int64, device=pose_stack.device
                )[None, :]
            )
        if versions is not None:
            self._atom_index_cache[cache_key] = (layout, versions, atom_indices)
        return atom_indices

    def _movable_atom_indices(
        self, pose_stack: PoseStack, ligand_block: int
    ) -> torch.Tensor:
        if not self.sidechain_blocks and not self.metal_blocks:
            return self._ligand_atom_indices(pose_stack, ligand_block)
        expected_blocks = 1 + len(self.sidechain_blocks) + len(self.context_blocks)
        if ligand_block != 0 or pose_stack.max_n_blocks != expected_blocks:
            raise ValueError(
                "flexible GridBackend requires a compact ligand-plus-sidechains pose"
            )
        if pose_stack.max_n_pose_atoms != self.movable_n_atoms:
            raise ValueError(
                "movable pose atom count does not match the grid backend topology"
            )
        return torch.arange(
            self.movable_n_atoms, dtype=torch.int64, device=pose_stack.device
        )[None, :].expand(pose_stack.n_poses, -1)

    def _score_ligand_coordinates(
        self, ligand_coordinates: torch.Tensor
    ) -> torch.Tensor:
        energies = self._scorer(ligand_coordinates.device, ligand_coordinates.dtype)(
            ligand_coordinates
        )
        if self._metal_module is not None:
            energies = energies + self._metal_energy_and_gradient(ligand_coordinates)[0]
        return energies

    def _score_ligand_coordinates_with_gradients(
        self, ligand_coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        energies, gradients = self._scorer(
            ligand_coordinates.device, ligand_coordinates.dtype
        ).value_and_grad(ligand_coordinates)
        if self._metal_module is not None:
            metal, metal_gradient = self._metal_energy_and_gradient(ligand_coordinates)
            energies = energies + metal.to(energies.dtype)
            gradients = gradients + metal_gradient.to(gradients.dtype)
        return energies, gradients

    def _gather_movable_coords(self, pose_stack: PoseStack) -> torch.Tensor:
        pose_indices = torch.arange(
            pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
        )
        atom_indices = (
            self._packed_from_union(pose_stack)[0]
            if self.ligand_variants
            else self._movable_atom_indices(pose_stack, self.ligand_block)
        )
        return pose_stack.coords[pose_indices[:, None], atom_indices]

    def score(self, pose_stack: PoseStack) -> torch.Tensor:
        """Return one grid GA objective energy per pose."""
        with torch.no_grad():
            energies = self._score_ligand_coordinates(
                self._gather_movable_coords(pose_stack)
            )
        if energies.shape != (pose_stack.n_poses,):
            raise RuntimeError(
                f"grid scorer returned {tuple(energies.shape)}; "
                f"expected {(pose_stack.n_poses,)}"
            )
        return energies

    def block_pair_energies(self, pose_stack: PoseStack) -> torch.Tensor:
        """Movable-movable upper-triangular energies per block pair, ``[pose, block, block]``."""
        coords = self._gather_movable_coords(pose_stack)
        return self._scorer(coords.device, coords.dtype).block_pair_energies(coords)

    @contextmanager
    def receptor_terms_only(self) -> Iterator[None]:
        """Score movable atoms against the fixed receptor, omitting movable-movable terms."""
        saved = [(s, s.live_ligand_intra) for s in self._scorers.values()]
        existing, backend_data = set(self._scorers), self.live_ligand_intra
        for scorer, _ in saved:
            scorer.live_ligand_intra = None
        self.live_ligand_intra = None
        try:
            yield
        finally:
            self.live_ligand_intra = backend_data
            for scorer, data in saved:
                scorer.live_ligand_intra = data
            for key in [k for k in self._scorers if k not in existing]:
                del self._scorers[key]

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
        kin_dtype = self.kin_dtype or pose_stack.coords.dtype
        objective, minimizer = self._objective_and_minimizer_for(
            pose_stack, docking_dofs, kin_dtype, initial_raw_dofs
        )
        x0 = objective.initial_masked_dofs.reshape(pose_stack.n_poses, -1)
        x, energies = minimizer.minimize(
            objective.full_dofs, x0, 200 if maxiter is None else maxiter
        )
        return replace(
            objective.final_result(x.reshape(-1)),
            energies=energies.to(pose_stack.coords.dtype),
        )

    def _captured_table_addresses(self) -> tuple:
        tables = [self._metal_index, self._metal_present]
        for scorer in self._scorers.values():
            tables += [
                scorer._type_table,
                scorer._charge_table,
                scorer._polar_type_table,
                *(scorer._lk_tables or ()),
                *(scorer._intra_packing or ()),
            ]
            for data in (scorer.live_hbond, scorer.live_lk_ball):
                if data is not None:
                    tables.extend(data._pose_tables())
        return tuple(None if t is None else t.data_ptr() for t in tables)

    def _use_pose_major(self, pose_stack: PoseStack, scorer: GridScorer) -> bool:
        return (
            not self.ligand_variants
            and self._metal_module is None
            and scorer._type_table.size(0) == 1
            and self._pose_intra_state is None
            and scorer._intra_packing is None
            and all(
                data is None or data._pose_tables()[0].size(0) == 1
                for data in (scorer.live_hbond, scorer.live_lk_ball)
            )
            and (
                pose_stack.n_poses <= 1
                or bool(
                    torch.equal(
                        pose_stack.block_type_ind,
                        pose_stack.block_type_ind[:1].expand_as(
                            pose_stack.block_type_ind
                        ),
                    )
                )
            )
        )

    def _can_reuse_minimizer(
        self,
        cached: Optional[tuple],
        pose_stack: PoseStack,
        kin_dtype: torch.dtype,
        layout: tuple,
    ) -> bool:
        if cached is None:
            return False
        old_layout, minimizer, _, topo_sig, _, variants_ref = cached
        scorer = self._scorers.get((pose_stack.device, kin_dtype))
        return (
            variants_ref is self.ligand_variant_dofs
            and scorer is not None
            and arrays_equal(
                pose_stack._backend(),
                (*old_layout, topo_sig.block_type_ind),
                (*layout, pose_stack.block_type_ind),
            )
            and minimizer.pose_major == self._use_pose_major(pose_stack, scorer)
        )

    def _minimizer_key(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        kin_dtype: torch.dtype,
    ) -> tuple:
        scorer = self._scorers.get((pose_stack.device, kin_dtype))
        scorer_sig = (
            None
            if scorer is None
            else (
                scorer._type_table.size(0) == 1,
                scorer._intra_packing is None,
                tuple(
                    None if d is None else d._pose_tables()[0].size(0) == 1
                    for d in (scorer.live_hbond, scorer.live_lk_ball)
                ),
            )
        )
        return (
            docking_dofs.ligand_block,
            docking_dofs.sidechain_blocks,
            pose_stack.n_poses,
            pose_stack.max_n_blocks,
            pose_stack.max_n_pose_atoms,
            pose_stack.device,
            kin_dtype,
            id(pose_stack.packed_block_types),
            bool(self.ligand_variants),
            id(self.ligand_variant_dofs),
            self._pose_intra_state is not None,
            scorer_sig,
            self._metal_render,
            *self._captured_table_addresses(),
        )

    def _objective_and_minimizer_for(
        self,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        kin_dtype: torch.dtype,
        initial_raw_dofs: Optional[torch.Tensor],
    ) -> tuple[_LightweightGridObjective, "_PopulationMinimizer"]:
        """Return cached ``(_LightweightGridObjective, _PopulationMinimizer)``."""
        backend = pose_stack._backend()
        key = self._minimizer_key(pose_stack, docking_dofs, kin_dtype)
        cached = self._minimizers.get(key)
        if cached is not None:
            layout, minimizer, objective, topo_sig, dofs_sig, variants_ref = cached
            cached_dofs, ff_bytes, mm_sig = dofs_sig
            if variants_ref is self.ligand_variant_dofs:
                fast_hit = (
                    cached_dofs is docking_dofs
                    and mm_sig.matches_fast(docking_dofs.move_map, backend)
                    and topo_sig.matches(pose_stack, check_metadata=False)
                )
                if fast_hit:
                    objective.reset_inputs(pose_stack, initial_raw_dofs)
                    return objective, minimizer
                value_hit = (
                    docking_dofs.fold_forest.edges.tobytes() == ff_bytes
                    and mm_sig.matches_values(docking_dofs.move_map, backend)
                    and topo_sig.matches(
                        pose_stack, check_values=True, check_metadata=False
                    )
                )
                if value_hit:
                    self._minimizers[key] = (
                        layout,
                        minimizer,
                        objective,
                        PoseTopologySignature.from_pose(
                            pose_stack, allow_unversioned=True
                        ),
                        _docking_dofs_sig(docking_dofs, backend),
                        variants_ref,
                    )
                    objective.reset_inputs(pose_stack, initial_raw_dofs)
                    return objective, minimizer

        objective = _LightweightGridObjective(
            self,
            pose_stack,
            docking_dofs,
            kin_dtype,
            initial_raw_dofs,
            variants=self.ligand_variant_dofs,
        )
        layout = _kinematic_layout(objective)
        if self._can_reuse_minimizer(cached, pose_stack, kin_dtype, layout):
            minimizer = cached[1]
        else:
            self._minimizers.clear()
            minimizer = _PopulationMinimizer(
                self, pose_stack, docking_dofs, kin_dtype, pose_objective=objective
            )
            key = self._minimizer_key(pose_stack, docking_dofs, kin_dtype)
        self._minimizers[key] = (
            layout,
            minimizer,
            objective,
            PoseTopologySignature.from_pose(pose_stack, allow_unversioned=True),
            _docking_dofs_sig(docking_dofs, backend),
            self.ligand_variant_dofs,
        )
        return objective, minimizer
