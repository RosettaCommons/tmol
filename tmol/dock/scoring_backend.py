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
    _host_block_types,
    _inverse_dofs_from_forest,
    _ligand_kinforest_nodes,
    _local_atom_offsets,
    _scatter_kin_coords,
    _sidechain_coordinate_indices,
    _validated_block_types,
    build_ligand_docking_dofs,
    merge_ligand_variant_dofs,
    per_pose_fold_forest_and_move_map,
    repeat_docking_dofs,
    select_docking_dofs,
)
from tmol.kinematics import PoseStackKinematicsModule
from tmol.kinematics._kinematics import MinimizerMap, NodeType
from tmol.kinematics.compiled._compiled_ops import (
    _forward_with_ht_batched_op,
    _forward_with_ht_op,
    _kin_deriv_batched_op,
    _kin_deriv_op,
)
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
    ps, dofs, forest, dof_mask, dtype, ligand_nodes=None, variants=None
) -> GeneIndex:
    fn = GeneIndex.build if variants is None else GeneIndex.build_union
    return fn(
        ps,
        dofs if variants is None else variants,
        forest,
        dof_mask,
        dtype,
        ligand_nodes,
    )


def _genes_from_index(
    gene_index: GeneIndex, raw_dofs: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    return gene_index.genes_from_raw_dofs(raw_dofs).to(dtype=dtype).detach()


def _live_pose_tables(scorer: GridScorer) -> list[tuple[torch.Tensor, ...]]:
    return [
        data._pose_tables()
        for data in (scorer.live_hbond, scorer.live_lk_ball)
        if data is not None
    ]


def _tensor_versions(tensors: Sequence[torch.Tensor]) -> tuple[int, ...] | None:
    if any(t.is_inference() for t in tensors):
        return None
    return tuple(t._version for t in tensors)


def _docking_site(ref_ps, ligand, param_db, flex, metal_ctx, vspace, bpad):
    """Resolve ligand, flexible sidechains, reachable metals, and complete types."""
    if ref_ps.n_poses != 1:
        raise ValueError("a docking backend is built from one reference pose")
    lb = resolve_ligand_block(ref_ps, ligand)
    ref = released_ligand(ref_ps, lb)
    sc = tuple(validated_sidechain_blocks(ref, lb, () if flex is None else flex))
    metals = (
        tuple(reachable_metal_blocks(ref, lb, voxel_spacing=vspace, bbox_padding=bpad))
        if metal_ctx
        else ()
    )
    complete = None
    if metals:
        from tmol.io.details._canonical_details import _with_donor_patches

        patched = _with_donor_patches(
            ref.packed_block_types, ligand_donor_patches(ref, lb, param_db.chemical)
        )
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

    def _init_common(self, lb, param_db, kin_dtype, sc, metals, complete) -> None:
        self.ligand_block, self.param_db, self.kin_dtype = lb, param_db, kin_dtype
        self.sidechain_blocks = tuple(int(b) for b in sc)
        self.metal_blocks = tuple(int(b) for b in metals)
        self.complete_block_types = complete
        self._complete_on: dict = {}
        self._single_variant_dofs: dict = {}
        self.ligand_variant_dofs: Optional[LigandVariantDOFs] = None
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


def _scoped_rep_scale(backend, scale: float) -> Iterator[None]:
    prev, backend._rep_scale = backend._rep_scale, float(scale)
    backend._apply_rep_scale()
    try:
        yield
    finally:
        backend._rep_scale = prev
        backend._apply_rep_scale()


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
        self._init_common(
            ligand_block,
            param_db,
            kin_dtype,
            sidechain_blocks,
            metal_blocks,
            complete_block_types,
        )
        self.value_only_line_search = value_only_line_search
        self._score_functions: dict[torch.device, ScoreFunction] = {}
        self._base_weights: dict = {}
        self._metal_weight: Optional[float] = None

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
        _, lb, sc, metals, complete = _docking_site(
            reference_pose_stack,
            ligand,
            param_db,
            flexible_residues,
            metal_context,
            voxel_spacing,
            bbox_padding,
        )
        return cls(
            lb,
            param_db=param_db,
            sidechain_blocks=sc,
            metal_blocks=metals,
            complete_block_types=complete,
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
            self._score_functions[dev] = sfxn
            self._apply_weights(sfxn)
        return sfxn

    def _apply_weights(self, sfxn: ScoreFunction) -> None:
        bw = self._base_weights
        sfxn.set_weight(ScoreType.fa_ljrep, bw[ScoreType.fa_ljrep] * self._rep_scale)
        mw = (
            bw[ScoreType.metal_coordination]
            if self._metal_weight is None
            else self._metal_weight
        )
        sfxn.set_weight(ScoreType.metal_coordination, mw)

    def _apply_rep_scale(self) -> None:
        for sfxn in self._score_functions.values():
            self._apply_weights(sfxn)

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block."""
        yield from _scoped_rep_scale(self, scale)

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
        scorer = self._score_function(
            pose_stack.device
        ).render_whole_pose_scoring_module(pose_stack)
        with torch.no_grad():
            energies = scorer(pose_stack.coords)
        return _checked_energies(
            energies, pose_stack.n_poses, "continuous whole-pose scorer returned shape"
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
        kf = _build_kinforest_network(
            ps,
            self._score_function(ps.device),
            ff,
            mm,
            kin_dtype=self.kin_dtype or ps.coords.dtype,
        )
        if initial_raw_dofs is not None:
            kf._set_initial_dofs(initial_raw_dofs)
        kw = {"value_only_line_search": self.value_only_line_search}
        if maxiter is not None:
            kw["max_iter"] = maxiter
        minimized = _run_min(kf, optimizer_kwargs=kw)
        minimized.coords = minimized.coords.detach()
        raw = kf.full_dofs.detach().clone()
        raw.reshape(-1)[kf._dof_flat_idx] = kf.masked_dofs.detach()
        gene_index = _build_gene_index(
            ps,
            dofs,
            kf.kin_module.kmd.forest,
            kf.dof_mask,
            raw.dtype,
            variants=variants,
        )
        genes = _genes_from_index(gene_index, raw, ps.coords.dtype)
        del raw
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
        id2n, lb = _forest_id_to_node(ps, self.forest.id), dofs.ligand_block
        self.ligand_nodes = _ligand_kinforest_nodes(
            ps,
            lb,
            ps.block_type(0, lb).n_atoms,
            self.forest.id,
            backend.ligand_local_atom_map(ps),
            id_to_node=id2n,
        )
        self.scan_f = (kin.nodes_f, kin.scans_f, kin.gens_f)
        self.scan_b = (kin.nodes_b, kin.scans_b, kin.gens_b)
        self.kintree = kin.kinforest

        self.dof_flat_idx, width = self._freed_dofs(ps)
        self.segment_ids = (
            (
                self.forest.id[self.dof_flat_idx // self.dof_mask.shape[1]]
                // ps.max_n_pose_atoms
            ).long()
            if width is None
            else torch.arange(ps.n_poses, device=dev).repeat_interleave(width)
        )
        if bool((self.segment_ids < 0).any()):
            raise ValueError("root node DOFs cannot be minimized")
        n_nodes = int(self.forest.id.shape[0])
        self.full_dofs = torch.empty((n_nodes, 9), dtype=kin_dtype, device=dev)
        self.reset_inputs(ps, initial_raw_dofs)

        self.ligand_atom_indices = backend._ligand_atom_indices(ps, lb)
        self.sidechain_nodes, self.sidechain_atom_indices = (
            _sidechain_coordinate_indices(ps, dofs, self.forest, id_to_node=id2n)
        )
        self.movable_nodes = (
            torch.cat(
                [
                    (
                        self.ligand_nodes
                        if b == lb
                        else _block_kinforest_nodes(
                            ps,
                            b,
                            ps.block_type(0, b).n_atoms,
                            self.forest.id,
                            id_to_node=id2n,
                        )
                    )
                    for b in range(ps.max_n_blocks)
                ],
                dim=1,
            )
            if backend.sidechain_blocks or backend.metal_blocks
            else self.ligand_nodes
        )
        mn = self.movable_nodes
        self.movable_present = mn >= 0
        self.movable_all_present = bool(self.movable_present.all())
        self.ligand_all_present = (
            self.movable_all_present
            if mn is self.ligand_nodes
            else bool((self.ligand_nodes >= 0).all())
        )
        self._gene_index: Optional[GeneIndex] = None
        if not self.movable_all_present:
            self.movable_present_flat = (
                self.movable_present.flatten().nonzero().flatten()
            )
            self.movable_present_nodes = mn.flatten()[self.movable_present_flat]
        self._movable_nodes_clamped, self._movable_nodes_flat = mn.clamp(
            min=0
        ), mn.reshape(-1)
        self._movable_contiguous_1_to_n = (
            self.movable_all_present
            and mn.numel() == n_nodes - 1
            and bool(
                torch.equal(
                    self._movable_nodes_flat,
                    torch.arange(1, n_nodes, dtype=mn.dtype, device=mn.device),
                )
            )
        )
        self._coord_grad_buf: Optional[torch.Tensor] = (
            torch.zeros((n_nodes, 3), dtype=kin_dtype, device=dev)
            if self._movable_contiguous_1_to_n
            else None
        )
        tpl = self._build_batched_kin_template(ps)
        self._forward, self._deriv = (
            (_forward_with_ht_op, _kin_deriv_op)
            if tpl is None
            else (_forward_with_ht_batched_op, _kin_deriv_batched_op)
        )
        fwd, bwd, tail = (self.scan_f, self.scan_b, ()) if tpl is None else tpl
        self._forward_args = (*fwd, self.kintree, *tail)
        self._deriv_args = (*bwd, self.kintree, *tail)

    def _build_batched_kin_template(self, ps: PoseStack):
        """Extract verified single-pose scans for warp-per-pose CUDA kinematics."""
        np_, nn = int(ps.n_poses), int(self.full_dofs.shape[0])
        if ps.device.type != "cuda" or np_ < 2 or nn <= 1 or (nn - 1) % np_:
            return None
        app = (nn - 1) // np_
        if not (0 < app <= (128 if self.kin_dtype == torch.float32 else 64)) or int(
            self.kintree[0, 1].item()
        ) != int(NodeType.root):
            return None
        fwd = self._extract_uniform_scan_template(*self.scan_f, np_, app, False)
        if fwd is None:
            return None
        bwd = self._extract_uniform_scan_template(*self.scan_b, np_, app, True)
        return None if bwd is None else (fwd, bwd, (np_, app))

    @staticmethod
    def _extract_uniform_scan_template(
        nodes: torch.Tensor,
        scans: torch.Tensor,
        gens: torch.Tensor,
        n_poses: int,
        atoms_per_pose: int,
        is_backward: bool,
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
            gn, gs = nodes[ns:ne].reshape(n_poses, pnn), scans[ss:se].reshape(
                n_poses, psc
            )
            s0 = gs[0]
            if int(s0[0].item()) != 0 or not torch.equal(
                gs, s0[None] + (pidx * pnn)[:, None]
            ):
                return None
            n0 = torch.where(gn[0] == 0, gn[0], gn[0] - shift0)
            if bool(((n0 < 0) | (n0 > atoms_per_pose)).any()):
                return None
            exp = torch.where(
                n0[None] == 0, n0[None], n0[None] + (prow * atoms_per_pose)[:, None]
            )
            if not torch.equal(gn, exp):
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

    def _set_masked_dofs(self, masked_dofs: torch.Tensor) -> None:
        if masked_dofs.shape != self.initial_masked_dofs.shape:
            raise ValueError(
                f"masked DOFs have shape {tuple(masked_dofs.shape)}; "
                f"expected {tuple(self.initial_masked_dofs.shape)}"
            )
        self.full_dofs.reshape(-1).index_copy_(
            0, self.dof_flat_idx, masked_dofs.detach()
        )

    def _forward_kinematics(self, masked_dofs: torch.Tensor):
        self._set_masked_dofs(masked_dofs)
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
            energies, grads = self.backend._score_ligand_coordinates_with_gradients(
                mcoords
            )
            if self._movable_contiguous_1_to_n:
                cgrads = self._coord_grad_buf
                cgrads[1:].copy_(grads.reshape(-1, 3))
            else:
                cgrads, fg = torch.zeros_like(kc), grads.reshape(-1, 3)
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
            src = _inverse_dofs_from_forest(
                pose_stack, self.forest, self.kin_dtype
            ).detach()
        self.full_dofs.copy_(src)
        del src
        self.initial_masked_dofs = self.full_dofs.reshape(-1)[self.dof_flat_idx]

    def final_result(self, masked_dofs: torch.Tensor) -> MinimizationResult:
        """Build output coordinates and gene directly from final raw DOFs."""
        ps = self.pose_stack
        with torch.no_grad():
            coords = _scatter_kin_coords(
                ps.coords.detach(),
                self._forward_kinematics(masked_dofs)[0],
                self.ligand_nodes,
                self.ligand_atom_indices,
                all_ligand_present=self.ligand_all_present,
                sidechain_nodes=self.sidechain_nodes,
                sidechain_atom_indices=self.sidechain_atom_indices,
            )
            if self._gene_index is None:
                self._gene_index = _build_gene_index(
                    ps,
                    self.docking_dofs,
                    self.forest,
                    self.dof_mask,
                    self.full_dofs.dtype,
                    self.ligand_nodes,
                    self.variants,
                )
            genes = _genes_from_index(self._gene_index, self.full_dofs, ps.coords.dtype)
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


def _write_into(buffers: Optional[tuple], values: Optional[tuple]) -> Optional[tuple]:
    """Copy into matching buffers, otherwise return ``values``."""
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
        pose_objective: Optional[_LightweightGridObjective] = None,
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
            ht, pres = _host_block_types(cands, lb)
            cache = backend._candidate_variant_cache
            dofs = {}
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
        cdofs = (
            select_docking_dofs(docking_dofs, crows)
            if cvars is None
            else cvars.reference
        )
        craw = None
        if pose_objective is not None:
            fd = pose_objective.full_dofs
            craw = fd.new_empty((1 + nt * (fd.shape[0] - 1), fd.shape[1]))
            _tile_fixed_dofs(craw, fd, np_, nt, pm)
        obj = self.objective = _LightweightGridObjective(
            backend, cands, cdofs, kin_dtype, craw, variants=cvars
        )
        robj = None
        if (
            nt > 1
            and np_ % scorer._type_table.size(0) == 0
            and all(np_ % tbls[0].size(0) == 0 for tbls in _live_pose_tables(scorer))
        ):
            robj = (
                pose_objective
                if pose_objective is not None
                else _LightweightGridObjective(
                    backend,
                    ps,
                    docking_dofs,
                    kin_dtype,
                    None,
                    variants=backend.ligand_variant_dofs,
                )
            )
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
        self._init_common(
            ligand_block,
            param_db,
            kin_dtype,
            sidechain_blocks,
            metal_blocks,
            complete_block_types,
        )
        self.grids, self.ligand_atom_types = grids, tuple(ligand_atom_types)
        self.ligand_charges = ligand_charges.detach().to("cpu", torch.float64)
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
        self.context_blocks, self.grid_atom_indices = (
            tuple(context_blocks),
            grid_atom_indices,
        )
        self.movable_n_atoms = movable_n_atoms or len(ligand_atom_types)
        self._candidate_variant_cache: dict = {}
        self.ligand_variants: dict[int, LigandVariantAtoms] = {}
        self._pose_atom_state = self._pose_intra_state = None
        self._packed_ligand_variants = self._ligand_variant_rows_cache = None
        self._metal_module = self._metal_stack = self._metal_shape = None
        self._metal_index = self._metal_present = None
        self._metal_n_poses = self._metal_render = 0
        self._minimizers: dict = {}
        self._scorers: dict[tuple[torch.device, torch.dtype], GridScorer] = {}
        self._atom_index_cache: dict = {}

    def search_view(
        self, pose_stack: PoseStack
    ) -> tuple[PoseStack, "GridBackend", tuple[int, ...]]:
        """Compact ligand(+flexible sidechain) pose the GA searches over."""
        ps = self._on_complete(pose_stack)
        sources, compact_sc, _ = movable_block_mapping(
            ps, self.ligand_block, self.sidechain_blocks, self.metal_blocks
        )
        return _compact_pose(ps, sources), self.for_ligand_block(0), compact_sc

    def for_ligand_block(self, ligand_block: int) -> "GridBackend":
        """Return a lightweight view targeting another ligand block index."""
        out = copy.copy(self)
        out.ligand_block = ligand_block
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
        excl = tuple(
            sorted(
                set(flex)
                | set(sidechain_context_blocks(pose_stack, blk, flex))
                | {int(b) for b in extra_excluded_blocks}
            )
        )
        return build_grid(
            pose_stack,
            tuple(sorted(set(atom_types))),
            param_db,
            ligand_name3=bt.name3,
            voxel_spacing=voxel_spacing,
            bbox_padding=bbox_padding,
            build_lk_ball=lk_ball_grid,
            score_function=score_function,
            excluded_receptor_blocks=excl,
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
        ref, lb, sc, metals, complete = _docking_site(
            reference_pose_stack,
            ligand,
            param_db,
            flexible_residues,
            metal_context,
            voxel_spacing,
            bbox_padding,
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
            query = gatoms = torch.cat(
                (
                    query,
                    _sidechain_coordinate_indices(mp, mdofs, forest)[1][0].to("cpu"),
                )
            ).contiguous()
        stypes = [int(ref.block_type_ind64[0, b]) for b in moving.source_blocks]
        mtypes = [pbt.active_block_types[i] for i in stypes]
        atypes = [a.atom_type for t in mtypes for a in t.atoms[: t.n_atoms]]
        ltypes = tuple(atypes[i] for i in query.tolist())
        met_types = ligand_metal_atom_types(bt, param_db.chemical) if metals else ()
        shared = _SharedReceptorTerms(moving=moving)
        if grids is None:
            grids = cls.pocket_grids(
                ref,
                lb,
                param_db,
                atom_types=(*ltypes, *met_types, *extra_atom_types),
                flexible_residues=sc,
                extra_excluded_blocks=metals,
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
        if missing := (set(ltypes) | set(met_types)) - set(grids.atom_type_names):
            raise ValueError(f"grids lack the ligand atom types {sorted(missing)}")
        charges = torch.cat(
            [pbt.elec_partial_charge[i, : t.n_atoms] for i, t in zip(stypes, mtypes)]
        )[query.to(pbt.elec_partial_charge.device)]
        common = dict(sidechain_blocks=sc, extra_blocks=metals)
        rec_kw = dict(
            **common,
            movable_atoms=gatoms,
            ligand_atom_maps=(
                ligand_variant_atom_maps(ref, lb) if complete is not None else None
            ),
            _shared=shared,
        )
        return cls(
            grids,
            lb,
            ltypes,
            charges,
            param_db=param_db,
            kin_dtype=kin_dtype,
            live_hbond=build_live_hbond_data(ref, lb, param_db, **rec_kw),
            live_ligand_intra=build_live_ligand_intra_data(
                ref, lb, param_db, score_function=score_function, **common
            ),
            live_lk_ball=build_live_lk_ball_data(ref, lb, param_db, **rec_kw),
            lk_ball_grid=lk_ball_grid,
            score_function=score_function,
            sidechain_blocks=sc,
            context_blocks=ctx,
            metal_blocks=metals,
            complete_block_types=complete,
            grid_atom_indices=gatoms,
            movable_n_atoms=moving.n_atoms,
            cuda_graph=cuda_graph,
        )

    def _scorer(self, device: torch.device, dtype: torch.dtype) -> GridScorer:
        """Return the cached grid scorer for ``(device, dtype)``."""
        dev = torch.device(device)
        key = (dev, dtype)
        if (scorer := self._scorers.get(key)) is None:
            scorer = GridScorer(
                self.grids,
                self.ligand_atom_types,
                self.ligand_charges,
                device=device,
                dtype=dtype,
                score_function=self.score_function
                or beta2016_score_function(device=dev),
                live_hbond=self.live_hbond,
                live_lk_ball=self.live_lk_ball,
                live_ligand_intra=self.live_ligand_intra,
                lk_ball_grid=self.lk_ball_grid,
                grid_atoms=self.grid_atom_indices,
            )
            scorer.set_rep_scale(self._rep_scale)
            self._scorers[key] = scorer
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
        n_lig = len(variants.atom_names)
        if n_lig > len(self.ligand_atom_types):
            raise ValueError("ligand variants are wider than the grid-scored atoms")
        n_other, dev = len(self.ligand_atom_types) - n_lig, pose_stack.device
        self.ligand_variants.clear()
        for idx in sorted(variants.dofs):
            bt, local = pbt.active_block_types[idx], variants.atom_map[idx].to("cpu")
            types, charges = list(self.ligand_atom_types), self.ligand_charges.clone()
            for slot, atom in enumerate(local.tolist()):
                if atom >= 0:
                    types[slot] = bt.atoms[atom].atom_type
                    charges[slot] = pbt.elec_partial_charge[idx, atom]
            if missing := sorted(set(types) - set(to_grid)):
                raise ValueError(f"grids lack the ligand atom types {missing}")
            pres = torch.cat(
                (local >= 0, torch.ones(n_other, dtype=torch.bool, device=local.device))
            )
            self.ligand_variants[idx] = LigandVariantAtoms(
                local.to(dev),
                torch.tensor([to_grid[t] for t in types], dtype=_I64, device=dev),
                charges.to(dev),
                pres.to(dev),
            )

    def set_metal_term(self, pose_stack: PoseStack, weight: float) -> None:
        """Point the metal coordination term at this population."""
        ps, pbt = pose_stack, pose_stack.packed_block_types
        has_metal = any(bt.metal_sites for bt in pbt.active_block_types) and any(
            pbt.active_block_types[i].metal_sites
            for i in ps.block_type_ind64[0].tolist()
            if i >= 0
        )
        if weight == 0.0 or not has_metal:
            self._metal_render += self._metal_module is not None
            self._metal_module = self._metal_stack = None
            self._metal_n_poses = 0
            return

        shape = (ps.n_poses, ps.max_n_pose_atoms, ps.device)
        if self._metal_stack is None or self._metal_shape != shape:
            sfxn = ScoreFunction(self.param_db, device=ps.device)
            sfxn.set_weight(ScoreType.metal_coordination, weight)
            owned = ps.clone()
            self._metal_module = sfxn.render_whole_pose_scoring_module(owned)
            self._metal_stack, self._metal_shape = owned, shape
            self._metal_render += 1
        else:
            for name in (
                "block_type_ind64",
                "block_type_ind",
                "inter_residue_connections64",
                "inter_residue_connections",
            ):
                getattr(self._metal_stack, name).copy_(getattr(ps, name))
        self._metal_n_poses, self._metal_max_atoms = ps.n_poses, ps.max_n_pose_atoms
        self._metal_index, self._metal_present = _write_into(
            (
                None
                if self._metal_index is None
                else (self._metal_index, self._metal_present)
            ),
            self._packed_from_union(ps),
        )

    def _packed_from_union(
        self, pose_stack: PoseStack
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map union movable-vector slots to each pose's packed coordinate indices."""
        ps, lmap = pose_stack, self.ligand_local_atom_map(pose_stack)
        idxs, pres = [], []
        for blk in range(ps.max_n_blocks):
            if int(ps.block_type_ind64[0, blk]) < 0:
                continue
            local = (
                lmap
                if blk == self.ligand_block and lmap is not None
                else torch.arange(
                    ps.block_type(0, blk).n_atoms, dtype=_I64, device=ps.device
                ).expand(ps.n_poses, -1)
            )
            idxs.append(_local_atom_offsets(ps, blk, local_atoms=local.clamp(min=0)))
            pres.append(local >= 0)
        return torch.cat(idxs, 1), torch.cat(pres, 1)

    def _metal_energy_and_gradient(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        np_ = self._metal_n_poses
        if coords.shape[0] == np_:
            return self._metal_chunk(coords)
        if coords.shape[0] % np_:
            raise ValueError(
                f"metal term rendered for {np_} poses cannot score {coords.shape[0]}"
            )
        scored = [self._metal_chunk(c) for c in coords.split(np_, dim=0)]
        return torch.cat([e for e, _ in scored]), torch.cat([g for _, g in scored])

    def _metal_chunk(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx, pres = self._metal_index, self._metal_present
        rows = torch.arange(coords.shape[0], dtype=_I64, device=coords.device)[
            :, None
        ].expand_as(idx)
        safe = torch.where(pres, idx, idx.new_zeros(()))
        with torch.enable_grad():
            tr = coords.detach().clone().requires_grad_(True)
            packed = tr.new_zeros(
                (coords.shape[0], self._metal_max_atoms, 3)
            ).index_put(
                (rows, safe),
                torch.where(pres[..., None], tr, tr.new_zeros(())),
                accumulate=True,
            )
            energies = self._metal_module(packed)
            if energies.dim() > 1:
                energies = energies.sum(dim=tuple(range(energies.dim() - 1)))
            (grad,) = torch.autograd.grad(energies.sum(), tr, allow_unused=True)
        return energies.detach(), torch.zeros_like(coords) if grad is None else grad

    def apply_pose_variants(self, pose_stack: PoseStack) -> None:
        """Give the scorer this population's per-pose atom types and charges."""
        if not self.ligand_variants:
            self._pose_atom_state = self._pose_intra_state = None
            return
        bts = pose_stack.block_type_ind64[:, self.ligand_block]
        packed, rows = self._ligand_variant_rows(pose_stack)
        local, gidx, chg, gpres = (col[rows.to(col.device)] for col in packed.columns)
        self._pose_atom_state = _write_into(self._pose_atom_state, (gidx, chg, gpres))
        self._pose_intra_state = _write_into(
            self._pose_intra_state, self._intra_topology(pose_stack, local)
        )
        known = set(packed.block_types)
        for data, setter, attr in (
            (self.live_hbond, set_hbond_pose_variants, "variant_sites"),
            (self.live_lk_ball, set_lk_ball_pose_variants, "variant_waters"),
        ):
            if data is not None:
                setter(data, bts, validate=not known <= getattr(data, attr).keys())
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
        bts = pose_stack.block_type_ind64
        c, ok = self._ligand_variant_rows_cache, not bts.is_inference()
        if (
            ok
            and c is not None
            and c[0] is bts
            and c[1] == bts._version
            and c[2] == self.ligand_block
            and c[3] is packed
        ):
            return packed, c[4]
        rows = variant_rows(packed, bts[:, self.ligand_block], "variant atoms")
        self._ligand_variant_rows_cache = (
            (bts, bts._version, self.ligand_block, packed, rows) if ok else None
        )
        return packed, rows

    def _intra_topology(self, ps: PoseStack, local: torch.Tensor):
        w, np_, dev = local.shape[1], ps.n_poses, ps.device
        idx = torch.arange(self.movable_n_atoms, device=dev).expand(np_, -1).clone()
        pres = torch.ones((np_, self.movable_n_atoms), dtype=torch.bool, device=dev)
        idx[:, :w] = local.clamp(min=0)
        pres[:, :w] = local >= 0
        return (
            ps.block_type_ind64.clone(),
            ps.inter_residue_connections64.clone(),
            idx,
            pres,
        )

    def _apply_rep_scale(self) -> None:
        for scorer in self._scorers.values():
            scorer.set_rep_scale(self._rep_scale)

    @contextmanager
    def rep_scale(self, scale: float) -> Iterator[None]:
        """Scale ``fa_rep`` for the duration of the block."""
        yield from _scoped_rep_scale(self, scale)

    def ligand_local_atom_map(self, pose_stack: PoseStack) -> Optional[torch.Tensor]:
        """Local ligand indices by pose and slot (-1 if absent), or ``None``."""
        if not self.ligand_variants:
            return None
        packed, rows = self._ligand_variant_rows(pose_stack)
        local = packed.columns[0]
        return local[rows.to(local.device)]

    def _ligand_atom_indices(self, ps: PoseStack, lb: int) -> torch.Tensor:
        if lb != self.ligand_block:
            raise ValueError(
                f"backend was built for ligand block {self.ligand_block}, not {lb}"
            )
        ckey = (
            torch.device(ps.device),
            ps.n_poses,
            ps.max_n_pose_atoms,
            ps.max_n_blocks,
            lb,
            id(ps.packed_block_types),
        )
        layout = (ps.packed_block_types, ps.block_coord_offset64, ps.block_type_ind64)
        vers = _tensor_versions(layout[1:])
        c = self._atom_index_cache.get(ckey)
        if (
            vers is not None
            and c is not None
            and all(a is b for a, b in zip(layout, c[0]))
            and vers == c[1]
        ):
            return c[2]
        bts = _validated_block_types(
            ps, lb, "ligand block is absent from at least one pose"
        )
        if (lmap := self.ligand_local_atom_map(ps)) is not None:
            aidx = _local_atom_offsets(ps, lb, local_atoms=lmap.clamp(min=0))
        else:
            if not bool(torch.all(bts == bts[0])):
                raise ValueError("GridBackend requires one homogeneous ligand type")
            n_atoms = ps.packed_block_types.active_block_types[int(bts[0])].n_atoms
            if not self.sidechain_blocks and n_atoms != len(self.ligand_atom_types):
                raise ValueError(
                    "pose ligand atom count does not match the grid backend"
                )
            aidx = _local_atom_offsets(ps, lb, n_atoms=n_atoms)
        if vers is not None:
            self._atom_index_cache[ckey] = (layout, vers, aidx)
        return aidx

    def _score_ligand_coordinates(self, coords: torch.Tensor) -> torch.Tensor:
        e = self._scorer(coords.device, coords.dtype)(coords)
        return (
            e
            if self._metal_module is None
            else e + self._metal_energy_and_gradient(coords)[0]
        )

    def _score_ligand_coordinates_with_gradients(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e, g = self._scorer(coords.device, coords.dtype).value_and_grad(coords)
        if self._metal_module is not None:
            me, mg = self._metal_energy_and_gradient(coords)
            e, g = e + me.to(e.dtype), g + mg.to(g.dtype)
        return e, g

    def _gather_movable_coords(self, ps: PoseStack) -> torch.Tensor:
        if self.ligand_variants:
            aidx = self._packed_from_union(ps)[0]
        elif self.sidechain_blocks or self.metal_blocks:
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
        else:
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
        saved = [(s, s.live_ligand_intra) for s in self._scorers.values()]
        existing, backend_data = set(self._scorers), self.live_ligand_intra
        for s, _ in saved:
            s.live_ligand_intra = None
        self.live_ligand_intra = None
        try:
            yield
        finally:
            self.live_ligand_intra = backend_data
            for s, data in saved:
                s.live_ligand_intra = data
            for k in [k for k in self._scorers if k not in existing]:
                del self._scorers[k]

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
        obj, minimizer = self._objective_and_minimizer_for(
            pose_stack,
            docking_dofs,
            self.kin_dtype or pose_stack.coords.dtype,
            initial_raw_dofs,
        )
        x, energies = minimizer.minimize(
            obj.full_dofs,
            obj.initial_masked_dofs.reshape(pose_stack.n_poses, -1),
            200 if maxiter is None else maxiter,
        )
        return replace(
            obj.final_result(x.reshape(-1)),
            energies=energies.to(pose_stack.coords.dtype),
        )

    def _captured_table_addresses(self) -> tuple:
        tables = [self._metal_index, self._metal_present]
        for s in self._scorers.values():
            tables += [
                s._type_table,
                s._charge_table,
                s._polar_type_table,
                *(s._lk_tables or ()),
                *(s._intra_packing or ()),
                *(t for tbls in _live_pose_tables(s) for t in tbls),
            ]
        return tuple(None if t is None else t.data_ptr() for t in tables)

    def _use_pose_major(self, ps: PoseStack, scorer: GridScorer) -> bool:
        t1, no_intra, live_1 = _scorer_uniform_sig(scorer)
        types = ps.block_type_ind
        return (
            not self.ligand_variants
            and self._metal_module is None
            and t1
            and self._pose_intra_state is None
            and no_intra
            and all(v is not False for v in live_1)
            and (
                ps.n_poses <= 1 or bool(torch.equal(types, types[:1].expand_as(types)))
            )
        )

    def _minimizer_key(self, ps, dofs, kin_dtype) -> tuple:
        scorer = self._scorers.get((ps.device, kin_dtype))
        return (
            dofs.ligand_block,
            dofs.sidechain_blocks,
            ps.n_poses,
            ps.max_n_blocks,
            ps.max_n_pose_atoms,
            ps.device,
            kin_dtype,
            id(ps.packed_block_types),
            bool(self.ligand_variants),
            id(self.ligand_variant_dofs),
            self._pose_intra_state is not None,
            None if scorer is None else _scorer_uniform_sig(scorer),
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
        ps, dofs = pose_stack, docking_dofs
        bk, key = ps._backend(), self._minimizer_key(ps, dofs, kin_dtype)
        ff_bytes: bytes | None = None

        def edges_bytes() -> bytes:
            nonlocal ff_bytes
            if ff_bytes is None:
                ff_bytes = dofs.fold_forest.edges.tobytes()
            return ff_bytes

        def remember(layout, minimizer, obj, variants):
            self._minimizers[key] = (
                layout,
                minimizer,
                obj,
                PoseTopologySignature.from_pose(ps, allow_unversioned=True),
                (
                    dofs,
                    edges_bytes(),
                    MoveMapSignature.from_move_map(dofs.move_map, bk),
                ),
                variants,
            )

        cached = self._minimizers.get(key)
        same_var = cached is not None and cached[5] is self.ligand_variant_dofs
        if same_var:
            layout, minimizer, obj, topo_sig, (c_dofs, c_ff, mm_sig), v_ref = cached
            fast = (
                c_dofs is dofs
                and mm_sig.matches_fast(dofs.move_map, bk)
                and topo_sig.matches(ps, check_metadata=False)
            )
            value = not fast and (
                edges_bytes() == c_ff
                and mm_sig.matches_values(dofs.move_map, bk)
                and topo_sig.matches(ps, check_values=True, check_metadata=False)
            )
            if value:
                remember(layout, minimizer, obj, v_ref)
            if fast or value:
                obj.reset_inputs(ps, initial_raw_dofs)
                return obj, minimizer

        obj = _LightweightGridObjective(
            self, ps, dofs, kin_dtype, initial_raw_dofs, self.ligand_variant_dofs
        )
        layout = (
            *obj.scan_f,
            *obj.scan_b,
            obj.kintree,
            obj.dof_flat_idx,
            obj.segment_ids,
            obj.movable_nodes,
            obj.ligand_nodes,
        )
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
