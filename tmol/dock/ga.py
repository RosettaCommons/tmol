"""Vectorized GALigandDock genetic operators for one ligand population.

Mirrors Rosetta ``GAOptimizer.cc:104-113``: generate an offspring batch,
optimize the batch (packing at each ramp weight then minimizing), and merge
into the parent pool. Genes are freed jump DOFs followed by logical ligand
and flexible-sidechain chis (see ``ligand_dofs.py``).
"""

from __future__ import annotations

import logging
import math
import numbers
from dataclasses import KW_ONLY, dataclass, field, replace as dataclass_replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence

import attr
import numpy
import torch

from tmol.dock._diversity import ligand_heavy_atom_rms, select_diverse_low_energy
from tmol.dock._metal_context import _max_metal_donor_distance, released_ligand
from tmol.dock.conformer_seed import generate_conformer_library
from tmol.dock.ligand_aligner import LigandAligner, _seed_count
from tmol.dock.ligand_dofs import (
    GeneIndex,
    LigandDockingDOFs,
    LigandVariantDOFs,
    _docking_torsions_from_coords,
    _forest_id_to_node,
    _gather_variant_rows,
    _host_block_types,
    _inverse_dofs,
    _local_atom_offsets,
    _local_torsion_atoms,
    _pose_indices,
    _scatter_kin_coords,
    _sidechain_block_local_atoms,
    _sidechain_coordinate_metadata,
    _sidechain_end_local_atoms,
    _validated_block_types,
    _wrap_angle,
    build_ligand_docking_dofs,
    repeat_docking_dofs,
)
from tmol.dock.rotamer_packing import _schedule_pair_rows, pack_candidates
from tmol.dock.rotamers import RotamerGeneLibrary, build_rotamer_gene_library
from tmol.dock.scoring_backend import (
    ExactBackend,
    GridBackend,
    MinimizationResult,
    ScoringBackend,
    variant_docking_dofs,
)
from tmol.io._pose_stack_construction import redetect_metal_coordination
from tmol.kinematics import PoseStackKinematicsModule
from tmol.kinematics._kinematics import MinimizerMap
from tmol.pose import metal_blocks, repeat_pose_stack, replace_poses, select_poses
from tmol.score.gridscore._movable import (
    has_nonpolymer_connection,
    resolve_ligand_block,
)
from tmol_core.chemical import _is_metal_cluster
from tmol_core.io.pdb_info import PDBInfo
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.pose.pose_stack import PoseStack

if TYPE_CHECKING:
    from tmol.dock.finalization import DockingFinalization, RefineProtocol


logger = logging.getLogger(__name__)
_I64 = torch.int64


@dataclass(frozen=True)
class DockingPerturbation:
    """Uniform half-widths for initial ligand DOF jitter (angstroms / radians)."""

    translation_angstrom: float = 0.25
    rotation_radians: float = math.radians(5.0)
    torsion_radians: float = math.radians(10.0)


PACK_OUTER = 10
PACK_INNER_MULT = 0.5


def _finite_real(v):
    return not isinstance(v, bool) and isinstance(v, numbers.Real) and math.isfinite(v)


@dataclass(frozen=True, kw_only=True)
class GASchedule:
    """Schedule for the docking genetic algorithm."""

    generations: int = 10
    npool: int = 800
    rmsdthreshold: float = 2.0
    pmut: float = 0.2
    detect_metal: bool = True
    metal_tolerance: float = 0.55
    metal_weight: float = 1.0
    maxiter: int = 50
    initial_perturbation: DockingPerturbation = DockingPerturbation()
    pack_outer_scale: float = 0.5
    pack_inner_scale: float = 1.0
    ramp: tuple[float, ...] = (0.1, 1.0)

    def __post_init__(self) -> None:
        for name in ("generations", "npool", "maxiter"):
            pos, val = name == "npool", getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, numbers.Integral)
                or (val <= 0 if pos else val < 0)
            ):
                kind = "positive" if pos else "non-negative"
                raise ValueError(f"{name} must be a {kind} int, got {val!r}")
        for name in ("rmsdthreshold", "pmut", "pack_outer_scale", "pack_inner_scale"):
            val = getattr(self, name)
            if not _finite_real(val) or val < 0.0 or (name == "pmut" and val > 1.0):
                raise ValueError(
                    f"pmut must be in [0, 1], got {val!r}"
                    if name == "pmut"
                    else f"{name} must be finite and non-negative, got {val!r}"
                )
        if (
            not isinstance(self.ramp, (tuple, list))
            or not self.ramp
            or not all(map(_finite_real, self.ramp))
        ):
            raise ValueError(
                f"ramp must be a non-empty sequence of finite weights, got {self.ramp!r}"
            )

    @property
    def pack_outer(self) -> int:
        return max(1, round(PACK_OUTER * self.pack_outer_scale))

    @property
    def pack_inner_mult(self) -> float:
        return PACK_INNER_MULT * self.pack_inner_scale


@dataclass(frozen=True, kw_only=True)
class RandomPlacement:
    """Ranges for an unbiased initial ligand population in the pocket bounding box."""

    pocket_padding_angstrom: float = 2.0


_GENE_INDEX_FIELDS = frozenset(
    (
        "jump_nodes",
        "torsion_nodes",
        "torsion_dof_types",
        "torsion_signs",
        "torsion_offsets",
        "ligand_nodes",
        "torsion_valid",
    )
)
_VERSIONED_FIELDS = (
    "block_type_ind",
    "block_coord_offset",
    "inter_residue_connections",
    "chain_id",
)
_TOPOLOGY_FIELDS = (
    "packed_block_types",
    *_VERSIONED_FIELDS,
    "inter_block_bondsep",
    "pdb_info",
)


def _pdb_info_uniform(pdb_info) -> bool:
    if pdb_info is None:
        return True
    for col in attr.fields(PDBInfo):
        arr = getattr(pdb_info, col.name, None)
        if arr is None or arr.shape[0] <= 1:
            continue
        first = arr[:1]
        eq = (
            (arr == first) | (numpy.isnan(arr) & numpy.isnan(first))
            if numpy.issubdtype(arr.dtype, numpy.floating)
            else arr == first
        )
        if not bool(numpy.all(eq)):
            return False
    return True


def _template_versions(ps: PoseStack) -> tuple:
    return tuple(getattr(getattr(ps, n), "_version", None) for n in _VERSIONED_FIELDS)


@dataclass(frozen=True)
class LigandGeneLayout:
    """Map ``[pose, jump | ligand chis | receptor chis]`` to coordinates."""

    template: PoseStack
    reference: PoseStack
    docking_dofs: LigandDockingDOFs
    kin_module: PoseStackKinematicsModule
    base_raw_dofs: torch.Tensor
    index: GeneIndex
    ligand_local_atoms: torch.Tensor
    heavy_local_atoms: torch.Tensor
    heavy_atoms_by_type: dict[int, torch.Tensor]
    variants: LigandVariantDOFs
    sidechain_nodes: torch.Tensor
    sidechain_atom_indices: torch.Tensor
    sidechain_atom_influence: torch.Tensor
    _: KW_ONLY
    all_ligand_atoms_present: bool = False
    uniform_template: bool = False
    ligand_has_no_connections: bool = False
    _template_versions: tuple | None = field(default=None, repr=False)

    @property
    def n_ligand_torsions(self) -> int:
        return len(self.docking_dofs.torsions)

    @property
    def torsion_groups(self) -> torch.Tensor:
        """Gene-column groups: each ligand chi alone, a residue's chis together."""
        first = self.n_ligand_torsions
        groups, by_blk = list(range(first)), {}
        for dof in self.docking_dofs.sidechain_torsions:
            groups.append(by_blk.setdefault(dof.block, first + len(by_blk)))
        t = torch.tensor(groups, dtype=_I64, device=self.template.device)
        t._tmol_n_groups = (getattr(t, "_version", None), first + len(by_blk))
        return t

    @classmethod
    def from_pose_stack(
        cls, pose_stack: PoseStack, docking_dofs: LigandDockingDOFs
    ) -> "LigandGeneLayout":
        """Lay out a population whose poses all hold one ligand block type."""
        return cls.from_pose_stack_union(
            pose_stack, LigandVariantDOFs._from_pose(pose_stack, docking_dofs)
        )

    @classmethod
    def from_pose_stack_union(
        cls, pose_stack: PoseStack, variants: LigandVariantDOFs
    ) -> "LigandGeneLayout":
        """Lay out a population whose poses hold different ligand block types."""
        ps, dofs = pose_stack, variants.reference
        kin = PoseStackKinematicsModule(ps, dofs.fold_forest)
        kmd = kin.kmd
        raw = _inverse_dofs(ps, kin)
        mm = MinimizerMap(ps, kmd, dofs.move_map)
        id2n = _forest_id_to_node(ps, kmd.forest.id)
        index = GeneIndex.build_union(
            ps, variants, kmd.forest, mm.dof_mask, raw.dtype, id_to_node=id2n
        )
        pbt, blk = ps.packed_block_types, dofs.ligand_block
        bts_list, present = _host_block_types(ps, blk)
        rt = variants.reference_block_type
        rbt = pbt.active_block_types[rt]
        is_h = pbt.host_data.atom_is_hydrogen[rt, : rbt.n_atoms].astype(bool)
        hnames = [rbt.atoms[i].name for i in numpy.flatnonzero(~is_h).tolist()]
        heavy_of = {
            v: torch.tensor(
                [pbt.active_block_types[v].atom_to_idx[n] for n in hnames],
                dtype=_I64,
                device=ps.device,
            )
            for v in variants.dofs
        }
        sc_n, sc_a, sc_inf = _sidechain_coordinate_metadata(
            ps, dofs, kmd.forest, id_to_node=id2n
        )
        conns = ps.inter_residue_connections64
        no_conn = ~(conns[:, blk, :, 0] >= 0).any()
        unif = no_conn.new_tensor(True)
        if ps.n_poses > 1:
            sep = ps.inter_block_bondsep
            for t in (
                ps.block_type_ind64,
                ps.block_coord_offset64,
                conns,
                ps.chain_id,
                *((sep.near_blocks, sep.bondsep) if sep is not None else ()),
            ):
                unif &= (t == t[:1]).all()
        no_conn_h, unif_h = torch.stack((no_conn, unif)).tolist()
        all_pres = all(all(a >= 0 for a in variants.atom_map_host(v)) for v in present)
        return cls(
            ps,
            ps,
            dofs,
            kin,
            raw,
            index,
            _gather_variant_rows(variants.atom_map, bts_list, present),
            _gather_variant_rows(heavy_of, bts_list, present),
            heavy_of,
            variants,
            sc_n,
            sc_a,
            sc_inf,
            all_ligand_atoms_present=all_pres,
            uniform_template=bool(unif_h) and _pdb_info_uniform(ps.pdb_info),
            ligand_has_no_connections=bool(no_conn_h),
            _template_versions=_template_versions(ps),
        )

    def _same_template_tensor(self, ps: PoseStack, attr_name: str, slot: int) -> bool:
        if self._template_versions is None:
            return False
        t = getattr(ps, attr_name)
        return (
            t is getattr(self.template, attr_name)
            and getattr(t, "_version", None) == self._template_versions[slot]
        )

    def _same_template_connectivity(self, ps: PoseStack) -> bool:
        if self._same_template_tensor(
            ps, "block_type_ind", 0
        ) and self._same_template_tensor(ps, "inter_residue_connections", 2):
            return True
        return bool(
            (self.template.block_type_ind64 == ps.block_type_ind64).all()
            & (
                self.template.inter_residue_connections64
                == ps.inter_residue_connections64
            ).all()
        )

    def _same_template_topology(self, ps: PoseStack) -> bool:
        return (
            self._template_versions is not None
            and all(
                getattr(ps, n) is getattr(self.template, n) for n in _TOPOLOGY_FIELDS
            )
            and _template_versions(ps) == self._template_versions
        )

    def rebound(
        self, pose_stack: PoseStack, variants: LigandVariantDOFs | None = None
    ) -> "LigandGeneLayout":
        """Re-index this layout against a population whose ligand block types changed."""
        out = type(self).from_pose_stack_union(
            self._reference_pose(pose_stack),
            self.variants if variants is None else variants,
        )
        return dataclass_replace(out, reference=self.reference)

    def _reference_pose(self, ps: PoseStack) -> PoseStack:
        """Put movable atoms in the original gene frame, matched by atom name."""
        coords, ref, dev = ps.coords.clone(), self.reference, ps.device
        for blk in (
            self.docking_dofs.ligand_block,
            *self.docking_dofs.sidechain_blocks,
        ):
            st, dt = ref.block_type_ind64[:, blk], ps.block_type_ind64[:, blk]
            for si, di in torch.stack((st, dt), 1).unique(dim=0).tolist():
                sbt = ref.packed_block_types.active_block_types[si]
                dbt = ps.packed_block_types.active_block_types[di]
                names = [a.name for a in dbt.atoms if a.name in sbt.atom_to_idx]
                rows = torch.nonzero((st == si) & (dt == di)).flatten()
                s_idx = ref.block_coord_offset64[rows, blk, None] + torch.tensor(
                    [sbt.atom_to_idx[n] for n in names], dtype=_I64, device=dev
                )
                d_idx = ps.block_coord_offset64[rows, blk, None] + torch.tensor(
                    [dbt.atom_to_idx[n] for n in names], dtype=_I64, device=dev
                )
                coords[rows[:, None], d_idx] = ref.coords[rows[:, None], s_idx]
        return attr.evolve(ps, coords=coords)

    def __getattr__(self, name: str):
        if name in _GENE_INDEX_FIELDS:
            return getattr(self.index, name)
        raise AttributeError(name)

    @property
    def n_dof(self) -> int:
        return 6 + self.index.torsion_nodes.shape[1]

    def genes_from_raw_dofs(
        self, raw_dofs: torch.Tensor, previous: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather the fixed-order gene from a raw kinematic DOF tensor."""
        if raw_dofs.shape != self.base_raw_dofs.shape:
            raise ValueError(
                "raw DOF shape does not match the gene layout: "
                f"{tuple(raw_dofs.shape)} != {tuple(self.base_raw_dofs.shape)}"
            )
        return self.index.genes_from_raw_dofs(raw_dofs, previous)

    def genes_from_pose_stack(self, pose_stack: PoseStack) -> torch.Tensor:
        """Recover the gene that reproduces ``pose_stack``."""
        if pose_stack.n_poses != self.template.n_poses:
            raise ValueError("pose stack size does not match the gene layout")
        return self._recover_genes(
            pose_stack, _inverse_dofs(pose_stack, self.kin_module)
        )

    def _recover_genes(self, ps, raw_dofs):
        genes = self.genes_from_raw_dofs(raw_dofs)
        if genes.shape[1] > 6:
            bg = self.genes_from_raw_dofs(self.base_raw_dofs)[:, 6:]
            ba = _docking_torsions_from_coords(self.template, self.docking_dofs)
            tg = bg + _wrap_angle(
                _docking_torsions_from_coords(ps, self.docking_dofs) - ba
            )
            genes[:, 6:] = torch.where(
                (tg > -math.pi) & (tg <= math.pi), tg, _wrap_angle(tg)
            )
        # Measure the jump rotation against a pose holding this pose's torsions.
        jn, rg = self.index.jump_nodes, genes.clone()
        rg[:, 3:6] = 0.0
        rd = _inverse_dofs(self.pose_stack_from_genes(rg), self.kin_module)
        del rg
        genes[:, 3:6] = _rotation_matrix_to_zyx(
            _zyx_rotation_matrix(rd[jn, 6:9]).transpose(-1, -2)
            @ _zyx_rotation_matrix(raw_dofs[jn, 6:9])
        )
        return genes

    def raw_dofs_from_genes(self, genes: torch.Tensor) -> torch.Tensor:
        """Write genes into a clone of the template raw-DOF tensor."""
        expected = (self.template.n_poses, self.n_dof)
        if genes.shape != expected:
            raise ValueError(
                f"genes have shape {tuple(genes.shape)}; expected {expected}"
            )
        raw = self.base_raw_dofs.clone()
        self.index.write_raw_dofs(raw, genes)
        return raw

    def pose_stack_from_genes(self, genes: torch.Tensor) -> PoseStack:
        """Rebuild ligand and movable-sidechain coordinates from genes."""
        return self._pose_stack_from_raw_dofs(self.raw_dofs_from_genes(genes))

    def _pose_stack_from_raw_dofs(self, raw_dofs: torch.Tensor) -> PoseStack:
        kin_coords = self.kin_module(raw_dofs)
        la = self.ligand_local_atoms
        idx = _local_atom_offsets(
            self.template, self.docking_dofs.ligand_block, local_atoms=la.clamp(min=0)
        )
        return attr.evolve(
            self.template,
            coords=_scatter_kin_coords(
                self.template.coords,
                kin_coords,
                self.ligand_nodes,
                idx,
                all_ligand_present=self.all_ligand_atoms_present,
                present_mask=la >= 0,
                sidechain_nodes=self.sidechain_nodes,
                sidechain_atom_indices=self.sidechain_atom_indices,
            ),
        )

    def ligand_heavy_coords(self, pose_stack: PoseStack) -> torch.Tensor:
        """Gather ligand heavy atoms as ``[pose, heavy_atom, xyz]``."""
        blk = self.docking_dofs.ligand_block
        if self._same_template_tensor(pose_stack, "block_type_ind", 0):
            return _gather_block_coords(pose_stack, blk, self.heavy_local_atoms)
        ts = pose_stack.block_type_ind64[:, blk].tolist()
        return _block_heavy_coords(
            pose_stack, blk, torch.stack([self.heavy_atoms_by_type[t] for t in ts])
        )


def _gather_block_coords(ps: PoseStack, blk: int, local: torch.Tensor) -> torch.Tensor:
    return ps.coords[
        _pose_indices(ps)[:, None],
        _local_atom_offsets(ps, blk, local_atoms=local),
    ]


def _block_heavy_coords(
    pose_stack: PoseStack, block: int, heavy_local_atoms: torch.Tensor | None = None
) -> torch.Tensor:
    """Gather a block's heavy-atom coordinates."""
    bts = _validated_block_types(
        pose_stack,
        block,
        f"block {block} is absent from at least one pose",
        (
            f"all poses must use the same type at block {block}"
            if heavy_local_atoms is None
            else None
        ),
    )
    if heavy_local_atoms is None:
        pbt, i = pose_stack.packed_block_types, int(bts[0])
        h = pbt.atom_is_hydrogen[i, : pbt.active_block_types[i].n_atoms].to(torch.bool)
        heavy_local_atoms = torch.nonzero(~h, as_tuple=False).flatten()
    if heavy_local_atoms.dim() == 1:
        heavy_local_atoms = heavy_local_atoms.expand(pose_stack.n_poses, -1)
    return _gather_block_coords(pose_stack, block, heavy_local_atoms)


def _ligand_ellipsoid(
    heavy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pose center, principal axes (rows) and semi-axes of a ligand."""
    center = heavy.mean(dim=1)
    centered = heavy - center[:, None, :]
    axes = torch.eye(3, dtype=heavy.dtype, device=heavy.device).expand(
        heavy.shape[0], 3, 3
    )
    if heavy.shape[1] >= 3 and bool(torch.isfinite(centered).all()):
        try:
            pr = torch.linalg.svd(centered.double(), full_matrices=False)[2]
        except Exception:  # degenerate ligands fall back to a sphere
            pr = None
        if pr is not None and bool(torch.isfinite(pr).all()):
            axes = pr.to(heavy.dtype)
    semi = (centered @ axes.transpose(-1, -2)).abs().amax(dim=1).clamp(min=2.0)
    return center, axes, semi


def select_pocket_residues(
    pose_stack: PoseStack, ligand: int | str | torch.Tensor, cutoff: float = 4.0
) -> torch.Tensor:
    """Sorted polymer blocks with sidechains facing the ligand within ``cutoff``."""
    ps, lb, cutoff = pose_stack, resolve_ligand_block(pose_stack, ligand), float(cutoff)
    center, axes, semi = _ligand_ellipsoid(_block_heavy_coords(ps, lb))
    pbt, dev = ps.packed_block_types, ps.device
    lo, hi = torch.aminmax(ps.block_type_ind64, dim=0)
    blocks, chi1, by_type = [], [], {}
    for blk, (bi, mx) in enumerate(torch.stack((lo, hi), 1).tolist()):
        if blk == lb or bi < 0:
            continue
        if mx != bi:
            raise ValueError(f"all poses must use the same type at block {blk}")
        bt = pbt.active_block_types[bi]
        if not bt.properties.polymer.is_polymer or has_nonpolymer_connection(
            ps, blk, bi
        ):
            continue
        if bi not in by_type:
            first = None
            for i in bt.sc_torsions:
                atoms = _local_torsion_atoms(bt, int(i))
                if not _sidechain_end_local_atoms(bt, atoms):
                    first = None
                    break
                if first is None:
                    first = atoms[1:3]
            by_type[bi] = first
        if by_type[bi] is not None:
            blocks.append(blk)
            chi1.append(by_type[bi])
    if not blocks:
        return torch.zeros((0,), dtype=_I64, device=dev)

    bidx = torch.tensor(blocks, dtype=_I64, device=dev)
    aa = torch.tensor(chi1, dtype=_I64, device=dev)
    offs, poses = ps.block_coord_offset64[:, bidx], _pose_indices(ps)[:, None]
    base = ps.coords[poses, offs + aa[None, :, 0]]
    tip = ps.coords[poses, offs + aa[None, :, 1]]
    at = axes.transpose(-1, -2)

    def _rho(pts):
        return torch.linalg.vector_norm(
            ((pts - center[:, None, :]) @ at) / semi[:, None, :], dim=-1
        )

    rb, rt = _rho(base), _rho(tip)
    rad = torch.linalg.vector_norm(tip - center[:, None, :], dim=-1)
    dist = torch.where(rt > 1, rad * (1 - 1 / rt.clamp(min=1e-9)), torch.zeros_like(rt))
    real = torch.isfinite(base).all(-1) & torch.isfinite(tip).all(-1)
    return bidx[(real & (rt < rb) & (dist <= cutoff)).any(0)]


@dataclass(frozen=True)
class GAPool:
    genes: torch.Tensor
    pose_stack: PoseStack
    energies: torch.Tensor
    n_diverse: int
    selected_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class GAResult:
    pool: GAPool
    best_energy_history: torch.Tensor
    diverse_count_history: tuple[int, ...]
    ranked_genes: torch.Tensor | None = None
    ranked_energies: torch.Tensor | None = None
    best_genes: torch.Tensor | None = None
    best_energies: torch.Tensor | None = None
    best_pose_stack: PoseStack | None = None
    #: [pool pose, reference ligand atom] -> that pose's own ligand atom, -1
    #: where its form has none; None when every pose holds the reference form
    pool_ligand_atoms: torch.Tensor | None = None


@dataclass(frozen=True)
class DockingResult:
    """Ranked end-to-end docking output for one input ligand."""

    best_pose_stack: PoseStack
    best_energies: torch.Tensor
    best_genes: torch.Tensor
    ranked_energies: torch.Tensor
    ranked_genes: torch.Tensor
    ga_result: GAResult
    finalization: DockingFinalization | None = field(default=None, kw_only=True)

    # Finalization outputs, exposed here as ``None`` until finalization has run.
    _FINALIZATION_FIELDS = {
        "finalized_pose_stack": "pose_stack",
        **{
            k: k
            for k in (
                "pre_refine_energies complex_energies free_ligand_energies "
                "free_receptor_energies nchi dH TdS dG"
            ).split()
        },
    }

    def __getattr__(self, name: str):
        if (target := DockingResult._FINALIZATION_FIELDS.get(name)) is None:
            raise AttributeError(name)
        return None if self.finalization is None else getattr(self.finalization, target)


@dataclass(frozen=True)
class SearchLayout:
    """Where a backend's search pose keeps what the reference complex moves."""

    pose_stack: PoseStack
    backend: ScoringBackend
    reference_ligand_block: int
    ligand_block: int
    sidechain_blocks: tuple[int, ...]
    sidechain_atoms: tuple[tuple[int, int, torch.Tensor], ...]
    docking_dofs: LigandDockingDOFs | None = field(default=None, kw_only=True)


def search_layout(reference_pose_stack: PoseStack, backend: ScoringBackend):
    """The search pose ``backend`` docks on, mapped onto ``reference_pose_stack``."""
    if reference_pose_stack.n_poses != 1:
        raise ValueError("a search layout needs one reference pose")
    sp, sb, ssc = backend.search_view(reference_pose_stack)
    sc = tuple(backend.sidechain_blocks)
    if len(ssc) != len(sc):
        raise ValueError("search view does not hold every flexible sidechain")
    dofs, sc_atoms = None, ()
    if ssc:
        dofs = build_ligand_docking_dofs(sp, sb.ligand_block, sidechain_blocks=ssc)
        ref_of = dict(zip(ssc, sc))
        sc_atoms = tuple(
            (b, ref_of[b], loc)
            for b, loc in _sidechain_block_local_atoms(sp, dofs, ssc, skip_empty=True)
        )
    return SearchLayout(
        sp,
        sb,
        backend.ligand_block,
        sb.ligand_block,
        tuple(ssc),
        sc_atoms,
        docking_dofs=dofs,
    )


def _place_ligand_in_reference(
    reference_pose_stack: PoseStack,
    search_pose_stack: PoseStack,
    layout: SearchLayout,
    *,
    ligand_atom_map: torch.Tensor | None = None,
) -> PoseStack:
    """Copy search ligands and flexible sidechain atoms into the reference."""
    ref, search, lb = (
        reference_pose_stack,
        search_pose_stack,
        layout.reference_ligand_block,
    )
    if search.n_poses != ref.n_poses:
        raise ValueError("search and reference pose counts must match")
    dev, rows = ref.device, _pose_indices(ref)[:, None]
    n_atoms = ref.block_type(0, lb).n_atoms

    def _same(rb, sb):
        return ref.block_type_ind64[:, rb] == search.block_type_ind64[:, sb]

    if ligand_atom_map is None and not _same(lb, layout.ligand_block).all():
        raise ValueError("ligand and reference block types must match")
    atoms = torch.arange(n_atoms, dtype=_I64, device=dev)
    local = (
        atoms.expand(ref.n_poses, -1)
        if ligand_atom_map is None
        else ligand_atom_map[:, :n_atoms].to(dev)
    )
    tgt = _local_atom_offsets(ref, lb, local_atoms=atoms[None, :])
    src = _local_atom_offsets(
        search, layout.ligand_block, local_atoms=local.clamp(min=0)
    )
    coords = ref.coords.clone()
    coords[rows, tgt] = torch.where(
        (local >= 0)[..., None], search.coords[rows, src], coords[rows, tgt]
    )
    if layout.sidechain_atoms:
        ok = _same(layout.sidechain_atoms[0][1], layout.sidechain_atoms[0][0])
        for sb, rb, _ in layout.sidechain_atoms[1:]:
            ok = ok & _same(rb, sb)
        if not ok.all():
            raise ValueError("sidechain and reference block types must match")
        for sb, rb, la in layout.sidechain_atoms:
            la = la.to(dev)[None, :]
            coords[rows, _local_atom_offsets(ref, rb, local_atoms=la)] = search.coords[
                rows, _local_atom_offsets(search, sb, local_atoms=la)
            ]
    return attr.evolve(ref, coords=coords)


def _unit_vectors(
    count: int, *, dtype: torch.dtype, device: torch.device, generator: torch.Generator
) -> torch.Tensor:
    v = torch.randn((count, 3), dtype=dtype, device=device, generator=generator)
    return v / torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp_min(
        torch.finfo(dtype).tiny
    )


def _canonicalize_genes(genes: torch.Tensor) -> torch.Tensor:
    """Wrap only logical torsions to ``(-pi, pi]``; preserve all six freed jump DOFs."""
    w = torch.remainder(genes[:, 6:] + math.pi, 2 * math.pi) - math.pi
    w = w.masked_fill(w == -math.pi, math.pi)
    return torch.cat((genes[:, :6], w), dim=1)


def _zyx_rotation_matrix(euler: torch.Tensor) -> torch.Tensor:
    """Build tmol's row-vector ZYX rotation matrix from ``[..., 3]`` angles."""
    a, b, g = torch.unbind(euler, dim=-1)
    si, sj, sk = torch.sin(a), torch.sin(b), torch.sin(g)
    ci, cj, ck = torch.cos(a), torch.cos(b), torch.cos(g)
    entries = (
        cj * ck,
        cj * sk,
        -sj,
        sj * si * ck - ci * sk,
        sj * si * sk + ci * ck,
        cj * si,
        sj * ci * ck + si * sk,
        sj * ci * sk - si * ck,
        cj * ci,
    )
    return torch.stack(entries, dim=-1).reshape(euler.shape[:-1] + (3, 3))


def _rotation_matrix_to_zyx(rotation: torch.Tensor) -> torch.Tensor:
    """Invert ``_zyx_rotation_matrix`` with common.hh's canonical branch."""
    x, y, z = rotation.unbind(-2)
    xx, xy, xz = x.unbind(-1)
    cy = torch.sqrt(xx**2 + xy**2)
    sing = cy < 1.0e-6
    alpha = torch.where(
        sing, torch.atan2(-z[..., 1], y[..., 1]), torch.atan2(y[..., 2], z[..., 2])
    )
    gamma = torch.where(sing, torch.zeros_like(cy), torch.atan2(xy, xx))
    return torch.stack((alpha, torch.atan2(-xz, cy), gamma), dim=-1)


def _quaternion_rotation_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Build Rosetta's column-vector rotation matrix from ``[..., w,x,y,z]``."""
    w, x, y, z = torch.unbind(quaternion, dim=-1)
    entries = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    return torch.stack(entries, dim=-1).reshape(quaternion.shape[:-1] + (3, 3))


def _apply_rosetta_rotation_mutation(
    parent_euler: torch.Tensor, axis: torch.Tensor, angle: torch.Tensor
) -> torch.Tensor:
    """Left-compose Rosetta's ``(cos(a), sin(a)*axis)`` perturbation."""
    q = torch.cat((torch.cos(angle)[..., None], torch.sin(angle)[..., None] * axis), -1)
    parent = _zyx_rotation_matrix(parent_euler).transpose(-1, -2)
    return _rotation_matrix_to_zyx(
        (_quaternion_rotation_matrix(q) @ parent).transpose(-1, -2)
    )


def _random_quaternions(
    n: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
    w_first: bool = True,
) -> torch.Tensor:
    """Shoemake uniform random unit quaternions on SO(3)."""
    u1, u2, u3 = torch.rand(
        (n, 3), dtype=dtype, device=device, generator=generator
    ).unbind(1)
    u2, u3 = 2 * math.pi * u2, 2 * math.pi * u3
    r, s = torch.sqrt(1 - u1), torch.sqrt(u1)
    a, b, c, d = (
        r * torch.sin(u2),
        r * torch.cos(u2),
        s * torch.sin(u3),
        s * torch.cos(u3),
    )
    return torch.stack((d, a, b, c) if w_first else (a, b, c, d), dim=1)


def _random_rotation_genes(n: int, **sampling) -> torch.Tensor:
    q = _random_quaternions(n, **sampling)
    return _rotation_matrix_to_zyx(_quaternion_rotation_matrix(q).transpose(-1, -2))


def _sample_groups(genes, groups, ligand_groups, rate, generator):
    """Sample one decision per group. Ungrouped genes need no index gather."""
    rows, count, cols = genes.shape[0], genes.shape[1] - 6, slice(None)
    if groups is not None:
        if tuple(groups.shape) != (count,):
            raise ValueError("torsion groups must label every torsion gene column")
        cached = getattr(groups, "_tmol_n_groups", None)
        count = (
            cached[1]
            if cached is not None and cached[0] == getattr(groups, "_version", None)
            else int(groups.max()) + 1
        )
        cols = groups.to(device=genes.device, dtype=_I64)
    mask = torch.rand((rows, count), device=genes.device, generator=generator) < rate
    return cols, mask, count if ligand_groups is None else ligand_groups


def _forced_group_mask(mask, force, n_forced, generator):
    idx = torch.randint(
        n_forced, (mask.shape[0], 1), device=mask.device, generator=generator
    )
    return torch.zeros_like(mask).scatter_(1, idx, force[:, None])


def mutate(
    genes: torch.Tensor,
    *,
    generator: torch.Generator,
    rtmutation_rate: float = 0.5,
    torsmutation_rate: float = 0.1,
    translation_width: float = 2.0,
    rotation_width: float = math.radians(60.0),
    torsion_width: float = math.radians(120.0),
    groups: torch.Tensor | None = None,
    n_ligand_groups: int | None = None,
    mutable_groups: int | None = None,
    rotamers: "RotamerGeneLibrary | None" = None,
) -> torch.Tensor:
    """Mutate a gene batch with Rosetta's rigid-body-or-chi semantics."""
    n, n_dof = genes.shape
    dev, dt = genes.device, genes.dtype
    samp = dict(dtype=dt, device=dev, generator=generator)
    rand_rt = torch.rand((n,), device=dev, generator=generator) < rtmutation_rate
    out = genes.clone()

    t_axis = _unit_vectors(n, **samp)
    out[:, :3] += (
        rand_rt[:, None] * t_axis * (torch.rand((n, 1), **samp) * translation_width)
    )
    if rotation_width > math.pi:
        mrot = _random_rotation_genes(n, w_first=False, **samp)
    else:
        r_axis = _unit_vectors(n, **samp)
        mrot = _apply_rosetta_rotation_mutation(
            genes[:, 3:6], r_axis, rotation_width * torch.randn((n,), **samp)
        )
    out[:, 3:6] = torch.where(rand_rt[:, None], mrot, genes[:, 3:6])

    if n_tor := n_dof - 6:
        cgrp, mgrp, n_forced = _sample_groups(
            genes, groups, n_ligand_groups, torsmutation_rate, generator
        )
        mgrp &= ~rand_rt[:, None]
        if mutable_groups is not None:
            mgrp[:, mutable_groups:] = False
        if n_forced:
            mgrp |= _forced_group_mask(
                mgrp, ~rand_rt & ~torch.any(mgrp, dim=1), n_forced, generator
            )
        u = torch.rand((n, n_tor), **samp)
        mtor = (
            2 * math.pi * u
            if torsion_width > math.pi
            else genes[:, 6:] + torsion_width * (1 - 2 * u)
        )
        if rotamers is not None and rotamers.n_sidechain_columns:
            mtor = mtor.clone()
            mtor[:, -rotamers.n_sidechain_columns :] = rotamers.draw(
                n, generator=generator, dtype=dt
            )
        out[:, 6:] = torch.where(mgrp[:, cgrp], mtor, genes[:, 6:])
    return _canonicalize_genes(out)


def crossover(
    parent1: torch.Tensor,
    parent2: torch.Tensor,
    *,
    generator: torch.Generator,
    groups: torch.Tensor | None = None,
    n_ligand_groups: int | None = None,
) -> torch.Tensor:
    """Uniform crossover with rigid body inherited as one indivisible unit."""
    if parent1.shape[1] < 6:
        raise ValueError("crossover genes need a six-value rigid body")
    n, n_dof = parent1.shape
    take_rb = torch.rand((n, 1), device=parent1.device, generator=generator) < 0.5
    out = torch.empty_like(parent1)
    out[:, :6] = torch.where(take_rb, parent1[:, :6], parent2[:, :6])
    if n_dof > 6:
        cgrp, tgrp, n_forced = _sample_groups(
            parent1, groups, n_ligand_groups, 0.5, generator
        )
        if n_forced:
            tgrp &= ~_forced_group_mask(
                tgrp, torch.all(tgrp, dim=1), n_forced, generator
            )
        out[:, 6:] = torch.where(tgrp[:, cgrp], parent1[:, 6:], parent2[:, 6:])
    return _canonicalize_genes(out)


def _retain_inactive_torsions(genes, previous, valid):
    """Hold columns absent from a pose's block type at their previous values."""
    return torch.cat(
        (genes[:, :6], torch.where(valid, genes[:, 6:], previous[:, 6:])), 1
    )


def next_generation(
    genes: torch.Tensor,
    npoolout: int,
    pmut: float,
    *,
    generator: torch.Generator,
    groups: torch.Tensor | None = None,
    n_ligand_groups: int | None = None,
    mutable_groups: int | None = None,
    rotamers: "RotamerGeneLibrary | None" = None,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Create offspring by cyclic parent assignment and mutation/crossover.

    This is the batched equivalent of ``GAOptimizer.cc:220-258``. Parent ``i``
    cycles modulo the input pool; mutation is chosen with ``pmut`` and a
    crossover partner is sampled uniformly from every other parent.
    ``valid`` marks each parent's live torsion columns; the rest are held.
    """
    npoolin, dev = genes.shape[0], genes.device
    pidx = torch.arange(npoolout, dtype=_I64, device=dev) % npoolin
    parents = genes[pidx]
    mchoice = torch.rand((npoolout,), device=dev, generator=generator) <= pmut
    if npoolin == 1:
        mchoice, partners = torch.ones_like(mchoice), parents
    else:
        qidx = torch.randint(npoolin - 1, (npoolout,), device=dev, generator=generator)
        partners = genes[qidx + (qidx >= pidx).to(_I64)]
    inh = dict(generator=generator, groups=groups, n_ligand_groups=n_ligand_groups)
    children = torch.where(
        mchoice[:, None],
        mutate(parents, mutable_groups=mutable_groups, rotamers=rotamers, **inh),
        crossover(parents, partners, **inh),
    )
    return (
        children
        if valid is None
        else _retain_inactive_torsions(children, parents, valid[pidx])
    )


def _metal_reachable(
    ps: PoseStack, lb: int, tolerance: float, metals: Sequence[int]
) -> torch.Tensor:
    """[pose] whether redetection could change this pose's ligand bonds."""
    bound = (ps.inter_residue_connections64[:, lb, :, 0] >= 0).any(1)
    if not metals:
        return bound
    if any(_is_metal_cluster(ps.block_type(0, b)) for b in metals):
        return torch.ones_like(bound)
    pbt, dev = ps.packed_block_types, ps.device
    dtypes = {t.name for t in pbt.chem_db.atom_types if t.is_metal_donor}
    pres, inv = numpy.unique(ps.block_type_ind64[:, lb].tolist(), return_inverse=True)
    drows = numpy.zeros((len(pres), int(pbt.host_data.n_atoms[pres].max())), dtype=bool)
    for row, idx in zip(drows, pres):
        bt = pbt.active_block_types[idx]
        names = {
            a.name
            for r in pbt.chem_db.residues
            if r.io_equiv_class == bt.io_equiv_class
            for a in r.atoms
            if a.atom_type in dtypes
        }
        atoms = bt.atoms[: bt.n_atoms]
        row[: len(atoms)] = [a.name in names for a in atoms]
    donors = torch.as_tensor(drows[inv], device=dev)
    rows, offs = _pose_indices(ps)[:, None], ps.block_coord_offset64
    idx = (offs[:, lb, None] + torch.arange(donors.shape[1], device=dev)).clamp(
        max=ps.max_n_pose_atoms - 1
    )
    matoms = [
        offs[:, b] + bt.atom_to_idx[s.metal_atom]
        for b in metals
        for bt in (ps.block_type(0, b),)
        for s in bt.metal_sites
    ]
    dist = torch.cdist(
        ps.coords[rows, idx].to(torch.float32),
        ps.coords[rows, torch.stack(matoms, 1)].to(torch.float32),
    )
    return bound | (
        (dist <= _max_metal_donor_distance() + tolerance).any(2) & donors
    ).any(1)


def detect_metal_variants(
    pose_stack: PoseStack,
    layout: LigandGeneLayout,
    backend: ScoringBackend,
    *,
    tolerance: float = 0.55,
    metal_weight: float = 1.0,
) -> tuple[PoseStack, LigandGeneLayout]:
    """Redeclare the ligand's metal bonds from this pool's geometry."""
    ps, lb = pose_stack, layout.docking_dofs.ligand_block
    det, metals = ps, metal_blocks(ps, 0)
    no_conn = layout.ligand_has_no_connections and layout._same_template_tensor(
        ps, "inter_residue_connections", 2
    )
    if metals or not no_conn:
        poses = torch.nonzero(_metal_reachable(ps, lb, tolerance, metals)).squeeze(-1)
        if poses.numel():
            full = poses.numel() == ps.n_poses
            sub = ps if full else select_poses(ps, poses)
            prot = torch.zeros_like(sub.block_type_ind, dtype=torch.bool)
            prot[:, lb] = True
            redet = redetect_metal_coordination(
                sub,
                tolerance=tolerance,
                drop_existing=(lb,),
                only_donor_blocks=(lb,),
                protonated_donors=prot,
            )
            if full:
                det = redet
            elif redet is not sub:
                det = replace_poses(ps, poses, redet)

    variants = layout.variants
    if not (det is ps and layout._same_template_tensor(det, "block_type_ind", 0)):
        bts, pres = _host_block_types(det, lb)
        if missing := [i for i in pres if i not in variants.dofs]:
            ref_pose, sc = (
                layout._reference_pose(det),
                layout.docking_dofs.sidechain_blocks,
            )
            for idx in missing:
                vdofs = variant_docking_dofs(
                    backend, ref_pose.split(bts.index(idx)), lb, sc, det.n_poses
                )
                bt = det.packed_block_types.active_block_types[idx]
                variants = variants.with_variant(vdofs, idx, bt, det.device)
    if variants is not layout.variants:
        backend.set_ligand_variants(variants, det)
    backend.apply_pose_variants(det)
    backend.set_metal_term(det, metal_weight)
    return det, (layout if det is ps else layout.rebound(det, variants))


_TABLE_POSE_BUDGET = 4096


def _population_layout(pop, single_dofs):
    return LigandGeneLayout.from_pose_stack(
        pop, repeat_docking_dofs(single_dofs, pop.n_poses)
    )


def optimize_generation(
    genes: torch.Tensor,
    layout: LigandGeneLayout,
    backend: ScoringBackend,
    *,
    maxiter: int,
    rotamers: "RotamerGeneLibrary | None" = None,
    pack_outer: int = PACK_OUTER,
    pack_inner_mult: float = PACK_INNER_MULT,
    pack_table_layout: "LigandGeneLayout | None" = None,
    pack_table_cache: dict | None = None,
    ramp: tuple[float, ...] = (1.0,),
    generator: torch.Generator | None = None,
) -> GAPool:
    """Optionally pack rotamers along ``ramp``, then locally minimize the population."""
    if rotamers is not None:
        if generator is None:
            raise ValueError("rotamer packing needs a random generator")
        for rep_scale in ramp:
            rk = float(rep_scale)
            with backend.rep_scale(rep_scale):
                genes, built = pack_candidates(
                    genes,
                    layout,
                    backend,
                    rotamers,
                    generator=generator,
                    outer=pack_outer,
                    inner_mult=pack_inner_mult,
                    table=(
                        None if pack_table_cache is None else pack_table_cache.get(rk)
                    ),
                    table_layout=pack_table_layout,
                )
                if pack_table_cache is not None:
                    pack_table_cache[rk] = built
            if rep_scale != ramp[-1]:
                genes = optimize_generation(
                    genes, layout, backend, maxiter=maxiter
                ).genes

    raw = layout.raw_dofs_from_genes(genes)
    res = backend.minimize(
        layout._pose_stack_from_raw_dofs(raw),
        layout.docking_dofs,
        maxiter=maxiter,
        initial_raw_dofs=raw,
    )
    if not isinstance(res, MinimizationResult):
        raise TypeError(
            "GA backends must return MinimizationResult with optimizer genes"
        )
    minimized, opt = res.pose_stack, res.genes
    if opt is None:
        raise ValueError("GA minimization did not return a freed-DOF gene")
    if opt.shape != genes.shape:
        raise ValueError(
            f"backend.minimize returned genes with shape {tuple(opt.shape)}; expected {tuple(genes.shape)}"
        )
    if opt.device != genes.device:
        raise ValueError("minimized genes moved to a different device")
    if opt.dtype != genes.dtype:
        raise ValueError("minimized genes changed dtype")
    if not layout.index.all_torsions_valid:
        opt = _retain_inactive_torsions(opt, genes, layout.torsion_valid)
    energies = backend.score(minimized) if res.energies is None else res.energies
    if energies.shape != (genes.shape[0],):
        raise ValueError(
            f"backend.score returned {tuple(energies.shape)}; expected {(genes.shape[0],)}"
        )
    return GAPool(opt.detach(), minimized, energies.detach(), genes.shape[0])


def _update_pool_impl(
    parents: GAPool,
    offspring: GAPool,
    layout: LigandGeneLayout,
    *,
    npool: int,
    rmsdthreshold: float,
    sync_n_diverse: bool = True,
) -> tuple[GAPool, torch.Tensor]:
    off_ps, par_ps = offspring.pose_stack, parents.pose_stack
    genes = torch.cat((offspring.genes, parents.genes), 0)
    energies = torch.cat((offspring.energies, parents.energies), 0)
    coords = torch.cat([layout.ligand_heavy_coords(ps) for ps in (off_ps, par_ps)])
    if genes.shape[0] <= npool:
        raise ValueError("combined parent and offspring pools must exceed npool")
    sel, count = select_diverse_low_energy(
        energies, coords, npool=npool, rmsdthreshold=rmsdthreshold
    )
    if (
        isinstance(layout, LigandGeneLayout)
        and layout.uniform_template
        and off_ps.n_poses == par_ps.n_poses == npool
        and off_ps.constraint_set is par_ps.constraint_set is None
        and not off_ps.split_block_mapping
        and not par_ps.split_block_mapping
        and off_ps.coords.shape[1] == par_ps.coords.shape[1]
        and layout._same_template_topology(off_ps)
        and layout._same_template_topology(par_ps)
    ):
        sel_ps = attr.evolve(
            par_ps, coords=torch.cat((off_ps.coords, par_ps.coords))[sel]
        )
    else:
        dt = torch.promote_types(off_ps.coords.dtype, par_ps.coords.dtype)
        if off_ps.coords.dtype != dt:
            off_ps = attr.evolve(off_ps, coords=off_ps.coords.to(dt))
        cands = PoseStackBuilder.from_poses([off_ps, par_ps], device=par_ps.device)
        if cands.constraint_set is not None or cands.split_block_mapping:
            sel_ps = attr.evolve(
                PoseStackBuilder.from_poses(
                    [cands.split(i) for i in sel.tolist()], device=cands.device
                ),
                coords=cands.coords[sel],
            )
        else:
            sel_ps = select_poses(cands, sel)
    return (
        GAPool(
            genes[sel], sel_ps, energies[sel], int(count) if sync_n_diverse else 0, sel
        ),
        count,
    )


def update_pool(
    parents: GAPool,
    offspring: GAPool,
    layout: LigandGeneLayout,
    *,
    npool: int,
    rmsdthreshold: float,
) -> GAPool:
    """Keep RMS-diverse genes in energy order, then fill from rejected poses."""
    return _update_pool_impl(
        parents, offspring, layout, npool=npool, rmsdthreshold=rmsdthreshold
    )[0]


def _ligand_centroids(layout, genes):
    return layout.ligand_heavy_coords(layout.pose_stack_from_genes(genes)).mean(dim=1)


def _random_initial_genes(
    layout: LigandGeneLayout,
    *,
    pocket_bounds: torch.Tensor | None,
    placement: RandomPlacement,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample random centroid, uniform SO(3) orientation, and ligand torsions."""
    out = layout.genes_from_raw_dofs(layout.base_raw_dofs)
    npool = out.shape[0]
    if pocket_bounds is None:
        heavy, pad = (
            layout.ligand_heavy_coords(layout.template)[0],
            placement.pocket_padding_angstrom,
        )
        bounds = torch.stack((heavy.amin(0) - pad, heavy.amax(0) + pad))
    else:
        bounds = torch.as_tensor(
            pocket_bounds,
            dtype=layout.base_raw_dofs.dtype,
            device=layout.template.device,
        )
    samp = dict(dtype=out.dtype, device=out.device, generator=generator)
    target = bounds[0] + torch.rand((npool, 3), **samp) * (bounds[1] - bounds[0])
    out[:, 3:6] = _random_rotation_genes(npool, **samp)
    if nr := layout.n_ligand_torsions:
        out[:, 6 : 6 + nr] = 2 * math.pi * torch.rand((npool, nr), **samp) - math.pi
    out = _canonicalize_genes(out)
    out[:, :3] += target - _ligand_centroids(layout, out)
    return out


def _initial_genes(init, layout, sp, sb, schedule, generator, opts) -> torch.Tensor:
    bounds, rplace, mol2, n_conf, seed_frac, ewin, crmsd, aligner = opts
    if init == "jitter":
        pert = schedule.initial_perturbation
        genes = layout._recover_genes(layout.template, layout.base_raw_dofs)
        jit = (
            2
            * torch.rand(
                genes.shape, dtype=genes.dtype, device=genes.device, generator=generator
            )
            - 1
        )
        jit[0] = 0
        for cols, scale in (
            (slice(0, 3), pert.translation_angstrom),
            (slice(3, 6), pert.rotation_radians),
            (slice(6, None), pert.torsion_radians),
        ):
            genes[:, cols] += jit[:, cols] * scale
        return _canonicalize_genes(genes)

    lib = None
    if init == "conformer":
        if mol2 is None:
            logger.warning(
                "conformer initialization requested without ligand_mol2; falling back to blind random initialization"
            )
        else:
            try:
                lib = generate_conformer_library(
                    mol2,
                    sp.block_type(0, 0),
                    sp.packed_block_types,
                    n_conformers=n_conf,
                    energy_window=ewin,
                    cluster_rmsd=crmsd,
                )
            except Exception as exc:
                logger.warning(
                    "ligand conformer generation failed (%s: %s); falling back to blind random initialization",
                    type(exc).__name__,
                    exc,
                )
    place = dict(pocket_bounds=bounds, generator=generator)
    genes = _random_initial_genes(layout, placement=rplace, **place)
    if lib is not None and (ns := _seed_count(seed_frac, genes.shape[0])):
        tmpl = layout.template
        rows = torch.arange(1, ns + 1, device=tmpl.device)
        coords = tmpl.coords.clone()
        lc = torch.as_tensor(lib.coords, dtype=tmpl.coords.dtype, device=tmpl.device)
        coords[
            rows[:, None],
            tmpl.block_coord_offset64[rows, layout.docking_dofs.ligand_block, None]
            + layout.ligand_local_atoms[rows],
        ] = lc[(rows - 1) % lc.shape[0]]
        del lc
        cg = layout.genes_from_pose_stack(attr.evolve(tmpl, coords=coords))
        del coords
        seeded, tor = genes.clone(), slice(6, 6 + layout.n_ligand_torsions)
        seeded[rows, tor] = cg[rows, tor]
        seeded[rows, :3] += (
            _ligand_centroids(layout, genes)[rows]
            - _ligand_centroids(layout, seeded)[rows]
        )
        return seeded
    if init not in ("random", "conformer"):
        return aligner.seed_genes(layout, sb, genes, **place)
    return genes


def _ranked_result(ref, view, layout, pool, best_hist, div_hist) -> GAResult:
    """Rank the candidate population and construct the single best pose."""
    sp, order = view.pose_stack, torch.argsort(pool.energies)
    re, rg = pool.energies[order].unsqueeze(0), pool.genes[order].unsqueeze(0)
    best = int(order[0])
    win = pool.pose_stack.split(best)
    same = torch.equal(win.block_type_ind64, sp.block_type_ind64) and torch.equal(
        win.inter_residue_connections64, sp.inter_residue_connections64
    )
    pa = layout.ligand_local_atoms
    if not layout._same_template_tensor(pool.pose_stack, "block_type_ind", 0):
        pa = torch.stack(
            [
                layout.variants.atom_map[int(b)]
                for b in pool.pose_stack.block_type_ind64[:, view.ligand_block].tolist()
            ]
        )
    best_ps = _place_ligand_in_reference(
        ref,
        attr.evolve(
            sp if same else win,
            coords=pool.pose_stack.coords[order[:1]].detach().clone(),
        ),
        view,
        ligand_atom_map=pa[best : best + 1],
    )
    return GAResult(
        pool,
        torch.stack(best_hist),
        tuple(div_hist),
        rg,
        re,
        rg[:, 0],
        re[:, 0],
        best_ps,
        pa,
    )


def run_docking(
    pose_stack: PoseStack,
    backend: ScoringBackend,
    *,
    schedule: GASchedule = GASchedule(),
    seed: int = 0,
    initialization: Literal["random", "jitter", "conformer", "aligner"] = "random",
    pocket_bounds: torch.Tensor | None = None,
    random_placement: RandomPlacement = RandomPlacement(),
    ligand_mol2: str | Path | None = None,
    n_conformers: int = 200,
    seed_fraction: float = 0.5,
    energy_window: float = 20.0,
    cluster_rmsd: float = 0.5,
    ligand_aligner: LigandAligner = LigandAligner(),
    finalize: bool | "RefineProtocol" = False,
    top_k: int | None = None,
) -> DockingResult:
    """Dock the backend's ligand into ``pose_stack`` with a genetic algorithm."""
    if pose_stack.n_poses != 1:
        raise ValueError("pose_stack must contain one reference pose")
    if isinstance(backend, ExactBackend) and backend.sidechain_blocks:
        raise ValueError(
            "Flexible sidechain docking requires GridBackend. "
            "Use ExactBackend with a fixed receptor."
        )
    grids = getattr(backend, "grids", None)
    if (
        grids is not None
        and pose_stack.device.type == "cpu"
        and (gdev := grids.fa_atr.device).type != "cpu"
    ):
        logger.warning(
            "grids are on %s but pose_stack is on cpu, so the genetic algorithm "
            "will run on the cpu; pass pose_stack.to('%s') to search on %s",
            gdev,
            gdev.type,
            gdev,
        )
    if initialization == "aligner" and not isinstance(backend, GridBackend):
        raise ValueError(
            'initialization="aligner" needs a GridBackend; the other '
            "initializations work with any backend"
        )
    ref = released_ligand(pose_stack, backend.ligand_block)
    view = search_layout(ref, backend)
    sp, sb, npool = view.pose_stack, view.backend, schedule.npool
    single_dofs = view.docking_dofs or build_ligand_docking_dofs(
        sp, view.ligand_block, sidechain_blocks=view.sidechain_blocks
    )
    layout = _population_layout(repeat_pose_stack(sp, npool), single_dofs)
    gen = torch.Generator(device=ref.device).manual_seed(seed)
    genes = _initial_genes(
        initialization,
        layout,
        sp,
        sb,
        schedule,
        gen,
        (
            pocket_bounds,
            random_placement,
            ligand_mol2,
            n_conformers,
            seed_fraction,
            energy_window,
            cluster_rmsd,
            ligand_aligner,
        ),
    )
    rotamers = groups = table_layout = None
    if view.sidechain_blocks:
        bg = layout.genes_from_raw_dofs(layout.base_raw_dofs)
        rotamers = build_rotamer_gene_library(
            sp,
            layout.docking_dofs,
            bg[0, 6 + layout.n_ligand_torsions :],
            backend.param_db,
        )
        del bg
        groups = layout.torsion_groups
    if rotamers:
        n_rot = [int(v) for v in rotamers.n_rotamers.tolist()]
        stride = min(
            _TABLE_POSE_BUDGET // npool,
            max(1 + sum(n_rot), math.ceil(_schedule_pair_rows(n_rot)[0] / npool)),
        )
        if stride >= 2:
            table_layout = _population_layout(
                repeat_pose_stack(sp, stride * npool), single_dofs
            )
    gkw = dict(
        maxiter=schedule.maxiter,
        rotamers=rotamers,
        pack_outer=schedule.pack_outer,
        pack_inner_mult=schedule.pack_inner_mult,
        pack_table_layout=table_layout,
        pack_table_cache={},
        ramp=schedule.ramp,
        generator=gen,
    )
    metal_free = None

    def _detected(cg, cur):
        nonlocal metal_free
        if not schedule.detect_metal or (
            cur is metal_free
            and _template_versions(cur.template) == cur._template_versions
        ):
            return cur
        if not metal_blocks(cur.template, 0) and cur.ligand_has_no_connections:
            sb.apply_pose_variants(cur.template)
            sb.set_metal_term(cur.template, schedule.metal_weight)
            metal_free = cur
            return cur
        return detect_metal_variants(
            cur.pose_stack_from_genes(cg),
            cur,
            sb,
            tolerance=schedule.metal_tolerance,
            metal_weight=schedule.metal_weight,
        )[1]

    layout = _detected(genes, layout)
    pool = optimize_generation(genes, layout, sb, **gkw)
    best_hist, div_ts = [torch.min(pool.energies)], []

    for _ in range(schedule.generations):
        cg = next_generation(
            pool.genes,
            npool,
            schedule.pmut,
            generator=gen,
            groups=groups,
            n_ligand_groups=layout.n_ligand_torsions,
            mutable_groups=layout.n_ligand_torsions,
            valid=None if layout.index.all_torsions_valid else layout.torsion_valid,
        )
        layout = _detected(cg, layout)
        off = optimize_generation(cg, layout, sb, **gkw)
        pool, nd = _update_pool_impl(
            pool,
            off,
            layout,
            npool=npool,
            rmsdthreshold=schedule.rmsdthreshold,
            sync_n_diverse=False,
        )
        if not layout._same_template_connectivity(pool.pose_stack):
            layout = layout.rebound(pool.pose_stack)
        sb.apply_pose_variants(pool.pose_stack)
        best_hist.append(torch.min(pool.energies))
        div_ts.append(nd)

    div_hist: list[int] = []
    if div_ts:
        div_hist = [int(v) for v in torch.stack(div_ts).tolist()]
        pool = dataclass_replace(pool, n_diverse=div_hist[-1])

    ga_res = _ranked_result(ref, view, layout, pool, best_hist, div_hist)
    if finalize:
        from tmol.dock.finalization import finalize_ga_docking

        fin = finalize_ga_docking(
            ref,
            backend,
            ga_res,
            refine=None if finalize is True else finalize,
            top_k=top_k,
        )
        bf = select_poses(
            fin.pose_stack, torch.zeros(1, dtype=_I64, device=fin.pose_stack.device)
        )
        return DockingResult(
            attr.evolve(bf, coords=bf.coords.detach().clone()),
            fin.dG[:, 0],
            fin.genes[:, 0],
            fin.dG,
            fin.genes,
            ga_res,
            finalization=fin,
        )
    return DockingResult(
        ga_res.best_pose_stack,
        ga_res.best_energies,
        ga_res.best_genes,
        ga_res.ranked_energies,
        ga_res.ranked_genes,
        ga_res,
    )


__all__ = [
    "GAPool",
    "GAResult",
    "GASchedule",
    "DockingResult",
    "LigandGeneLayout",
    "RandomPlacement",
    "crossover",
    "ligand_heavy_atom_rms",
    "mutate",
    "next_generation",
    "optimize_generation",
    "run_docking",
    "SearchLayout",
    "search_layout",
    "select_pocket_residues",
    "update_pool",
]
