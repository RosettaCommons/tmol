"""Docking-only ligand rigid-body and torsional DOF setup.

This module deliberately lives under :mod:`tmol.dock`: resolving a logical
ligand chi from either end of its dihedral is a docking policy, not a change to
the residue type or to tmol's shared kinematic scan ordering.  In particular,
the resolver below stores its logical mapping only in the returned object.  A
``PoseStackKinematicsModule`` may lazily populate the ordinary kinematics
caches on block types and ``PackedBlockTypes``; the builder does not alter
existing cache contents, the default jump connection atom, or global
``MoveMap`` defaults.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Sequence

import attrs
import numpy
import torch

from tmol.kinematics.compiled._compiled_ops import _inverse_kin
from tmol.kinematics import BondDOFTypes, JumpDOFTypes, NodeType
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest
from tmol.kinematics._kinematics import MoveMap
from tmol.kinematics import PoseStackKinematicsModule
from tmol_core.pose.pose_stack import PoseStack
from tmol.score.gridscore._movable import (
    validated_sidechain_blocks,
)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _coord_dihedrals(a, b, c, d):
    """Measure dihedrals without down-casting float64 coordinates."""

    ba = a - b
    bc = c - b
    cd = d - c
    all_finite = (
        torch.isfinite(a).all(dim=1)
        & torch.isfinite(b).all(dim=1)
        & torch.isfinite(c).all(dim=1)
        & torch.isfinite(d).all(dim=1)
    )
    bc_norm = torch.linalg.vector_norm(bc, dim=1, keepdim=True)
    zero_bond = (bc_norm == 0) & all_finite.unsqueeze(1)
    safe_bc_norm = torch.where(zero_bond, torch.ones_like(bc_norm), bc_norm)
    unit_bc = torch.where(zero_bond, torch.zeros_like(bc), bc / safe_bc_norm)
    v = ba - torch.sum(ba * unit_bc, dim=1, keepdim=True) * unit_bc
    w = cd - torch.sum(cd * unit_bc, dim=1, keepdim=True) * unit_bc
    x = torch.sum(v * w, dim=1)
    y = torch.sum(torch.linalg.cross(unit_bc, v) * w, dim=1)
    zero_xy = (x == 0) & (y == 0) & all_finite
    degenerate = zero_bond.squeeze(1) | zero_xy
    safe_x = torch.where(degenerate, torch.ones_like(x), x)
    safe_y = torch.where(degenerate, torch.zeros_like(y), y)
    return torch.where(degenerate, torch.zeros_like(x), torch.atan2(safe_y, safe_x))


@dataclass(frozen=True)
class LigandTorsionDOF:
    """A docking-local logical-chi to raw-kinematic-DOF mapping.

    ``raw_atom`` is an atom index local to the ligand block.  Angles obey
    ``logical_chi = wrap(sign * raw_dof + offset[pose])``.  The per-pose
    offset is needed because raw internal-coordinate zero and named-dihedral
    zero use different frame conventions.
    """

    name: str
    torsion_index: int
    raw_atom: int
    dof_type: BondDOFTypes
    sign: int
    offset: torch.Tensor


@dataclass(frozen=True)
class SidechainTorsionDOF:
    """A receptor sidechain chi to raw-kinematic-DOF mapping."""

    block: int
    name: str
    torsion_index: int
    sc_torsion_index: int
    raw_atom: int
    dof_type: BondDOFTypes
    sign: int
    offset: torch.Tensor


@dataclass(frozen=True)
class LigandDockingDOFs:
    """Fold forest, MoveMap, and logical docking torsion mappings."""

    fold_forest: FoldForest
    move_map: MoveMap
    ligand_block: int
    torsions: tuple[LigandTorsionDOF, ...]
    sidechain_blocks: tuple[int, ...] = ()
    sidechain_torsions: tuple[SidechainTorsionDOF, ...] = ()


def _slot_map(
    entries: dict[str, int],
    union_names: tuple[str, ...],
    error_message: str,
    device: torch.device,
) -> tuple[tuple[int, ...], torch.Tensor]:
    extra = set(entries) - set(union_names)
    if extra:
        raise ValueError(f"{error_message}: {sorted(extra)}")
    host = tuple(entries.get(name, -1) for name in union_names)
    return host, torch.tensor(host, dtype=torch.int64, device=device)


@dataclass(frozen=True)
class LigandVariantDOFs:
    """One gene layout shared by every block type a ligand can take in a search."""

    atom_names: tuple[str, ...]
    torsion_names: tuple[str, ...]
    dofs: dict[int, LigandDockingDOFs]
    atom_map: dict[int, torch.Tensor]
    torsion_map: dict[int, torch.Tensor]
    _atom_map_host: dict[int, tuple[int, ...]] | None = field(
        default=None, kw_only=True, repr=False
    )
    _torsion_map_host: dict[int, tuple[int, ...]] | None = field(
        default=None, kw_only=True, repr=False
    )
    _reference_block_type_cache: int | None = field(
        default=None, kw_only=True, repr=False
    )

    def atom_map_host(self, block_type_index: int) -> tuple[int, ...]:
        """Host copy of ``atom_map[block_type_index]`` without syncing CUDA."""
        if self._atom_map_host and block_type_index in self._atom_map_host:
            return self._atom_map_host[block_type_index]
        return tuple(self.atom_map[block_type_index].tolist())

    def torsion_map_host(self, block_type_index: int) -> tuple[int, ...]:
        """Host copy of ``torsion_map[block_type_index]`` without syncing CUDA."""
        if self._torsion_map_host and block_type_index in self._torsion_map_host:
            return self._torsion_map_host[block_type_index]
        return tuple(self.torsion_map[block_type_index].tolist())

    @classmethod
    def single(
        cls,
        docking_dofs: LigandDockingDOFs,
        block_type_index: int,
        block_type,
        device: torch.device,
    ) -> "LigandVariantDOFs":
        """Wrap already-built DOFs as a one-entry table."""
        atom_names = tuple(a.name for a in block_type.atoms[: block_type.n_atoms])
        torsion_names = tuple(m.name for m in docking_dofs.torsions)
        n_a, n_t = len(atom_names), len(torsion_names)
        return cls(
            atom_names=atom_names,
            torsion_names=torsion_names,
            dofs={block_type_index: docking_dofs},
            atom_map={
                block_type_index: torch.arange(n_a, dtype=torch.int64, device=device)
            },
            torsion_map={
                block_type_index: torch.arange(n_t, dtype=torch.int64, device=device)
            },
            _atom_map_host={block_type_index: tuple(range(n_a))},
            _torsion_map_host={block_type_index: tuple(range(n_t))},
            _reference_block_type_cache=block_type_index,
        )

    def with_variant(
        self,
        docking_dofs: LigandDockingDOFs,
        block_type_index: int,
        block_type,
        device: torch.device,
    ) -> "LigandVariantDOFs":
        """This table plus one more block type, on the same gene columns."""
        names = tuple(a.name for a in block_type.atoms[: block_type.n_atoms])
        a_host, a_tensor = _slot_map(
            {name: i for i, name in enumerate(names)},
            self.atom_names,
            f"ligand block type {block_type_index} has atoms outside the union",
            device,
        )
        t_host, t_tensor = _slot_map(
            {m.name: i for i, m in enumerate(docking_dofs.torsions)},
            self.torsion_names,
            f"ligand block type {block_type_index} has torsions outside the union",
            device,
        )
        atom_map_host = {
            **{k: self.atom_map_host(k) for k in self.dofs},
            block_type_index: a_host,
        }
        torsion_map_host = {
            **{k: self.torsion_map_host(k) for k in self.dofs},
            block_type_index: t_host,
        }
        new_dofs = {**self.dofs, block_type_index: docking_dofs}
        ref_bt = max(new_dofs, key=lambda i: sum(a >= 0 for a in atom_map_host[i]))
        return LigandVariantDOFs(
            atom_names=self.atom_names,
            torsion_names=self.torsion_names,
            dofs=new_dofs,
            atom_map={**self.atom_map, block_type_index: a_tensor},
            torsion_map={**self.torsion_map, block_type_index: t_tensor},
            _atom_map_host=atom_map_host,
            _torsion_map_host=torsion_map_host,
            _reference_block_type_cache=ref_bt,
        )

    @property
    def reference(self) -> LigandDockingDOFs:
        """The widest variant's DOFs; its fold forest and move map are shared."""
        return self.dofs[self.reference_block_type]

    @property
    def reference_block_type(self) -> int:
        if self._reference_block_type_cache is not None:
            return self._reference_block_type_cache
        if len(self.dofs) == 1:
            return next(iter(self.dofs))
        return max(self.dofs, key=lambda i: int((self.atom_map[i] >= 0).sum()))


def _map_docking_dofs(
    docking_dofs: LigandDockingDOFs,
    edges: numpy.ndarray,
    map_tensor,
) -> LigandDockingDOFs:
    move_map = copy.copy(docking_dofs.move_map)
    for attribute in attrs.fields(type(move_map)):
        value = getattr(move_map, attribute.name)
        if isinstance(value, torch.Tensor):
            setattr(move_map, attribute.name, map_tensor(value))
    return replace(
        docking_dofs,
        fold_forest=FoldForest.from_edges(edges),
        move_map=move_map,
        torsions=tuple(
            replace(t, offset=map_tensor(t.offset)) for t in docking_dofs.torsions
        ),
        sidechain_torsions=tuple(
            replace(t, offset=map_tensor(t.offset))
            for t in docking_dofs.sidechain_torsions
        ),
    )


def repeat_docking_dofs(
    docking_dofs: LigandDockingDOFs, n_poses: int
) -> LigandDockingDOFs:
    """``n_poses`` copies of DOFs built on a single pose."""
    forest = docking_dofs.fold_forest
    if forest.edges.shape[0] != 1:
        raise ValueError("only DOFs built on a single pose can be repeated")
    return _map_docking_dofs(
        docking_dofs,
        numpy.repeat(forest.edges, n_poses, 0),
        lambda value: value.repeat((n_poses,) + (1,) * (value.ndim - 1)),
    )


def select_docking_dofs(
    docking_dofs: LigandDockingDOFs, indices: Sequence[int]
) -> LigandDockingDOFs:
    """Gather per-pose DOF rows at ``indices`` without rebuilding kinematics."""
    idx_np = numpy.asarray(indices, dtype=numpy.int64)
    idx_by_device: dict[torch.device, torch.Tensor] = {}

    def _gather(value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 0:
            return value
        if value.shape[0] == 1:
            return value.expand((len(idx_np),) + value.shape[1:]).clone()
        idx = idx_by_device.get(value.device)
        if idx is None:
            idx = torch.tensor(idx_np, dtype=torch.int64, device=value.device)
            idx_by_device[value.device] = idx
        return value[idx]

    return _map_docking_dofs(
        docking_dofs,
        docking_dofs.fold_forest.edges[idx_np],
        _gather,
    )


def per_pose_fold_forest_and_move_map(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=()
) -> tuple[FoldForest, MoveMap]:
    """Docking fold forest and move map for poses whose ligand forms differ."""
    sidechain_blocks = tuple(sidechain_blocks)
    types = pose_stack.block_type_ind64[:, ligand_block]
    present = sorted(set(types.tolist()))
    if len(present) == 1:
        dofs = build_ligand_docking_dofs(
            pose_stack, ligand_block, sidechain_blocks=sidechain_blocks
        )
        return dofs.fold_forest, dofs.move_map
    built = {
        index: build_ligand_docking_dofs(
            pose_stack.split(int(torch.nonzero(types == index)[0])),
            ligand_block,
            sidechain_blocks=sidechain_blocks,
        )
        for index in present
    }
    host_types = types.tolist()
    width = max(d.fold_forest.edges.shape[1] for d in built.values())
    edges = numpy.full((pose_stack.n_poses, width, 4), -1, dtype=numpy.int64)
    for pose, index in enumerate(host_types):
        own = built[index].fold_forest.edges[0]
        edges[pose, : own.shape[0]] = own
    move_map = copy.copy(built[present[0]].move_map)
    for attribute in attrs.fields(type(move_map)):
        if isinstance(getattr(move_map, attribute.name), torch.Tensor):
            setattr(
                move_map,
                attribute.name,
                torch.cat(
                    [
                        getattr(built[index].move_map, attribute.name)
                        for index in host_types
                    ]
                ),
            )
    return FoldForest.from_edges(edges), move_map


def merge_ligand_variant_dofs(
    dofs: dict[int, LigandDockingDOFs], block_types, device: torch.device
) -> LigandVariantDOFs:
    """Lay already-built per-variant DOFs onto the widest variant's slots."""
    atoms = {
        index: tuple(
            a.name for a in block_types[index].atoms[: block_types[index].n_atoms]
        )
        for index in dofs
    }
    widest = max(atoms, key=lambda i: len(atoms[i]))
    atom_names = atoms[widest]
    torsion_names = tuple(m.name for m in dofs[widest].torsions)
    atom_map: dict[int, torch.Tensor] = {}
    torsion_map: dict[int, torch.Tensor] = {}
    atom_map_host: dict[int, tuple[int, ...]] = {}
    torsion_map_host: dict[int, tuple[int, ...]] = {}
    for index, names in atoms.items():
        atom_map_host[index], atom_map[index] = _slot_map(
            {name: i for i, name in enumerate(names)},
            atom_names,
            f"ligand block type {index} has atoms the widest one lacks",
            device,
        )
        torsion_map_host[index], torsion_map[index] = _slot_map(
            {m.name: i for i, m in enumerate(dofs[index].torsions)},
            torsion_names,
            f"ligand block type {index} has torsions the widest one lacks",
            device,
        )
    return LigandVariantDOFs(
        atom_names=atom_names,
        torsion_names=torsion_names,
        dofs=dofs,
        atom_map=atom_map,
        torsion_map=torsion_map,
        _atom_map_host=atom_map_host,
        _torsion_map_host=torsion_map_host,
        _reference_block_type_cache=widest,
    )


@dataclass(frozen=True)
class GeneIndex:
    """Where each gene (six jump DOFs, then logical chis) sits in the raw DOFs."""

    jump_nodes: torch.Tensor  # [pose] kinematic node of the ligand jump
    torsion_nodes: torch.Tensor  # [pose, chi]
    torsion_dof_types: torch.Tensor  # [pose, chi]
    torsion_signs: torch.Tensor  # [pose, chi]
    torsion_offsets: torch.Tensor  # [pose, chi]
    ligand_nodes: torch.Tensor  # [pose, ligand atom]
    #: Columns a pose's own ligand block type holds. A pose whose ligand
    #: deprotonated on binding a metal loses that hydroxyl's rotor, so the gene
    #: columns are the union over block types and the rest ride along frozen.
    torsion_valid: torch.Tensor  # [pose, chi]
    all_torsions_valid: bool = field(default=False, kw_only=True)

    @classmethod
    def build(
        cls,
        pose_stack: PoseStack,
        docking_dofs: LigandDockingDOFs,
        forest,
        dof_mask: torch.Tensor,
        dtype: torch.dtype,
        ligand_nodes: torch.Tensor | None = None,
        *,
        id_to_node: torch.Tensor | None = None,
    ) -> "GeneIndex":
        """Index a population whose poses all hold one ligand block type."""
        block_type_index = int(
            pose_stack.block_type_ind64[0, docking_dofs.ligand_block]
        )
        block_type = pose_stack.packed_block_types.active_block_types[block_type_index]
        return cls.build_union(
            pose_stack,
            LigandVariantDOFs.single(
                docking_dofs, block_type_index, block_type, pose_stack.device
            ),
            forest,
            dof_mask,
            dtype,
            ligand_nodes,
            id_to_node=id_to_node,
        )

    @staticmethod
    def _jump_nodes(pose_stack: PoseStack, forest, dof_mask: torch.Tensor):
        """The kinematic node of each pose's movable ligand jump."""
        jump_mask = (forest.doftype == int(NodeType.jump)) & torch.all(
            dof_mask[:, : int(JumpDOFTypes.RBdel_gamma) + 1], dim=1
        )
        jump_node_list = torch.nonzero(jump_mask, as_tuple=False).flatten()
        if jump_node_list.numel() != pose_stack.n_poses:
            raise ValueError("expected exactly one movable ligand jump per pose")
        jump_pose = torch.div(
            forest.id[jump_node_list],
            pose_stack.max_n_pose_atoms,
            rounding_mode="floor",
        ).to(torch.int64)
        jump_nodes = torch.empty(
            pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
        )
        jump_nodes.scatter_(0, jump_pose, jump_node_list)
        return jump_nodes

    @classmethod
    def build_union(
        cls,
        pose_stack: PoseStack,
        variants: "LigandVariantDOFs",
        forest,
        dof_mask: torch.Tensor,
        dtype: torch.dtype,
        ligand_nodes: torch.Tensor | None = None,
        *,
        id_to_node: torch.Tensor | None = None,
    ) -> "GeneIndex":
        """Index a population whose poses hold different ligand block types.

        Every pose gets the union's gene columns; the ones its block type does
        not declare address a dead DOF slot of a bond node it does hold, so a
        write lands nowhere and the frozen value comes from the previous gene.
        """
        device, n_poses = pose_stack.device, pose_stack.n_poses
        ligand_block = variants.reference.ligand_block
        block_types = pose_stack.block_type_ind64[:, ligand_block]
        block_types_list = block_types.tolist()
        present_variants = sorted(set(block_types_list))
        unknown = [v for v in present_variants if v not in variants.dofs]
        if unknown:
            raise ValueError(f"ligand block types {unknown} have no docking DOFs")

        jump_nodes = cls._jump_nodes(pose_stack, forest, dof_mask)
        sidechains = variants.reference.sidechain_torsions
        if id_to_node is None and (ligand_nodes is None or sidechains):
            id_to_node = _forest_id_to_node(pose_stack, forest.id)
        if ligand_nodes is None:
            local_atom_map = (
                variants.atom_map[present_variants[0]].unsqueeze(0).expand(n_poses, -1)
                if len(present_variants) == 1
                else torch.stack(
                    [variants.atom_map[i] for i in block_types_list], dim=0
                )
            )
            ligand_nodes = _block_kinforest_nodes(
                pose_stack,
                ligand_block,
                len(variants.atom_names),
                forest.id,
                local_atom_map,
                id_to_node=id_to_node,
            )

        n_ligand = len(variants.torsion_names)
        n_columns = n_ligand + len(sidechains)
        nodes = torch.zeros((n_poses, n_columns), dtype=torch.int64, device=device)
        types = torch.full((n_poses, n_columns), 8, dtype=torch.int64, device=device)
        signs = torch.ones((n_poses, n_columns), dtype=dtype, device=device)
        offsets = torch.zeros((n_poses, n_columns), dtype=dtype, device=device)
        valid = torch.zeros((n_poses, n_columns), dtype=torch.bool, device=device)

        single_variant = len(present_variants) == 1
        all_variants_have_column = True
        all_columns_valid = True
        for variant in present_variants:
            variant_dofs = variants.dofs[variant]
            held_host = variants.torsion_map_host(variant)
            slot_of_local = {
                a: s for s, a in enumerate(variants.atom_map_host(variant)) if a >= 0
            }
            variant_has_column = bool(sidechains)
            rows = (
                slice(None)
                if single_variant
                else torch.nonzero(block_types == variant, as_tuple=False).flatten()
            )
            for column, index in enumerate(held_host):
                if index < 0:
                    all_columns_valid = False
                    continue
                variant_has_column = True
                mapping = variant_dofs.torsions[index]
                nodes[rows, column] = ligand_nodes[
                    rows, slot_of_local[mapping.raw_atom]
                ]
                types[rows, column] = int(mapping.dof_type)
                signs[rows, column] = mapping.sign
                offset = mapping.offset.to(device=device, dtype=dtype)
                offsets[rows, column] = (
                    offset
                    if single_variant or offset.ndim == 0 or offset.shape[0] == 1
                    else offset[rows]
                )
                valid[rows, column] = True
            all_variants_have_column &= variant_has_column

        sidechain_nodes_by_block: dict[int, torch.Tensor] = {}
        for k, mapping in enumerate(sidechains):
            column = n_ligand + k
            block_nodes = sidechain_nodes_by_block.get(mapping.block)
            if block_nodes is None:
                block_nodes = _block_kinforest_nodes(
                    pose_stack,
                    mapping.block,
                    pose_stack.block_type(0, mapping.block).n_atoms,
                    forest.id,
                    id_to_node=id_to_node,
                )
                sidechain_nodes_by_block[mapping.block] = block_nodes
            nodes[:, column] = block_nodes[:, mapping.raw_atom]
            types[:, column] = int(mapping.dof_type)
            signs[:, column] = mapping.sign
            offsets[:, column] = mapping.offset.to(device=device, dtype=dtype)
            valid[:, column] = True

        if n_columns and not all_columns_valid:
            first = valid.to(torch.int64).argmax(dim=1)
            fallback = nodes[torch.arange(n_poses, device=device), first]
            if not all_variants_have_column:
                held_none = ~valid.any(dim=1)
                if bool(held_none.any()):
                    bond = (ligand_nodes >= 0) & (
                        forest.doftype.to(device)[ligand_nodes.clamp(min=0)]
                        == int(NodeType.bond)
                    )
                    if not bool(bond[held_none].any(dim=1).all()):
                        raise ValueError(
                            "a pose holds no torsion and no ligand bond node for "
                            "its dead DOF writes"
                        )
                    bond_node = ligand_nodes.gather(
                        1, bond.to(torch.int64).argmax(dim=1, keepdim=True)
                    )[:, 0]
                    fallback = torch.where(held_none, bond_node, fallback)
            nodes = torch.where(valid, nodes, fallback[:, None])

        return cls(
            jump_nodes=jump_nodes,
            torsion_nodes=nodes,
            torsion_dof_types=types,
            torsion_signs=signs,
            torsion_offsets=offsets,
            ligand_nodes=ligand_nodes,
            torsion_valid=valid,
            all_torsions_valid=all_columns_valid,
        )

    def genes_from_raw_dofs(
        self, raw_dofs: torch.Tensor, previous: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather ``[pose, 6 + n_chi]`` genes from a raw kinematic DOF tensor."""
        jump_dofs = raw_dofs[self.jump_nodes, :6]
        raw_torsions = raw_dofs[self.torsion_nodes, self.torsion_dof_types]
        chis = _wrap_angle(self.torsion_signs * raw_torsions + self.torsion_offsets)
        if previous is not None and not self.all_torsions_valid:
            chis = torch.where(self.torsion_valid, chis, previous[:, 6:])
        return torch.cat((jump_dofs, chis), dim=1)

    def write_raw_dofs(self, raw_dofs: torch.Tensor, genes: torch.Tensor) -> None:
        """Write genes into ``raw_dofs`` in place."""
        raw_dofs[self.jump_nodes, :6] = genes[:, :6]
        raw_dofs[self.torsion_nodes, self.torsion_dof_types] = _wrap_angle(
            self.torsion_signs * (genes[:, 6:] - self.torsion_offsets)
        )


def _forest_id_to_node(pose_stack: PoseStack, forest_ids: torch.Tensor) -> torch.Tensor:
    """Build flat ``target_atom_id -> kinforest_node`` lookup once per forest."""
    n_targets = pose_stack.n_poses * pose_stack.max_n_pose_atoms
    id_to_node = torch.full(
        (n_targets,), -1, dtype=torch.int64, device=pose_stack.device
    )
    nodes = torch.arange(
        1, forest_ids.shape[0], dtype=torch.int64, device=pose_stack.device
    )
    id_to_node.scatter_(0, forest_ids[1:].to(torch.int64), nodes)
    return id_to_node


def _block_kinforest_nodes(
    pose_stack: PoseStack,
    block: int,
    n_atoms: int,
    forest_ids: torch.Tensor,
    local_atom_map: torch.Tensor | None = None,
    *,
    id_to_node: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the ``[pose, block_atom]`` kinematic-node lookup."""
    if id_to_node is None:
        id_to_node = _forest_id_to_node(pose_stack, forest_ids)
    poses = torch.arange(
        pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
    )
    local_atoms = (
        torch.arange(n_atoms, dtype=torch.int64, device=pose_stack.device).expand(
            pose_stack.n_poses, -1
        )
        if local_atom_map is None
        else local_atom_map
    )
    absent = local_atoms < 0
    target_ids = (
        poses[:, None] * pose_stack.max_n_pose_atoms
        + pose_stack.block_coord_offset64[:, block, None]
        + local_atoms.clamp(min=0)
    )
    block_nodes = id_to_node[target_ids]
    if bool(torch.any((block_nodes < 0) & ~absent)):
        raise ValueError(
            f"an atom in block {block} is absent from the kinematic forest"
        )
    return block_nodes.masked_fill(absent, -1)


_ligand_kinforest_nodes = _block_kinforest_nodes


def _raw_dof_affected_nodes(
    forest,
    controller_node: torch.Tensor,
    candidate_nodes: torch.Tensor,
    dof_type: BondDOFTypes,
) -> torch.Tensor:
    """Return the candidate nodes moved by one raw torsion DOF."""

    ancestors = candidate_nodes.clone()
    affected = torch.zeros_like(ancestors, dtype=torch.bool)
    if dof_type == BondDOFTypes.phi_p:
        affected |= ancestors == controller_node
    while bool(torch.any(ancestors != 0)):
        ancestors = forest.parent[ancestors].to(torch.int64)
        affected |= ancestors == controller_node
    return affected


def _sidechain_end_local_atoms(
    block_type,
    torsion_atoms: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Return the chemical-graph component beyond a chi's central bond."""

    _, atom_b, atom_c, atom_d = torsion_atoms
    adjacency = [set() for _ in range(block_type.n_atoms)]
    for left, right in block_type.bond_indices:
        left = int(left)
        right = int(right)
        if {left, right} == {atom_b, atom_c}:
            continue
        adjacency[left].add(right)
        adjacency[right].add(left)

    downstream = {atom_d}
    pending = [atom_d]
    while pending:
        atom = pending.pop()
        for neighbor in adjacency[atom] - downstream:
            downstream.add(neighbor)
            pending.append(neighbor)
    if atom_b in downstream:
        return torch.empty(0, dtype=torch.int64, device=device)
    return torch.tensor(sorted(downstream), dtype=torch.int64, device=device)


def _ligand_controller_preserves_components(
    block_type, local_parents, torsion_atoms, raw_atom, dof_type
):
    """Check whether a control rotates one complete chemical component."""
    _, atom_b, atom_c, _ = torsion_atoms
    component = set(
        _sidechain_end_local_atoms(
            block_type, torsion_atoms, torch.device("cpu")
        ).tolist()
    )
    if not component:
        return False
    affected = set()
    for atom in range(block_type.n_atoms):
        ancestor = atom if dof_type == BondDOFTypes.phi_p else local_parents[atom]
        while ancestor != -1:
            if ancestor == raw_atom:
                affected.add(atom)
                break
            ancestor = local_parents[ancestor]
    # Axis atoms are unchanged by rotation and may belong to either component.
    off_axis = set(range(block_type.n_atoms)) - {atom_b, atom_c}
    return (affected & off_axis) in (component & off_axis, off_axis - component)


def _resolve_ligand_ring_controllers(
    block_type,
    kmd,
    ligand_nodes,
    torsion_atoms_host,
    raw_atoms,
    child_central,
    use_reversed,
):
    raw_atoms = raw_atoms.clone()
    # Copy only the first pose's ligand nodes/parents once during setup. This is
    # discrete topology; repeated device ancestry walks add synchronization.
    nodes = ligand_nodes[0]
    ids, parents = torch.stack((nodes, kmd.forest.parent[nodes].long())).cpu().tolist()
    by_id = {node: atom for atom, node in enumerate(ids)}
    local_parents = [by_id.get(parent, -1) for parent in parents]
    # Keep the established controller when it rotates a whole chemical
    # component. An opposite outer atom inside a ring may instead tear that
    # ring; the child-central phi_p can rotate the intact opposite component.
    for torsion_index in torch.nonzero(use_reversed).flatten().cpu().tolist():
        atoms = torsion_atoms_host[torsion_index]
        raw_atom = int(raw_atoms[torsion_index])
        if _ligand_controller_preserves_components(
            block_type, local_parents, atoms, raw_atom, BondDOFTypes.phi_p
        ):
            continue
        alternative = int(child_central[torsion_index])
        alternative_nodes = ligand_nodes[:, alternative]
        if bool(
            torch.any(kmd.keep_atom_fixed[alternative_nodes, int(BondDOFTypes.phi_p)])
        ) or not _ligand_controller_preserves_components(
            block_type,
            local_parents,
            atoms,
            alternative,
            BondDOFTypes.phi_p,
        ):
            raise ValueError(
                "no ligand torsion controller preserves chemical components"
            )
        raw_atoms[torsion_index] = alternative
    return raw_atoms


def _first_pose_nodes(forest, max_n_pose_atoms: int) -> torch.Tensor:
    first_pose_stop = int(
        torch.searchsorted(forest.id, forest.id.new_tensor(max_n_pose_atoms))
    )
    return torch.arange(
        1, first_pose_stop, dtype=torch.int64, device=forest.parent.device
    )


def _validate_sidechain_controller(
    forest,
    block: int,
    block_nodes: torch.Tensor,
    sidechain_local_atoms: torch.Tensor,
    raw_atom: int,
    dof_type: BondDOFTypes,
    required_local_atom: int,
    max_n_pose_atoms: int,
    *,
    pose_nodes: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return a topology-local downstream mask, or ``None`` if unsafe."""
    if pose_nodes is None:
        pose_nodes = _first_pose_nodes(forest, max_n_pose_atoms)
    affected = _raw_dof_affected_nodes(
        forest,
        block_nodes[0, raw_atom],
        pose_nodes,
        dof_type,
    )
    affected_nodes = pose_nodes[affected]
    allowed_nodes = block_nodes[0, sidechain_local_atoms]
    required_node = block_nodes[0, required_local_atom]
    if (
        affected_nodes.numel() == 0
        or not bool(torch.any(affected_nodes == required_node))
        or not bool(torch.all(torch.isin(affected_nodes, allowed_nodes)))
    ):
        return None
    return torch.isin(block_nodes[0], affected_nodes)


def _scatter_kin_coords(
    base_coords: torch.Tensor,
    kin_coords: torch.Tensor,
    ligand_nodes: torch.Tensor,
    ligand_atom_indices: torch.Tensor,
    *,
    all_ligand_present: bool,
    present_mask: torch.Tensor | None = None,
    sidechain_nodes: torch.Tensor,
    sidechain_atom_indices: torch.Tensor,
) -> torch.Tensor:
    """Scatter rebuilt ligand and sidechain coordinates from kinematic nodes."""
    coords = base_coords.clone()
    pose_indices = torch.arange(
        coords.shape[0], dtype=torch.int64, device=coords.device
    )
    ligand_xyz = kin_coords[ligand_nodes.clamp(min=0)].to(coords.dtype)
    if all_ligand_present:
        coords[pose_indices[:, None], ligand_atom_indices] = ligand_xyz
    else:
        present = ligand_nodes >= 0 if present_mask is None else present_mask
        rows = pose_indices[:, None].expand_as(ligand_atom_indices)
        coords[rows[present], ligand_atom_indices[present]] = ligand_xyz[present]
    if sidechain_nodes.shape[1]:
        coords[pose_indices[:, None], sidechain_atom_indices] = kin_coords[
            sidechain_nodes
        ].to(coords.dtype)
    return coords


def _sidechain_coordinate_metadata(
    pose_stack: PoseStack,
    docking_dofs: LigandDockingDOFs,
    forest,
    *,
    id_to_node: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather sidechain atoms and their per-chi downstream relationships."""
    device = pose_stack.device

    def _empty(n_torsions: int = 0):
        empty = torch.empty((pose_stack.n_poses, 0), dtype=torch.int64, device=device)
        return (
            empty,
            empty.clone(),
            torch.empty((n_torsions, 0), dtype=torch.bool, device=device),
        )

    if not docking_dofs.sidechain_torsions:
        return _empty()

    if id_to_node is None:
        id_to_node = _forest_id_to_node(pose_stack, forest.id)
    pose_nodes = _first_pose_nodes(forest, pose_stack.max_n_pose_atoms)
    affected_by_block: dict[int, set[int]] = {
        b: set() for b in docking_dofs.sidechain_blocks
    }
    mapping_local_masks = []
    block_nodes_by_block = {
        b: _block_kinforest_nodes(
            pose_stack,
            b,
            pose_stack.block_type(0, b).n_atoms,
            forest.id,
            id_to_node=id_to_node,
        )
        for b in docking_dofs.sidechain_blocks
    }

    for mapping in docking_dofs.sidechain_torsions:
        block_type = pose_stack.block_type(0, mapping.block)
        torsion_atoms = _local_torsion_atoms(block_type, mapping.torsion_index)
        local_mask = _validate_sidechain_controller(
            forest,
            mapping.block,
            block_nodes_by_block[mapping.block],
            _sidechain_end_local_atoms(block_type, torsion_atoms, device),
            mapping.raw_atom,
            mapping.dof_type,
            torsion_atoms[3],
            pose_stack.max_n_pose_atoms,
            pose_nodes=pose_nodes,
        )
        if local_mask is None:
            raise ValueError(
                f"sidechain chi {mapping.name!r} in block {mapping.block} "
                "does not control only its own downstream sidechain atoms"
            )
        affected_by_block[mapping.block].update(
            torch.nonzero(local_mask, as_tuple=False).flatten().cpu().tolist()
        )
        mapping_local_masks.append((mapping.block, local_mask))

    node_parts, atom_index_parts = [], []
    block_slices: dict[int, tuple[int, int, torch.Tensor]] = {}
    total_atoms = 0
    for block in docking_dofs.sidechain_blocks:
        local_host = sorted(affected_by_block[block])
        if not local_host:
            continue
        local_atoms = torch.tensor(local_host, dtype=torch.int64, device=device)
        node_parts.append(block_nodes_by_block[block][:, local_atoms])
        atom_index_parts.append(
            pose_stack.block_coord_offset64[:, block, None] + local_atoms[None, :]
        )
        block_slices[block] = (total_atoms, total_atoms + len(local_host), local_atoms)
        total_atoms += len(local_host)

    if not node_parts:
        return _empty(len(docking_dofs.sidechain_torsions))

    influence = torch.zeros(
        (len(mapping_local_masks), total_atoms), dtype=torch.bool, device=device
    )
    for i, (block, local_mask) in enumerate(mapping_local_masks):
        if block in block_slices:
            start, stop, local_atoms = block_slices[block]
            influence[i, start:stop] = local_mask[local_atoms]
    return torch.cat(node_parts, dim=1), torch.cat(atom_index_parts, dim=1), influence


def _sidechain_coordinate_indices(
    pose_stack: PoseStack,
    docking_dofs: LigandDockingDOFs,
    forest,
    *,
    id_to_node: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _sidechain_coordinate_metadata(
        pose_stack, docking_dofs, forest, id_to_node=id_to_node
    )[:2]


def _sidechain_block_local_atoms(
    pose_stack: PoseStack,
    docking_dofs: LigandDockingDOFs,
    blocks: Sequence[int],
    *,
    skip_empty: bool = False,
) -> tuple[tuple[int, torch.Tensor], ...]:
    """Return ``(block, local_moving_atoms)`` for each flexible sidechain block."""
    forest = PoseStackKinematicsModule(pose_stack, docking_dofs.fold_forest).kmd.forest
    _, indices = _sidechain_coordinate_indices(pose_stack, docking_dofs, forest)
    moving = indices[0]
    result = []
    for block in blocks:
        start = int(pose_stack.block_coord_offset64[0, block])
        end = start + pose_stack.block_type(0, block).n_atoms
        selected = moving[(moving >= start) & (moving < end)] - start
        if not skip_empty or selected.numel():
            result.append((block, selected))
    if skip_empty and sum(int(a.numel()) for _, a in result) != int(moving.numel()):
        raise ValueError("sidechain atom mapping is incomplete")
    return tuple(result)


def _local_torsion_atoms(block_type, torsion_index: int) -> tuple[int, int, int, int]:
    uaids = block_type.ordered_torsions[torsion_index]
    if any(int(uaid[1]) != -1 for uaid in uaids):
        raise ValueError(
            f"torsion {block_type.torsions[torsion_index].name!r} reaches "
            "another block; docking torsions must be block-local"
        )
    atoms = tuple(int(uaid[0]) for uaid in uaids)
    if any(atom < 0 for atom in atoms):
        raise ValueError(
            f"torsion {block_type.torsions[torsion_index].name!r} "
            "contains an unresolved atom"
        )
    return atoms


def _inverse_dofs_from_forest(
    pose_stack: PoseStack, forest, dtype: torch.dtype
) -> torch.Tensor:
    kincoords = torch.zeros(
        (forest.id.shape[0], 3), dtype=dtype, device=pose_stack.device
    )
    kincoords[1:] = pose_stack.coords.reshape(-1, 3)[forest.id[1:].to(torch.int64)].to(
        dtype
    )
    return _inverse_kin(
        kincoords,
        forest.parent,
        forest.frame_x,
        forest.frame_y,
        forest.frame_z,
        forest.doftype,
    )


def _inverse_dofs(pose_stack: PoseStack, kin_module: PoseStackKinematicsModule):
    dtype = pose_stack.coords.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("ligand docking kinematics require float32 or float64 coords")
    return _inverse_dofs_from_forest(pose_stack, kin_module.kmd.forest, dtype)


def _batched_coord_dihedrals(
    coords: torch.Tensor,
    atom_nodes: torch.Tensor,
) -> torch.Tensor:
    """Measure ``[pose, torsion, 4]`` atom-node dihedrals in one batch."""

    selected = coords[atom_nodes].double()
    shape = atom_nodes.shape[:2]
    flattened = selected.reshape(-1, 4, 3)
    values = _coord_dihedrals(*(flattened[:, i] for i in range(4)))
    return values.reshape(shape)


def _logical_torsions_from_coords(
    pose_stack: PoseStack,
    mappings: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Measure ``(block, torsion index)`` dihedrals with per-pose atom indices."""

    if not mappings:
        return torch.empty(
            (pose_stack.n_poses, 0),
            dtype=pose_stack.coords.dtype,
            device=pose_stack.device,
        )

    blocks = torch.tensor(
        [block for block, _ in mappings],
        dtype=torch.int64,
        device=pose_stack.device,
    )
    torsion_atoms = torch.tensor(
        [
            _local_torsion_atoms(pose_stack.block_type(0, block), torsion_index)
            for block, torsion_index in mappings
        ],
        dtype=torch.int64,
        device=pose_stack.device,
    )
    atom_indices = (
        pose_stack.block_coord_offset64[:, blocks, None] + torsion_atoms[None, :, :]
    )
    pose_indices = torch.arange(
        pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
    )
    flat_atom_indices = (
        pose_indices[:, None, None] * pose_stack.max_n_pose_atoms + atom_indices
    )
    return _batched_coord_dihedrals(
        pose_stack.coords.reshape(-1, 3), flat_atom_indices
    ).to(dtype=pose_stack.coords.dtype)


def _docking_torsions_from_coords(
    pose_stack: PoseStack, docking_dofs: LigandDockingDOFs
) -> torch.Tensor:
    """Measure every docking torsion in gene order: ligand then sidechains."""
    return _logical_torsions_from_coords(
        pose_stack,
        [(docking_dofs.ligand_block, t.torsion_index) for t in docking_dofs.torsions]
        + [(m.block, m.torsion_index) for m in docking_dofs.sidechain_torsions],
    )


def _sidechain_logical_torsions_from_coords(
    pose_stack: PoseStack, docking_dofs: LigandDockingDOFs
) -> torch.Tensor:
    """Measure the flexible sidechains' chis."""
    return _logical_torsions_from_coords(
        pose_stack,
        [(m.block, m.torsion_index) for m in docking_dofs.sidechain_torsions],
    )


class _TorsionResponseError(ValueError):
    """Format the measured matrix only if a failed repair needs diagnostics."""

    def __init__(self, message, values):
        super().__init__(message)
        self.values = values.detach()

    def __str__(self):
        return super().__str__() + str(self.values.cpu().tolist())


def _empirical_torsion_signs(
    kin_module: PoseStackKinematicsModule,
    raw_dofs: torch.Tensor,
    ligand_nodes: torch.Tensor,
    torsion_atoms: torch.Tensor,
    raw_nodes: torch.Tensor,
    dof_types: torch.Tensor,
) -> torch.Tensor:
    """Measure and validate declared-dihedral responses to each raw DOF."""
    if torsion_atoms.shape[0] == 0:
        return torch.empty(0, dtype=torch.int64, device=raw_dofs.device)

    # Measure in float64 regardless of pose dtype; fp32 forward kinematics near
    # the root jump introduces spurious non-unit slopes at delta=1e-3.
    measure_dofs = raw_dofs.double().contiguous()
    delta = 1.0e-3
    base_coords = kin_module(measure_dofs)
    atom_nodes = ligand_nodes[:, torsion_atoms]
    base = _batched_coord_dihedrals(base_coords, atom_nodes)

    perturbed_dofs = measure_dofs.clone()
    flat_measure = measure_dofs.view(-1)
    flat_perturbed = perturbed_dofs.view(-1)
    flat_indices = raw_nodes * measure_dofs.shape[1] + dof_types[None, :]
    response_rows = []
    for torsion_index in range(torsion_atoms.shape[0]):
        col_flat = flat_indices[:, torsion_index]
        orig = flat_measure.index_select(0, col_flat)
        flat_perturbed.index_copy_(0, col_flat, orig + delta)
        perturbed_coords = kin_module(perturbed_dofs)
        flat_perturbed.index_copy_(0, col_flat, orig)
        changed = _batched_coord_dihedrals(perturbed_coords, atom_nodes)
        response_rows.append(_wrap_angle(changed - base) / delta)
    responses = torch.stack(response_rows, dim=1)
    self_slopes = torch.diagonal(responses, dim1=1, dim2=2)

    unit_tolerance = 5.0e-3
    isolation_tolerance = 1.0e-2
    off_diagonal = ~torch.eye(
        responses.shape[1], dtype=torch.bool, device=responses.device
    )
    positive = self_slopes > 0
    finite, unit, coupled, mixed_signs = torch.stack(
        (
            torch.isfinite(responses).all(),
            ((self_slopes.abs() - 1).abs() <= unit_tolerance).all(),
            ((responses.abs() > isolation_tolerance) & off_diagonal).any(),
            (positive != positive[0:1]).any(),
        )
    ).tolist()
    if not finite:
        raise _TorsionResponseError(
            "ligand torsion raw-DOF perturbation must have finite declared-"
            "dihedral responses; measured ",
            responses,
        )
    if not unit:
        raise _TorsionResponseError(
            "ligand torsion raw-DOF perturbation must change its declared "
            f"dihedral with unit magnitude (tol {unit_tolerance}); measured ",
            self_slopes,
        )
    if coupled:
        raise _TorsionResponseError(
            "ligand torsion raw-DOF perturbation changes another declared "
            f"dihedral by more than {isolation_tolerance} rad/rad; measured "
            "response matrices ",
            responses,
        )
    if mixed_signs:
        raise _TorsionResponseError(
            "ligand torsion raw-DOF slope has inconsistent signs across poses: ",
            self_slopes,
        )
    return torch.where(positive[0], 1, -1)


def _validate_ligand_root_jumps(
    pose_stack: PoseStack, ligand_block: int, fold_forest: FoldForest
) -> None:
    edges = fold_forest.edges
    active = numpy.arange(edges.shape[1])[None, :] < fold_forest.n_edges[:, None]
    ligand_root = (
        active
        & (edges[:, :, 0] == int(EdgeType.root_jump))
        & (edges[:, :, 2] == ligand_block)
    )
    counts = numpy.sum(ligand_root, axis=1)
    if numpy.any(counts != 1):
        raise ValueError(
            f"ligand block {ligand_block} must have exactly one root jump per "
            f"pose; found {counts.tolist()}"
        )


def _prepare_block_torsion_geometry(
    pose_stack: PoseStack,
    block: int,
    block_type,
    torsion_indices: Sequence[int],
    kmd,
    label: str,
    *,
    check_orientation: bool = False,
    id_to_node: torch.Tensor | None = None,
):
    """Resolve central bond parent/child nodes and fixed-DOF status for a block's torsions."""
    block_nodes = _block_kinforest_nodes(
        pose_stack, block, block_type.n_atoms, kmd.forest.id, id_to_node=id_to_node
    )
    torsion_atoms_host = [
        _local_torsion_atoms(block_type, torsion_index)
        for torsion_index in torsion_indices
    ]
    torsion_atoms = torch.tensor(
        torsion_atoms_host, dtype=torch.int64, device=pose_stack.device
    ).reshape(-1, 4)

    first_nodes = block_nodes[0]
    atom_a, atom_b, atom_c, atom_d = torsion_atoms.unbind(dim=1)
    node_b = first_nodes[atom_b]
    node_c = first_nodes[atom_c]
    c_is_child = kmd.forest.parent[node_c] == node_b
    b_is_child = kmd.forest.parent[node_b] == node_c
    if bool(torch.any(c_is_child == b_is_child)):
        raise ValueError(
            f"central atoms for a {label} are not a parent/child pair "
            "in the docking fold forest"
        )

    child_central = torch.where(c_is_child, atom_c, atom_b)
    central_parent = torch.where(c_is_child, atom_b, atom_c)
    reverse_outer = torch.where(c_is_child, atom_a, atom_d)
    child_nodes = block_nodes[:, child_central]
    parent_nodes = block_nodes[:, central_parent]
    if check_orientation and bool(
        torch.any(kmd.forest.parent[child_nodes] != parent_nodes)
    ):
        raise ValueError(f"a {label} has inconsistent tree orientation across poses")
    if bool(torch.any(kmd.forest.doftype[child_nodes] != int(NodeType.bond))):
        raise ValueError(f"a normal {label} controller is not a bond node")
    normal_fixed = kmd.keep_atom_fixed[child_nodes, int(BondDOFTypes.phi_c)]
    return (
        block_nodes,
        torsion_atoms_host,
        torsion_atoms,
        atom_d,
        child_central,
        reverse_outer,
        parent_nodes,
        normal_fixed,
    )


def _finalize_torsion_mappings(
    pose_stack: PoseStack,
    block: int,
    kin_module: PoseStackKinematicsModule,
    raw_dofs: torch.Tensor,
    block_nodes: torch.Tensor,
    torsion_atoms: torch.Tensor,
    raw_atoms: torch.Tensor,
    dof_types: torch.Tensor,
    pose_indices: torch.Tensor,
    duplicate_error: str,
) -> tuple[list[list[int]], torch.Tensor]:
    """Validate unique raw DOFs, measure empirical signs, and compute affine offsets."""
    raw_nodes = block_nodes[:, raw_atoms]
    raw_keys = raw_atoms * raw_dofs.shape[1] + dof_types
    if torch.unique(raw_keys).numel() != raw_keys.numel():
        raise ValueError(duplicate_error)

    signs = _empirical_torsion_signs(
        kin_module, raw_dofs, block_nodes, torsion_atoms, raw_nodes, dof_types
    )
    coord_atom_indices = (
        pose_stack.block_coord_offset64[:, block, None, None]
        + torsion_atoms[None, :, :]
    )
    coord_pose_indices = pose_indices[:, None, None].expand_as(coord_atom_indices)
    logical = _batched_coord_dihedrals(
        pose_stack.coords.reshape(-1, 3),
        coord_pose_indices * pose_stack.max_n_pose_atoms + coord_atom_indices,
    )
    raw = raw_dofs[raw_nodes, dof_types[None, :]].double()
    offsets = _wrap_angle(logical - signs[None, :] * raw).detach().clone()
    mapping_metadata = torch.stack((raw_atoms, dof_types, signs), dim=1).cpu().tolist()
    return mapping_metadata, offsets


def _resolve_sidechain_torsions(
    pose_stack: PoseStack,
    sidechain_blocks: tuple[int, ...],
    kin_module: PoseStackKinematicsModule,
    raw_dofs: torch.Tensor,
    *,
    id_to_node: torch.Tensor | None = None,
) -> tuple[SidechainTorsionDOF, ...]:
    """Resolve protein chis to controllers on the isolated sidechain end."""
    if not sidechain_blocks:
        return ()

    kmd = kin_module.kmd
    if id_to_node is None:
        id_to_node = _forest_id_to_node(pose_stack, kmd.forest.id)
    pose_nodes = _first_pose_nodes(kmd.forest, pose_stack.max_n_pose_atoms)
    pose_indices = torch.arange(
        pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
    )
    mappings: list[SidechainTorsionDOF] = []

    for block in sidechain_blocks:
        block_type = pose_stack.block_type(0, block)
        torsion_indices = [int(index) for index in block_type.sc_torsions]
        if not torsion_indices:
            continue

        (
            block_nodes,
            torsion_atoms_host,
            torsion_atoms,
            atom_d,
            child_central,
            reverse_outer,
            parent_nodes,
            normal_fixed,
        ) = _prepare_block_torsion_geometry(
            pose_stack,
            block,
            block_type,
            torsion_indices,
            kmd,
            f"sidechain torsion in block {block}",
            check_orientation=True,
            id_to_node=id_to_node,
        )
        if bool(torch.any(normal_fixed != normal_fixed[0:1])):
            raise ValueError(
                f"a sidechain torsion in block {block} has inconsistent fixed-"
                "DOF status across poses"
            )
        raw_atoms = torch.empty_like(child_central)
        dof_types = torch.empty_like(child_central)
        for chi_index in range(torsion_atoms.shape[0]):
            sidechain_local_atoms = _sidechain_end_local_atoms(
                block_type, torsion_atoms_host[chi_index], pose_stack.device
            )
            candidates = []
            if not bool(normal_fixed[0, chi_index]):
                candidates.append((int(child_central[chi_index]), BondDOFTypes.phi_c))

            reversed_atom = int(reverse_outer[chi_index])
            reversed_nodes = block_nodes[:, reversed_atom]
            reversed_fixed = kmd.keep_atom_fixed[
                reversed_nodes, int(BondDOFTypes.phi_p)
            ]
            if bool(torch.any(reversed_fixed != reversed_fixed[0:1])):
                raise ValueError(
                    f"a reversed sidechain torsion controller in block {block} "
                    "has inconsistent fixed-DOF status across poses"
                )
            reversed_is_valid = (
                bool(
                    torch.all(
                        kmd.forest.parent[reversed_nodes] == parent_nodes[:, chi_index]
                    )
                )
                and bool(
                    torch.all(kmd.forest.doftype[reversed_nodes] == int(NodeType.bond))
                )
                and not bool(reversed_fixed[0])
            )
            if reversed_is_valid:
                candidates.append((reversed_atom, BondDOFTypes.phi_p))

            selected = None
            for raw_atom, dof_type in candidates:
                affected = _validate_sidechain_controller(
                    kmd.forest,
                    block,
                    block_nodes,
                    sidechain_local_atoms,
                    raw_atom,
                    dof_type,
                    int(atom_d[chi_index]),
                    pose_stack.max_n_pose_atoms,
                    pose_nodes=pose_nodes,
                )
                if affected is not None:
                    selected = (raw_atom, dof_type)
                    break
            if selected is None:
                torsion_name = block_type.torsions[torsion_indices[chi_index]].name
                raise ValueError(
                    f"sidechain chi {torsion_name!r} in block {block} has no "
                    "raw controller whose downstream set is confined to that "
                    "residue's sidechain; exclude this residue from flexible "
                    "sidechain selection"
                )
            raw_atoms[chi_index] = selected[0]
            dof_types[chi_index] = int(selected[1])

        mapping_metadata, offsets = _finalize_torsion_mappings(
            pose_stack,
            block,
            kin_module,
            raw_dofs,
            block_nodes,
            torsion_atoms,
            raw_atoms,
            dof_types,
            pose_indices,
            f"two sidechain torsions in block {block} share the same raw DOF",
        )
        for sc_torsion_index, (
            torsion_index,
            (raw_atom, dof_type, sign),
        ) in enumerate(zip(torsion_indices, mapping_metadata)):
            mappings.append(
                SidechainTorsionDOF(
                    block=block,
                    name=block_type.torsions[torsion_index].name,
                    torsion_index=torsion_index,
                    sc_torsion_index=sc_torsion_index,
                    raw_atom=raw_atom,
                    dof_type=BondDOFTypes(dof_type),
                    sign=sign,
                    offset=offsets[:, sc_torsion_index],
                )
            )

    return tuple(mappings)


def build_ligand_docking_dofs(
    pose_stack: PoseStack,
    ligand_block: int,
    sidechain_blocks=(),
) -> LigandDockingDOFs:
    """Build ligand and selected receptor-sidechain docking freedoms."""
    if ligand_block < 0 or ligand_block >= pose_stack.max_n_blocks:
        raise ValueError(f"ligand block {ligand_block} is out of range")

    indices = pose_stack.block_type_ind64[:, ligand_block].tolist()
    if any(i < 0 for i in indices):
        raise ValueError(
            f"ligand block {ligand_block} is absent from at least one pose"
        )
    block_type_index = indices[0]
    if any(i != block_type_index for i in indices):
        raise ValueError("all poses must use the same ligand block type")

    block_type = pose_stack.packed_block_types.active_block_types[block_type_index]
    if block_type.properties.polymer.is_polymer:
        raise ValueError(f"block {ligand_block} ({block_type.name}) is polymeric")
    sidechain_blocks = validated_sidechain_blocks(
        pose_stack, ligand_block, sidechain_blocks
    )

    fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
    _validate_ligand_root_jumps(pose_stack, ligand_block, fold_forest)
    kin_module = PoseStackKinematicsModule(pose_stack, fold_forest)
    kmd = kin_module.kmd
    raw_dofs = _inverse_dofs(pose_stack, kin_module)
    id_to_node = _forest_id_to_node(pose_stack, kmd.forest.id)

    (
        ligand_nodes,
        torsion_atoms_host,
        torsion_atoms,
        _,
        child_central,
        reverse_outer,
        parent_nodes,
        normal_fixed,
    ) = _prepare_block_torsion_geometry(
        pose_stack,
        ligand_block,
        block_type,
        range(block_type.n_torsions),
        kmd,
        "ligand torsion",
        id_to_node=id_to_node,
    )

    use_reversed = normal_fixed[0]
    raw_atoms = torch.where(use_reversed, reverse_outer, child_central)
    dof_types = torch.where(
        use_reversed, int(BondDOFTypes.phi_p), int(BondDOFTypes.phi_c)
    )
    raw_nodes = ligand_nodes[:, raw_atoms]

    bad_parent, bad_node, fixed_end = torch.stack(
        (
            ((kmd.forest.parent[raw_nodes] != parent_nodes) & use_reversed).any(),
            (
                (kmd.forest.doftype[raw_nodes] != int(NodeType.bond)) & use_reversed
            ).any(),
            (
                kmd.keep_atom_fixed[raw_nodes, int(BondDOFTypes.phi_p)] & use_reversed
            ).any(),
        )
    ).tolist()
    if bad_parent:
        raise ValueError(
            "a reversed ligand torsion endpoint is not a child of its central atom"
        )
    if bad_node:
        raise ValueError("a reversed ligand torsion controller is not a bond node")
    if fixed_end:
        raise ValueError("both ends of a ligand torsion are fixed by the fold forest")

    raw_atoms = _resolve_ligand_ring_controllers(
        block_type,
        kmd,
        ligand_nodes,
        torsion_atoms_host,
        raw_atoms,
        child_central,
        use_reversed,
    )
    pose_indices = torch.arange(
        pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
    )
    mapping_metadata, offsets = _finalize_torsion_mappings(
        pose_stack,
        ligand_block,
        kin_module,
        raw_dofs,
        ligand_nodes,
        torsion_atoms,
        raw_atoms,
        dof_types,
        pose_indices,
        "two ligand torsions share the same raw DOF",
    )
    mappings = [
        LigandTorsionDOF(
            name=block_type.torsions[torsion_index].name,
            torsion_index=torsion_index,
            raw_atom=raw_atom,
            dof_type=BondDOFTypes(dof_type),
            sign=sign,
            offset=offsets[:, torsion_index],
        )
        for torsion_index, (raw_atom, dof_type, sign) in enumerate(mapping_metadata)
    ]

    sidechain_mappings = _resolve_sidechain_torsions(
        pose_stack, sidechain_blocks, kin_module, raw_dofs, id_to_node=id_to_node
    )

    move_map = MoveMap.from_pose_stack(pose_stack)
    blocks = torch.full_like(pose_indices, ligand_block)
    move_map.set_move_all_jump_dofs_for_root_jump(pose_indices, blocks, value=True)

    def _enable_torsion_move(
        block_ids, mapping, phi_c_setter, phi_c_index: int
    ) -> None:
        if mapping.dof_type == BondDOFTypes.phi_c:
            phi_c_setter(
                pose_indices,
                block_ids,
                torch.full_like(pose_indices, phi_c_index),
                value=True,
            )
        else:
            move_map.set_move_atom_dof_for_blocks(
                pose_indices,
                block_ids,
                torch.full_like(pose_indices, mapping.raw_atom),
                torch.full_like(pose_indices, int(mapping.dof_type)),
                value=True,
            )

    for mapping in mappings:
        _enable_torsion_move(
            blocks,
            mapping,
            move_map.set_move_named_torsion_for_blocks,
            mapping.torsion_index,
        )
    for mapping in sidechain_mappings:
        _enable_torsion_move(
            torch.full_like(pose_indices, mapping.block),
            mapping,
            move_map.set_move_sc_tor_for_blocks,
            mapping.sc_torsion_index,
        )

    return LigandDockingDOFs(
        fold_forest=fold_forest,
        move_map=move_map,
        ligand_block=ligand_block,
        torsions=tuple(mappings),
        sidechain_blocks=sidechain_blocks,
        sidechain_torsions=sidechain_mappings,
    )
