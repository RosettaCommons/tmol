"""Docking-only ligand rigid-body and torsional DOF setup."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Sequence

import attrs
import numpy as np
import torch

from tmol import kinematics as _kin
from tmol.kinematics import BondDOFTypes, JumpDOFTypes, NodeType
from tmol.kinematics._kinematics import MoveMap
from tmol.kinematics.compiled._compiled_ops import _inverse_kin
from tmol.score.gridscore._movable import validated_sidechain_blocks
from tmol_core.kinematics.chemical import _connected_components_uf
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest
from tmol_core.pose.pose_stack import PoseStack

_I64 = torch.int64


def _priv():
    return field(default=None, kw_only=True, repr=False)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _coord_dihedrals(a, b, c, d):
    """Measure dihedrals without down-casting float64 coordinates."""
    ba, bc, cd = a - b, c - b, d - c
    fin = (
        torch.isfinite(a).all(1)
        & torch.isfinite(b).all(1)
        & torch.isfinite(c).all(1)
        & torch.isfinite(d).all(1)
    )
    bn = torch.linalg.vector_norm(bc, dim=1, keepdim=True)
    zb = (bn == 0) & fin[:, None]
    u = torch.where(zb, 0.0, bc / torch.where(zb, 1.0, bn))
    v = ba - (ba * u).sum(1, keepdim=True) * u
    w = cd - (cd * u).sum(1, keepdim=True) * u
    x, y = (v * w).sum(1), (torch.linalg.cross(u, v) * w).sum(1)
    deg = zb.squeeze(1) | ((x == 0) & (y == 0) & fin)
    return torch.atan2(torch.where(deg, 0.0, y), torch.where(deg, 1.0, x))


def _validated_block_types(
    pose_stack: PoseStack,
    block: int,
    absent_msg: str,
    homogeneous_msg: str | None = None,
) -> torch.Tensor:
    bt = pose_stack.block_type_ind64[:, block]
    if bool(torch.any(bt < 0)):
        raise ValueError(absent_msg)
    if homogeneous_msg is not None and bool(torch.any(bt != bt[0])):
        raise ValueError(homogeneous_msg)
    return bt


def _local_atom_offsets(pose_stack, block, n_atoms=None, local_atoms=None):
    if local_atoms is None:
        n = pose_stack.block_type(0, block).n_atoms if n_atoms is None else n_atoms
        local_atoms = torch.arange(n, device=pose_stack.device)[None]
    return pose_stack.block_coord_offset64[:, block, None] + local_atoms


def _host_block_types(pose_stack, block):
    host = pose_stack.block_type_ind64[:, block].tolist()
    return host, sorted(set(host))


@dataclass(frozen=True)
class LigandTorsionDOF:
    """Docking-local logical-chi to raw-kinematic-DOF mapping."""

    name: str
    torsion_index: int
    raw_atom: int
    dof_type: BondDOFTypes
    sign: int
    offset: torch.Tensor


@dataclass(frozen=True)
class SidechainTorsionDOF:
    """Receptor sidechain chi to raw-kinematic-DOF mapping."""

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


def _variant_table(dofs, bts, dev, *, base=None, single_cls=None):
    """Map new variants to the existing union or the widest input's slots."""
    atoms = {i: tuple(a.name for a in bt.atoms[: bt.n_atoms]) for i, bt in bts.items()}
    if base is None:
        widest = max(atoms, key=lambda i: len(atoms[i]))
        a_names = atoms[widest]
        t_names = tuple(m.name for m in dofs[widest].torsions)
        mismatch = "the widest one lacks"
    else:
        a_names, t_names, mismatch = (
            base.atom_names,
            base.torsion_names,
            "outside the union",
        )

    def slots(idx, names, union, kind):
        if single_cls is not None:
            n = len(union)
            return tuple(range(n)), torch.arange(n, device=dev)
        entries = {name: i for i, name in enumerate(names)}
        if extra := set(entries) - set(union):
            raise ValueError(
                f"ligand block type {idx} has {kind} {mismatch}: {sorted(extra)}"
            )
        host = tuple(entries.get(name, -1) for name in union)
        return host, torch.tensor(host, dtype=_I64, device=dev)

    amap, tmap, ahost, thost = {}, {}, {}, {}
    for idx, names in atoms.items():
        ahost[idx], amap[idx] = slots(idx, names, a_names, "atoms")
        thost[idx], tmap[idx] = slots(
            idx, (m.name for m in dofs[idx].torsions), t_names, "torsions"
        )
    if base is not None:
        ahost = {i: base.atom_map_host(i) for i in base.dofs} | ahost
        thost = {i: base.torsion_map_host(i) for i in base.dofs} | thost
        widest = max(dofs, key=lambda i: sum(a >= 0 for a in ahost[i]))
        amap, tmap = base.atom_map | amap, base.torsion_map | tmap
    cls = LigandVariantDOFs if single_cls is None else single_cls
    return cls(
        a_names,
        t_names,
        dofs,
        amap,
        tmap,
        _atom_map_host=ahost,
        _torsion_map_host=thost,
        _reference_block_type_cache=widest,
    )


@dataclass(frozen=True)
class LigandVariantDOFs:
    """One gene layout shared by every block type a ligand can take in a search."""

    atom_names: tuple[str, ...]
    torsion_names: tuple[str, ...]
    dofs: dict[int, LigandDockingDOFs]
    atom_map: dict[int, torch.Tensor]
    torsion_map: dict[int, torch.Tensor]
    _atom_map_host: dict[int, tuple[int, ...]] | None = _priv()
    _torsion_map_host: dict[int, tuple[int, ...]] | None = _priv()
    _reference_block_type_cache: int | None = _priv()

    def _host(self, cache, mapping, idx: int) -> tuple[int, ...]:
        return cache[idx] if cache and idx in cache else tuple(mapping[idx].tolist())

    def atom_map_host(self, block_type_index: int) -> tuple[int, ...]:
        """Host copy of ``atom_map[block_type_index]`` without syncing CUDA."""
        return self._host(self._atom_map_host, self.atom_map, block_type_index)

    def torsion_map_host(self, block_type_index: int) -> tuple[int, ...]:
        """Host copy of ``torsion_map[block_type_index]`` without syncing CUDA."""
        return self._host(self._torsion_map_host, self.torsion_map, block_type_index)

    @classmethod
    def _from_pose(cls, pose, dofs):
        i = int(pose.block_type_ind64[0, dofs.ligand_block])
        return cls.single(
            dofs, i, pose.packed_block_types.active_block_types[i], pose.device
        )

    @classmethod
    def single(
        cls,
        docking_dofs: LigandDockingDOFs,
        block_type_index: int,
        block_type,
        device: torch.device,
    ) -> "LigandVariantDOFs":
        """Wrap already-built DOFs as a one-entry table."""
        i = block_type_index
        return _variant_table(
            {i: docking_dofs}, {i: block_type}, device, single_cls=cls
        )

    def with_variant(
        self,
        docking_dofs: LigandDockingDOFs,
        block_type_index: int,
        block_type,
        device: torch.device,
    ) -> "LigandVariantDOFs":
        """This table plus one more block type, on the same gene columns."""
        i = block_type_index
        return _variant_table(
            {**self.dofs, i: docking_dofs}, {i: block_type}, device, base=self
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


def _map_move_tensors(src, fn):
    mm = copy.copy(src)
    for f in attrs.fields(type(mm)):
        if isinstance(v := getattr(mm, f.name), torch.Tensor):
            setattr(mm, f.name, fn(f.name, v))
    return mm


def _map_docking_dofs(dofs, edges, fn):
    def mapped(ts):
        return tuple(replace(t, offset=fn(t.offset)) for t in ts)

    return replace(
        dofs,
        fold_forest=FoldForest.from_edges(edges),
        move_map=_map_move_tensors(dofs.move_map, lambda _, v: fn(v)),
        torsions=mapped(dofs.torsions),
        sidechain_torsions=mapped(dofs.sidechain_torsions),
    )


def repeat_docking_dofs(
    docking_dofs: LigandDockingDOFs, n_poses: int
) -> LigandDockingDOFs:
    """``n_poses`` copies of DOFs built on a single pose."""
    edges = docking_dofs.fold_forest.edges
    if edges.shape[0] != 1:
        raise ValueError("only DOFs built on a single pose can be repeated")
    return _map_docking_dofs(
        docking_dofs,
        np.repeat(edges, n_poses, 0),
        lambda v: v.repeat((n_poses,) + (1,) * (v.ndim - 1)),
    )


def select_docking_dofs(
    docking_dofs: LigandDockingDOFs, indices: Sequence[int]
) -> LigandDockingDOFs:
    """Gather per-pose DOF rows at ``indices`` without rebuilding kinematics."""
    idx_np = np.asarray(indices, dtype=np.int64)
    by_dev: dict[torch.device, torch.Tensor] = {}

    def _gather(v: torch.Tensor) -> torch.Tensor:
        if v.ndim == 0:
            return v
        if v.shape[0] == 1:
            return v.expand((len(idx_np),) + v.shape[1:]).clone()
        if v.device not in by_dev:
            by_dev[v.device] = torch.tensor(idx_np, dtype=_I64, device=v.device)
        return v[by_dev[v.device]]

    return _map_docking_dofs(
        docking_dofs, docking_dofs.fold_forest.edges[idx_np], _gather
    )


def per_pose_fold_forest_and_move_map(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=()
) -> tuple[FoldForest, MoveMap]:
    """Docking fold forest and move map for poses whose ligand forms differ."""
    sc = tuple(sidechain_blocks)
    ht, present = _host_block_types(pose_stack, ligand_block)
    if len(present) == 1:
        d = build_ligand_docking_dofs(pose_stack, ligand_block, sc)
        return d.fold_forest, d.move_map
    first = {ht[p]: p for p in range(len(ht) - 1, -1, -1)}
    built = {
        i: build_ligand_docking_dofs(pose_stack.split(first[i]), ligand_block, sc)
        for i in present
    }
    w = max(d.fold_forest.edges.shape[1] for d in built.values())
    edges = np.full((pose_stack.n_poses, w, 4), -1, dtype=np.int64)
    for p, i in enumerate(ht):
        own = built[i].fold_forest.edges[0]
        edges[p, : own.shape[0]] = own
    mm = _map_move_tensors(
        built[present[0]].move_map,
        lambda k, _: torch.cat([getattr(built[i].move_map, k) for i in ht]),
    )
    return FoldForest.from_edges(edges), mm


def merge_ligand_variant_dofs(
    dofs: dict[int, LigandDockingDOFs], block_types, device: torch.device
) -> LigandVariantDOFs:
    """Lay already-built per-variant DOFs onto the widest variant's slots."""
    return _variant_table(dofs, {i: block_types[i] for i in dofs}, device)


def _gather_variant_rows(mapping, block_types, present, *, copy_uniform=True):
    if len(present) == 1:
        rows = mapping[block_types[0]].unsqueeze(0).expand(len(block_types), -1)
        return rows.clone() if copy_uniform else rows
    return torch.stack([mapping[v] for v in block_types], dim=0)


@dataclass(frozen=True)
class GeneIndex:
    """Where each gene (six jump DOFs, then logical chis) sits in the raw DOFs."""

    jump_nodes: torch.Tensor  # [pose] kinematic node of the ligand jump
    torsion_nodes: torch.Tensor  # [pose, chi]
    torsion_dof_types: torch.Tensor  # [pose, chi]
    torsion_signs: torch.Tensor  # [pose, chi]
    torsion_offsets: torch.Tensor  # [pose, chi]
    ligand_nodes: torch.Tensor  # [pose, ligand atom]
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
        v = LigandVariantDOFs._from_pose(pose_stack, docking_dofs)
        return cls.build_union(
            pose_stack, v, forest, dof_mask, dtype, ligand_nodes, id_to_node=id_to_node
        )

    @staticmethod
    def _jump_nodes(ps, forest, dof_mask):
        jm = (forest.doftype == int(NodeType.jump)) & torch.all(
            dof_mask[:, : int(JumpDOFTypes.RBdel_gamma) + 1], dim=1
        )
        jl = torch.nonzero(jm, as_tuple=False).flatten()
        if jl.numel() != ps.n_poses:
            raise ValueError("expected exactly one movable ligand jump per pose")
        jp = torch.div(forest.id[jl], ps.max_n_pose_atoms, rounding_mode="floor").to(
            _I64
        )
        return torch.empty_like(jl, device=ps.device).scatter_(0, jp, jl)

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
        """Index a population whose poses hold different ligand block types."""
        ps, dev, n_p = pose_stack, pose_stack.device, pose_stack.n_poses
        lb = variants.reference.ligand_block
        bts = ps.block_type_ind64[:, lb]
        ht = bts.tolist()
        present = sorted(set(ht))
        if unk := [v for v in present if v not in variants.dofs]:
            raise ValueError(f"ligand block types {unk} have no docking DOFs")

        jnodes = cls._jump_nodes(ps, forest, dof_mask)
        scs = variants.reference.sidechain_torsions
        if id_to_node is None and (ligand_nodes is None or scs):
            id_to_node = _forest_id_to_node(ps, forest.id)

        def bnodes(blk, cnt, amap=None):
            return _block_kinforest_nodes(
                ps, blk, cnt, forest.id, amap, id_to_node=id_to_node
            )

        if ligand_nodes is None:
            am = _gather_variant_rows(
                variants.atom_map, ht, present, copy_uniform=False
            )
            ligand_nodes = bnodes(lb, len(variants.atom_names), am)

        n_lig = len(variants.torsion_names)
        shp = (n_p, n_lig + len(scs))
        nodes = torch.zeros(shp, dtype=_I64, device=dev)
        types = torch.full(shp, 8, dtype=_I64, device=dev)
        signs = torch.ones(shp, dtype=dtype, device=dev)
        offsets = torch.zeros(shp, dtype=dtype, device=dev)
        valid = torch.zeros(shp, dtype=torch.bool, device=dev)
        all_r = slice(None)

        def assign(rows, col, m, ctrl):
            nodes[rows, col], types[rows, col], signs[rows, col] = (
                ctrl,
                int(m.dof_type),
                m.sign,
            )
            off = m.offset.to(device=dev, dtype=dtype)
            offsets[rows, col] = (
                off[rows]
                if rows is not all_r and off.ndim and off.shape[0] != 1
                else off
            )
            valid[rows, col] = True

        all_col = all_val = True
        for v in present:
            vd = variants.dofs[v]
            slot = {a: s for s, a in enumerate(variants.atom_map_host(v)) if a >= 0}
            has_c = bool(scs)
            rows = all_r if len(present) == 1 else torch.nonzero(bts == v).flatten()
            for col, idx in enumerate(variants.torsion_map_host(v)):
                if idx < 0:
                    all_val = False
                    continue
                has_c, m = True, vd.torsions[idx]
                assign(rows, col, m, ligand_nodes[rows, slot[m.raw_atom]])
            all_col &= has_c

        sc_n = {}
        for col, m in enumerate(scs, n_lig):
            if m.block not in sc_n:
                sc_n[m.block] = bnodes(m.block, ps.block_type(0, m.block).n_atoms)
            assign(all_r, col, m, sc_n[m.block][:, m.raw_atom])

        if shp[1] and not all_val:
            fb = nodes[torch.arange(n_p, device=dev), valid.to(_I64).argmax(1)]
            if not all_col and bool((none_m := ~valid.any(1)).any()):
                bond = (ligand_nodes >= 0) & (
                    forest.doftype.to(dev)[ligand_nodes.clamp(min=0)]
                    == int(NodeType.bond)
                )
                if not bool(bond[none_m].any(1).all()):
                    raise ValueError(
                        "a pose holds no torsion and no ligand bond node for its dead DOF writes"
                    )
                fb_i = bond.to(_I64).argmax(1, keepdim=True)
                fb = torch.where(none_m, ligand_nodes.gather(1, fb_i)[:, 0], fb)
            nodes = torch.where(valid, nodes, fb[:, None])

        return cls(
            jnodes,
            nodes,
            types,
            signs,
            offsets,
            ligand_nodes,
            valid,
            all_torsions_valid=all_val,
        )

    def genes_from_raw_dofs(
        self, raw_dofs: torch.Tensor, previous: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather ``[pose, 6 + n_chi]`` genes from a raw kinematic DOF tensor."""
        raw_t = raw_dofs[self.torsion_nodes, self.torsion_dof_types]
        chis = _wrap_angle(self.torsion_signs * raw_t + self.torsion_offsets)
        if previous is not None and not self.all_torsions_valid:
            chis = torch.where(self.torsion_valid, chis, previous[:, 6:])
        return torch.cat((raw_dofs[self.jump_nodes, :6], chis), dim=1)

    def write_raw_dofs(self, raw_dofs: torch.Tensor, genes: torch.Tensor) -> None:
        """Write genes into ``raw_dofs`` in place."""
        raw_dofs[self.jump_nodes, :6] = genes[:, :6]
        raw_dofs[self.torsion_nodes, self.torsion_dof_types] = _wrap_angle(
            self.torsion_signs * (genes[:, 6:] - self.torsion_offsets)
        )


def _pose_indices(pose_stack):
    return torch.arange(pose_stack.n_poses, device=pose_stack.device)


def _forest_id_to_node(pose_stack, forest_ids):
    """Build flat ``target_atom_id -> kinforest_node`` lookup once per forest."""
    dev, n = pose_stack.device, pose_stack.n_poses * pose_stack.max_n_pose_atoms
    return torch.full((n,), -1, dtype=_I64, device=dev).scatter_(
        0, forest_ids[1:].to(_I64), torch.arange(1, forest_ids.shape[0], device=dev)
    )


def _block_kinforest_nodes(
    pose_stack, block, n_atoms, forest_ids, local_atom_map=None, *, id_to_node=None
):
    """Return the ``[pose, block_atom]`` kinematic-node lookup."""
    ps = pose_stack
    if id_to_node is None:
        id_to_node = _forest_id_to_node(ps, forest_ids)
    local = (
        torch.arange(n_atoms, device=ps.device).expand(ps.n_poses, -1)
        if local_atom_map is None
        else local_atom_map
    )
    absent = local < 0
    tids = (
        _pose_indices(ps)[:, None] * ps.max_n_pose_atoms
        + ps.block_coord_offset64[:, block, None]
        + local.clamp(min=0)
    )
    bn = id_to_node[tids]
    if bool(torch.any((bn < 0) & ~absent)):
        raise ValueError(
            f"an atom in block {block} is absent from the kinematic forest"
        )
    return bn.masked_fill(absent, -1)


_ligand_kinforest_nodes = _block_kinforest_nodes


def _sidechain_end_local_atoms(bt, torsion_atoms):
    """Chemical component beyond the central bond, empty if the bond closes a ring."""
    _, b, c, d = torsion_atoms
    cut = (min(b, c), max(b, c))
    edges = ((i, j) for i, j in bt.bond_indices.tolist() if i < j and (i, j) != cut)
    _, roots = _connected_components_uf(edges, bt.n_atoms)
    return (
        set()
        if roots[b] == roots[d]
        else {i for i, r in enumerate(roots) if r == roots[d]}
    )


def _children(parents, start):
    ch = {}
    for node, par in enumerate(parents, start):
        ch.setdefault(par, []).append(node)
    return ch


def _first_pose_children(forest, max_n_pose_atoms):
    stop = int(torch.searchsorted(forest.id, forest.id.new_tensor(max_n_pose_atoms)))
    return _children(forest.parent[1:stop].tolist(), 1)


def _rotated_nodes(ch, root, dof_type):
    pend = list(ch.get(root, ()))
    aff = {root} if dof_type == BondDOFTypes.phi_p else set()
    while pend:
        n = pend.pop()
        aff.add(n)
        pend.extend(ch.get(n, ()))
    return aff


def _controlled_atoms(ch, nodes, allowed, raw_atom, dof_type, req):
    aff = _rotated_nodes(ch, nodes[raw_atom], dof_type)
    if nodes[req] not in aff or not aff.issubset(nodes[i] for i in allowed):
        return None
    return [i for i, n in enumerate(nodes) if n in aff]


def _scatter_kin_coords(
    base_coords,
    kin_coords,
    ligand_nodes,
    ligand_atom_indices,
    *,
    all_ligand_present,
    present_mask=None,
    sidechain_nodes,
    sidechain_atom_indices,
):
    """Scatter rebuilt ligand and sidechain coordinates from kinematic nodes."""
    coords = base_coords.clone()
    rows = torch.arange(coords.shape[0], device=coords.device)[:, None]
    lxyz = kin_coords[ligand_nodes.clamp(min=0)].to(coords.dtype)
    if all_ligand_present:
        coords[rows, ligand_atom_indices] = lxyz
    else:
        pres = ligand_nodes >= 0 if present_mask is None else present_mask
        coords[rows.expand_as(ligand_atom_indices)[pres], ligand_atom_indices[pres]] = (
            lxyz[pres]
        )
    if sidechain_nodes.shape[1]:
        coords[rows, sidechain_atom_indices] = kin_coords[sidechain_nodes].to(
            coords.dtype
        )
    return coords


def _sidechain_coordinate_metadata(
    pose_stack, docking_dofs, forest, *, id_to_node=None
):
    """Gather sidechain atoms and their per-chi downstream relationships."""
    ps, dev, ms = pose_stack, pose_stack.device, docking_dofs.sidechain_torsions
    if not ms:
        e = torch.empty((ps.n_poses, 0), dtype=_I64, device=dev)
        return e, e.clone(), torch.empty((0, 0), dtype=torch.bool, device=dev)
    if id_to_node is None:
        id_to_node = _forest_id_to_node(ps, forest.id)
    ch = _first_pose_children(forest, ps.max_n_pose_atoms)
    nparts, aparts, masks = [], [], []
    for blk in docking_dofs.sidechain_blocks:
        bt = ps.block_type(0, blk)
        bn = _block_kinforest_nodes(
            ps, blk, bt.n_atoms, forest.id, id_to_node=id_to_node
        )
        first, mask = bn[0].tolist(), np.zeros((len(ms), bt.n_atoms), dtype=bool)
        for i, m in enumerate(ms):
            if m.block != blk:
                continue
            atoms = _local_torsion_atoms(bt, m.torsion_index)
            moved = _controlled_atoms(
                ch,
                first,
                _sidechain_end_local_atoms(bt, atoms),
                m.raw_atom,
                m.dof_type,
                atoms[3],
            )
            if moved is None:
                raise ValueError(
                    f"sidechain chi {m.name!r} in block {blk} "
                    "does not control only its own downstream sidechain atoms"
                )
            mask[i, moved] = True
        loc = np.flatnonzero(mask.any(axis=0))
        at = torch.as_tensor(loc, device=dev)
        nparts.append(bn[:, at])
        aparts.append(ps.block_coord_offset64[:, blk, None] + at)
        masks.append(mask[:, loc])
    return (
        torch.cat(nparts, 1),
        torch.cat(aparts, 1),
        torch.as_tensor(np.concatenate(masks, axis=1), device=dev),
    )


def _sidechain_coordinate_indices(pose_stack, docking_dofs, forest, *, id_to_node=None):
    return _sidechain_coordinate_metadata(
        pose_stack, docking_dofs, forest, id_to_node=id_to_node
    )[:2]


def _sidechain_block_local_atoms(pose_stack, docking_dofs, blocks, *, skip_empty=False):
    """Return ``(block, local_moving_atoms)`` for each flexible sidechain block."""
    ps = pose_stack
    forest = _kin.PoseStackKinematicsModule(ps, docking_dofs.fold_forest).kmd.forest
    moving = _sidechain_coordinate_indices(ps, docking_dofs, forest)[1][0]
    res = []
    for blk in blocks:
        s = int(ps.block_coord_offset64[0, blk])
        sel = moving[(moving >= s) & (moving < s + ps.block_type(0, blk).n_atoms)] - s
        if not skip_empty or sel.numel():
            res.append((blk, sel))
    if skip_empty and sum(int(a.numel()) for _, a in res) != int(moving.numel()):
        raise ValueError("sidechain atom mapping is incomplete")
    return tuple(res)


def _local_torsion_atoms(bt, idx):
    uaids, name = bt.ordered_torsions[idx], bt.torsions[idx].name
    if any(int(u[1]) != -1 for u in uaids):
        raise ValueError(
            f"torsion {name!r} reaches another block; docking torsions must be block-local"
        )
    atoms = tuple(int(u[0]) for u in uaids)
    if any(a < 0 for a in atoms):
        raise ValueError(f"torsion {name!r} contains an unresolved atom")
    return atoms


def _inverse_dofs_from_forest(pose_stack, forest, dtype):
    kc = torch.zeros((forest.id.shape[0], 3), dtype=dtype, device=pose_stack.device)
    kc[1:] = pose_stack.coords.reshape(-1, 3)[forest.id[1:].to(_I64)].to(dtype)
    return _inverse_kin(
        kc,
        forest.parent,
        forest.frame_x,
        forest.frame_y,
        forest.frame_z,
        forest.doftype,
    )


def _inverse_dofs(pose_stack, kin_module):
    dtype = pose_stack.coords.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("ligand docking kinematics require float32 or float64 coords")
    return _inverse_dofs_from_forest(pose_stack, kin_module.kmd.forest, dtype)


def _batched_coord_dihedrals(coords, atom_nodes):
    """Measure ``[pose, torsion, 4]`` atom-node dihedrals in one batch."""
    return _coord_dihedrals(
        *coords[atom_nodes].double().reshape(-1, 4, 3).unbind(1)
    ).reshape(atom_nodes.shape[:2])


def _pose_dihedrals(ps, pidx, offs, atoms):
    flat = pidx[:, None, None] * ps.max_n_pose_atoms + (offs[..., None] + atoms[None])
    return _batched_coord_dihedrals(ps.coords.reshape(-1, 3), flat)


def _logical_torsions_from_coords(ps, dofs, *, include_ligand):
    ms = (
        [(dofs.ligand_block, t.torsion_index) for t in dofs.torsions]
        if include_ligand
        else []
    ) + [(m.block, m.torsion_index) for m in dofs.sidechain_torsions]
    if not ms:
        return ps.coords.new_empty((ps.n_poses, 0))
    dev = ps.device
    blks = torch.tensor([b for b, _ in ms], dtype=_I64, device=dev)
    atoms = torch.tensor(
        [_local_torsion_atoms(ps.block_type(0, b), i) for b, i in ms],
        dtype=_I64,
        device=dev,
    )
    return _pose_dihedrals(
        ps, _pose_indices(ps), ps.block_coord_offset64[:, blks], atoms
    ).to(dtype=ps.coords.dtype)


def _docking_torsions_from_coords(pose_stack, docking_dofs):
    return _logical_torsions_from_coords(pose_stack, docking_dofs, include_ligand=True)


def _sidechain_logical_torsions_from_coords(pose_stack, docking_dofs):
    return _logical_torsions_from_coords(pose_stack, docking_dofs, include_ligand=False)


class _TorsionResponseError(ValueError):
    """Format the measured matrix only if a failed repair needs diagnostics."""

    def __init__(self, message, values):
        super().__init__(message)
        self.values = values.detach()

    def __str__(self):
        return super().__str__() + str(self.values.cpu().tolist())


def _empirical_torsion_signs(
    kin_module, raw_dofs, ligand_nodes, torsion_atoms, raw_nodes, dof_types
):
    """Measure and validate declared-dihedral responses to each raw DOF."""
    if torsion_atoms.shape[0] == 0:
        return torch.empty(0, dtype=_I64, device=raw_dofs.device)

    # Measure in float64 regardless of pose dtype; fp32 forward kinematics near
    # the root jump introduces spurious non-unit slopes at delta=1e-3.
    md, delta = raw_dofs.double().contiguous(), 1.0e-3
    anodes = ligand_nodes[:, torsion_atoms]
    base = _batched_coord_dihedrals(kin_module(md), anodes)
    pert = md.clone()
    fm, fp = md.view(-1), pert.view(-1)
    fidx = raw_nodes * md.shape[1] + dof_types[None, :]
    rows = []
    for ti in range(torsion_atoms.shape[0]):
        col = fidx[:, ti]
        orig = fm.index_select(0, col)
        fp.index_copy_(0, col, orig + delta)
        changed = _batched_coord_dihedrals(kin_module(pert), anodes)
        fp.index_copy_(0, col, orig)
        rows.append(_wrap_angle(changed - base) / delta)
    del pert
    resp = torch.stack(rows, dim=1)
    slopes = torch.diagonal(resp, dim1=1, dim2=2)
    utol, itol = 5.0e-3, 1.0e-2
    off = ~torch.eye(resp.shape[1], dtype=torch.bool, device=resp.device)
    pos = slopes > 0
    fin, unit, cpl, mix = torch.stack(
        (
            torch.isfinite(resp).all(),
            ((slopes.abs() - 1).abs() <= utol).all(),
            ((resp.abs() > itol) & off).any(),
            (pos != pos[0:1]).any(),
        )
    ).tolist()
    p = "ligand torsion raw-DOF perturbation "
    checks = (
        (not fin, p + "must have finite declared-dihedral responses; measured ", resp),
        (
            not unit,
            p
            + f"must change its declared dihedral with unit magnitude (tol {utol}); measured ",
            slopes,
        ),
        (
            cpl,
            p
            + f"changes another declared dihedral by more than {itol} rad/rad; measured response matrices ",
            resp,
        ),
        (
            mix,
            "ligand torsion raw-DOF slope has inconsistent signs across poses: ",
            slopes,
        ),
    )
    for bad, msg, vals in checks:
        if bad:
            raise _TorsionResponseError(msg, vals)
    return torch.where(pos[0], 1, -1)


def _ligand_controllers(args):
    kmd, bt, bn, ahost, child, outer, pn, fixed = args
    phi_p, rev = int(BondDOFTypes.phi_p), fixed[0]
    ratoms = torch.where(rev, outer, child)
    dtypes = torch.where(rev, phi_p, int(BondDOFTypes.phi_c))
    rn = bn[:, ratoms]
    msgs = (
        "a reversed ligand torsion endpoint is not a child of its central atom",
        "a reversed ligand torsion controller is not a bond node",
        "both ends of a ligand torsion are fixed by the fold forest",
    )
    masks = (
        kmd.forest.parent[rn] != pn,
        kmd.forest.doftype[rn] != int(NodeType.bond),
        kmd.keep_atom_fixed[rn, phi_p],
    )
    for bad, msg in zip(torch.stack([(m & rev).any() for m in masks]).tolist(), msgs):
        if bad:
            raise ValueError(msg)
    first = bn[0]
    ids, pars = torch.stack((first, kmd.forest.parent[first].long())).cpu().tolist()
    by_id = {n: a for a, n in enumerate(ids)}
    lch = _children((by_id.get(p, -1) for p in pars), 0)

    def preserves(ctrl, comp, off):
        aff = _rotated_nodes(lch, ctrl, BondDOFTypes.phi_p)
        return comp and (aff & off) in (comp & off, off - comp)

    for ti in torch.nonzero(rev).flatten().cpu().tolist():
        atoms = ahost[ti]
        comp = _sidechain_end_local_atoms(bt, atoms)
        off = set(range(bt.n_atoms)) - set(atoms[1:3])
        if preserves(int(ratoms[ti]), comp, off):
            continue
        alt = int(child[ti])
        if bool(torch.any(kmd.keep_atom_fixed[bn[:, alt], phi_p])) or not preserves(
            alt, comp, off
        ):
            raise ValueError(
                "no ligand torsion controller preserves chemical components"
            )
        ratoms[ti] = alt
    return ratoms, dtypes


def _sidechain_controllers(args, blk, tidx, ch):
    kmd, bt, bn, ahost, child, outer, pn, fixed = args
    phi_p = int(BondDOFTypes.phi_p)

    def check_fixed(mask, what):
        if bool(torch.any(mask != mask[0:1])):
            raise ValueError(
                f"a {what} in block {blk} has inconsistent fixed-DOF status across poses"
            )

    check_fixed(fixed, "sidechain torsion")
    ratoms, dtypes, first = (
        torch.empty_like(child),
        torch.empty_like(child),
        bn[0].tolist(),
    )
    for chi, atoms in enumerate(ahost):
        allowed = _sidechain_end_local_atoms(bt, atoms)
        cands = [] if bool(fixed[0, chi]) else [(int(child[chi]), BondDOFTypes.phi_c)]
        atom = int(outer[chi])
        rev = bn[:, atom]
        rf = kmd.keep_atom_fixed[rev, phi_p]
        check_fixed(rf, "reversed sidechain torsion controller")
        if (
            torch.all(kmd.forest.parent[rev] == pn[:, chi])
            and torch.all(kmd.forest.doftype[rev] == int(NodeType.bond))
            and not bool(rf[0])
        ):
            cands.append((atom, BondDOFTypes.phi_p))
        for ra, dt in cands:
            if _controlled_atoms(ch, first, allowed, ra, dt, atoms[3]) is not None:
                ratoms[chi], dtypes[chi] = ra, int(dt)
                break
        else:
            name = bt.torsions[tidx[chi]].name
            raise ValueError(
                f"sidechain chi {name!r} in block {blk} has no raw controller whose "
                "downstream set is confined to that residue's sidechain; exclude this "
                "residue from flexible sidechain selection"
            )
    return ratoms, dtypes


def _resolve_block_torsions(ctx, blk, bt, ch=None):
    """Resolve controllers, empirical signs, and affine offsets for block torsions."""
    ps, kin, raw_dofs, id2n, pidx = ctx
    kmd = kin.kmd
    if ch is None:
        kind, loc, tidx = "ligand torsion", "", range(bt.n_torsions)
    else:
        kind, loc, tidx = (
            "sidechain torsion",
            f" in block {blk}",
            [int(i) for i in bt.sc_torsions],
        )
        if not tidx:
            return []
    label = kind + loc
    bn = _block_kinforest_nodes(ps, blk, bt.n_atoms, kmd.forest.id, id_to_node=id2n)
    ahost = [_local_torsion_atoms(bt, i) for i in tidx]
    tatoms = torch.tensor(ahost, dtype=_I64, device=ps.device).reshape(-1, 4)

    a, b, c, d = tatoms.unbind(1)
    nb, nc = bn[0, b], bn[0, c]
    c_ch = kmd.forest.parent[nc] == nb
    if bool(torch.any(c_ch == (kmd.forest.parent[nb] == nc))):
        raise ValueError(
            f"central atoms for a {label} are not a parent/child pair in the docking fold forest"
        )
    child, outer = torch.where(c_ch, c, b), torch.where(c_ch, a, d)
    cn, pn = bn[:, child], bn[:, torch.where(c_ch, b, c)]
    if ch is not None and bool(torch.any(kmd.forest.parent[cn] != pn)):
        raise ValueError(f"a {label} has inconsistent tree orientation across poses")
    if bool(torch.any(kmd.forest.doftype[cn] != int(NodeType.bond))):
        raise ValueError(f"a normal {label} controller is not a bond node")
    ctrl = (
        kmd,
        bt,
        bn,
        ahost,
        child,
        outer,
        pn,
        kmd.keep_atom_fixed[cn, int(BondDOFTypes.phi_c)],
    )
    ratoms, dtypes = (
        _ligand_controllers(ctrl)
        if ch is None
        else _sidechain_controllers(ctrl, blk, tidx, ch)
    )
    rn = bn[:, ratoms]
    if torch.unique(ratoms * raw_dofs.shape[1] + dtypes).numel() != ratoms.numel():
        raise ValueError(f"two {kind}s{loc} share the same raw DOF")

    signs = _empirical_torsion_signs(kin, raw_dofs, bn, tatoms, rn, dtypes)
    logical = _pose_dihedrals(ps, pidx, ps.block_coord_offset64[:, blk, None], tatoms)
    offs = (
        _wrap_angle(logical - signs[None, :] * raw_dofs[rn, dtypes[None, :]].double())
        .detach()
        .clone()
    )
    out = []
    for i, (atom, dof, sign) in enumerate(
        torch.stack((ratoms, dtypes, signs), 1).cpu().tolist()
    ):
        ti = tidx[i]
        tail = (atom, BondDOFTypes(dof), sign, offs[:, i])
        name = bt.torsions[ti].name
        out.append(
            LigandTorsionDOF(name, ti, *tail)
            if ch is None
            else SidechainTorsionDOF(blk, name, ti, i, *tail)
        )
    return out


def build_ligand_docking_dofs(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=()
) -> LigandDockingDOFs:
    """Build ligand and selected receptor-sidechain docking freedoms."""
    ps, lb = pose_stack, ligand_block
    if lb < 0 or lb >= ps.max_n_blocks:
        raise ValueError(f"ligand block {lb} is out of range")
    bt_inds = ps.block_type_ind64[:, lb].tolist()
    if any(i < 0 for i in bt_inds):
        raise ValueError(f"ligand block {lb} is absent from at least one pose")
    if len(set(bt_inds)) != 1:
        raise ValueError("all poses must use the same ligand block type")
    bt = ps.packed_block_types.active_block_types[bt_inds[0]]
    if bt.properties.polymer.is_polymer:
        raise ValueError(f"block {lb} ({bt.name}) is polymeric")
    sc = validated_sidechain_blocks(ps, lb, sidechain_blocks)

    ff = FoldForest.reasonable_fold_forest(ps)
    edges = ff.edges
    active = np.arange(edges.shape[1])[None, :] < ff.n_edges[:, None]
    counts = np.sum(
        active & (edges[:, :, 0] == int(EdgeType.root_jump)) & (edges[:, :, 2] == lb), 1
    )
    if np.any(counts != 1):
        raise ValueError(
            f"ligand block {lb} must have exactly one root jump per pose; found {counts.tolist()}"
        )
    del edges, active, counts
    kin = _kin.PoseStackKinematicsModule(ps, ff)
    raw_dofs = _inverse_dofs(ps, kin)
    pidx = _pose_indices(ps)
    ctx = (ps, kin, raw_dofs, _forest_id_to_node(ps, kin.kmd.forest.id), pidx)
    mappings = _resolve_block_torsions(ctx, lb, bt)
    sc_ms = []
    if sc:
        ch = _first_pose_children(kin.kmd.forest, ps.max_n_pose_atoms)
        for b in sc:
            sc_ms.extend(_resolve_block_torsions(ctx, b, ps.block_type(0, b), ch))

    mm = MoveMap.from_pose_stack(ps)

    def pp(v):
        return torch.full_like(pidx, v)

    blks = pp(lb)
    mm.set_move_all_jump_dofs_for_root_jump(pidx, blks, value=True)
    for bids, ms, setter, attr in (
        (blks, mappings, mm.set_move_named_torsion_for_blocks, "torsion_index"),
        (None, sc_ms, mm.set_move_sc_tor_for_blocks, "sc_torsion_index"),
    ):
        for m in ms:
            b = pp(m.block) if bids is None else bids
            if m.dof_type == BondDOFTypes.phi_c:
                setter(pidx, b, pp(getattr(m, attr)), value=True)
            else:
                mm.set_move_atom_dof_for_blocks(
                    pidx, b, pp(m.raw_atom), pp(int(m.dof_type)), value=True
                )

    return LigandDockingDOFs(ff, mm, lb, tuple(mappings), sc, tuple(sc_ms))
