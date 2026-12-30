"""User-defined fragmentation of fully prepared ligands.

Fragments are specified by the integer ``tmol_fragment_id`` annotation on the
input Biotite AtomArray. Chemistry is perceived once for the complete ligand;
these functions only partition that prepared chemistry.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

import biotite.structure as struc
import numpy as np

from tmol_core.chemical.ideal_coords import full_ideal_coords as _full_ideal_coords
from tmol_core.chemical import Connection, Icoor, RawResidueType
from tmol_core.chemical.bond_orders import _bond_type_name
from tmol_core.chemical.icoor_tree import _signed_dihedral_angle, _vertex_angle
from tmol_core.ligand._graph_utils import _bond_adjacency, _residue_types
from tmol_core.ligand._registry import LigandPreparation

FRAGMENT_ID_ANNOTATION = "tmol_fragment_id"
MAX_FRAGMENT_CONNECTIONS = 4
MIN_FRAGMENT_HEAVY_ATOMS = 3


@dataclass(frozen=True)
class FragmentConnection:
    """One directed side of a cut bond."""

    fragment_id: int
    partner_fragment_id: int
    connection_name: str
    partner_connection_name: str
    atom_name: str
    partner_atom_name: str
    bond_type: str
    in_ring: bool = False


@dataclass(frozen=True)
class LigandFragmentDefinition:
    """Structure-independent definition of one fragmented ligand type."""

    ligand_name: str
    atom_to_fragment: Mapping[str, int]
    fragment_ids: tuple[int, ...]
    fragment_preparations: tuple[LigandPreparation, ...]
    connections: tuple[FragmentConnection, ...]

    def fragment_name(self, fragment_id: int) -> str:
        return f"{self.ligand_name}.{fragment_id}"


@dataclass(frozen=True)
class LigandFragmentBlockMapping:
    """Map a user fragment ID onto its block in a built pose."""

    pose_index: int
    ligand_name: str
    residue_label: int
    pose_residue_label: int
    chain_label: str
    insertion_code: str
    fragment_id: int
    block_index: int
    atom_names: tuple[str, ...]

    @property
    def fragment_name(self) -> str:
        return f"{self.ligand_name}.{self.fragment_id}"


@dataclass(frozen=True)
class FragmentedLigandPoseMapping:
    """Runtime mapping and connection list for a fragmented pose."""

    blocks: tuple[LigandFragmentBlockMapping, ...]
    connection_pairs: tuple[tuple[int, str, int, str], ...]

    def split(self, pose_index: int) -> "FragmentedLigandPoseMapping":
        """Return the mapping for one pose, reindexed as pose zero."""
        return replace(
            self,
            blocks=tuple(
                replace(block, pose_index=0)
                for block in self.blocks
                if block.pose_index == pose_index
            ),
        )


def _fragment_ids_from_atom_array(atom_array: struc.AtomArray) -> np.ndarray | None:
    """Return validated fragment IDs, or ``None`` when no split is requested."""
    if FRAGMENT_ID_ANNOTATION not in atom_array.get_annotation_categories():
        return None
    raw_ids = np.asarray(getattr(atom_array, FRAGMENT_ID_ANNOTATION))
    if raw_ids.ndim != 1 or raw_ids.shape[0] != atom_array.array_length():
        raise ValueError(f"{FRAGMENT_ID_ANNOTATION} must contain one integer per atom")
    if not np.issubdtype(raw_ids.dtype, np.integer):
        raise ValueError(f"{FRAGMENT_ID_ANNOTATION} values must be integers")
    fragment_ids = raw_ids.astype(np.int64)
    if np.any(fragment_ids < 0):
        raise ValueError(f"{FRAGMENT_ID_ANNOTATION} values must be non-negative")
    return (
        None
        if not fragment_ids.size or (fragment_ids == fragment_ids[0]).all()
        else fragment_ids
    )


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b, in radians; zero where the points coincide."""
    return (
        0.0
        if float(np.linalg.norm(a - b) * np.linalg.norm(c - b)) < 1e-12
        else _vertex_angle(a, b, c)
    )


def _fragment_atom_tree(
    atom_names: Sequence[str],
    bonds: Sequence[tuple],
    coords: Mapping[str, np.ndarray],
) -> tuple[list[str], dict[str, str], dict[str, tuple[str, str]]]:
    adjacency = _bond_adjacency(bonds, atom_names)
    root = max(atom_names, key=lambda name: len(adjacency[name]))
    order, parent, queue = [], {root: root}, deque([root])
    while queue:
        order.append(current := queue.popleft())
        for neighbor in sorted(adjacency[current]):
            if neighbor not in parent:
                parent[neighbor] = current
                queue.append(neighbor)
    if len(order) != len(atom_names):
        raise ValueError("fragment atoms must form one connected component")

    pos, n_order, grandparents = {n: i for i, n in enumerate(order)}, len(order), {}

    def first_earlier(cands, exclude, limit, fallback):
        return next(
            (n for n in cands if n not in exclude and pos.get(n, n_order) < limit),
            fallback,
        )

    for name in order:
        par, limit = parent[name], pos[name]
        gp = parent.get(par, par)
        if name != root and gp == par:
            gp = first_earlier(adjacency[par], (name,), limit, gp)
        ggp = parent.get(gp, gp)
        if name != root and ggp in (name, par, gp):
            cands = (*adjacency[par], *adjacency.get(gp, ()))
            ggp = first_earlier(cands, (name, par, gp), limit, ggp)
        grandparents[name] = (gp, ggp)
    return order, parent, grandparents


def _point_icoor(
    name, target, par, gp, ggp, coords, *, dihedral=True, theta=None, dist=None
) -> Icoor:
    p_pos = coords[par]
    phi = (
        -_signed_dihedral_angle(target, p_pos, coords[gp], coords[ggp])
        if dihedral
        else 0.0
    )
    ang = math.pi - _angle(target, p_pos, coords[gp]) if theta is None else theta
    length = float(np.linalg.norm(target - p_pos)) if dist is None else dist
    return Icoor(name, phi, ang, length, par, gp, ggp)


def _atom_icoors(order, parent, grandparents, coords) -> list[Icoor]:
    return [
        _point_icoor(
            name,
            coords[name],
            parent[name],
            *grandparents[name],
            coords,
            dihedral=i >= 3,
            theta=0.0 if i == 0 else (math.pi if i == 1 else None),
            dist=0.0 if i == 0 else None,
        )
        for i, name in enumerate(order)
    ]


def _validate_bonded_cut_layout(
    ligand_name: str,
    adjacency: Mapping[str, Sequence[str]],
    cut_bonds: Sequence[tuple],
) -> None:
    """Reject layouts containing bonded terms that span three or more blocks."""
    cut_edges = {frozenset(bond[:2]) for bond in cut_bonds}
    cut_atoms = set().union(*cut_edges)
    cut_partner: dict[str, str] = {}
    for atom, neighbors in adjacency.items():
        if atom not in cut_atoms:
            continue
        for neighbor in neighbors:
            if frozenset((atom, neighbor)) in cut_edges:
                if atom in cut_partner:
                    raise ValueError(
                        f"{ligand_name}: no atom may participate in more than one fragment "
                        "cut; impropers spanning three blocks are not supported"
                    )
                cut_partner[atom] = neighbor

    # Once cuts are disjoint, a forbidden torsion must be cut-local-cut.
    for a, b in cut_partner.items():
        for c in adjacency[b]:
            if c != a and c in cut_partner and (d := cut_partner[c]) not in (a, b, c):
                raise ValueError(
                    f"{ligand_name}: fragment cuts are too close along bonded path "
                    f"{a}-{b}-{c}-{d}; torsions spanning three blocks are not supported"
                )


def _validate_scoring_cut_layout(restype: RawResidueType, cut_bonds: Sequence[tuple]):
    """Reject cuts that break nonbonded scoring geometry assumptions."""
    from tmol_core.ligand._chemistry_tables import _get_hbond_properties

    hbond_properties = _get_hbond_properties()
    atom_types = _residue_types(restype)
    bad_cuts = [
        f"{atom}-{nbr} ({atype})"
        for bond in cut_bonds
        for atom, nbr in ((bond[0], bond[1]), (bond[1], bond[0]))
        if hbond_properties.get(atype := atom_types[atom], {}).get("is_acceptor")
    ]
    if bad_cuts:
        raise ValueError(
            f"{restype.name}: fragment cuts through hbond/lk_ball acceptor "
            "geometry are not supported; acceptor atoms must remain in the "
            "same fragment as their bonded frame atoms. Unsupported cut(s): "
            + ", ".join(bad_cuts)
        )


def _build_ligand_fragment_definition(  # noqa: C901
    preparation: LigandPreparation,
    source_atom_array: struc.AtomArray,
) -> LigandFragmentDefinition | None:
    """Partition a fully prepared ligand according to its source annotation."""
    restype = preparation.residue_type
    source_ids = _fragment_ids_from_atom_array(source_atom_array)
    if source_ids is None:
        return None
    if np.any(source_ids == 0):
        zeros = list(map(str, source_atom_array.atom_name[source_ids == 0][:8]))
        raise ValueError(
            f"{restype.name}: every atom in a fragmented residue must have a "
            f"positive {FRAGMENT_ID_ANNOTATION}; found 0 for {zeros}"
        )

    snames = list(map(str, source_atom_array.atom_name))
    source_name_to_id = dict(zip(snames, map(int, source_ids)))
    source_elements = dict(
        zip(snames, np.char.upper(source_atom_array.element.astype(str)).tolist())
    )
    atom_names = [a.name for a in restype.atoms]
    adjacency = _bond_adjacency(restype.bonds, atom_names)
    atom_to_fragment = {
        n: source_name_to_id[n] for n in atom_names if n in source_name_to_id
    }
    unresolved = set(atom_names) - set(atom_to_fragment)
    while unresolved:
        progressed = False
        for name in tuple(unresolved):
            nbrs = {
                atom_to_fragment[n] for n in adjacency[name] if n in atom_to_fragment
            }
            if len(nbrs) == 1:
                atom_to_fragment[name] = nbrs.pop()
                unresolved.remove(name)
                progressed = True
        if not progressed:
            raise ValueError(
                f"{restype.name}: could not assign prepared atoms to fragments: {sorted(unresolved)}"
            )
    # Retain source-only hydrogen names in the mapping; prepared ligands may rename H.
    atom_to_fragment.update(source_name_to_id)

    fragment_ids = sorted({atom_to_fragment[a.name] for a in restype.atoms})
    if orphan_ids := set(atom_to_fragment.values()) - set(fragment_ids):
        raise ValueError(
            f"{restype.name}: fragment id(s) {sorted(orphan_ids)} have no prepared atoms"
        )
    cut_bonds = [
        b for b in restype.bonds if atom_to_fragment[b[0]] != atom_to_fragment[b[1]]
    ]
    _validate_bonded_cut_layout(restype.name, adjacency, cut_bonds)
    _validate_scoring_cut_layout(restype, cut_bonds)

    conns_by_frag: dict[int, list[FragmentConnection]] = {f: [] for f in fragment_ids}
    directed_connections: list[FragmentConnection] = []
    for cut_idx, bond in enumerate(cut_bonds, start=1):
        a, b = bond[:2]
        fa, fb = atom_to_fragment[a], atom_to_fragment[b]
        na, nb = f"conn_{cut_idx}_{fa}_to_{fb}", f"conn_{cut_idx}_{fb}_to_{fa}"
        in_ring = bool(bond[3]) if len(bond) > 3 else False
        order = _bond_type_name(bond)
        for conn in (
            FragmentConnection(fa, fb, na, nb, a, b, order, in_ring),
            FragmentConnection(fb, fa, nb, na, b, a, order, in_ring),
        ):
            conns_by_frag[conn.fragment_id].append(conn)
            directed_connections.append(conn)

    coords, type_els = _full_ideal_coords(restype), preparation.atom_type_elements or {}
    fragment_preparations: list[LigandPreparation] = []
    for fid in fragment_ids:
        fname = f"{restype.name}.{fid}"
        atoms = tuple(a for a in restype.atoms if atom_to_fragment[a.name] == fid)
        names = [a.name for a in atoms]
        name_set = set(names)

        def in_frag(bs):
            return tuple(b for b in bs if b[0] in name_set and b[1] in name_set)

        local_bonds = in_frag(restype.bonds)
        try:
            order, parent, gp_map = _fragment_atom_tree(names, local_bonds, coords)
        except ValueError as err:
            raise ValueError(
                f"{fname}: fragment must be one connected component"
            ) from err

        n_heavy = sum(
            (
                source_elements.get(a.name)
                or type_els.get(a.atom_type)
                or a.atom_type[:1]
            ).upper()
            != "H"
            for a in atoms
        )
        if n_heavy < MIN_FRAGMENT_HEAVY_ATOMS:
            raise ValueError(
                f"{fname}: fragments require at least {MIN_FRAGMENT_HEAVY_ATOMS} "
                f"heavy atoms; found {n_heavy}"
            )
        if len(frag_conns := conns_by_frag[fid]) > MAX_FRAGMENT_CONNECTIONS:
            raise ValueError(
                f"{fname}: at most {MAX_FRAGMENT_CONNECTIONS} "
                "inter-block connections are supported"
            )

        icoors = _atom_icoors(order, parent, gp_map, coords)
        if frag_conns:
            local_adj = _bond_adjacency(local_bonds, names)
            for c in frag_conns:
                if not local_adj[p := c.atom_name]:
                    raise ValueError(f"connection atom {p} has no local frame atom")
                gp = min(local_adj[p])
                ggp = [n for n in local_adj[gp] if n != p] or [
                    n for n in names if n not in (p, gp)
                ]
                if not ggp:
                    raise ValueError(
                        f"connection at {p} lacks a third local frame atom"
                    )
                tpos = coords[c.partner_atom_name]
                icoors.append(
                    _point_icoor(c.connection_name, tpos, p, gp, min(ggp), coords)
                )

        torsions = tuple(
            t
            for t in restype.torsions
            if all(a.atom in name_set for a in (t.a, t.b, t.c, t.d))
        )
        tnames = {t.name for t in torsions}
        rt = RawResidueType(
            fname,
            restype.name,
            fname,
            fname,
            atoms,
            tuple(al for al in restype.atom_aliases if al.name in name_set),
            local_bonds,
            tuple(
                Connection(c.connection_name, c.atom_name, c.bond_type, c.in_ring)
                for c in frag_conns
            ),
            torsions,
            tuple(icoors),
            restype.properties,
            tuple(s for s in restype.chi_samples if s.chi_dihedral in tnames),
            order[0],
            hydrogens_regenerated=False,
            io_bond_orders=in_frag(restype.io_bond_orders),
            is_ligand_fragment=True,
        )
        fragment_preparations.append(
            LigandPreparation(
                rt,
                {n: q for n, q in preparation.partial_charges.items() if n in name_set},
                preparation.cartbonded_params,
                preparation.atom_type_elements,
            )
        )

    return LigandFragmentDefinition(
        restype.name,
        atom_to_fragment,
        tuple(fragment_ids),
        tuple(fragment_preparations),
        tuple(directed_connections),
    )


def _expand_fragmented_ligands(  # noqa: C901
    structure: struc.AtomArray | struc.AtomArrayStack,
    definitions: Sequence[LigandFragmentDefinition],
) -> tuple[struc.AtomArray | struc.AtomArrayStack, FragmentedLigandPoseMapping]:
    """Replace each annotated ligand residue with contiguous fragment residues."""
    if not definitions:
        return structure, FragmentedLigandPoseMapping((), ())
    definition_by_name = {d.ligand_name: d for d in definitions}
    is_stack = isinstance(structure, struc.AtomArrayStack)
    rep = structure[0] if is_stack else structure
    boundaries = struc.get_residue_starts(rep, add_exclusive_stop=True)
    full_ann = (
        np.asarray(getattr(rep, FRAGMENT_ID_ANNOTATION))
        if FRAGMENT_ID_ANNOTATION in rep.get_annotation_categories()
        else None
    )

    atom_order, output_names, output_res_ids = [], [], []
    block_records, connection_pairs = [], []
    block_idx, next_res_id = 0, int(np.max(rep.res_id)) + 1

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        start, end = int(start), int(end)
        ligand_name = str(rep.res_name[start])
        if (definition := definition_by_name.get(ligand_name)) is None:
            atom_order.extend(range(start, end))
            output_names.extend(map(str, rep.res_name[start:end]))
            output_res_ids.extend(map(int, rep.res_id[start:end]))
            block_idx += 1
            continue

        local_ids, ann = [], None if full_ann is None else full_ann[start:end]
        for local_i, raw_name in enumerate(rep.atom_name[start:end]):
            atom_name = str(raw_name)
            if (fid := definition.atom_to_fragment.get(atom_name)) is None:
                raise ValueError(
                    f"{ligand_name}: atom {atom_name!r} is absent from the prepared "
                    "fragment mapping"
                )
            if ann is not None and int(ann[local_i]) != fid:
                raise ValueError(
                    f"{ligand_name}: {FRAGMENT_ID_ANNOTATION} changed for atom "
                    f"{atom_name!r} after the build context was created"
                )
            local_ids.append(fid)

        block_for_frag: dict[int, int] = {}
        meta = (
            int(rep.res_id[start]),
            str(rep.chain_id[start]),
            str(rep.ins_code[start]),
        )
        for fid in definition.fragment_ids:
            selected = [start + i for i, v in enumerate(local_ids) if v == fid]
            if not selected:
                raise ValueError(
                    f"{ligand_name}.{fid}: no atoms found in this structure"
                )
            atom_order.extend(selected)
            output_names.extend([definition.fragment_name(fid)] * len(selected))
            syn_id, next_res_id = next_res_id, next_res_id + 1
            output_res_ids.extend([syn_id] * len(selected))
            block_for_frag[fid] = block_idx
            anames = tuple(str(rep.atom_name[i]) for i in selected)
            block_records.append(
                LigandFragmentBlockMapping(
                    0,
                    ligand_name,
                    meta[0],
                    syn_id,
                    meta[1],
                    meta[2],
                    fid,
                    block_idx,
                    anames,
                )
            )
            block_idx += 1

        seen_pairs: set[frozenset[str]] = set()
        for c in definition.connections:
            key = frozenset((c.connection_name, c.partner_connection_name))
            if key not in seen_pairs:
                seen_pairs.add(key)
                connection_pairs.append(
                    (
                        block_for_frag[c.fragment_id],
                        c.connection_name,
                        block_for_frag[c.partner_fragment_id],
                        c.partner_connection_name,
                    )
                )

    expanded = (structure[:, atom_order] if is_stack else structure[atom_order]).copy()
    # Replace Biotite's U3 res_name so deterministic names like ``XYZ.12`` fit.
    width = max(3, max(map(len, output_names), default=3))
    expanded.set_annotation("res_name", np.asarray(output_names, dtype=f"U{width}"))
    expanded.set_annotation("res_id", np.asarray(output_res_ids, dtype=np.int32))
    # Remove cut bonds so canonical conversion does not treat them as conjugations.
    if expanded.bonds is not None:
        orig_res = np.repeat(
            np.arange(len(boundaries) - 1), boundaries[1:] - boundaries[:-1]
        )[atom_order]
        bonds = expanded.bonds.as_array()
        a, b = bonds[:, 0], bonds[:, 1]
        is_cut = (orig_res[a] == orig_res[b]) & (
            expanded.res_id[a] != expanded.res_id[b]
        )
        expanded.bonds = struc.BondList(expanded.array_length(), bonds[~is_cut])

    blocks = tuple(
        replace(rec, pose_index=pose_i)
        for pose_i in range(len(structure) if is_stack else 1)
        for rec in block_records
    )
    return expanded, FragmentedLigandPoseMapping(blocks, tuple(connection_pairs))
