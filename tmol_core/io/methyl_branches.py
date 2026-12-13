"""Framework-neutral equivalent VAL/LEU methyl branch qualification and planning."""

from dataclasses import dataclass
from typing import Any
import attr
import biotite.structure as struc
import numpy as np

from tmol_core.chemical.bond_orders import _chemical_bond_orders

METHYL_NAMING_PROTOCOL = "native_val_leu_equivalent_methyl_naming_fp64_sign_v2"
_MIN_IDEAL_NORMALIZED_VOLUME = 0.05
_ORIENTATION_ROUNDOFF_BOUND = 64 * float(np.finfo(np.float64).eps)
_MIN_BOND_LENGTH_A = 1.0e-4
_SOURCE_EQUIVALENT = "tmol_equivalent_methyls"
_DEFINITIONS = {
    "VAL": ("CB", "CA", "CG1", "CG2", "HB"),
    "LEU": ("CG", "CB", "CD1", "CD2", "HG"),
}


@dataclass(frozen=True)
class MethylBranch:
    """Qualified packed atom identities and their native orientation sign."""

    residue: str
    packed_indices: tuple[int, int, int, int]
    desired_sign: int


def normalized_methyl_volume_np(defining: np.ndarray) -> np.ndarray:
    """Normalized signed volume of (center, inward, branch1, branch2) in float64."""
    pts = np.asarray(defining, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        raise ValueError(
            "Cannot canonically name a methyl branch with nonfinite coordinates"
        )
    center = pts[..., 0, :]
    v_in = pts[..., 1, :] - center
    v1 = pts[..., 2, :] - center
    v2 = pts[..., 3, :] - center
    n_in = np.linalg.norm(v_in, axis=-1)
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    if np.any(
        (n_in < _MIN_BOND_LENGTH_A)
        | (n1 < _MIN_BOND_LENGTH_A)
        | (n2 < _MIN_BOND_LENGTH_A)
    ):
        raise ValueError(
            "Cannot canonically name a methyl branch with coincident atoms"
        )
    u_in = v_in / n_in[..., None]
    u1 = v1 / n1[..., None]
    u2 = v2 / n2[..., None]
    return np.sum(np.cross(u_in, u1) * u2, axis=-1)


def annotate_methyl_source_equivalence(structure):
    """Keep source chemistry exclusions through atom filtering and conversion."""
    if _SOURCE_EQUIVALENT in structure.get_annotation_categories():
        return structure
    structure = structure.copy()
    allowed = np.zeros(structure.array_length(), dtype=bool)
    categories = structure.get_annotation_categories()
    adjacency = None
    orders = {}
    if structure.bonds is not None:
        adjacency = [set() for _ in range(structure.array_length())]
        for a, b, order in structure.bonds.as_array():
            a, b = int(a), int(b)
            adjacency[a].add(b)
            adjacency[b].add(a)
            orders[frozenset((a, b))] = int(order)
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    for start, stop in zip(starts[:-1], starts[1:]):
        residue = str(structure.res_name[start])
        if residue not in _DEFINITIONS:
            continue
        ids = {str(structure.atom_name[i]): i for i in range(start, stop)}
        names = _DEFINITIONS[residue]
        if len(ids) != stop - start or any(n not in ids for n in names[:4]):
            continue
        if any(
            np.any(structure.get_annotation(k)[start:stop] != 0)
            for k in ("isotope", "isotope_number", "mass_number")
            if k in categories
        ) or np.any(np.isin(structure.element[start:stop], ["D", "T"])):
            continue
        center, inward, left, right = (ids[n] for n in names[:4])
        if any(
            structure.element[i].upper() != "C" for i in (center, inward, left, right)
        ):
            continue
        valid = True
        for atom, heavy, nh in (
            (center, {inward, left, right}, 1),
            (left, {center}, 3),
            (right, {center}, 3),
        ):
            if adjacency is None:
                neighbors = set()
                hydrogens = set()
            else:
                neighbors = adjacency[atom]
                hydrogens = {
                    i for i in neighbors if structure.element[i].upper() == "H"
                }
                if neighbors - hydrogens != heavy or len(hydrogens) not in (0, nh):
                    valid = False
                if any(adjacency[i] != {atom} for i in hydrogens):
                    valid = False
                if any(orders[frozenset((atom, i))] != 1 for i in neighbors):
                    valid = False
            for k in ("charge", "formal_charge"):
                if k in categories and np.any(
                    structure.get_annotation(k)[[atom, *hydrogens]] != 0
                ):
                    valid = False
            if "nhyd" in categories and not hydrogens:
                if structure.get_annotation("nhyd")[atom] != nh:
                    valid = False
        allowed[start:stop] = valid
    structure.set_annotation(_SOURCE_EQUIVALENT, allowed)
    return structure


def methyl_type_tables_np(active_block_types, chem_db, max_n_atoms: int):
    """Build host NumPy (definitions, signs, swaps) tables for qualified VAL/LEU types."""
    n_types = len(active_block_types)
    elements = {at.name: at.element for at in chem_db.atom_types}
    definitions = np.zeros((n_types, 4), dtype=np.int64)
    signs = np.zeros(n_types, dtype=np.int64)
    swaps = np.tile(np.arange(max_n_atoms, dtype=np.int64), (n_types, 1))
    for type_id, bt in enumerate(active_block_types):
        if bt.base_name not in _DEFINITIONS or bt.io_equiv_class != bt.base_name:
            continue
        names = _DEFINITIONS[bt.base_name]
        if any(name not in bt.atom_to_idx for name in names):
            continue
        center, inward, left, right, h = (int(bt.atom_to_idx[name]) for name in names)
        atom_elements = [elements[a.atom_type].upper() for a in bt.atoms]
        if [atom_elements[i] for i in (center, inward, left, right, h)] != [
            "C",
            "C",
            "C",
            "C",
            "H",
        ]:
            continue
        neighbors = [set() for _ in bt.atoms]
        orders = {}
        for pair, order in _chemical_bond_orders(bt, chem_db).items():
            a, b = (int(bt.atom_to_idx[name]) for name in pair)
            neighbors[a].add(b)
            neighbors[b].add(a)
            orders[frozenset((a, b))] = order
        if neighbors[center] != {inward, left, right, h} or neighbors[h] != {center}:
            continue
        child_h = []
        valid = True
        for branch in (left, right):
            children = neighbors[branch] - {center}
            if len(children) != 3 or any(
                atom_elements[j] != "H" or neighbors[j] != {branch} for j in children
            ):
                valid = False
                break
            child_h.append(sorted(children, key=lambda i: bt.atoms[i].name))
        if not valid:
            continue
        relevant_edges = (
            [(center, j) for j in (inward, left, right, h)]
            + [(left, j) for j in child_h[0]]
            + [(right, j) for j in child_h[1]]
        )
        if any(orders[frozenset(e)] != "SINGLE" for e in relevant_edges):
            continue
        lhs = [left, *child_h[0]]
        rhs = [right, *child_h[1]]
        if any(
            attr.evolve(bt.atoms[a], name="") != attr.evolve(bt.atoms[b], name="")
            for a, b in zip(lhs, rhs)
        ):
            continue
        if any(
            c.atom in {bt.atoms[i].name for i in (center, left, right)}
            for c in bt.connections
        ):
            continue
        icoor_indices = [int(bt.icoors_index[name]) for name in names[:4]]
        ideal = np.asarray(bt.ideal_coords, dtype=np.float64)[icoor_indices]
        volume = float(normalized_methyl_volume_np(ideal))
        if abs(volume) < _MIN_IDEAL_NORMALIZED_VOLUME:
            raise ValueError("Native ideal branch convention is degenerate")
        definitions[type_id] = (center, inward, left, right)
        signs[type_id] = 1 if volume > 0 else -1
        swaps[type_id, lhs] = rhs
        swaps[type_id, rhs] = lhs
    return definitions, signs, swaps


def _graph_from_biotite(structure):
    adj = [set() for _ in range(len(structure))]
    orders = {}
    for a, b, order in structure.bonds.as_array():
        a, b = int(a), int(b)
        adj[a].add(b)
        adj[b].add(a)
        orders[tuple(sorted((a, b)))] = int(order)
    return adj, orders


def _atom_key(structure, idx, has_ins):
    return (
        str(structure.chain_id[idx]),
        int(structure.res_id[idx]),
        str(structure.ins_code[idx]) if has_ins else "",
        str(structure.atom_name[idx]),
    )


def build_methyl_branch_plan(  # noqa: C901
    native: Any, pose: Any, *, source: Any = None, diagnostics: dict | None = None
) -> tuple[MethylBranch, ...]:
    """Qualify actual native VAL/LEU methyl chemistry and take convention from ideal coords."""
    from tmol_core.runtime import backend_for_pose

    be = backend_for_pose(pose)
    raw_types = getattr(pose, "block_type_ind64", None)
    if raw_types is None:
        raw_types = pose.block_type_ind
    types_arr = be.to_numpy(raw_types)
    if types_arr.ndim != 2 or types_arr.shape[0] != 1:
        raise ValueError("MethylBranch plan requires a single packed pose")
    adjacency, edge_order = _graph_from_biotite(native)
    native_cats = native.get_annotation_categories()
    native_has_ins = "ins_code" in native_cats
    source_by_key, source_adjacency, source_orders = {}, None, {}
    if source is not None:
        if source.bonds is None:
            raise ValueError(
                "Source topology must include bonds for branch qualification"
            )
        source_adjacency, source_orders = _graph_from_biotite(source)
        src_has_ins = "ins_code" in source.get_annotation_categories()
        for i in range(len(source)):
            key = _atom_key(source, i, src_has_ins)
            if key in source_by_key:
                raise ValueError("Ambiguous source atom identity for branch naming")
            source_by_key[key] = i
    packed_indices = (
        native.tmol_packed_index
        if "tmol_packed_index" in native_cats
        else np.arange(len(native))
    )
    if len(set(map(int, packed_indices))) != len(native):
        raise ValueError("Duplicate physical-to-packed atom mapping")
    physical_for_packed = {int(p): i for i, p in enumerate(packed_indices)}
    types = types_arr[0].tolist()
    offsets = be.to_numpy(pose.block_coord_offset)[0].tolist()
    candidates, result = [], []
    for block, type_id in enumerate(types):
        if type_id < 0:
            continue
        bt = pose.packed_block_types.active_block_types[type_id]
        base = bt.base_name
        if base not in _DEFINITIONS:
            continue
        candidates.append(block)
        names = _DEFINITIONS[base]
        if any(name not in bt.atom_to_idx for name in names):
            continue
        packed_ids = [int(offsets[block]) + int(bt.atom_to_idx[n]) for n in names]
        if any(j not in physical_for_packed for j in packed_ids):
            raise ValueError("Native topology omits a physical branch atom")
        ids = [physical_for_packed[j] for j in packed_ids]
        center, inward, left, right, h = ids
        if max(ids) >= len(native):
            raise ValueError("Native topology is not in packed atom order")
        if [str(native.atom_name[j]) for j in ids] != list(names):
            raise ValueError("Native/template atom identity mismatch in branch naming")
        if any(str(native.res_name[j]) != base for j in ids):
            continue
        if [str(native.element[j]).upper() for j in ids] != ["C", "C", "C", "C", "H"]:
            continue
        if adjacency[center] != {inward, left, right, h} or adjacency[h] != {center}:
            continue
        child_h, valid = [], True
        for branch in (left, right):
            children = adjacency[branch] - {center}
            if len(children) != 3 or any(
                str(native.element[j]).upper() != "H" or adjacency[j] != {branch}
                for j in children
            ):
                valid = False
                break
            child_h.append(sorted(children))
        if not valid:
            continue
        motif = sorted({center, inward, left, right, h, *child_h[0], *child_h[1]})
        relevant_edges = (
            [(center, j) for j in (inward, left, right, h)]
            + [(left, j) for j in child_h[0]]
            + [(right, j) for j in child_h[1]]
        )
        if any(edge_order[tuple(sorted(e))] != 1 for e in relevant_edges):
            continue
        if any(
            np.any(native.get_annotation(k)[motif] != 0)
            for k in ("isotope", "isotope_number", "mass_number")
            if k in native_cats
        ):
            valid = False
        if "formal_charge" in native_cats and np.any(
            native.get_annotation("formal_charge")[motif] != 0
        ):
            valid = False
        for k in ("charge", "formal_charge"):
            if k in native_cats:
                ch = native.get_annotation(k)
                if ch[left] != ch[right] or sorted(ch[child_h[0]].tolist()) != sorted(
                    ch[child_h[1]].tolist()
                ):
                    valid = False
        if source is not None and valid:
            source_pairs = []
            for j in motif:
                key = _atom_key(native, j, native_has_ins)
                if key not in source_by_key:
                    if str(native.element[j]).upper() != "H":
                        valid = False
                    continue
                source_pairs.append((j, source_by_key[key]))
            source_ids = [i for _, i in source_pairs]
            if valid:
                src_cats = source.get_annotation_categories()
                if any(
                    np.any(source.get_annotation(k)[source_ids] != 0)
                    for k in ("isotope", "isotope_number", "mass_number")
                    if k in src_cats
                ):
                    valid = False
                for j, i in source_pairs:
                    if (
                        str(source.element[i]).upper() != str(native.element[j]).upper()
                        or str(source.res_name[i]) != base
                    ):
                        valid = False
                by_native, selected = dict(source_pairs), set(source_ids)
                for native_center, expected_heavy, max_h in (
                    (center, {inward, left, right}, 1),
                    (left, {center}, 3),
                    (right, {center}, 3),
                ):
                    sc = by_native[native_center]
                    nbrs = source_adjacency[sc]
                    heavy_nbrs = {
                        i
                        for i in nbrs
                        if str(source.element[i]).upper() not in {"H", "D", "T"}
                    }
                    if heavy_nbrs != {by_native[j] for j in expected_heavy}:
                        valid = False
                    hyds = nbrs - heavy_nbrs
                    if len(hyds) not in (0, max_h) or any(
                        str(source.element[i]).upper() != "H"
                        or i not in selected
                        or source_adjacency[i] != {sc}
                        for i in hyds
                    ):
                        valid = False
                    if any(source_orders[tuple(sorted((sc, i)))] != 1 for i in nbrs):
                        valid = False
                for k in ("charge", "formal_charge"):
                    if k in src_cats:
                        ch = source.get_annotation(k)
                        if ch[by_native[left]] != ch[by_native[right]]:
                            valid = False
                        if k in native_cats and any(
                            ch[i] != native.get_annotation(k)[j]
                            for j, i in source_pairs
                        ):
                            valid = False
                if "nhyd" in src_cats:
                    for j, expected in ((center, 1), (left, 3), (right, 3)):
                        i = by_native[j]
                        explicit = sum(
                            str(source.element[k]).upper() == "H"
                            for k in source_adjacency[i]
                        )
                        if explicit == 0:
                            imp = source.get_annotation("nhyd")[i]
                            if not np.isfinite(imp) or imp != expected:
                                valid = False
        if not valid:
            continue
        icoor_indices = [int(bt.icoors_index[name]) for name in names[:4]]
        ideal = np.asarray(bt.ideal_coords, dtype=np.float64)[icoor_indices]
        volume = float(normalized_methyl_volume_np(ideal))
        if abs(volume) < _MIN_IDEAL_NORMALIZED_VOLUME:
            raise ValueError("Native ideal branch convention is degenerate")
        residue = (
            f"{native.chain_id[center]}:{native.res_name[center]}"
            f"{native.res_id[center]}"
        )
        result.append(
            MethylBranch(residue, tuple(packed_ids[:4]), 1 if volume > 0 else -1)
        )
    if diagnostics is not None:
        diagnostics.update(
            candidate_residues=len(candidates),
            qualified_residues=len(result),
            skipped_residues=len(candidates) - len(result),
            protocol=METHYL_NAMING_PROTOCOL,
        )
    return tuple(result)
