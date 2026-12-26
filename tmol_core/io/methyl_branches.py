"""Framework-neutral equivalent VAL/LEU methyl branch qualification and planning."""

from dataclasses import dataclass, field
import weakref
from typing import Any
import attr
import biotite.structure as struc
import numpy as np

from tmol_core.chemical.bond_orders import _chemical_bond_orders
from tmol_core.runtime import (
    Array,
    Device,
    backend_for_array,
    backend_name_for_object,
    get_runtime,
    to_numpy,
)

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

    def __post_init__(self) -> None:
        if (
            not isinstance(self.packed_indices, tuple)
            or len(self.packed_indices) != 4
            or any(
                isinstance(i, bool)
                or not isinstance(i, (int, np.integer))
                or int(i) < 0
                for i in self.packed_indices
            )
            or len({int(i) for i in self.packed_indices}) != 4
        ):
            raise ValueError(
                "MethylBranch.packed_indices must be a 4-tuple of distinct "
                "non-negative integers"
            )
        if (
            isinstance(self.desired_sign, bool)
            or not isinstance(self.desired_sign, (int, np.integer))
            or int(self.desired_sign) not in (-1, 1)
        ):
            raise ValueError("MethylBranch.desired_sign must be -1 or 1")


def normalized_methyl_volume_np(defining: np.ndarray) -> np.ndarray:
    """Normalized signed volume of (center, inward, branch1, branch2) in float64."""
    return _normalized_methyl_volume(np.asarray(defining, dtype=np.float64))


def _normalized_methyl_volume(x: Array) -> Array:
    """The same signed triple product for ideal templates and live coordinates."""
    vectors = x[..., 1:, :] - x[..., :1, :]
    host = isinstance(x, np.ndarray)
    be = np if host else backend_for_array(x)
    lengths = np.linalg.norm(vectors, axis=-1) if host else be.vector_norm(vectors)
    finite = be.isfinite(vectors).all()
    distinct = (lengths >= _MIN_BOND_LENGTH_A).all()
    # Check all branches in one device synchronization on the normal path.
    unit = vectors / be.where(lengths > 0, lengths, 1.0)[..., None]
    volume = (be.cross(unit[..., 0, :], unit[..., 1, :]) * unit[..., 2, :]).sum(-1)
    resolved = host or (abs(volume) > _ORIENTATION_ROUNDOFF_BOUND).all()
    if not bool(finite & distinct & resolved):
        if not bool(finite):
            raise ValueError(
                "Cannot canonically name a methyl branch with nonfinite coordinates"
            )
        if not bool(distinct):
            raise ValueError(
                "Cannot canonically name a methyl branch with coincident atoms"
            )
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    return volume


def _branch_hydrogens(atom, heavy, nh, adj, is_h):
    """Return explicit hydrogens, or None for an incompatible bond graph."""
    if adj is None:
        return set()
    neighbors = set()
    for nb, order in adj.get(atom, ()):
        if order != 1:
            return None
        neighbors.add(nb)
    hydrogens = {nb for nb in neighbors if is_h[nb]}
    if neighbors - hydrogens != heavy or len(hydrogens) not in (0, nh):
        return None
    for h_idx in hydrogens:
        h_nbs = adj.get(h_idx, ())
        if len(h_nbs) != 1 or h_nbs[0][0] != atom:
            return None
    return hydrogens


def annotate_methyl_source_equivalence(structure):
    """Keep source chemistry exclusions through atom filtering and conversion."""
    if _SOURCE_EQUIVALENT in structure.get_annotation_categories():
        return structure
    structure = structure.copy()
    n_atoms = structure.array_length()
    allowed = np.zeros(n_atoms, dtype=bool)
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    first_res = structure.res_name[starts[:-1]]
    val_leu_res = np.flatnonzero((first_res == "VAL") | (first_res == "LEU"))
    if not len(val_leu_res):
        structure.set_annotation(_SOURCE_EQUIVALENT, allowed)
        return structure
    categories = set(structure.get_annotation_categories())
    starts_list = starts.tolist()
    val_leu_list = val_leu_res.tolist()
    adj: dict[int, list[tuple[int, int]]] | None = None
    if structure.bonds is not None:
        bond_arr = structure.bonds.as_array()
        adj = {}
        if len(bond_arr):
            is_val_leu = np.zeros(n_atoms, dtype=bool)
            for r in val_leu_list:
                is_val_leu[starts_list[r] : starts_list[r + 1]] = True
            keep = is_val_leu[bond_arr[:, 0]] | is_val_leu[bond_arr[:, 1]]
            for a, b, order in bond_arr[keep].tolist():
                adj.setdefault(a, []).append((b, order))
                adj.setdefault(b, []).append((a, order))
    aname_arr = structure.atom_name
    elem_arr = structure.element
    is_h = ((elem_arr == "H") | (elem_arr == "h")).tolist()
    has_dt = bool(
        (
            (elem_arr == "D")
            | (elem_arr == "T")
            | (elem_arr == "d")
            | (elem_arr == "t")
        ).any()
    )
    isotope_arrs = [
        arr
        for k in ("isotope", "isotope_number", "mass_number")
        if k in categories and np.any((arr := structure.get_annotation(k)) != 0)
    ]
    charge_arrs = [
        arr
        for k in ("charge", "formal_charge")
        if k in categories and np.any((arr := structure.get_annotation(k)) != 0)
    ]
    nhyd_arr = structure.get_annotation("nhyd") if "nhyd" in categories else None
    first_res_list = first_res.tolist()
    for r in val_leu_list:
        start, stop = starts_list[r], starts_list[r + 1]
        residue = first_res_list[r]
        local_names = aname_arr[start:stop].tolist()
        ids = {name: start + off for off, name in enumerate(local_names)}
        names = _DEFINITIONS[residue]
        if len(ids) != stop - start or any(n not in ids for n in names[:4]):
            continue
        local_elems = elem_arr[start:stop].tolist()
        if any(np.any(arr[start:stop] != 0) for arr in isotope_arrs) or (
            has_dt and any(e.upper() in ("D", "T") for e in local_elems)
        ):
            continue
        center, inward, left, right = (ids[n] for n in names[:4])
        if any(
            local_elems[i - start].upper() != "C" for i in (center, inward, left, right)
        ):
            continue
        valid = True
        for atom, heavy, nh in (
            (center, {inward, left, right}, 1),
            (left, {center}, 3),
            (right, {center}, 3),
        ):
            hydrogens = _branch_hydrogens(atom, heavy, nh, adj, is_h)
            if hydrogens is None:
                valid = False
                break
            if charge_arrs:
                idxs = [atom, *hydrogens]
                if any(np.any(arr[idxs] != 0) for arr in charge_arrs):
                    valid = False
            if nhyd_arr is not None and not hydrogens:
                if nhyd_arr[atom] != nh:
                    valid = False
        allowed[start:stop] = valid
    structure.set_annotation(_SOURCE_EQUIVALENT, allowed)
    return structure


def _ideal_methyl_sign(bt, names) -> int:
    ideal = np.asarray(bt.ideal_coords, dtype=np.float64)[
        [int(bt.icoors_index[n]) for n in names[:4]]
    ]
    volume = float(normalized_methyl_volume_np(ideal))
    if abs(volume) < _MIN_IDEAL_NORMALIZED_VOLUME:
        raise ValueError("Native ideal branch convention is degenerate")
    return 1 if volume > 0 else -1


def _methyl_child_hydrogens(center, inward, left, right, h, adj, elements, key_fn=None):
    if adj[center] != {inward, left, right, h} or adj[h] != {center}:
        return None
    child_h = []
    for branch in (left, right):
        children = adj[branch] - {center}
        if len(children) != 3 or any(
            elements[j] != "H" or adj[j] != {branch} for j in children
        ):
            return None
        child_h.append(sorted(children, key=key_fn))
    return child_h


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
        child_h = _methyl_child_hydrogens(
            center,
            inward,
            left,
            right,
            h,
            neighbors,
            atom_elements,
            key_fn=lambda i: bt.atoms[i].name,
        )
        if child_h is None:
            continue
        relevant_edges = (
            [(center, j) for j in (inward, left, right, h)]
            + [(left, j) for j in child_h[0]]
            + [(right, j) for j in child_h[1]]
        )
        if any(orders[frozenset(e)] != "SINGLE" for e in relevant_edges):
            continue
        lhs, rhs = [left, *child_h[0]], [right, *child_h[1]]
        if any(
            attr.evolve(bt.atoms[a], name="") != attr.evolve(bt.atoms[b], name="")
            for a, b in zip(lhs, rhs)
        ) or any(
            c.atom in {bt.atoms[i].name for i in (center, left, right)}
            for c in bt.connections
        ):
            continue
        definitions[type_id] = (center, inward, left, right)
        signs[type_id] = _ideal_methyl_sign(bt, names)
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
    from tmol_core.runtime import to_numpy

    raw_types = getattr(pose, "block_type_ind64", None)
    if raw_types is None:
        raw_types = pose.block_type_ind
    types_arr = to_numpy(raw_types)
    if types_arr.ndim != 2 or types_arr.shape[0] != 1:
        raise ValueError("MethylBranch plan requires a single packed pose")
    if native.bonds is None:
        raise ValueError("Native topology must include bonds for branch qualification")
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
    offsets = to_numpy(pose.block_coord_offset)[0].tolist()
    candidates, result = 0, []
    for block, type_id in enumerate(types):
        if type_id < 0:
            continue
        bt = pose.packed_block_types.active_block_types[type_id]
        base = bt.base_name
        if base not in _DEFINITIONS:
            continue
        candidates += 1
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
            candidate_residues=candidates,
            qualified_residues=len(result),
            skipped_residues=candidates - len(result),
            protocol=METHYL_NAMING_PROTOCOL,
        )
    return tuple(result)


@dataclass(frozen=True)
class PreparedMethylBranchIndices:
    """Validated topology-only indices, reusable across coordinate graphs."""

    rows: Array
    desired_sign: Array
    n_heavy: int
    _plan: tuple[MethylBranch, ...] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _mapping_ref: weakref.ReferenceType[Array] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _mapping_version: int | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _packed_signature: tuple[int, ...] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


def _packed_indices(mapping):
    mapping = to_numpy(mapping)
    if mapping.ndim != 1 or mapping.dtype.kind not in "iu":
        raise ValueError("Expected a one-dimensional integer source-heavy mapping")
    packed = tuple(mapping.tolist())
    if len(set(packed)) != len(packed) or any(p < 0 for p in packed):
        raise ValueError("Invalid source-heavy mapping")
    return packed


def _branch_rows(packed, plan):
    lookup = {p: i for i, p in enumerate(packed)}
    try:
        row_values = [[lookup[p] for p in item.packed_indices] for item in plan]
    except KeyError as error:
        raise ValueError(
            "MethylBranch naming requires all four heavy atoms to be retained"
        ) from error
    branch_rows = [row[i] for row in row_values for i in (2, 3)]
    if len(set(branch_rows)) != len(branch_rows):
        raise ValueError("Overlapping branch canonicalization plans")
    return row_values


def prepare_methyl_branch_indices(
    source_heavy_to_packed: Array,
    plan: tuple[MethylBranch, ...],
    *,
    device: Device | None = None,
) -> PreparedMethylBranchIndices:
    """Resolve packed atom identities once; no coordinate-dependent decisions."""
    be = get_runtime(
        backend_name_for_object(device)
        or backend_name_for_object(source_heavy_to_packed)
    )
    packed = _packed_indices(source_heavy_to_packed)
    plan = tuple(plan)
    row_values = _branch_rows(packed, plan)
    if device is None:
        device = be.device_of(source_heavy_to_packed)
    rows = be.from_numpy(row_values, dtype=be.idx_dtype, device=device)
    signs = be.from_numpy(
        [p.desired_sign for p in plan], dtype=be.idx_dtype, device=device
    )
    return PreparedMethylBranchIndices(
        rows.reshape(-1, 4),
        signs,
        len(packed),
        _plan=plan,
        _mapping_ref=weakref.ref(source_heavy_to_packed),
        _mapping_version=be.array_version(source_heavy_to_packed),
        _packed_signature=packed,
    )


def _validate_prepared_indices(
    prepared: PreparedMethylBranchIndices,
    mapping: Array,
    plan: tuple[MethylBranch, ...],
    n_heavy: int,
) -> None:
    if prepared.n_heavy != n_heavy:
        raise ValueError("Invalid source-heavy mapping")
    plan = tuple(plan)
    if len(prepared.rows) != len(plan) or len(prepared.desired_sign) != len(plan):
        raise ValueError("Prepared branch indices do not match plan")
    if prepared._plan is not None:
        if prepared._plan != plan:
            raise ValueError("Prepared branch indices do not match plan")
    elif plan:
        if not np.array_equal(
            to_numpy(prepared.desired_sign), [item.desired_sign for item in plan]
        ):
            raise ValueError("Prepared branch indices do not match plan")
    if (
        prepared._mapping_ref is not None
        and prepared._mapping_ref() is mapping
        and prepared._mapping_version is not None
        and backend_for_array(mapping).array_version(mapping)
        == prepared._mapping_version
    ):
        return
    packed = _packed_indices(mapping)
    if prepared._packed_signature is not None:
        if packed != prepared._packed_signature:
            raise ValueError(
                "Prepared branch indices do not match source-heavy mapping"
            )
        return
    if plan:
        rows = to_numpy(prepared.rows).tolist()
        if any(
            any(idx < 0 or idx >= n_heavy for idx in row)
            or tuple(packed[idx] for idx in row) != item.packed_indices
            for row, item in zip(rows, plan, strict=True)
        ):
            raise ValueError(
                "Prepared branch indices do not match source-heavy mapping"
            )


def normalize_methyl_branches(
    heavy: Array,
    source_heavy_to_packed: Array,
    plan: tuple[MethylBranch, ...],
    *,
    prepared: PreparedMethylBranchIndices | None = None,
) -> tuple[Array, Array]:
    """Return a pure coordinate permutation and an auditable source-row map."""
    if heavy.ndim != 2 or heavy.shape[-1] != 3:
        raise ValueError("Expected [n_heavy,3] angstrom coordinates")
    be = backend_for_array(heavy)
    device = be.device_of(heavy)
    permutation = be.arange(len(heavy), dtype=be.idx_dtype, device=device)
    mapping = source_heavy_to_packed
    if (plan or prepared is not None) and mapping.shape != (len(heavy),):
        raise ValueError("Expected one source-heavy mapping index per coordinate")
    if prepared is not None:
        _validate_prepared_indices(prepared, mapping, plan, len(heavy))
    if not plan:
        return heavy, permutation
    if prepared is None:
        prepared = prepare_methyl_branch_indices(mapping, plan, device=device)
    rows = prepared.rows
    if rows.device != device or prepared.desired_sign.device != device:
        raise ValueError("Prepared branch indices must be on the coordinate device")
    return _relabel(heavy, rows, prepared.desired_sign, permutation)


def _relabel(heavy, rows, signs, permutation):
    """Resolve orientation in FP64, then gather from the original live coordinates."""
    be = backend_for_array(heavy)
    with be.double_precision():
        volume = _normalized_methyl_volume(
            be.cast(be.detach(heavy[rows]), be.dtype("float64"))
        )
        swap = volume * signs < 0
    branches = rows[:, 2:]
    reversed_rows = be.stack((rows[:, 3], rows[:, 2]), axis=1)
    permutation = be.scatter_set(
        permutation, branches, be.where(swap[:, None], reversed_rows, branches)
    )
    return heavy[permutation], permutation
