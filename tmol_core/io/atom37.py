"""Shared Atom37 atom identity, slot routing and topology validation."""

from dataclasses import dataclass

import numpy
import biotite.structure
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.runtime import backend_for_array, to_numpy


class Atom37MappingError(ValueError):
    """An AtomArray cannot be routed unambiguously into an Atom37 tensor."""


def required_mainchain_entries(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    co: CanonicalOrdering,
) -> tuple[tuple[int, int, str], ...]:
    """Describe canonical mainchain atoms required for pose construction."""
    bs = biotite_structure
    starts = biotite.structure.get_residue_starts(bs)
    residue_names = biotite.structure.get_residues(bs)[1]
    entries = []
    for res, (s, rname) in enumerate(zip(starts, residue_names)):
        required = co.restypes_required_mainchain_atoms.get(rname) or ()
        mapping = co.restypes_atom_index_mapping[rname]
        label = f"{rname} {bs.chain_id[s]}:{bs.res_id[s]}{bs.ins_code[s]}"
        entries.extend((res, mapping[aname], f"{label}/{aname}") for aname in required)
    return tuple(entries)


def atom37_mapping(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    valid_atom_mask: numpy.ndarray,
    valid_res_inds: numpy.ndarray,
    valid_atom_inds: numpy.ndarray,
    max_n_tokens: int | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Validate and return source/target indices for Atom37 routing."""
    bs, names = biotite_structure, ("token_id", "atom37_slot")
    if missing := set(names) - set(bs.get_annotation_categories()):
        raise Atom37MappingError(
            "atom37 coordinate routing requires integer Biotite annotation(s): "
            + ", ".join(sorted(missing))
        )
    raw = [numpy.asarray(getattr(bs, n)) for n in names]
    for name, arr in zip(names, raw):
        if not numpy.issubdtype(arr.dtype, numpy.integer):
            raise Atom37MappingError(
                f"Biotite {name} annotation must have an integer dtype"
            )
    token_id, slot = (
        arr.astype(numpy.int64, copy=False)[valid_atom_mask] for arr in raw
    )
    mapped = (token_id >= 0) & (slot >= 0)
    if not numpy.any(mapped):
        raise Atom37MappingError("No supported Biotite atoms map to atom37_coords")
    m_tok, m_slot = token_id[mapped], slot[mapped]
    if numpy.any(m_slot >= 37):
        raise Atom37MappingError(
            f"atom37_slot values must be less than 37; got {int(m_slot.max())}"
        )
    if max_n_tokens is not None and numpy.any(m_tok >= max_n_tokens):
        raise Atom37MappingError(
            f"token_id {int(m_tok.max())} exceeds atom37_coords token count {max_n_tokens}"
        )
    pairs = numpy.column_stack((m_tok, m_slot))
    if numpy.unique(pairs, axis=0).shape[0] != pairs.shape[0]:
        raise Atom37MappingError(
            "Each mapped Biotite atom must use a unique (token_id, atom37_slot) pair"
        )
    return (
        m_tok,
        m_slot,
        numpy.asarray(valid_res_inds)[mapped],
        numpy.asarray(valid_atom_inds)[mapped],
    )


def validate_atom37_shape(coords):
    """Check the common Atom37 coordinate layout before preparing topology."""
    if coords.ndim != 4 or coords.shape[-2:] != (37, 3):
        raise ValueError(
            f"atom37_coords must have shape [n_poses, n_tokens, 37, 3], got {tuple(coords.shape)}"
        )


def _guard_invalid(runtime, coords, bad, result, on_eager, *args):
    if runtime.is_tracer(coords):
        return runtime.where(bad.any(), numpy.nan, result)
    if bool(bad.any()):
        on_eager(*args)
    return result


def _format_details(details, total: int, limit: int = 20) -> str:
    tail = f"; ... and {total - limit} more" if total > limit else ""
    return "; ".join(details) + tail


def validate_mainchain_coords(coords, entries):
    """Report absent atoms eagerly and mark invalid traced coordinates as missing."""
    if not entries:
        return coords
    rt = backend_for_array(coords)
    dev = rt.device_of(coords)
    residues, atoms, _ = zip(*entries)
    res_i, atm_i = (rt.from_numpy(i, device=dev) for i in (residues, atoms))
    absent = ~rt.isfinite(coords[:, res_i, atm_i]).all(-1)
    return _guard_invalid(
        rt, coords, absent, coords, raise_missing_mainchain_coords, absent, entries
    )


def canonical_atom37_coords(plan, co, coords):
    """Overlay mapped triplets on a Biotite reference in canonical atom order."""
    from .canonical_atom_array import canonical_reference_coords

    rt, bs = backend_for_array(coords), plan.structure
    dev, count = rt.device_of(coords), coords.shape[0]
    mp = (plan.valid_atom_mask, plan.valid_res_inds, plan.valid_atom_inds)
    routing = atom37_mapping(bs, *mp, coords.shape[1])
    ref = canonical_reference_coords(
        bs, len(plan.residue_names), co.max_n_canonical_atoms, *mp
    )
    if len(ref) not in (1, count):
        raise ValueError(
            f"Biotite structure has {len(ref)} poses but atom37_coords has {count}"
        )
    base = rt.broadcast_to(rt.from_numpy(ref, device=dev), (count, *ref.shape[1:]))
    toks, slots, res, atms = (rt.from_numpy(i, device=dev) for i in routing)
    src = coords[:, toks, slots]
    fin, miss = rt.isfinite(src), rt.isnan(src)
    bad = ~(fin.all(-1) | miss.all(-1))
    res_c = _guard_invalid(
        rt,
        coords,
        bad,
        rt.scatter_set(base, (slice(None), res, atms), src),
        lambda: raise_malformed_atom37_triplets(bad, (~(fin | miss)).any(-1), routing),
    )
    return validate_mainchain_coords(res_c, required_mainchain_entries(bs, co))


def atom37_slot_map_for_ordering(canonical_ordering, atom_names_by_slot):
    """Build residue-specific canonical atom indices, preserving terminal policy."""
    co = canonical_ordering
    n_slots = max((len(n) for n in atom_names_by_slot.values()), default=0)
    slot_map = numpy.full((co.n_restype_io_equiv_classes, n_slots), -1, numpy.int64)
    for ri, name3 in enumerate(co.restype_io_equiv_classes):
        if (names := atom_names_by_slot.get(name3)) is None:
            continue
        # Per residue class: H1/H2/H3 are terminus-only on amino acids but base atoms on NA/water.
        term = co.termini_only_atoms_by_class.get(name3, ())
        atom_idx = co.restypes_atom_index_mapping[name3]
        for slot, aname in enumerate(names):
            if aname and aname not in term and (ca := atom_idx.get(aname)) is not None:
                slot_map[ri, slot] = ca
    return slot_map


@dataclass(frozen=True)
class Atom37Routing:
    """Paired source/target indices for framework coordinate scatter."""

    source_indices: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    target_indices: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    canonical_shape: tuple[int, int, int]


def raise_malformed_atom37_triplets(malformed, has_infinity, routing):
    """Report source token and slot for at most 20 invalid coordinate triplets."""
    malformed = to_numpy(malformed)
    if isinstance(routing, Atom37Routing):
        poses, tokens, slots = (i[malformed] for i in routing.source_indices)
    else:
        poses, atoms = numpy.nonzero(malformed)
        tokens, slots = (to_numpy(i)[atoms] for i in routing[:2])
    details = [
        f"pose={p} token_id={t} atom37_slot={s} "
        f"({'contains infinity' if inf else 'partial NaN'})"
        for p, t, s, inf in zip(
            poses[:20], tokens, slots, to_numpy(has_infinity)[malformed]
        )
    ]
    raise Atom37MappingError(
        "Malformed mapped Atom37 coordinate triplet(s): "
        + _format_details(details, len(poses))
        + ". Each mapped triplet must be wholly finite or exactly "
        "[NaN, NaN, NaN] for a missing atom."
    )


def raise_missing_mainchain_coords(absent, required_mainchain_entries):
    """Report missing atoms in mainchain order, then by pose."""
    entries, poses = numpy.nonzero(to_numpy(absent).T)
    missing = [
        f"pose={pose} residue={required_mainchain_entries[entry][2]}"
        for entry, pose in zip(entries[:20], poses)
    ]
    raise Atom37MappingError(
        "Required mainchain coordinates are missing from both usable "
        "Atom37/Biotite coordinate sources: "
        + _format_details(missing, len(entries))
        + ". Supply a wholly finite mapped Atom37 triplet or, for an unmapped "
        "atom, a finite Biotite reference coordinate. Mapped all-NaN triplets "
        "are missing and never fall back to the reference."
    )


def prepare_atom37_routing(res_types, slot_map, n_slots, canonical_ordering):
    """Resolve static Atom37 topology without reading coordinates or frameworks."""
    co = canonical_ordering
    if slot_map is None:
        from tmol_core.io.atomworks_encoding import ATOMWORKS_ATOM37_NAMES

        slot_map = atom37_slot_map_for_ordering(co, ATOMWORKS_ATOM37_NAMES)
    res_types, slot_map = numpy.asarray(res_types), numpy.asarray(slot_map)
    if res_types.ndim != 2 or slot_map.ndim != 2:
        raise ValueError("res_types and slot_map must both be two-dimensional")
    if not all(numpy.issubdtype(x.dtype, numpy.integer) for x in (res_types, slot_map)):
        raise TypeError("res_types and slot_map must have integer dtypes")
    if n_slots < 0 or slot_map.shape[1] < n_slots:
        raise ValueError(
            f"slot map covers {slot_map.shape[1]} slots but coordinates supply {n_slots}"
        )
    classes, real = co.restype_io_equiv_classes, res_types >= 0
    if numpy.any(res_types < -1) or numpy.any(
        res_types[real] >= min(len(classes), slot_map.shape[0])
    ):
        raise ValueError("res_types contains an index outside the canonical slot map")
    used = numpy.unique(res_types[real])
    rows = slot_map[used, :n_slots]
    lengths = numpy.asarray(
        [len(co.restypes_ordered_atom_names[classes[i]]) for i in used]
    )
    if numpy.any(rows < -1) or numpy.any(rows >= lengths[:, None]):
        raise ValueError("slot_map contains an index outside the canonical atom range")
    unroutable = used[~(rows >= 0).any(axis=1)]
    if unroutable.size:
        named = ", ".join(classes[i] for i in unroutable[:8])
        raise ValueError(
            f"the slot map routes no atom of residue type(s) {named}, so their "
            "coordinates cannot come from atom37_coords. Supply a slot_map that "
            "covers them, or build the pose from the atom-array path instead"
        )
    ordered = numpy.sort(rows, axis=1)
    if numpy.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError("Multiple Atom37 slots route to the same canonical atom")
    pose, token = numpy.nonzero(real)
    can = slot_map[res_types[real], :n_slots]
    row, slot = numpy.nonzero(can >= 0)
    src = (pose[row], token[row], slot)
    dst = (src[0], src[1], can[row, slot].astype(numpy.int64))
    return Atom37Routing(src, dst, (*res_types.shape, co.max_n_canonical_atoms))


_BOND_TEMPLATE_FIELDS = frozenset(
    "disulfides cyclic_bonds covalent_bonds metal_coordination metal_sites".split()
)


@dataclass(frozen=True)
class Atom37BiotiteTopology:
    """Resolved host topology, Atom37 routing, and validation metadata."""

    plan: object
    routing: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
    fragment_mapping: object
    required_mainchain_entries: tuple[tuple[int, int, str], ...]
    has_metals: bool


def prepare_atom37_biotite_topology(
    structure, context, *, unknown_residues="drop"
) -> Atom37BiotiteTopology:
    """Resolve fragment expansion, canonical atom-array plan, and Atom37 routing."""
    from tmol_core.io.atom_array import is_metal
    from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array

    mapping = None
    if context.fragment_definitions:
        from tmol_core.ligand._fragmentation import _expand_fragmented_ligands

        structure, mapping = _expand_fragmented_ligands(
            structure, context.fragment_definitions
        )
    co = context.canonical_ordering
    plan = prepare_canonical_atom_array(
        structure,
        co,
        missing_density_distance_threshold=0.0,
        filter_missing_mainchain=False,
        chemical_database=context.parameter_database.chemical,
        cut_partners=context.cut_covalent_partners,
        unknown_residues=unknown_residues,
    )
    filtered = plan.structure
    return Atom37BiotiteTopology(
        plan,
        atom37_mapping(
            filtered, plan.valid_atom_mask, plan.valid_res_inds, plan.valid_atom_inds
        ),
        mapping,
        required_mainchain_entries(filtered, co),
        bool(is_metal(filtered).any()),
    )


def has_ambiguous_his_template(plan, canonical_ordering) -> bool:
    """Return True if any histidine in a canonical template has finite tautomer atoms."""
    his_inds = canonical_ordering.his_inds
    if not his_inds.his_co_aa_inds:
        return False
    from tmol_core.io.canonical_ordering import histidine_atom_indices

    indices = histidine_atom_indices(his_inds)[:, 4:7]
    res_types = numpy.asarray(plan.fields["res_types"])
    coords = numpy.asarray(plan.fields["coords"])
    rows = (
        numpy.zeros_like(res_types)
        if len(indices) == 1
        else numpy.clip(res_types, 0, len(indices) - 1)
    )
    selected = numpy.take_along_axis(
        coords, numpy.maximum(indices[rows], 0)[..., None], axis=2
    )
    is_his = numpy.isin(res_types, his_inds.his_co_aa_inds)
    return bool(numpy.any(is_his[..., None] & numpy.isfinite(selected).all(axis=-1)))


def expand_host_canonical_template(template: dict, count: int) -> dict:
    """Replicate a single-pose host canonical dict template to ``count`` poses."""
    n0, expanded = template["coords"].shape[0], {}
    for name, value in template.items():
        if name in _BOND_TEMPLATE_FIELDS and value is not None and count != n0:
            arr = numpy.asarray(value)
            rep = numpy.tile(arr, (count, 1))
            if rep.shape[0]:
                rep[:, 0] = numpy.repeat(numpy.arange(count), arr.shape[0])
            value = rep
        elif isinstance(value, numpy.ndarray) and value.ndim and value.shape[0] == n0:
            value = numpy.broadcast_to(value, (count, *value.shape[1:])).copy()
        expanded[name] = value
    return expanded


def canonical_atom_indices(
    types, offsets, mapping, methyl_perms, canonical_types=None, *, atom_counts=None
):
    """Match packed atoms to their named sources, including renamed VAL/LEU branches."""
    mapped = mapping[types]
    for (p, b), perm in methyl_perms.items():
        mapped[p, b, : len(perm)] = mapped[p, b, perm]
    valid = (types[..., None] >= 0) & (mapped >= 0)
    if atom_counts is not None:
        valid &= numpy.arange(mapped.shape[-1]) < atom_counts[types, None]
    p, b, atom = numpy.nonzero(valid)
    residue = b
    if canonical_types is not None:
        source = numpy.zeros_like(types)
        source[types >= 0] = numpy.nonzero(canonical_types >= 0)[1]
        residue = source[p, b]
    return (
        numpy.array((p, residue, mapped[p, b, atom]), numpy.int32),
        numpy.array((p, b, atom, offsets[p, b] + atom), numpy.int32),
    )


def build_atom37_replay_indices(
    types,
    offsets,
    canonical_types,
    active_block_types,
    max_n_atoms,
    bt_canonical_atom_ind_map,
    leaves,
    metal_placements=None,
    methyl_perms=None,
):
    """Build host index arrays mapping canonical Atom37 slots to packed atoms."""
    canonical, packed = canonical_atom_indices(
        types,
        offsets,
        bt_canonical_atom_ind_map[:, :max_n_atoms],
        methyl_perms or {},
        canonical_types,
        atom_counts=numpy.asarray([len(bt.atoms) for bt in active_block_types]),
    )
    p, b, atom, flat = packed
    leaf = leaves[types[p, b], atom]
    if metal_placements is not None and len(metal_placements):
        placed = {(int(i), int(a)) for i, a, _ in numpy.asarray(metal_placements)}
        leaf &= numpy.fromiter(
            ((i, a) not in placed for i, a in zip(p.tolist(), flat.tolist())),
            dtype=bool,
            count=leaf.size,
        )
    return canonical, packed, leaf


def build_atom37_frozen_indices(
    old_types, packed_types, old_offsets, packed_offsets, old_bts, packed_bts, frozen
):
    """Build host (pose, old_atom, packed_atom) indices for frozen blocks."""
    rows, src, dst = [], [], []
    for p, b in zip(*numpy.nonzero(numpy.asarray(frozen))):
        b0, b1 = old_bts[int(old_types[p, b])], packed_bts[int(packed_types[p, b])]
        if b0.name != b1.name:
            raise ValueError("input packing changed a frozen residue identity")
        ar = numpy.arange(n := len(b0.atoms))
        rows.extend([p] * n)
        src.extend(old_offsets[p, b] + ar)
        dst.extend(packed_offsets[p, b] + ar)
    return numpy.asarray((rows, src, dst), numpy.int32)
