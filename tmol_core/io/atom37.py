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
    starts = biotite.structure.get_residue_starts(biotite_structure)
    residue_names = biotite.structure.get_residues(biotite_structure)[1]
    entries = []
    for residue, (start, residue_name) in enumerate(zip(starts, residue_names)):
        required = co.restypes_required_mainchain_atoms.get(residue_name) or ()
        mapping = co.restypes_atom_index_mapping[residue_name]
        label = (
            f"{residue_name} {biotite_structure.chain_id[start]}:"
            f"{biotite_structure.res_id[start]}"
            f"{biotite_structure.ins_code[start]}"
        )
        entries.extend(
            (residue, mapping[atom_name], f"{label}/{atom_name}")
            for atom_name in required
        )
    return tuple(entries)


def atom37_mapping(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    valid_atom_mask: numpy.ndarray,
    valid_res_inds: numpy.ndarray,
    valid_atom_inds: numpy.ndarray,
    max_n_tokens: int | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Validate and return source/target indices for Atom37 routing."""
    categories = set(biotite_structure.get_annotation_categories())
    missing = {"token_id", "atom37_slot"} - categories
    if missing:
        raise Atom37MappingError(
            "atom37 coordinate routing requires integer Biotite annotation(s): "
            + ", ".join(sorted(missing))
        )

    token_id = numpy.asarray(biotite_structure.token_id)
    slot = numpy.asarray(biotite_structure.atom37_slot)
    if not numpy.issubdtype(token_id.dtype, numpy.integer):
        raise Atom37MappingError(
            "Biotite token_id annotation must have an integer dtype"
        )
    if not numpy.issubdtype(slot.dtype, numpy.integer):
        raise Atom37MappingError(
            "Biotite atom37_slot annotation must have an integer dtype"
        )

    token_id = token_id.astype(numpy.int64, copy=False)[valid_atom_mask]
    slot = slot.astype(numpy.int64, copy=False)[valid_atom_mask]
    mapped = (token_id >= 0) & (slot >= 0)
    if numpy.any(slot[mapped] >= 37):
        maximum = int(slot[mapped].max())
        raise Atom37MappingError(
            f"atom37_slot values must be less than 37; got {maximum}"
        )
    if not numpy.any(mapped):
        raise Atom37MappingError("No supported Biotite atoms map to atom37_coords")
    if max_n_tokens is not None and numpy.any(token_id[mapped] >= max_n_tokens):
        maximum = int(token_id[mapped].max())
        raise Atom37MappingError(
            f"token_id {maximum} exceeds atom37_coords token count {max_n_tokens}"
        )

    source_pairs = numpy.column_stack((token_id[mapped], slot[mapped]))
    if numpy.unique(source_pairs, axis=0).shape[0] != source_pairs.shape[0]:
        raise Atom37MappingError(
            "Each mapped Biotite atom must use a unique (token_id, atom37_slot) pair"
        )
    return (
        token_id[mapped],
        slot[mapped],
        numpy.asarray(valid_res_inds)[mapped],
        numpy.asarray(valid_atom_inds)[mapped],
    )


def validate_atom37_shape(coords):
    """Check the common Atom37 coordinate layout before preparing topology."""
    if coords.ndim != 4 or coords.shape[-2:] != (37, 3):
        raise ValueError(
            "atom37_coords must have shape [n_poses, n_tokens, 37, 3]"
            f", got {tuple(coords.shape)}"
        )


def validate_mainchain_coords(coords, entries):
    """Report absent atoms eagerly and mark invalid traced coordinates as missing."""
    if not entries:
        return coords
    runtime = backend_for_array(coords)
    device = runtime.device_of(coords)
    residues, atoms, _ = zip(*entries)
    indices = tuple(runtime.from_numpy(i, device=device) for i in (residues, atoms))
    absent = ~runtime.isfinite(coords[:, indices[0], indices[1]]).all(-1)
    if runtime.is_tracer(coords):
        return runtime.where(absent.any(), numpy.nan, coords)
    if bool(absent.any()):
        raise_missing_mainchain_coords(absent, entries)
    return coords


def canonical_atom37_coords(plan, co, coords):
    """Overlay mapped triplets on a Biotite reference in canonical atom order.

    All-NaN mapped triplets stay missing. Only unmapped atoms use the reference.
    """
    from .canonical_atom_array import canonical_reference_coords

    runtime = backend_for_array(coords)
    device = runtime.device_of(coords)
    mapping = (plan.valid_atom_mask, plan.valid_res_inds, plan.valid_atom_inds)
    routing = atom37_mapping(plan.structure, *mapping, coords.shape[1])
    ref = canonical_reference_coords(
        plan.structure, len(plan.residue_names), co.max_n_canonical_atoms, *mapping
    )
    count = coords.shape[0]
    if len(ref) not in (1, count):
        raise ValueError(
            f"Biotite structure has {len(ref)} poses but atom37_coords has {count}"
        )
    base = runtime.broadcast_to(
        runtime.from_numpy(ref, device=device), (count, *ref.shape[1:])
    )
    tokens, slots, residues, atoms = (
        runtime.from_numpy(index, device=device) for index in routing
    )
    source = coords[:, tokens, slots]
    finite = runtime.isfinite(source)
    missing = runtime.isnan(source)
    malformed = ~(finite.all(-1) | missing.all(-1))
    result = runtime.scatter_set(base, (slice(None), residues, atoms), source)
    if runtime.is_tracer(coords):
        result = runtime.where(malformed.any(), numpy.nan, result)
    elif bool(malformed.any()):
        raise_malformed_atom37_triplets(
            malformed, (~(finite | missing)).any(-1), routing
        )
    return validate_mainchain_coords(
        result, required_mainchain_entries(plan.structure, co)
    )


def atom37_slot_map_for_ordering(canonical_ordering, atom_names_by_slot):
    """Build residue-specific canonical atom indices, preserving terminal policy."""
    n_slots = max((len(names) for names in atom_names_by_slot.values()), default=0)
    slot_map = numpy.full(
        (canonical_ordering.n_restype_io_equiv_classes, n_slots),
        -1,
        dtype=numpy.int64,
    )
    for restype_index, name3 in enumerate(canonical_ordering.restype_io_equiv_classes):
        names = atom_names_by_slot.get(name3)
        if names is None:
            continue
        # Per residue type, not pooled: H1, H2 and H3 are terminus-only on an
        # amino acid but ordinary base atoms of DG, DA, DT and water, and a
        # pooled set would leave those unrouted and silently rebuilt.
        terminus_atoms = canonical_ordering.termini_only_atoms_by_class.get(name3, ())
        atom_index = canonical_ordering.restypes_atom_index_mapping[name3]
        for slot, atom_name in enumerate(names):
            if not atom_name or atom_name in terminus_atoms:
                continue
            canonical_atom = atom_index.get(atom_name)
            if canonical_atom is not None:
                slot_map[restype_index, slot] = canonical_atom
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
        poses, tokens, slots = (
            indices[malformed] for indices in routing.source_indices
        )
    else:
        poses, atoms = numpy.nonzero(malformed)
        tokens, slots = (to_numpy(indices)[atoms] for indices in routing[:2])
    infinite = to_numpy(has_infinity)[malformed]
    details = [
        f"pose={pose} token_id={token} atom37_slot={slot} "
        f"({'contains infinity' if inf else 'partial NaN'})"
        for pose, token, slot, inf in zip(poses[:20], tokens, slots, infinite)
    ]
    tail = f"; ... and {len(poses) - 20} more" if len(poses) > 20 else ""
    raise Atom37MappingError(
        "Malformed mapped Atom37 coordinate triplet(s): "
        + "; ".join(details)
        + tail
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
    tail = f"; ... and {len(entries) - 20} more" if len(entries) > 20 else ""
    raise Atom37MappingError(
        "Required mainchain coordinates are missing from both usable "
        "Atom37/Biotite coordinate sources: "
        + "; ".join(missing)
        + tail
        + ". Supply a wholly finite mapped Atom37 triplet or, for an unmapped "
        "atom, a finite Biotite reference coordinate. Mapped all-NaN triplets "
        "are missing and never fall back to the reference."
    )


def prepare_atom37_routing(res_types, slot_map, n_slots, canonical_ordering):
    """Resolve static Atom37 topology without reading coordinates or frameworks.

    Residue indices are ``[pose, token]``, with -1 for padding. The integer
    ``[residue_type, slot]`` map uses -1 for absent slots. Each supplied atom
    must have one source slot; multiple slots targeting one atom are ambiguous.
    The returned paired indices can be placed on any execution device.
    """
    if slot_map is None:
        from tmol_core.io.atomworks_encoding import ATOMWORKS_ATOM37_NAMES

        slot_map = atom37_slot_map_for_ordering(
            canonical_ordering, ATOMWORKS_ATOM37_NAMES
        )
    res_types, slot_map = numpy.asarray(res_types), numpy.asarray(slot_map)
    if res_types.ndim != 2 or slot_map.ndim != 2:
        raise ValueError("res_types and slot_map must both be two-dimensional")
    if not all(numpy.issubdtype(x.dtype, numpy.integer) for x in (res_types, slot_map)):
        raise TypeError("res_types and slot_map must have integer dtypes")
    if n_slots < 0 or slot_map.shape[1] < n_slots:
        raise ValueError(
            f"slot map covers {slot_map.shape[1]} slots but coordinates supply "
            f"{n_slots}"
        )
    classes = canonical_ordering.restype_io_equiv_classes
    real = res_types >= 0
    if numpy.any(res_types < -1) or numpy.any(
        res_types[real] >= min(len(classes), slot_map.shape[0])
    ):
        raise ValueError("res_types contains an index outside the canonical slot map")
    used = numpy.unique(res_types[real])
    rows = slot_map[used, :n_slots]
    width = canonical_ordering.max_n_canonical_atoms
    lengths = numpy.asarray(
        [len(canonical_ordering.restypes_ordered_atom_names[classes[i]]) for i in used]
    )
    if numpy.any(rows < -1) or numpy.any(rows >= lengths[:, None]):
        raise ValueError("slot_map contains an index outside the canonical atom range")
    unroutable = used[~(rows >= 0).any(axis=1)]
    if unroutable.size:
        named = ", ".join(classes[index] for index in unroutable[:8])
        raise ValueError(
            f"the slot map routes no atom of residue type(s) {named}, so their "
            "coordinates cannot come from atom37_coords. Supply a slot_map that "
            "covers them, or build the pose from the atom-array path instead"
        )
    ordered = numpy.sort(rows, axis=1)
    if numpy.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError("Multiple Atom37 slots route to the same canonical atom")
    # Index only real rows, including the empty/all-padding case. No placeholder
    # residue or canonical atom is needed for padding.
    pose, token = numpy.nonzero(real)
    canonical = slot_map[res_types[real], :n_slots]
    row, slot = numpy.nonzero(canonical >= 0)
    source = (pose[row], token[row], slot)
    target = (source[0], source[1], canonical[row, slot].astype(numpy.int64))
    return Atom37Routing(source, target, (*res_types.shape, width))


_BOND_TEMPLATE_FIELDS = frozenset(
    {
        "disulfides",
        "cyclic_bonds",
        "covalent_bonds",
        "metal_coordination",
        "metal_sites",
    }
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
    routing = atom37_mapping(
        filtered, plan.valid_atom_mask, plan.valid_res_inds, plan.valid_atom_inds
    )
    return Atom37BiotiteTopology(
        plan=plan,
        routing=routing,
        fragment_mapping=mapping,
        required_mainchain_entries=required_mainchain_entries(filtered, co),
        has_metals=bool(is_metal(filtered).any()),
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
    ambiguous_atoms = numpy.maximum(indices[rows], 0)
    is_his = numpy.isin(res_types, his_inds.his_co_aa_inds)
    selected = numpy.take_along_axis(coords, ambiguous_atoms[..., None], axis=2)
    return bool(numpy.any(is_his[..., None] & numpy.isfinite(selected).all(axis=-1)))


def expand_host_canonical_template(template: dict, count: int) -> dict:
    """Replicate a single-pose host canonical dict template to ``count`` poses."""
    template_poses = template["coords"].shape[0]
    expanded = {}
    for name, value in template.items():
        if (
            name in _BOND_TEMPLATE_FIELDS
            and value is not None
            and count != template_poses
        ):
            arr = numpy.asarray(value)
            repeated = numpy.tile(arr, (count, 1))
            if repeated.shape[0]:
                repeated[:, 0] = numpy.repeat(numpy.arange(count), arr.shape[0])
            expanded[name] = repeated
        elif (
            isinstance(value, numpy.ndarray)
            and value.ndim
            and value.shape[0] == template_poses
        ):
            expanded[name] = numpy.broadcast_to(value, (count, *value.shape[1:])).copy()
        else:
            expanded[name] = value
    return expanded


def canonical_atom_indices(
    types, offsets, mapping, methyl_perms, canonical_types=None, *, atom_counts=None
):
    """Match packed atoms to their named sources, including renamed VAL/LEU branches."""
    # Advanced indexing makes a private table, leaving cached type metadata intact.
    mapped = mapping[types]
    for (p, b), permutation in methyl_perms.items():
        mapped[p, b, : len(permutation)] = mapped[p, b, permutation]
    valid = (types[..., None] >= 0) & (mapped >= 0)
    if atom_counts is not None:
        valid &= numpy.arange(mapped.shape[-1]) < atom_counts[types, None]
    p, b, atom = numpy.nonzero(valid)
    residue = b
    if canonical_types is not None:
        # Replay reads the original input, which can still contain padding.
        source = numpy.zeros_like(types)
        source[types >= 0] = numpy.nonzero(canonical_types >= 0)[1]
        residue = source[p, b]
    canonical = numpy.array((p, residue, mapped[p, b, atom]), dtype=numpy.int32)
    packed = numpy.array((p, b, atom, offsets[p, b] + atom), dtype=numpy.int32)
    return canonical, packed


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
    rows, source, target = [], [], []
    for p, b in zip(*numpy.nonzero(numpy.asarray(frozen))):
        before = old_bts[int(old_types[p, b])]
        after = packed_bts[int(packed_types[p, b])]
        if before.name != after.name:
            raise ValueError("input packing changed a frozen residue identity")
        count = len(before.atoms)
        rows.extend([p] * count)
        source.extend(old_offsets[p, b] + numpy.arange(count))
        target.extend(packed_offsets[p, b] + numpy.arange(count))
    return numpy.asarray((rows, source, target), numpy.int32)
