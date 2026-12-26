"""Chemical retained-atom identities and sampler-owned packing copy plans."""

from collections import OrderedDict
import math

import attr
import numpy
from typing import Generic, Mapping, Tuple, TypeVar, Union
from tmol_core.cache import AnnotationKey
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.weak_identity_cache import WeakIdentityLRU

IndexArray = TypeVar("IndexArray")

_CHEM_DB_ATOMIC_NUMBERS_CACHE = WeakIdentityLRU(capacity=32)
_FINGERPRINT_BASIS_CAPACITY = 8
_FINGERPRINT_HISTORY_CAPACITY = 16


def _lru_get(owner, attr_name: str, key):
    cache = getattr(owner, attr_name, None)
    if not isinstance(cache, OrderedDict) or key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _lru_set(owner, attr_name: str, key, value, capacity: int):
    cache = getattr(owner, attr_name, None)
    if not isinstance(cache, OrderedDict):
        cache = OrderedDict()
        setattr(owner, attr_name, cache)
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > capacity:
        cache.popitem(last=False)
    return value


def _atomic_number_for_atom_type(chem_db) -> dict[str, int]:
    """Map atom type names to atomic numbers for ``chem_db``."""

    def build() -> dict[str, int]:
        # Preserve the first record for each name, matching scalar lookups.
        element_for_type: dict[str, str] = {}
        for at in chem_db.atom_types:
            element_for_type.setdefault(at.name, at.element)
        number_for_element: dict[str, int] = {}
        for element in chem_db.element_types:
            number_for_element.setdefault(element.name, element.atomic_number)
        return {
            name: number_for_element[element]
            for name, element in element_for_type.items()
            if element in number_for_element
        }

    return _CHEM_DB_ATOMIC_NUMBERS_CACHE.get_or_create(chem_db, "atom_type_z", build)


def _scalar_dihedral_degrees(a, b, c, d) -> float:
    """Compute the dihedral angle in degrees for four 3D points."""
    bax = float(a[0] - b[0])
    bay = float(a[1] - b[1])
    baz = float(a[2] - b[2])
    bcx = float(c[0] - b[0])
    bcy = float(c[1] - b[1])
    bcz = float(c[2] - b[2])
    cdx = float(d[0] - c[0])
    cdy = float(d[1] - c[1])
    cdz = float(d[2] - c[2])
    bc_norm = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    if bc_norm == 0.0:
        return float("nan")
    inv_norm = 1.0 / bc_norm
    ux = bcx * inv_norm
    uy = bcy * inv_norm
    uz = bcz * inv_norm
    ba_dot_u = bax * ux + bay * uy + baz * uz
    vx = bax - ba_dot_u * ux
    vy = bay - ba_dot_u * uy
    vz = baz - ba_dot_u * uz
    cd_dot_u = cdx * ux + cdy * uy + cdz * uz
    wx = cdx - cd_dot_u * ux
    wy = cdy - cd_dot_u * uy
    wz = cdz - cd_dot_u * uz
    x = vx * wx + vy * wy + vz * wz
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    y = cx * wx + cy * wy + cz * wz
    return math.degrees(math.atan2(y, x))


def _atom_fingerprint_key(
    af: "AtomFingerprint",
) -> tuple[int, int, int, int, int]:
    return (
        af.mc_ind,
        af.mc_bond_dist,
        af.chirality,
        af.element,
        af.duplicate_index,
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AtomFingerprint:
    """Backbone position, tree distance, side of its frame and atomic number.

    Chirality is 0 when unclassified, 1/2 on opposite sides, and 3 in-plane.
    This distinguishes even glycine's equivalent hydrogens. Duplicate indices
    disambiguate atoms with the same descriptor independently of sampler roots.
    """

    _tmol_host_only = True

    mc_ind: int
    mc_bond_dist: int
    chirality: int
    element: int
    duplicate_index: int = 0


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MCFingerprint:
    """Main-chain atom fingerprint and its residue-local atom mapping."""

    _tmol_host_only = True

    mc_ats: numpy.ndarray
    mc_at_fingerprints: Tuple[AtomFingerprint, ...]
    fingerprint: Tuple[AtomFingerprint, ...]
    at_for_fingerprint: Mapping[AtomFingerprint, int]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MCFingerprints(Generic[IndexArray]):
    atom_mapping: IndexArray
    sampler_mapping: Mapping[Union[str, int], int]
    source_atom_mapping: IndexArray
    source_fingerprint: IndexArray


def create_non_sidechain_fingerprint(  # noqa: C901
    rt,
    parents: numpy.ndarray,
    sc_atoms: numpy.ndarray,
    chem_db,
):
    non_sc_atoms = numpy.nonzero(sc_atoms == 0)[0]
    atomic_number_for_type = _atomic_number_for_atom_type(chem_db)
    mc_at_names = rt.properties.polymer.mainchain_atoms
    mc_atoms = numpy.array(
        [rt.atom_to_idx[at] for at in mc_at_names], dtype=numpy.int32
    )
    # mc_ind: which mainchain atom [0..n_mc_atoms) is a particular
    # atom by atom index
    n_atoms = rt.n_atoms
    mc_ind = [-1] * n_atoms
    for idx, atom_idx in enumerate(mc_atoms.tolist()):
        mc_ind[atom_idx] = idx

    # A kinematic parent tree has to cut cycles. For polymer rings branching
    # from the mainchain (notably the nucleotide sugar), following parents can
    # therefore reach the tree root without ever visiting a declared mainchain
    # atom. Keep the parent-tree path as the normal definition, but fall back to
    # the shortest chemical-bond path for those atoms.
    bonded_neighbors = None

    def closest_mainchain_atom(atom):
        nonlocal bonded_neighbors
        if bonded_neighbors is None:
            bonded_neighbors = [[] for _ in range(n_atoms)]
            for atom1, atom2 in rt.bond_indices.tolist():
                bonded_neighbors[atom1].append(atom2)
                bonded_neighbors[atom2].append(atom1)
        visited = {atom}
        frontier = [atom]
        for bond_distance in range(n_atoms):
            mainchain = sorted(a for a in frontier if mc_ind[a] >= 0)
            if mainchain:
                return mainchain[0], bond_distance
            frontier = sorted(
                {
                    neighbor
                    for current in frontier
                    for neighbor in bonded_neighbors[current]
                    if neighbor not in visited
                }
            )
            visited.update(frontier)
        raise ValueError(f"Atom {atom} in {rt.name} is disconnected from its mainchain")

    # Each directed internal edge and each external connection is one neighbour.
    n_bonds = numpy.bincount(
        numpy.concatenate((rt.bond_indices[:, 0], rt.ordered_connection_atoms)),
        minlength=n_atoms,
    ).tolist()
    parents_list = parents.tolist()
    at_to_icoor = rt.at_to_icoor_ind.tolist()
    icoor_coords = None
    chiral_frames = {}

    non_sc_atom_fingerprints = []
    at_for_fingerprint = {}
    fp_seen_count = {}

    # Every atom is walked, but only the backbone ones are described. The
    #    duplicate index breaks ties between atoms the four fields cannot tell
    #    apart, and counting over the whole residue keeps it a property of the
    #    residue type: a sampler that calls an atom sidechain must not renumber
    #    the atoms it shares with a sampler that calls it backbone.
    is_non_sc = (sc_atoms == 0).tolist()
    atoms = rt.atoms
    for nsc_at in range(n_atoms):
        # a protein's non-sidechain atoms all lie within one bond of the
        #    mainchain, so the branches below set this. A nucleotide's do not:
        #    its sugar is backbone and reaches two bonds out, where there is
        #    no side to be on, and the default stands.
        chirality = 0
        # find the mc atom this branches from using the kinforest. mc_anc is
        #    its position along the mainchain, which is what a fingerprint
        #    records; `atom` is that same atom's index, for reading per-atom
        #    arrays. The two coincide only when the mainchain atoms come first.
        mc_anc = mc_ind[nsc_at]
        bonds_from_mc = 0
        atom = nsc_at
        for _ in range(n_atoms):
            if mc_anc != -1:
                break
            par = parents_list[atom]
            if par < 0 or par == atom:
                break
            mc_anc = mc_ind[par]
            atom = par
            bonds_from_mc += 1

        if mc_anc == -1:
            atom, bonds_from_mc = closest_mainchain_atom(nsc_at)
            mc_anc = mc_ind[atom]

        # Four substituents need side-of-plane labels even if chemically equal.
        if bonds_from_mc == 1 and n_bonds[atom] == 4:
            if icoor_coords is None:
                icoor_coords = rt.ideal_coords.tolist()
            if mc_anc not in chiral_frames:
                chiral_frames[mc_anc] = _mc_inds_for_chiral_mc_atom(
                    rt, mc_atoms, mc_anc
                )
            first, second = chiral_frames[mc_anc]
            dihe = _scalar_dihedral_degrees(
                icoor_coords[at_to_icoor[nsc_at]],
                icoor_coords[at_to_icoor[atom]],
                icoor_coords[first],
                icoor_coords[second],
            )
            # some atoms are going to be placed in the plane
            # defined by the three "main chain" atoms. If the
            # atoms are within an epsilon of a dihedral angle of 0 or 180
            # then we will label their "chirality" as 3
            epsilon = 1  # 1 degree of fudge for planarity
            abs_dihe = abs(dihe)
            if abs_dihe < epsilon or abs(180.0 - abs_dihe) < epsilon:
                chirality = 3
            elif dihe > 0:
                chirality = 1
            else:
                chirality = 2

        atomic_number = atomic_number_for_type[atoms[nsc_at].atom_type]
        base_key = (mc_anc, bonds_from_mc, chirality, atomic_number)
        dup_idx = fp_seen_count.get(base_key, 0)
        fp_seen_count[base_key] = dup_idx + 1

        if not is_non_sc[nsc_at]:
            continue
        at_fingerprint = AtomFingerprint(
            mc_ind=mc_anc,
            mc_bond_dist=bonds_from_mc,
            chirality=chirality,
            element=atomic_number,
            duplicate_index=dup_idx,
        )
        non_sc_atom_fingerprints.append(at_fingerprint)
        at_for_fingerprint[at_fingerprint] = nsc_at
    return non_sc_atoms, tuple(non_sc_atom_fingerprints), at_for_fingerprint


def _mc_inds_for_chiral_mc_atom(rt, mc_atoms, mc_index):
    """Two reference points defining the sides of a mainchain atom.

    Extend the backbone with its connection coordinates. Short caps lacking a
    third backbone point use their declared construction frame. These labels
    distinguish substituent positions; they are not CIP stereochemical labels.
    """
    backbone = [int(rt.at_to_icoor_ind[atom]) for atom in mc_atoms]
    if "down" in rt.icoors_index:
        backbone.insert(0, rt.icoors_index["down"])
        mc_index += 1
    if "up" in rt.icoors_index:
        backbone.append(rt.icoors_index["up"])
    if len(backbone) >= 3:
        if mc_index == 0:
            return backbone[1], backbone[2]
        if mc_index == len(backbone) - 1:
            return backbone[-2], backbone[-3]
        return backbone[mc_index - 1], backbone[mc_index + 1]

    center = backbone[mc_index]
    candidates = [index for index in backbone if index != center]
    for index in (*candidates, center):
        candidates.extend(int(i) for i in rt.icoors_ancestors[index])
    # The first two construction points use self references; the first child
    # placed off their axis supplies the missing plane (e.g. a one-atom cap).
    candidates.extend(
        i for i, ancestors in enumerate(rt.icoors_ancestors) if ancestors[0] in backbone
    )
    references = []
    origin = rt.ideal_coords[center]
    for index in dict.fromkeys(candidates):
        vector = rt.ideal_coords[index] - origin
        if index == center or numpy.linalg.norm(vector) < 1e-8:
            continue
        if references:
            first = rt.ideal_coords[references[0]] - origin
            if numpy.linalg.norm(numpy.cross(first, vector)) > 1e-8:
                return references[0], index
        else:
            references.append(index)
    raise ValueError(
        f"{rt.name}: no noncollinear construction frame at {rt.icoors[center].name}"
    )


def create_mainchain_fingerprint(rt, sc_roots: Tuple[str, ...], chem_db):
    parents, sidechain_atoms = _mainchain_region(rt, sc_roots)
    return create_non_sidechain_fingerprint(rt, parents, sidechain_atoms, chem_db)


def _mainchain_region(rt, sc_roots):
    return sidechain_region(rt, tuple(rt.atom_to_idx[at] for at in sc_roots))


def annotate_residue_type_with_sampler_fingerprints(
    restype,
    samplers,
    chem_db,
):
    # Publish only the current task's ownership configurations. Fingerprints
    # depend on chem_db solely through each atom's atomic number, so keying the
    # bounded per-residue caches on that signature shares work across ligand-
    # patched databases without retaining chem_db.
    records, fingerprints, labels, aliases = {}, {}, {}, {}
    names = [sampler.sampler_name() for sampler in samplers]
    all_atom_fps = None
    if restype.properties.polymer.is_polymer:
        atomic_numbers = _atomic_number_for_atom_type(chem_db)
        z_sig = tuple(atomic_numbers[a.atom_type] for a in restype.atoms)
        history = getattr(restype, "_mc_fingerprint_history", None)
        if not isinstance(history, WeakIdentityLRU):
            history = WeakIdentityLRU(capacity=_FINGERPRINT_HISTORY_CAPACITY)
            restype._mc_fingerprint_history = history
        for index, sampler in enumerate(samplers):
            if not sampler.defines_rotamers_for_residue_type(restype):
                continue
            name = names[index]
            slot = name if names.count(name) == 1 else id(sampler)
            roots = tuple(sorted(set(sampler.first_sc_atoms_for_residue_type(restype))))
            key = (z_sig, roots)

            def _build_mc_fingerprint(key=key, roots=roots):
                nonlocal all_atom_fps
                template = _lru_get(restype, "_mc_fingerprint_templates", key)
                if template is None:
                    if all_atom_fps is None:
                        all_atom_fps = _lru_get(
                            restype, "_mc_atom_fingerprint_basis", z_sig
                        )
                        if all_atom_fps is None:
                            all_atom_fps = _lru_set(
                                restype,
                                "_mc_atom_fingerprint_basis",
                                z_sig,
                                create_mainchain_fingerprint(restype, (), chem_db)[1],
                                _FINGERPRINT_BASIS_CAPACITY,
                            )
                    _, sidechain_atoms = _mainchain_region(restype, roots)
                    mc_ats = numpy.nonzero(sidechain_atoms == 0)[0]
                    mc_ats.flags.writeable = False
                    mc_at_fps = tuple(all_atom_fps[at] for at in mc_ats)
                    sorted_fp = tuple(sorted(mc_at_fps, key=_atom_fingerprint_key))
                    at_for_fp_items = tuple(
                        (all_atom_fps[at], int(at)) for at in mc_ats
                    )
                    template = _lru_set(
                        restype,
                        "_mc_fingerprint_templates",
                        key,
                        (mc_ats, mc_at_fps, sorted_fp, at_for_fp_items),
                        _FINGERPRINT_HISTORY_CAPACITY,
                    )
                tmpl_mc_ats, tmpl_mc_at_fps, tmpl_sorted_fp, tmpl_at_items = template
                return MCFingerprint(
                    mc_ats=tmpl_mc_ats.copy(),
                    mc_at_fingerprints=tmpl_mc_at_fps,
                    fingerprint=tmpl_sorted_fp,
                    at_for_fingerprint=dict(tmpl_at_items),
                )

            try:
                value = history.get_or_create(chem_db, key, _build_mc_fingerprint)
            except TypeError:
                value = _build_mc_fingerprint()
            records[slot] = (key, value)
            fingerprints[slot] = value
            labels[slot] = (name, index)
            aliases[id(sampler)] = slot
    restype._mc_fingerprint_annotations = records
    restype.mc_fingerprints = fingerprints
    restype._mc_sampler_labels = labels
    restype._mc_sampler_aliases = aliases


def fingerprint_mapping_layout(block_types):
    """Return sampler rows, identity aliases and their weak source cache key."""
    labels, aliases = {}, {}
    for rt in block_types:
        labels.update(getattr(rt, "_mc_sampler_labels", {}))
        aliases.update(getattr(rt, "_mc_sampler_aliases", {}))
    sampler_types = sorted(labels, key=labels.get)
    sampler_inds = {sampler: i for i, sampler in enumerate(sampler_types)}
    sampler_mapping = dict(sampler_inds)
    sampler_mapping.update(
        {identity: sampler_inds[slot] for identity, slot in aliases.items()}
    )
    rows = [
        [getattr(rt, "mc_fingerprints", {}).get(sampler) for sampler in sampler_types]
        for rt in block_types
    ]
    key = AnnotationKey.from_sources(
        *(fp for row in rows for fp in row if fp is not None),
        settings=(
            tuple(labels[sampler][0] for sampler in sampler_types),
            tuple(tuple(fp is not None for fp in row) for row in rows),
        ),
    )
    return rows, sampler_mapping, key


def pack_fingerprint_rows(rows, sampler_mapping):
    """Match each sampler's retained atoms against the source-region union.

    Rows are indexed by residue type, then sampler. Arrays use int32 host
    indices and -1 padding; frontends choose their device index representation.
    """
    n_types = len(rows)
    n_samplers = len(rows[0]) if rows else 0
    sources = []
    for row in rows:
        source = {}
        for fp in row:
            if fp is None:
                continue
            for atom_fp, atom in fp.at_for_fingerprint.items():
                prev = source.get(atom_fp)
                if prev is not None and prev != atom:
                    raise ValueError(
                        "Sampler fingerprints disagree on an atom identity"
                    )
                source[atom_fp] = atom
        sources.append(source)
    source_fps = [
        tuple(sorted(source, key=_atom_fingerprint_key)) for source in sources
    ]
    fp_sets = sorted(
        {fp for fp in source_fps if fp},
        key=lambda fps: tuple(_atom_fingerprint_key(at) for at in fps),
    )
    fp_to_ind = {fp: i for i, fp in enumerate(fp_sets)}
    max_n_mc_atoms = max((len(fp) for fp in fp_sets), default=0)
    source_indices = numpy.full((n_types, max_n_mc_atoms), -1, dtype=numpy.int32)
    source_fp_indices = numpy.full(n_types, -1, dtype=numpy.int32)
    for i, (source, fp) in enumerate(zip(sources, source_fps)):
        if fp:
            source_indices[i, : len(fp)] = [source[atom_fp] for atom_fp in fp]
            source_fp_indices[i] = fp_to_ind[fp]

    n_fp_sets = len(fp_sets)
    if n_samplers > 0 and n_fp_sets > 0 and n_types > 0 and max_n_mc_atoms > 0:
        atom_fp_to_id: dict[AtomFingerprint, int] = {}
        fp_set_rows = [
            [atom_fp_to_id.setdefault(at, len(atom_fp_to_id)) for at in fp]
            for fp in fp_sets
        ]
        pad_id = len(atom_fp_to_id)
        fp_set_ids = numpy.full((n_fp_sets, max_n_mc_atoms), pad_id, dtype=numpy.int32)
        for fi, id_row in enumerate(fp_set_rows):
            fp_set_ids[fi, : len(id_row)] = id_row

        # Column ``pad_id`` remains -1 so padded entries in ``fp_set_ids`` map to -1.
        lut = numpy.full((n_samplers, n_types, pad_id + 1), -1, dtype=numpy.int32)
        for ti, row in enumerate(rows):
            for si, fingerprint in enumerate(row):
                if fingerprint is None:
                    continue
                lut_row = lut[si, ti]
                for atom_fp, atom_idx in fingerprint.at_for_fingerprint.items():
                    aid = atom_fp_to_id.get(atom_fp)
                    if aid is not None:
                        lut_row[aid] = atom_idx

        atom_mapping = numpy.ascontiguousarray(
            lut[:, :, fp_set_ids].transpose(0, 2, 1, 3)
        )
    else:
        atom_mapping = numpy.full(
            (n_samplers, n_fp_sets, n_types, max_n_mc_atoms),
            -1,
            dtype=numpy.int32,
        )

    return MCFingerprints(
        atom_mapping=atom_mapping,
        sampler_mapping=sampler_mapping,
        source_atom_mapping=source_indices,
        source_fingerprint=source_fp_indices,
    )


def _packing_annotation_key(chem_db, samplers, keyed_types):
    from tmol_core.pack.samplers import (
        FallbackSampler,
        FixedAAChiSampler,
        IncludeCurrentSampler,
    )

    # Only the built-ins below have a complete key. Custom sampler ownership
    # can change between calls, even when the sampler object is unchanged.
    # Duplicate sampler names key residue fingerprints by id(sampler), so skip
    # cross-instance reuse in that case.
    names = [sampler.sampler_name() for sampler in samplers]
    if len(set(names)) != len(names):
        return None
    sources = [chem_db]
    settings = []
    for sampler, name in zip(samplers, names):
        stype = type(sampler)
        if stype in keyed_types:
            skey = sampler._annotation_key()
            if isinstance(skey, AnnotationKey):
                live = [ref() for ref in skey.sources]
                if any(src is None for src in live):
                    return None
                sources.extend(live)
                settings.append((stype, name, skey.settings))
            else:
                settings.append((stype, name, skey))
        elif stype in (
            FallbackSampler,
            FixedAAChiSampler,
            IncludeCurrentSampler,
        ):
            settings.append((stype, name))
        else:
            return None
    return AnnotationKey.from_sources(*sources, settings=settings)


def prepare_sampler_fingerprints(
    pbt, samplers, chem_db, *, keyed_types, annotate_samplers=False
):
    """Reuse retained-atom tables while the palette and residue owners agree."""
    from tmol_core.pack.kinematics import prepare_pbt_rotamer_kinematics

    samplers = tuple(samplers)
    key = _packing_annotation_key(chem_db, samplers, keyed_types)
    previous = getattr(pbt, "_rotamer_annotations", None)
    reuse = (
        key is not None
        and previous is not None
        and previous[0].matches(key)
        and getattr(pbt, "mc_fingerprints", None) is previous[1]
        and len(pbt.active_block_types) == len(previous[2])
        and all(
            getattr(rt, "mc_fingerprints", None) is fp
            for rt, fp in zip(pbt.active_block_types, previous[2])
        )
    )
    if annotate_samplers:
        for sampler in samplers:
            if not reuse:
                for rt in pbt.active_block_types:
                    sampler.annotate_residue_type(rt)
            sampler.annotate_packed_block_types(pbt)
    if reuse:
        mapping = pbt.mc_fingerprints
        slot_for_pos = previous[3]
        if any(
            slot is not None and mapping.sampler_mapping.get(id(s)) != slot
            for s, slot in zip(samplers, slot_for_pos)
        ):
            updated = {
                k: v
                for k, v in mapping.sampler_mapping.items()
                if not isinstance(k, int)
            }
            for s, slot in zip(samplers, slot_for_pos):
                if slot is not None:
                    updated[id(s)] = slot
            name_to_id = {s.sampler_name(): id(s) for s in samplers}
            for rt in pbt.active_block_types:
                rt._mc_sampler_aliases = {
                    name_to_id[slot]: slot for slot in rt.mc_fingerprints
                }
            mapping = attr.evolve(mapping, sampler_mapping=updated)
            pbt.mc_fingerprints = mapping
            pbt._rotamer_annotations = (previous[0], mapping, previous[2], slot_for_pos)
        return mapping

    prepare_pbt_rotamer_kinematics(pbt)
    for rt in pbt.active_block_types:
        annotate_residue_type_with_sampler_fingerprints(rt, samplers, chem_db)
    mapping = prepare_pbt_atom_copy_plan(pbt)
    pbt._rotamer_annotations = (
        None
        if key is None
        else (
            key,
            mapping,
            tuple(rt.mc_fingerprints for rt in pbt.active_block_types),
            tuple(mapping.sampler_mapping.get(id(s)) for s in samplers),
        )
    )
    return mapping


def prepare_pbt_atom_copy_plan(pbt):
    """Pack the currently annotated residue fingerprints on the palette device."""
    from dataclasses import replace as dc_replace
    from tmol_core.cache import PreparationCache
    from tmol_core.runtime import backend_for_device

    b = backend_for_device(pbt.device)
    rows, sampler_mapping, key = fingerprint_mapping_layout(pbt.active_block_types)
    dtype = b.idx_dtype
    key = dc_replace(key, settings=(*key.settings, pbt.device, dtype))
    if not hasattr(pbt, "_atom_copy_cache"):
        pbt._atom_copy_cache = PreparationCache()

    def build():
        host = pack_fingerprint_rows(rows, sampler_mapping)
        return attr.evolve(
            host,
            **{
                name: b.from_numpy(getattr(host, name), device=pbt.device, dtype=dtype)
                for name in (
                    "atom_mapping",
                    "source_atom_mapping",
                    "source_fingerprint",
                )
            },
        )

    cached = pbt._atom_copy_cache.get_or_create("mapping", key, build)
    if cached.sampler_mapping != sampler_mapping:
        cached = attr.evolve(cached, sampler_mapping=sampler_mapping)
        pbt._atom_copy_cache._entries["mapping"] = (key, cached)
    pbt.mc_fingerprints = cached
    return cached
