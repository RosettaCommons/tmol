"""Chemical retained-atom identities and sampler-owned packing copy plans."""

import attr
import numpy
from typing import Generic, Mapping, Tuple, TypeVar, Union
from tmol_core.cache import AnnotationKey, _cached_annotation, _store_annotation
from tmol_core.geometry import numpy_coord_dihedrals
from tmol_core.pack.sidechain import sidechain_region

IndexArray = TypeVar("IndexArray")


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AtomFingerprint:
    """Backbone position, tree distance, side of its frame and atomic number.

    Chirality is 0 when unclassified, 1/2 on opposite sides, and 3 in-plane.
    This distinguishes even glycine's equivalent hydrogens. Duplicate indices
    disambiguate atoms with the same descriptor independently of sampler roots.
    """

    mc_ind: int
    mc_bond_dist: int
    chirality: int
    element: int
    duplicate_index: int = 0


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MCFingerprint:
    """Main-chain atom fingerprint and its residue-local atom mapping."""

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
    # Preserve the first record for each name, matching the scalar lookups.
    element_for_type = {}
    for at in chem_db.atom_types:
        element_for_type.setdefault(at.name, at.element)
    number_for_element = {}
    for element in chem_db.element_types:
        number_for_element.setdefault(element.name, element.atomic_number)
    mc_at_names = rt.properties.polymer.mainchain_atoms
    mc_atoms = numpy.array(
        [rt.atom_to_idx[at] for at in mc_at_names], dtype=numpy.int32
    )
    # mc_ind: which mainchain atom [0..n_mc_atoms) is a particular
    # atom by atom index
    mc_ind = numpy.full(rt.n_atoms, -1, dtype=numpy.int32)
    mc_ind[mc_atoms] = numpy.arange(mc_atoms.shape[0], dtype=numpy.int32)

    # A kinematic parent tree has to cut cycles. For polymer rings branching
    # from the mainchain (notably the nucleotide sugar), following parents can
    # therefore reach the tree root without ever visiting a declared mainchain
    # atom. Keep the parent-tree path as the normal definition, but fall back to
    # the shortest chemical-bond path for those atoms.
    bonded_neighbors = [[] for _ in range(rt.n_atoms)]
    for atom1, atom2 in rt.bond_indices:
        bonded_neighbors[atom1].append(atom2)
        bonded_neighbors[atom2].append(atom1)

    def closest_mainchain_atom(atom):
        visited = {atom}
        frontier = [atom]
        for bond_distance in range(rt.n_atoms):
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
        minlength=rt.n_atoms,
    )
    icoor_coords = rt.ideal_coords
    chiral_frames = {}

    non_sc_atom_fingerprints = []
    at_for_fingerprint = {}
    fp_seen_count = {}

    # Every atom is walked, but only the backbone ones are described. The
    #    duplicate index breaks ties between atoms the four fields cannot tell
    #    apart, and counting over the whole residue keeps it a property of the
    #    residue type: a sampler that calls an atom sidechain must not renumber
    #    the atoms it shares with a sampler that calls it backbone.
    is_non_sc = sc_atoms == 0
    for nsc_at in range(rt.n_atoms):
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
        for _ in range(rt.n_atoms):
            if mc_anc != -1:
                break
            par = parents[atom]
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
            if mc_anc not in chiral_frames:
                chiral_frames[mc_anc] = _mc_inds_for_chiral_mc_atom(
                    rt, mc_atoms, mc_anc
                )
            first, second = chiral_frames[mc_anc]
            dihe = numpy.degrees(
                numpy_coord_dihedrals(
                    icoor_coords[rt.at_to_icoor_ind[nsc_at]],
                    icoor_coords[rt.at_to_icoor_ind[atom]],
                    icoor_coords[first],
                    icoor_coords[second],
                )
            )
            # some atoms are going to be placed in the plane
            # defined by the three "main chain" atoms. If the
            # atoms are within an epsilon of a dihedral angle of 0 or 180
            # then we will label their "chirality" as 3
            epsilon = 1  # 1 degree of fudge for planarity
            abs_dihe = numpy.absolute(dihe)
            if abs_dihe < epsilon or numpy.absolute(180 - abs_dihe) < epsilon:
                chirality = 3
            elif dihe > 0:
                chirality = 1
            else:
                chirality = 2

        atom_type_name = rt.atoms[nsc_at].atom_type
        atomic_number = number_for_element[element_for_type[atom_type_name]]
        base_fp = AtomFingerprint(
            mc_ind=mc_anc,
            mc_bond_dist=bonds_from_mc,
            chirality=chirality,
            element=atomic_number,
        )
        dup_idx = fp_seen_count.get(base_fp, 0)
        fp_seen_count[base_fp] = dup_idx + 1
        at_fingerprint = AtomFingerprint(
            mc_ind=mc_anc,
            mc_bond_dist=bonds_from_mc,
            chirality=chirality,
            element=atomic_number,
            duplicate_index=dup_idx,
        )

        if not is_non_sc[nsc_at]:
            continue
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
    # Publish only the current task's ownership configurations. The bounded
    # history preserves fingerprints when shared types alternate databases;
    # weak identity keys neither retain databases nor alias equal copies.
    records, fingerprints, labels, aliases = {}, {}, {}, {}
    names = [sampler.sampler_name() for sampler in samplers]
    all_atom_fps = None
    if restype.properties.polymer.is_polymer:
        for index, sampler in enumerate(samplers):
            if not sampler.defines_rotamers_for_residue_type(restype):
                continue
            name = names[index]
            slot = name if names.count(name) == 1 else id(sampler)
            roots = tuple(sorted(set(sampler.first_sc_atoms_for_residue_type(restype))))
            key = AnnotationKey.from_sources(chem_db, settings=roots)
            value = _cached_annotation(restype, "_mc_fingerprint_history", key)
            if value is None:
                if all_atom_fps is None:
                    basis_key = AnnotationKey.from_sources(chem_db)
                    basis = getattr(restype, "_mc_atom_fingerprint_basis", None)
                    if basis is None or not basis_key.matches(basis[0]):
                        basis = (
                            basis_key,
                            create_mainchain_fingerprint(restype, (), chem_db)[1],
                        )
                        restype._mc_atom_fingerprint_basis = basis
                    all_atom_fps = basis[1]
                _, sidechain_atoms = _mainchain_region(restype, roots)
                mc_ats = numpy.nonzero(sidechain_atoms == 0)[0]
                mc_at_fps = tuple(all_atom_fps[at] for at in mc_ats)
                at_for_fp = {all_atom_fps[at]: int(at) for at in mc_ats}
                value = _store_annotation(
                    restype,
                    "_mc_fingerprint_history",
                    key,
                    MCFingerprint(
                        mc_ats=mc_ats,
                        mc_at_fingerprints=mc_at_fps,
                        fingerprint=tuple(sorted(mc_at_fps)),
                        at_for_fingerprint=at_for_fp,
                    ),
                )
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
                if atom_fp in source and source[atom_fp] != atom:
                    raise ValueError(
                        "Sampler fingerprints disagree on an atom identity"
                    )
                source[atom_fp] = atom
        sources.append(source)
    source_fps = [tuple(sorted(source)) for source in sources]
    fp_sets = sorted(set(fp for fp in source_fps if fp))
    fp_to_ind = {fp: i for i, fp in enumerate(fp_sets)}
    max_n_mc_atoms = max((len(fp) for fp in fp_sets), default=0)
    source_indices = numpy.full((n_types, max_n_mc_atoms), -1, dtype=numpy.int32)
    source_fp_indices = numpy.full(n_types, -1, dtype=numpy.int32)
    for i, (source, fp) in enumerate(zip(sources, source_fps)):
        source_indices[i, : len(fp)] = [source[atom_fp] for atom_fp in fp]
        source_fp_indices[i] = fp_to_ind.get(fp, -1)

    atom_mapping = numpy.full(
        (n_samplers, len(fp_sets), n_types, max_n_mc_atoms),
        -1,
        dtype=numpy.int32,
    )
    for ti, row in enumerate(rows):
        for si, fingerprint in enumerate(row):
            if fingerprint is None:
                continue
            lookup = fingerprint.at_for_fingerprint
            for fi, fp in enumerate(fp_sets):
                atom_mapping[si, fi, ti, : len(fp)] = [lookup.get(at, -1) for at in fp]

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
