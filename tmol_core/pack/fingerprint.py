"""Chemical retained-atom identities and sampler-owned packing copy plans."""

from dataclasses import replace as dc_replace
import math
from typing import Generic, Mapping, Tuple, TypeVar, Union

import attr
import numpy
from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.pack.conjugated import _lru_cache_on
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.weak_identity_cache import WeakIdentityLRU

IndexArray = TypeVar("IndexArray")

_CHEM_DB_ATOMIC_NUMBERS_CACHE = WeakIdentityLRU(capacity=32)
_FINGERPRINT_BASIS_CAPACITY = 8
_FINGERPRINT_HISTORY_CAPACITY = 16


def _atomic_number_for_atom_type(chem_db) -> dict[str, int]:
    """Map atom type names to atomic numbers for ``chem_db``."""

    def build() -> dict[str, int]:
        # Preserve the first record for each name, matching scalar lookups.
        elem_for_type, num_for_elem = {}, {}
        for at in chem_db.atom_types:
            elem_for_type.setdefault(at.name, at.element)
        for el in chem_db.element_types:
            num_for_elem.setdefault(el.name, el.atomic_number)
        return {
            n: num_for_elem[e] for n, e in elem_for_type.items() if e in num_for_elem
        }

    return _CHEM_DB_ATOMIC_NUMBERS_CACHE.get_or_create(chem_db, "atom_type_z", build)


def _scalar_dihedral_degrees(a, b, c, d) -> float:
    """Compute the dihedral angle in degrees for four 3D points."""
    bax, bay, baz = float(a[0] - b[0]), float(a[1] - b[1]), float(a[2] - b[2])
    bcx, bcy, bcz = float(c[0] - b[0]), float(c[1] - b[1]), float(c[2] - b[2])
    cdx, cdy, cdz = float(d[0] - c[0]), float(d[1] - c[1]), float(d[2] - c[2])
    bc_norm = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    if bc_norm == 0.0:
        return float("nan")
    inv_norm = 1.0 / bc_norm
    ux, uy, uz = bcx * inv_norm, bcy * inv_norm, bcz * inv_norm
    ba_u = bax * ux + bay * uy + baz * uz
    vx, vy, vz = bax - ba_u * ux, bay - ba_u * uy, baz - ba_u * uz
    cd_u = cdx * ux + cdy * uy + cdz * uz
    wx, wy, wz = cdx - cd_u * ux, cdy - cd_u * uy, cdz - cd_u * uz
    x = vx * wx + vy * wy + vz * wz
    y = (uy * vz - uz * vy) * wx + (uz * vx - ux * vz) * wy + (ux * vy - uy * vx) * wz
    return math.degrees(math.atan2(y, x))


@attr.s(auto_attribs=True, frozen=True, slots=True, order=True)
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


def _closest_mainchain_by_bond(rt, mc_atom_list: list[int], n_atoms: int):
    """Multi-source BFS from sorted mainchain atoms (smallest index breaks ties)."""
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for u, v in rt.bond_indices.tolist():
        adj[u].append(v)
        adj[v].append(u)
    best_mc, dist = [-1] * n_atoms, [-1] * n_atoms
    frontier = sorted(set(mc_atom_list))
    for m in frontier:
        best_mc[m], dist[m] = m, 0
    d = 0
    while frontier:
        d += 1
        nxt = []
        for u in frontier:
            mc_u = best_mc[u]
            for nb in adj[u]:
                if dist[nb] == -1:
                    dist[nb], best_mc[nb] = d, mc_u
                    nxt.append(nb)
        frontier = nxt
    return best_mc, dist


def create_non_sidechain_fingerprint(  # noqa: C901
    rt, parents: numpy.ndarray, sc_atoms: numpy.ndarray, chem_db
):
    non_sc_atoms = numpy.nonzero(sc_atoms == 0)[0]
    atomic_num = _atomic_number_for_atom_type(chem_db)
    mc_atom_list = [rt.atom_to_idx[at] for at in rt.properties.polymer.mainchain_atoms]
    n_atoms = rt.n_atoms
    mc_ind = [-1] * n_atoms
    for idx, atom_idx in enumerate(mc_atom_list):
        mc_ind[atom_idx] = idx

    # A kinematic parent tree has to cut cycles (e.g. nucleotide sugars), so
    # fall back to shortest chemical-bond path for atoms that miss the mainchain.
    bfs_result = None
    n_bonds = numpy.bincount(
        numpy.concatenate((rt.bond_indices[:, 0], rt.ordered_connection_atoms)),
        minlength=n_atoms,
    ).tolist()
    parents_list = parents.tolist()
    at_to_icoor = rt.at_to_icoor_ind.tolist()
    icoor_coords = None
    chiral_frames: dict[int, tuple[int, int]] = {}
    non_sc_fps, at_for_fp, fp_seen = [], {}, {}

    # Walk every atom so duplicate_index is a property of the residue type
    # independent of which atoms a sampler treats as sidechain.
    is_non_sc = (sc_atoms == 0).tolist()
    atoms = rt.atoms
    for nsc_at in range(n_atoms):
        chirality, mc_anc, bonds_from_mc, atom = 0, mc_ind[nsc_at], 0, nsc_at
        while mc_anc == -1 and bonds_from_mc < n_atoms:
            par = parents_list[atom]
            if par < 0 or par == atom:
                break
            mc_anc, atom = mc_ind[par], par
            bonds_from_mc += 1

        if mc_anc == -1:
            if bfs_result is None:
                bfs_result = _closest_mainchain_by_bond(rt, mc_atom_list, n_atoms)
            atom, bonds_from_mc = bfs_result[0][nsc_at], bfs_result[1][nsc_at]
            if atom < 0:
                raise ValueError(
                    f"Atom {nsc_at} in {rt.name} is disconnected from its mainchain"
                )
            mc_anc = mc_ind[atom]

        # Four substituents need side-of-plane labels even if chemically equal.
        if bonds_from_mc == 1 and n_bonds[atom] == 4:
            if icoor_coords is None:
                icoor_coords = rt.ideal_coords.tolist()
            frame = chiral_frames.get(mc_anc)
            if frame is None:
                frame = chiral_frames[mc_anc] = _mc_inds_for_chiral_mc_atom(
                    rt, mc_atom_list, mc_anc
                )
            dihe = _scalar_dihedral_degrees(
                icoor_coords[at_to_icoor[nsc_at]],
                icoor_coords[at_to_icoor[atom]],
                icoor_coords[frame[0]],
                icoor_coords[frame[1]],
            )
            abs_dihe = abs(dihe)
            chirality = (
                3
                if abs_dihe < 1.0 or abs(180.0 - abs_dihe) < 1.0
                else (1 if dihe > 0 else 2)
            )

        z = atomic_num[atoms[nsc_at].atom_type]
        base_key = (mc_anc, bonds_from_mc, chirality, z)
        dup_idx = fp_seen.get(base_key, 0)
        fp_seen[base_key] = dup_idx + 1

        if is_non_sc[nsc_at]:
            fp = AtomFingerprint(mc_anc, bonds_from_mc, chirality, z, dup_idx)
            non_sc_fps.append(fp)
            at_for_fp[fp] = nsc_at
    return non_sc_atoms, tuple(non_sc_fps), at_for_fp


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
    candidates = [i for i in backbone if i != center]
    for i in (*candidates, center):
        candidates.extend(int(a) for a in rt.icoors_ancestors[i])
    # First child off the axis supplies the missing plane for one-atom caps.
    candidates.extend(
        i for i, anc in enumerate(rt.icoors_ancestors) if anc[0] in backbone
    )
    refs, origin = [], rt.ideal_coords[center]
    for idx in dict.fromkeys(candidates):
        vec = rt.ideal_coords[idx] - origin
        if idx == center or numpy.linalg.norm(vec) < 1e-8:
            continue
        if refs:
            if (
                numpy.linalg.norm(numpy.cross(rt.ideal_coords[refs[0]] - origin, vec))
                > 1e-8
            ):
                return refs[0], idx
        else:
            refs.append(idx)
    raise ValueError(
        f"{rt.name}: no noncollinear construction frame at {rt.icoors[center].name}"
    )


def create_mainchain_fingerprint(rt, sc_roots: Tuple[str, ...], chem_db):
    parents, sc_atoms = sidechain_region(rt, tuple(rt.atom_to_idx[a] for a in sc_roots))
    return create_non_sidechain_fingerprint(rt, parents, sc_atoms, chem_db)


def annotate_residue_type_with_sampler_fingerprints(restype, samplers, chem_db):
    # Publish only the current task's ownership configurations. Fingerprints
    # depend on chem_db solely through each atom's atomic number, so keying the
    # bounded per-residue caches on that signature shares work across ligand-
    # patched databases without retaining chem_db.
    records, fingerprints, labels, aliases = {}, {}, {}, {}
    names = [s.sampler_name() for s in samplers]
    all_atom_fps = None
    if restype.properties.polymer.is_polymer:
        atomic_num = _atomic_number_for_atom_type(chem_db)
        z_sig = tuple(atomic_num[a.atom_type] for a in restype.atoms)
        history = getattr(restype, "_mc_fingerprint_history", None)
        if not isinstance(history, WeakIdentityLRU):
            history = restype._mc_fingerprint_history = WeakIdentityLRU(
                capacity=_FINGERPRINT_HISTORY_CAPACITY
            )
        for index, sampler in enumerate(samplers):
            if not sampler.defines_rotamers_for_residue_type(restype):
                continue
            name = names[index]
            slot = name if names.count(name) == 1 else id(sampler)
            roots = tuple(sorted(set(sampler.first_sc_atoms_for_residue_type(restype))))
            key = (z_sig, roots)

            def _build_template(roots=roots):
                nonlocal all_atom_fps
                if all_atom_fps is None:
                    all_atom_fps = _lru_cache_on(
                        restype,
                        "_mc_atom_fingerprint_basis",
                        z_sig,
                        lambda: create_mainchain_fingerprint(restype, (), chem_db)[1],
                        maxsize=_FINGERPRINT_BASIS_CAPACITY,
                    )
                _, sc_atoms = sidechain_region(
                    restype, tuple(restype.atom_to_idx[a] for a in roots)
                )
                mc_ats = numpy.nonzero(sc_atoms == 0)[0]
                mc_ats.flags.writeable = False
                mc_at_fps = tuple(all_atom_fps[at] for at in mc_ats)
                return (
                    mc_ats,
                    mc_at_fps,
                    tuple(sorted(mc_at_fps)),
                    tuple((all_atom_fps[at], int(at)) for at in mc_ats),
                )

            def _build_mc(key=key, build_tmpl=_build_template):
                mc_ats, mc_at_fps, sorted_fp, items = _lru_cache_on(
                    restype,
                    "_mc_fingerprint_templates",
                    key,
                    build_tmpl,
                    maxsize=_FINGERPRINT_HISTORY_CAPACITY,
                )
                return MCFingerprint(
                    mc_ats=mc_ats.copy(),
                    mc_at_fingerprints=mc_at_fps,
                    fingerprint=sorted_fp,
                    at_for_fingerprint=dict(items),
                )

            try:
                value = history.get_or_create(chem_db, key, _build_mc)
            except TypeError:
                value = _build_mc()
            records[slot], fingerprints[slot], labels[slot], aliases[id(sampler)] = (
                (key, value),
                value,
                (name, index),
                slot,
            )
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
    sampler_inds = {s: i for i, s in enumerate(sampler_types)}
    sampler_mapping = {
        **sampler_inds,
        **{ident: sampler_inds[slot] for ident, slot in aliases.items()},
    }
    rows = [
        [getattr(rt, "mc_fingerprints", {}).get(s) for s in sampler_types]
        for rt in block_types
    ]
    key = AnnotationKey.from_sources(
        *(fp for row in rows for fp in row if fp is not None),
        settings=(
            tuple(labels[s][0] for s in sampler_types),
            tuple(tuple(fp is not None for fp in row) for row in rows),
        ),
    )
    return rows, sampler_mapping, key


def pack_fingerprint_rows(rows, sampler_mapping):
    """Match each sampler's retained atoms against the source-region union.

    Rows are indexed by residue type, then sampler. Arrays use int32 host
    indices and -1 padding; frontends choose their device index representation.
    """
    n_types, n_samplers = len(rows), (len(rows[0]) if rows else 0)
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
    source_fps = [tuple(sorted(s)) for s in sources]
    fp_sets = sorted({fp for fp in source_fps if fp})
    fp_to_ind = {fp: i for i, fp in enumerate(fp_sets)}
    max_n_mc = max((len(fp) for fp in fp_sets), default=0)
    source_indices = numpy.full((n_types, max_n_mc), -1, dtype=numpy.int32)
    source_fp_indices = numpy.full(n_types, -1, dtype=numpy.int32)
    for i, (source, fp) in enumerate(zip(sources, source_fps)):
        if fp:
            source_indices[i, : len(fp)] = [source[a] for a in fp]
            source_fp_indices[i] = fp_to_ind[fp]

    n_fp_sets = len(fp_sets)
    if n_samplers and n_fp_sets and n_types and max_n_mc:
        afp_to_id: dict[AtomFingerprint, int] = {}
        fp_set_rows = [
            [afp_to_id.setdefault(at, len(afp_to_id)) for at in fp] for fp in fp_sets
        ]
        pad_id = len(afp_to_id)
        fp_set_ids = numpy.full((n_fp_sets, max_n_mc), pad_id, dtype=numpy.int32)
        for fi, id_row in enumerate(fp_set_rows):
            fp_set_ids[fi, : len(id_row)] = id_row
        # Column ``pad_id`` remains -1 so padded entries in ``fp_set_ids`` map to -1.
        lut = numpy.full((n_samplers, n_types, pad_id + 1), -1, dtype=numpy.int32)
        for ti, row in enumerate(rows):
            for si, fp in enumerate(row):
                if fp is None:
                    continue
                lut_row = lut[si, ti]
                for atom_fp, atom_idx in fp.at_for_fingerprint.items():
                    aid = afp_to_id.get(atom_fp)
                    if aid is not None:
                        lut_row[aid] = atom_idx
        atom_mapping = numpy.ascontiguousarray(
            lut[:, :, fp_set_ids].transpose(0, 2, 1, 3)
        )
    else:
        atom_mapping = numpy.full(
            (n_samplers, n_fp_sets, n_types, max_n_mc), -1, dtype=numpy.int32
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

    # Custom sampler ownership can change between calls; duplicate names key by id().
    names = [s.sampler_name() for s in samplers]
    if len(set(names)) != len(names):
        return None
    sources, settings = [chem_db], []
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
        elif stype in (FallbackSampler, FixedAAChiSampler, IncludeCurrentSampler):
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
        mapping, slot_for_pos = pbt.mc_fingerprints, previous[3]
        if any(
            slot is not None and mapping.sampler_mapping.get(id(s)) != slot
            for s, slot in zip(samplers, slot_for_pos)
        ):
            updated = {
                k: v
                for k, v in mapping.sampler_mapping.items()
                if not isinstance(k, int)
            }
            updated.update(
                {
                    id(s): slot
                    for s, slot in zip(samplers, slot_for_pos)
                    if slot is not None
                }
            )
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
                n: b.from_numpy(getattr(host, n), device=pbt.device, dtype=dtype)
                for n in ("atom_mapping", "source_atom_mapping", "source_fingerprint")
            },
        )

    cached = pbt._atom_copy_cache.get_or_create("mapping", key, build)
    if cached.sampler_mapping != sampler_mapping:
        cached = attr.evolve(cached, sampler_mapping=sampler_mapping)
        pbt._atom_copy_cache._entries["mapping"] = (key, cached)
    pbt.mc_fingerprints = cached
    return cached
