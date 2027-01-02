"""Select and map canonical coordinates with caller-supplied execution hooks."""

import logging

import numpy as np

from tmol_core.array import fits_int32
from tmol_core.cache import AnnotationKey
from tmol_core.io import canonical_selection as _cs, metal_detection as _md
from tmol_core.io.canonical import prepare_canonical_selection, prepare_conjugations
from tmol_core.io.missing_atoms import prepare_leaf_atom_flags
from tmol_core.io.methyl_branches import (
    _ORIENTATION_ROUNDOFF_BOUND,
    methyl_type_tables_np,
    normalized_methyl_volume_np,
)

logger = logging.getLogger(__name__)


def _leaf_flags(pbt):
    return prepare_leaf_atom_flags(
        pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
    )


def _canonical_metadata(pbt, co):
    key = AnnotationKey.from_sources(
        co, pbt.chem_db, *pbt.active_block_types, settings=(pbt.max_n_atoms,)
    )
    cached = getattr(pbt, "_canonical_input_metadata", None)
    if cached is not None and cached[0].matches(key):
        return cached[1:]
    prepared = prepare_canonical_selection(co, pbt.active_block_types, pbt.max_n_atoms)
    flags = _leaf_flags(pbt)
    object.__setattr__(pbt, "_canonical_input_metadata", (key, prepared, flags))
    return prepared, flags


def _missing_nonleaf(residue, available):
    return ~available & ~residue.leaf_atom_ann.buildable(available)


def _require_rebuildable(residue, available):
    missing = _missing_nonleaf(residue, available)
    if missing.any():
        atoms = ", ".join(residue.atoms[i].name for i in np.flatnonzero(missing))
        raise ValueError(f"missing non-leaf atoms on {residue.name}: {atoms}")


def _map_residue_atoms(residue, source, present, mapping, allow_nonleaf=False):
    mapping = mapping[: residue.n_atoms]
    valid = (mapping >= 0) & (mapping < source.shape[0])
    safe = np.where(valid, mapping, 0)
    available = valid & present[safe]
    coords = np.where(available[:, None], source[safe], 0)
    if not allow_nonleaf:
        _require_rebuildable(residue, available)
    return coords, available


def _rows(cf, name, width, shape, endpoints):
    val = cf.get(name)
    src = np.asarray(() if val is None else val)
    if src.size and (src.dtype.kind not in "iu" or not fits_int32(src)):
        raise ValueError(f"{name} requires integer indices within the int32 range")
    vals = src.astype(np.int32).reshape(-1, width)
    if len(vals):
        if np.any((vals[:, 0] < 0) | (vals[:, 0] >= shape[0])):
            raise ValueError(f"{name}: pose index outside input")
        for col in endpoints:
            if np.any((vals[:, col] < 0) | (vals[:, col] >= shape[1])):
                raise ValueError(f"{name}: residue index outside input")
    return vals


def grow_palette(pbt, co, patches, metal_classes):
    """Keep existing block IDs stable when activating metal and donor types."""
    from tmol_core.chemical.restypes import cached_refined_from_raw

    def create(current, chem):
        existing = {t.name for t in current.active_block_types}
        added = tuple(
            cached_refined_from_raw(t) for t in chem.residues if t.name not in existing
        )
        return type(current).from_restypes(chem, (*current.active_block_types, *added))

    return _cs.grow_variant_palette(pbt, patches, metal_classes, create)


def resolve_input_variants(
    co, pbt, cf, types, coords, present, bonds, *, grow_palette, resolve_histidine
):
    g = cf.get
    disulfides = _rows(cf, "disulfides", 3, types.shape, (1, 2))
    declared, required = _md.declared_metal_sites(
        g("metal_sites"), g("metal_coordination")
    )

    return _cs.resolve_canonical_variants_host(
        co,
        pbt,
        types,
        coords,
        present,
        disulfides=disulfides if "disulfides" in cf else None,
        find_additional_disulfides=g("find_additional_disulfides", True),
        explicit_protonation=g("protonation_variants"),
        declared_metal_sites=declared,
        required_metal_donors=required,
        find_additional_metal_coordination=g(
            "find_additional_metal_coordination", True
        ),
        require_all_metal_donors=g("require_all_metal_donors", False),
        extra_bonds=bonds,
        grow_palette=lambda cur, patches, mcls: grow_palette(cur, co, patches, mcls),
        resolve_histidine=resolve_histidine,
    )[:-1]


def _conjugations(pbt, prepared):
    cached = getattr(pbt, "_canonical_conjugations", None)
    if cached is None or cached[0] is not prepared:
        cached = (prepared, prepare_conjugations(pbt.active_block_types))
        object.__setattr__(pbt, "_canonical_conjugations", cached)
    return cached[1]


def _cyclic_closures(cf, types, chains, coords, connection_atoms):
    cycles = _rows(cf, "cyclic_bonds", 3, types.shape, (1, 2))
    if cf.get("find_additional_cyclic_closures", True):
        ports = connection_atoms.astype(np.int32, copy=False)
        partners = _cs.canonical_cycles(
            types, chains, ports[:, 1], ports[:, 0], coords, cycles
        )
        p, r = np.nonzero(partners >= 0)
        if len(p):
            extra = np.stack((p, r, partners[p, r]), axis=1).astype(np.int32)
            cycles = np.concatenate((cycles, extra))
    return cycles


def select_and_connect(
    co, pbt, cf, types, chains, coords, present, gaps, *, resolve_variants
):

    covalent_bonds = _rows(cf, "covalent_bonds", 5, types.shape, (1, 3))
    pbt, disulfides, variants, coords, present, assigns, mrows = resolve_variants(
        co, pbt, cf, types, coords, present, covalent_bonds
    )
    prepared, _ = _canonical_metadata(pbt, co)
    cycles = _cyclic_closures(
        cf, types, chains, coords, prepared.co_polymer_connection_atoms
    )
    metal_rows = np.concatenate(
        (mrows, _rows(cf, "metal_connections", 5, types.shape, (1, 3)))
    )
    selected, conns = _cs.select_and_wire_canonical_host(
        co,
        pbt.active_block_types,
        prepared,
        _conjugations(pbt, prepared),
        present=present,
        chains=chains,
        types=types,
        variants=variants,
        disulfides=disulfides,
        gaps=gaps,
        cycles=cycles,
        covalent_bonds=covalent_bonds,
        metal_rows=metal_rows,
        max_n_conn=pbt.max_n_conn,
        logger=logger,
    )
    return selected, conns, coords, present, pbt, assigns


def map_canonical_blocks(
    pbt, prepared, selected, real, coords, present, methyl_equiv, *, allow_nonleaf
):
    methyl_defs, methyl_desired, methyl_swaps = methyl_type_tables_np(
        pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms
    )
    rows, xyz, masks = [], [], []
    methyl_perms = {}
    for p in range(real.shape[0]):
        indices = np.flatnonzero(real[p])
        kinds = selected[p, indices]
        mapped = []
        for b_out, (r, kind) in enumerate(zip(indices, kinds)):
            block_xyz, block_mask = _map_residue_atoms(
                pbt.active_block_types[kind],
                coords[p, r],
                present[p, r],
                prepared.bt_canonical_atom_ind_map[kind],
                allow_nonleaf=allow_nonleaf,
            )
            desired_sign = int(methyl_desired[kind])
            if desired_sign != 0 and (methyl_equiv is None or bool(methyl_equiv[p, r])):
                def_idx = methyl_defs[kind]
                if bool(block_mask[def_idx].all()):
                    vol = float(normalized_methyl_volume_np(block_xyz[def_idx]))
                    if abs(vol) <= _ORIENTATION_ROUNDOFF_BOUND:
                        raise ValueError(
                            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
                        )
                    if vol * desired_sign < 0:
                        perm = methyl_swaps[kind, : len(block_mask)]
                        block_xyz, block_mask = block_xyz[perm], block_mask[perm]
                        methyl_perms[(p, b_out)] = perm
            mapped.append((block_xyz, block_mask))
        rows.append(kinds)
        xyz.append(np.concatenate([x for x, _ in mapped]))
        masks.append([m for _, m in mapped])
    return rows, xyz, masks, methyl_perms
