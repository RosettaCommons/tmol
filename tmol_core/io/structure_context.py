"""Shared structure chemistry and parameter context preparation."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import logging
from types import SimpleNamespace as _SimpleNamespace
import warnings

import biotite.structure as struc
import numpy as np
from tmol_core.chemical import _metal_table
from tmol_core.io.atom_array import (
    METAL_ORIGIN,
    is_metal as _is_metal,
    metal_coordination_bond_mask as _metal_coordination_bond_mask,
    template_array as _template_array,
)
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)
RESIDUE_ANNOTATIONS = ("hetero", "is_polymer", "chain_type")
UNKNOWN_RESIDUE_POLICIES = ("drop", "raise")
_SOLVENT_RESIDUE_NAMES = frozenset({"HOH", "WAT", "DOD"})
_ION_FOR_ELEMENT: dict[tuple[str, int], str] | None = None
_ION_ELEMENTS_UPPER: frozenset[str] | None = None


def _ion_lookup():
    global _ION_FOR_ELEMENT, _ION_ELEMENTS_UPPER
    if _ION_FOR_ELEMENT is None:
        by_el, elems = {}, set()
        for ion in _metal_table()["ions"]:
            el = ion["element"].upper()
            elems.add(el)
            by_el.setdefault((el, 0), ion["name3"])
            by_el[el, ion["oxidation_state"]] = ion["name3"]
        _ION_FOR_ELEMENT, _ION_ELEMENTS_UPPER = by_el, frozenset(elems)
    return _ION_FOR_ELEMENT, _ION_ELEMENTS_UPPER


def _has_ann(obj, name: str) -> bool:
    return name in obj.get_annotation_categories()


def _upper_el(arr) -> np.ndarray:
    return np.char.upper(arr.element.astype(str))


def _empty_bonds() -> np.ndarray:
    return np.empty((0, 3), dtype=int)


def _validate_1d_annotations(structure) -> None:
    n = structure.array_length()
    per_cats = (
        structure.get_per_stack_annotation_categories()
        if callable(getattr(type(structure), "get_per_stack_annotation", None))
        else ()
    )
    exp = (structure.stack_depth(), n) if per_cats else ()
    for k in ("res_name", "element"):
        chk = [(structure.get_annotation(k), (n,))] if _has_ann(structure, k) else []
        if k in per_cats:
            chk.append((structure.get_per_stack_annotation(k), exp))
        for a, want in chk:
            if getattr(a, "shape", None) != want:
                raise ValueError(f"1D {k} required: {getattr(a, 'shape', type(a))}")


def _validated_template(structure):
    _validate_1d_annotations(structure)
    return _template_array(structure)


def _name3_aliases(chemdb) -> dict[str, str]:
    return {a.name3: a.read_as for a in chemdb.name3_aliases}


def _apply_stated_termini(structure, chemdb, co):
    _validate_1d_annotations(structure)
    from . import input_termini as term

    structure = term._with_stated_termini(structure, chemdb, co)
    term._validate_connection_hydrogens(structure, chemdb)
    return structure


def _ion_elements(metal_atom):
    ions = _metal_table()["ions"]
    return list(
        dict.fromkeys(i["element"].upper() for i in ions if i["name3"] in metal_atom)
    )


def _supported_residues(tmpl, co, starts, unknown_residues):
    """Return one mask per topology and report omitted residues once per input."""
    _validate_1d_annotations(tmpl)
    if unknown_residues not in UNKNOWN_RESIDUE_POLICIES:
        raise ValueError(
            f"unknown_residues must be one of {UNKNOWN_RESIDUE_POLICIES}, "
            f"got {unknown_residues!r}"
        )
    supported, unknown = np.zeros(len(starts), dtype=bool), {}
    for i, name in enumerate(tmpl.res_name[starts].tolist()):
        if name in _SOLVENT_RESIDUE_NAMES:
            continue
        if co.restype_index(name) >= 0:
            supported[i] = True
        else:
            s = starts[i]
            lbl = f"{tmpl.chain_id[s]}:{tmpl.res_id[s]}{tmpl.ins_code[s].strip()}"
            unknown.setdefault(name, []).append(lbl)
    if not unknown:
        return supported
    summary = ", ".join(f"{n} ({', '.join(ls)})" for n, ls in unknown.items())
    if unknown_residues == "raise":
        raise ValueError(
            f"Unrecognized residues not in CanonicalOrdering: {summary}. Pass "
            "prepare_ligands=True, supply residue parameters "
            "(ligand_params_files/param_db/canonical_ordering), or pass "
            "unknown_residues='drop' to omit them."
        )
    for name, labels in unknown.items():
        logger.warning("Unrecognized 3lc %s (omitted %s)", name, ", ".join(labels))
    warnings.warn(
        f"Omitting unrecognized residues not in CanonicalOrdering: {summary}. "
        "Pass prepare_ligands=True, supply residue parameters, or pass "
        "unknown_residues='raise' to reject unrecognized residues.",
        UserWarning,
        stacklevel=4,
    )
    if not supported.any():
        raise ValueError(
            "No supported residues remain after omitting unrecognized residues: "
            f"{summary}."
        )
    return supported


def _without_metal_coordination_bonds(structure):
    _validate_1d_annotations(structure)
    if structure.bonds is None:
        return structure, {}
    bonds, coord = _metal_coordination_bond_mask(structure)
    if not coord.any():
        return structure, {}
    tmpl = _template_array(structure)
    metal, bound = _is_metal(tmpl), {}
    for i in bonds[coord, :2].ravel():
        if not metal[i]:
            bound.setdefault(str(tmpl.res_name[i]), set()).add(str(tmpl.atom_name[i]))
    structure = structure.copy()
    structure.bonds = struc.BondList(tmpl.array_length(), bonds[~coord])
    return structure, {n: frozenset(a) for n, a in bound.items()}


def _metal_atom_names(chemdb=None, co=None):
    if chemdb is not None:
        return {
            r.io_equiv_class: r.metal_sites[0].metal_atom
            for r in chemdb.residues
            if r.metal_sites
        }
    out = {}
    for ion in _metal_table()["ions"]:
        n3 = ion["name3"]
        if names := co.restypes_ordered_atom_names.get(n3):
            virt = co.restypes_virtual_atoms.get(n3, frozenset())
            out[n3] = next(n for n in names if n and n not in virt)
    return out


def _chelated_metals(tmpl, metal_atom):
    _validate_1d_annotations(tmpl)
    if tmpl.array_length() == 0:
        return {}
    by_el, ion_els = _ion_lookup()
    els = [e.upper() for e in tmpl.element.tolist()]
    if ion_els.isdisjoint(els):
        return {}
    q = tmpl.charge.tolist() if _has_ann(tmpl, "charge") else None
    slist = struc.get_residue_starts(tmpl, add_exclusive_stop=True).tolist()
    bonds, coords, moved = tmpl.bonds, tmpl.coord, {}
    for a, b in zip(slist[:-1], slist[1:]):
        if b - a < 2 or not (ms := [i for i in range(a, b) if els[i] in ion_els]):
            continue
        rest = set(range(a, b))
        rest.difference_update(ms)
        if not any(els[i] == "C" for i in rest):
            continue
        nb = [rest.intersection(bonds.get_bonds(i)[0].tolist()) for i in ms]
        if not all(nb) or not all(els[j] in ("N", "O", "S") for p in nb for j in p):
            continue
        seen, stack = set(), [min(rest)]
        while stack:
            if (i := stack.pop()) not in seen:
                seen.add(i)
                stack.extend(j for j in bonds.get_bonds(i)[0].tolist() if j in rest)
        if seen != rest:
            continue
        for i in ms:
            n3 = by_el.get((els[i], 0 if q is None else int(q[i])))
            if n3 in metal_atom and np.isfinite(coords[i]).all():
                moved[i] = (n3, metal_atom[n3])
    return moved


def _residue_annotations(structure):
    cats = structure.get_annotation_categories()
    if not (names := [n for n in RESIDUE_ANNOTATIONS if n in cats]):
        return None
    starts = struc.get_residue_starts(structure)
    vals = [
        v.astype(object) if v.dtype.kind in "US" else v
        for v in (structure.get_annotation(n)[starts] for n in names)
    ]
    return np.rec.fromarrays(vals, names=names).view(np.ndarray)


def _metal_origins(structure):
    if not _has_ann(structure, METAL_ORIGIN):
        return None
    vals = structure.get_annotation(METAL_ORIGIN)[struc.get_residue_starts(structure)]
    if not any(vals):
        return None
    out = np.empty(len(vals), dtype=object)
    for i, v in enumerate(vals):
        if v:
            idx, ch, res, atom = str(v).split("\t")
            out[i] = (int(idx), ch, res, atom)
    return out


def _with_peptide_tautomers(structure):
    tmpl = _validated_template(structure)
    n_at, bt = tmpl.array_length(), struc.BondType
    if tmpl.bonds is None or not n_at or not len(bonds := tmpl.bonds.as_array()):
        return structure
    dbl = bonds[bonds[:, 2] == bt.DOUBLE]
    if not len(dbl):
        return structure
    rstarts = struc.get_residue_starts(tmpl)
    r0 = np.searchsorted(rstarts, dbl[:, 0], side="right")
    r1 = np.searchsorted(rstarts, dbl[:, 1], side="right")
    del rstarts
    diff = r0 != r1
    del r0, r1
    if not diff.any():
        return structure
    inter = dbl[diff]
    del dbl, diff
    els = [e.upper() for e in tmpl.element.tolist()]
    q = tmpl.charge if _has_ann(tmpl, "charge") else np.zeros(n_at, dtype=int)
    orders, dropped = {}, set()
    for a, b, _ in inter:
        c, n = (a, b) if els[a] == "C" else (b, a)
        if els[c] != "C" or els[n] != "N":
            continue
        for x, order in zip(*tmpl.bonds.get_bonds(c)):
            if els[x] in ("O", "S") and order == bt.SINGLE and q[x] == 0:
                ps = tmpl.bonds.get_bonds(x)[0]
                hs = [h for h in ps if els[h] in ("H", "D")]
                if len(ps) - len(hs) == 1:
                    orders[frozenset((c, n))] = bt.SINGLE
                    orders[frozenset((c, x))] = bt.DOUBLE
                    dropped.update(hs)
                    break
    if not orders:
        return structure
    for row in bonds:
        if (order := orders.get(frozenset((int(row[0]), int(row[1]))))) is not None:
            row[2] = order
    structure = structure.copy()
    structure.bonds = struc.BondList(n_at, bonds)
    keep = np.ones(n_at, dtype=bool)
    keep[list(dropped)] = False
    return structure[..., keep]


def _with_input_chemistry_normalized(structure, metal_atom):
    _validate_1d_annotations(structure)
    from tmol_core.io.methyl_branches import annotate_methyl_source_equivalence

    norm = _with_peptide_tautomers(annotate_methyl_source_equivalence(structure))
    return _with_chelated_metals_split(norm, metal_atom)


def _with_chelated_metals_split(structure, metal_atom):
    tmpl = _validated_template(structure)
    if tmpl.bonds is None or not (moved := _chelated_metals(tmpl, metal_atom)):
        return structure
    starts = struc.get_residue_starts(tmpl, add_exclusive_stop=True)
    structure = structure.copy()
    n_at, bonds, mlist = tmpl.array_length(), tmpl.bonds.as_array(), list(moved)
    touches = np.isin(bonds[:, 0], mlist) | np.isin(bonds[:, 1], mlist)
    bonds[touches, 2] = struc.BondType.COORDINATION
    structure.bonds = struc.BondList(n_at, bonds)
    next_id = {
        c: int(structure.res_id[structure.chain_id == c].max()) + 1
        for c in np.unique(structure.chain_id)
    }
    origin = np.full(n_at, "", dtype=object)
    if _has_ann(structure, METAL_ORIGIN):
        origin[:] = structure.get_annotation(METAL_ORIGIN)
    for i, (n3, aname) in sorted(moved.items()):
        ch, rid, ic = structure.chain_id[i], structure.res_id[i], structure.ins_code[i]
        origin[i] = f"{rid}\t{ic}\t{structure.res_name[i]}\t{structure.atom_name[i]}"
        structure.res_name[i], structure.atom_name[i] = n3, aname
        structure.hetero[i] = True
        structure.res_id[i], next_id[ch] = next_id[ch], next_id[ch] + 1
    structure.set_annotation(METAL_ORIGIN, origin.astype(str))
    # Each ion follows its source component so residues stay contiguous.
    order, comps = [], set()
    for a, b in zip(starts[:-1], starts[1:]):
        kept, split = [], []
        for i in range(a, b):
            (split if i in moved else kept).append(i)
        order.extend(kept)
        order.extend(split)
        if kept and split:
            comps.add(str(tmpl.res_name[kept[0]]))
    reg = getattr(structure, "_custom_ccd_registry", None)
    structure = structure[..., order]
    if reg:
        out, els = dict(reg), _ion_elements(metal_atom)
        for name in comps:
            t = reg.get(name)
            if t is not None and (m := np.isin(_upper_el(t), els)).any():
                t = t.copy()
                if _has_ann(t, "stereo"):
                    for i in np.flatnonzero(m):
                        t.stereo[t.bonds.get_bonds(i)[0]] = "N"
                out[name] = t[~m]
        structure._custom_ccd_registry = out
    return structure


def _validate_filtered_covalent_partners(
    arr, co, atom_res, valid_res, res_names, cut_partners=frozenset()
):
    if arr.bonds is None:
        return
    removed = ~valid_res & ~np.isin(res_names, [*_SOLVENT_RESIDUE_NAMES, *cut_partners])
    if not np.any(removed) or not len(bonds := arr.bonds.as_array()):
        return
    r0, r1 = atom_res[bonds[:, 0]], atom_res[bonds[:, 1]]
    crosses = (removed[r0] & valid_res[r1]) | (removed[r1] & valid_res[r0])
    t_idx = {n: i for i, n in enumerate(co.restype_io_equiv_classes)}
    pc = co.polymer_conn_inds
    up, down = pc.up_atom_for_co_restype, pc.down_atom_for_co_restype
    idx_map, coord_bt = co.restypes_atom_index_mapping, struc.BondType.COORDINATION

    def fills(i, rt, rn, role):
        return (
            rt is None
            or (a := idx_map[rn].get(arr.atom_name[i], -1)) >= 0
            and a == role[rt]
        )

    for a, b, order in bonds[crosses]:
        if order == coord_bt:
            continue
        ra, rb = atom_res[a], atom_res[b]
        if ra > rb:
            a, b, ra, rb = b, a, rb, ra
        na, nb = arr.res_name[a], arr.res_name[b]
        ta, tb = t_idx.get(na), t_idx.get(nb)
        if rb == ra + 1 and arr.chain_id[a] == arr.chain_id[b]:
            if fills(a, ta, na, up) and fills(b, tb, nb, down):
                continue
            if (
                fills(a, ta, na, down)
                and fills(b, tb, nb, up)
                and (arr.res_id[a], arr.ins_code[a]) > (arr.res_id[b], arr.ins_code[b])
            ):
                continue
        la, lb = (
            f"{arr.res_name[i]} {arr.chain_id[i]}:{arr.res_id[i]}{arr.ins_code[i]}/{arr.atom_name[i]}"
            for i in (a, b)
        )
        raise ValueError(
            "Cannot discard an incomplete or unsupported residue while retaining "
            f"its covalent partner: declared bond {la} -- {lb} would be lost. "
            "Supply the required backbone coordinates/chemical definition, or "
            "explicitly select a complete covalent component before construction."
        )


def _filter_supported_atoms_and_connectivity(  # noqa: C901
    biotite_structure: struc.AtomArray | struc.AtomArrayStack,
    co: CanonicalOrdering,
    *,
    filter_missing_mainchain: bool = True,
    cut_partners: frozenset[str] = frozenset(),
    unknown_residues: str = "drop",
):
    tmpl = _validated_template(biotite_structure)
    sws = struc.get_residue_starts(tmpl, add_exclusive_stop=True)
    starts = sws[:-1]
    valid = _supported_residues(tmpl, co, starts, unknown_residues)
    n_miss = 0
    if filter_missing_mainchain:
        anames, rnames = tmpl.atom_name.tolist(), tmpl.res_name.tolist()
        ax = (0, 2) if isinstance(biotite_structure, struc.AtomArrayStack) else 1
        ok = np.isfinite(biotite_structure.coord).all(axis=ax).tolist()
        slist, req_map = sws.tolist(), co.restypes_required_mainchain_atoms
        idx_map = co.restypes_atom_index_mapping
        for i in np.flatnonzero(valid).tolist():
            a, b = slist[i], slist[i + 1]
            if not (req := req_map.get(rn := rnames[a])):
                continue
            m = idx_map[rn]
            got = {m[anames[j]] for j in range(a, b) if ok[j] and anames[j] in m}
            if miss := {n for n in req if m[n] not in got}:
                msg = "Residue %s %s %d is missing mainchain atoms %s; skipping"
                logger.warning(msg, tmpl.chain_id[a], rn, tmpl.res_id[a], sorted(miss))
                valid[i], n_miss = False, n_miss + 1
    if n_miss and not valid.any():
        raise ValueError(
            f"No residue remains: {n_miss} polymer residues lack mainchain atoms "
            "(a CA-only or P-only trace model?) and were dropped. A PoseStack "
            "needs resolved backbones; rebuild them first or pass complete coordinates."
        )
    atom_res = np.repeat(np.arange(len(starts), dtype=np.intp), np.diff(sws))
    _validate_filtered_covalent_partners(
        tmpl, co, atom_res, valid, tmpl.res_name[starts], cut_partners
    )
    lo, hi = np.roll(valid, 1)[valid], np.roll(valid, -1)[valid]
    if lo.size:
        lo[0] = hi[-1] = True
    return biotite_structure[..., valid[atom_res]], ~np.column_stack((lo, hi))


def _chain_boundaries(structure, starts) -> np.ndarray:
    cats = structure.get_annotation_categories()
    bounds = np.zeros(len(starts), dtype=bool)
    for k in ("chain_id", "entity_id", "sym_id"):
        if k in cats:
            v = structure.get_annotation(k)[starts]
            bounds[1:] |= v[1:] != v[:-1]
    return bounds


def _extract_residue_metadata(
    biotite_structure: struc.AtomArray | struc.AtomArrayStack, not_connected
):
    _validate_1d_annotations(biotite_structure)
    starts = struc.get_residue_starts(biotite_structure)
    bounds = _chain_boundaries(biotite_structure, starts)
    if len(starts) > 1:
        not_connected[1:, 0] &= ~bounds[1:]
        not_connected[:-1, 1] &= ~bounds[1:]
    fields = ("chain_id", "ins_code", "res_id", "res_name")
    return np.cumsum(bounds), *(getattr(biotite_structure, k)[starts] for k in fields)


def _normalize_input_identifiers(biotite_structure, name3_aliases):
    """Resolve residue aliases and AtomWorks assembly instances without mutation."""
    _validate_1d_annotations(biotite_structure)
    chains = (
        biotite_structure.chain_iid
        if _has_ann(biotite_structure, "chain_iid")
        else biotite_structure.chain_id
    )
    names = biotite_structure.res_name
    rename = bool(name3_aliases) and any(n in name3_aliases for n in np.unique(names))
    if not rename and (
        chains is biotite_structure.chain_id
        or np.array_equal(chains, biotite_structure.chain_id)
    ):
        return biotite_structure
    out = biotite_structure.copy()
    out.chain_id = chains.copy()
    if rename:
        out.res_name = np.array([name3_aliases.get(n, n) for n in names])
    return out


def with_supplied_terminal_chemistry(structure, chemical_database, co):
    """Annotate complete supplied termini without generating or protonating atoms."""
    _validate_1d_annotations(structure)
    from . import input_termini as term, protonation_input as prot

    if isinstance(structure, struc.AtomArrayStack):
        return prot._map_stack_chemistry(
            structure,
            lambda m: with_supplied_terminal_chemistry(m, chemical_database, co),
            "Supplied terminal chemistry differs between models of this stack",
        )
    structure = _apply_stated_termini(structure, chemical_database, co)
    if _has_ann(structure, prot.PROTONATION_VARIANT) or not (
        _has_ann(structure, term.EXPLICIT_TERMINI)
        and np.any(structure.get_annotation(term.EXPLICIT_TERMINI) & 1)
    ):
        return structure
    forms = prot._database_forms(chemical_database)
    starts, lacking = prot._residues_lacking_hydrogens(
        structure, co.restype_io_equiv_classes, forms
    )
    variants = prot._stated_terminal_variants(structure, starts, lacking, forms)
    return prot._with_terminal_variants(structure, variants)


def detected_metal_bonds_from_biotite(biotite_structure, co, chemdb):
    """Detect metal coordination bonds using the shared host canonical plan."""
    tmpl = _validated_template(biotite_structure)
    from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array

    known = np.isin(
        tmpl.res_name,
        [*co.restype_io_equiv_classes, *getattr(co, "name3_aliases", ())],
    )
    src = biotite_structure if known.all() else tmpl[known]
    f = prepare_canonical_atom_array(src, co, chemical_database=chemdb).fields
    keys = (
        "res_types coords chain_labels res_labels residue_insertion_codes "
        "metal_sites metal_coordination disulfides"
    ).split()
    cf = _SimpleNamespace(**{k: f.get(k) for k in keys})
    return detected_metal_bonds_for_canonical(biotite_structure, co, chemdb, cf)


def _can_skip_pass2_termini(structure, base_chemdb, new_chemdb, new_co) -> bool:
    """Check whether appended residues leave first-pass termini checks unchanged."""
    if new_chemdb is base_chemdb and new_co is None:
        return True
    from tmol_core.io.input_termini import _is_h_element, _parent_prefix

    cur = new_chemdb
    while cur is not base_chemdb:
        parent, _ = _parent_prefix(cur)
        cv, pv = getattr(cur, "variants", None), getattr(parent, "variants", None)
        if parent is None or (cv is not pv and cv != pv):
            return False
        cur = parent
    tail = new_chemdb.residues[len(base_chemdb.residues) :]
    base_names = {r.base_name for r in base_chemdb.residues}
    if any(
        r.base_name in base_names
        or any(c.name in ("up", "down") for c in r.connections)
        for r in tail
    ):
        return False
    bco = CanonicalOrdering.from_chemdb(base_chemdb)
    eco = CanonicalOrdering.from_chemdb(new_chemdb) if new_co is None else new_co
    if (
        eco.up_termini_patches != bco.up_termini_patches
        or eco.down_termini_patches != bco.down_termini_patches
        or {k: v for k, v in eco.termini_only_atoms.items() if v}
        != {k: v for k, v in bco.termini_only_atoms.items() if v}
    ):
        return False
    if not tail:
        return True
    tcls = {r.io_equiv_class for r in tail}
    if not tcls.isdisjoint(bco.restype_io_equiv_classes):
        return False
    tmpl = _validated_template(structure)
    if not (is_h := _is_h_element(tmpl.element)).any():
        return True
    tres = tcls | {a.name3 for a in new_chemdb.name3_aliases if a.read_as in tcls}
    if not (in_h := is_h & np.isin(tmpl.res_name, list(tres))).any():
        return True
    if tmpl.bonds is None or not len(bonds := tmpl.bonds.as_array()):
        return False
    bound = np.zeros(tmpl.array_length(), dtype=bool)
    bound[bonds[:, 0]] = True
    bound[bonds[:, 1]] = True
    return bool(bound[in_h].all())


_BACKBONE_CONNECTIONS = WeakIdentityLRU()


def _backbone_connections(chemdb) -> dict[str, tuple[str | None, str | None]]:
    from tmol_core.io.input_termini import _seq_same

    def _build():
        bb: dict[str, tuple[str | None, str | None]] = {}
        for r in chemdb.residues:
            cs = {c.name: c.atom for c in r.connections if c.name in ("up", "down")}
            up, dn = bb.get(r.io_equiv_class, (None, None))
            bb[r.io_equiv_class] = (up or cs.get("up"), dn or cs.get("down"))
        return bb, tuple(chemdb.residues)

    bb, snap = _BACKBONE_CONNECTIONS.get_or_create(chemdb, (), _build)
    return bb if _seq_same(chemdb.residues, snap) else _build()[0]


def _with_input_hydrogens(
    biotite_structure,
    ph,
    co,
    chemdb,
    find_metal_coordination,
    *,
    skip_termini: bool = False,
):
    """Protonate residues lacking hydrogens using AtomWorks with metal/backbone links."""
    _validate_1d_annotations(biotite_structure)
    from tmol_core.chemical.default import default_canonical_ordering
    from . import input_termini as term, protonation_input as prot

    if not skip_termini:
        biotite_structure = _apply_stated_termini(biotite_structure, chemdb, co)
    cats = _template_array(biotite_structure).get_annotation_categories()
    if prot.PROTONATION_VARIANT in cats:
        return biotite_structure
    aliases, names = _name3_aliases(chemdb), None
    if co is not None:
        # Custom residue parameters already define their hydrogen chemistry.
        def_cls = set(default_canonical_ordering().restype_io_equiv_classes)
        names = set(co.restype_io_equiv_classes) & def_cls
        names |= {a for a, n in aliases.items() if n in names}
    forms, lacking = prot._database_forms(chemdb), None
    if term.EXPLICIT_TERMINI not in cats:
        lacking = prot._residues_lacking_hydrogens(biotite_structure, names, forms)
        if not lacking[1].any():
            return biotite_structure
    metals = _metal_atom_names(chemdb=chemdb)
    norm = _normalize_input_identifiers(biotite_structure, aliases)
    split = _with_input_chemistry_normalized(norm, metals)
    if norm is not biotite_structure or (
        split is not norm and not np.array_equal(split.res_name, norm.res_name)
    ):
        lacking = None
    coord = None
    if (
        find_metal_coordination
        and np.isin(_template_array(split).res_name, list(metals)).any()
    ):
        coord = detected_metal_bonds_from_biotite(
            split, default_canonical_ordering() if co is None else co, chemdb
        )
    return prot._with_atomworks_hydrogens(
        split,
        ph=ph,
        residue_names=names,
        coordination=coord,
        backbone=_backbone_connections(chemdb),
        forms=forms,
        _lacking_info=lacking,
    )


def pose_build_result(pose, details, *, context, return_missing):
    """Both builders compute the missing-atom mask even for a pose-only call."""
    if context is not None:
        return pose, context
    return (pose, details) if return_missing or len(details) > 1 else pose


_PRE_PROTONATED_INPUT = ContextVar("tmol_pre_protonated_input", default=None)


def prepare_pose_input(
    structure,
    context,
    *,
    build_context,
    default_database,
    atom37_coords,
    find_metal_coordination,
    param_db,
    prepare_ligands,
    ligand_ph,
    **options,
):
    """Use the same protonation states for ligand typing and pose construction."""
    _validate_1d_annotations(structure)
    pre_prot, base_chem = False, None
    if context is not None:
        if param_db is not None or options.get("ligand_params_files"):
            raise ValueError(
                "Pass either context= or param_db=/ligand_params_files, not both; "
                "the context already carries its parameter database."
            )
        if prepare_ligands:
            raise ValueError(
                "context= already contains prepared ligands; do not also pass "
                "prepare_ligands=True."
            )
        _check_multimodel_stereo(
            structure, context.parameter_database, default_database()
        )
    else:
        token = None
        if prepare_ligands and atom37_coords is None:
            base_chem = (default_database() if param_db is None else param_db).chemical
            structure = _with_input_hydrogens(
                structure, ligand_ph, None, base_chem, find_metal_coordination
            )
            pre_prot = True
            token = _PRE_PROTONATED_INPUT.set((structure, base_chem, float(ligand_ph)))
        try:
            context = build_context(
                structure,
                param_db=param_db,
                prepare_ligands=prepare_ligands,
                ligand_ph=ligand_ph,
                **options,
            )
        finally:
            if token is not None:
                _PRE_PROTONATED_INPUT.reset(token)
    chem = context.parameter_database.chemical
    if atom37_coords is None and not (pre_prot and chem is base_chem):
        co = context.canonical_ordering
        skip = pre_prot and _can_skip_pass2_termini(structure, base_chem, chem, co)
        structure = _with_input_hydrogens(
            structure, ligand_ph, co, chem, find_metal_coordination, skip_termini=skip
        )
    return structure, context


@dataclass(frozen=True)
class ContextPreparation:
    structure: object
    parameter_database: object
    canonical_ordering: object
    fragment_definitions: object
    cut_covalent_partners: object
    use_default_context: bool


def _residue_names(residues, exclude_bases=None) -> set[str]:
    return {
        n
        for r in residues
        if exclude_bases is None or r.base_name not in exclude_bases
        for n in (r.base_name, r.io_equiv_class, r.name3)
        if n
    }


def _check_multimodel_stereo(structure, db, default_db) -> None:
    if not (
        isinstance(structure, struc.AtomArrayStack)
        and len(structure) > 1
        and db is not default_db
    ):
        return
    dres = default_db.chemical.residues
    nonstd = _residue_names(
        db.chemical.residues, {r.base_name for r in dres}
    ) - _residue_names(dres)
    _validate_multimodel_ligand_stereochemistry(structure, nonstd, chemical=db.chemical)


def _residue_with_covalent_neighbors(
    model, start: int, end: int, internal_bonds, ext_indices, cross_bonds
):
    reidx = internal_bonds.astype(int, copy=True) if len(internal_bonds) else None
    if reidx is not None:
        reidx[:, :2] -= int(start)
    if not ext_indices:
        sub = model[start:end]
        if reidx is not None and (
            sub.bonds is None or len(sub.bonds.as_array()) != len(reidx)
        ):
            sub = sub.copy()
            sub.bonds = struc.BondList(len(sub), reidx)
        return sub, 0
    sub = model[np.r_[np.arange(start, end, dtype=int), ext_indices]]
    epos = {idx: (end - start) + r for r, idx in enumerate(ext_indices)}
    any_b, sgl_b = int(struc.BondType.ANY), int(struc.BondType.SINGLE)
    rows = [reidx] if reidx is not None else []
    if cross_bonds:
        rows.append(
            np.asarray(
                [
                    (i - start, epos[e], sgl_b if bt == any_b else bt)
                    for i, e, bt in cross_bonds
                ],
                dtype=int,
            )
        )
    sub.bonds = struc.BondList(len(sub), np.vstack(rows) if rows else _empty_bonds())
    return sub, len(ext_indices)


def _ligand_stereochemistry_signature(residue, res_name: str, n_external: int = 0):
    from rdkit import Chem
    from tmol_core.ligand._rdkit_mol import (
        _assign_stereochemistry_from_3d,
        _rdkit_mol_from_ligand_atom_array,
    )

    mol = _rdkit_mol_from_ligand_atom_array(
        residue, res_name=res_name, keep_hydrogens=False
    )
    n_int = mol.GetNumAtoms() - n_external
    if n_external:
        for rank in range(n_external):
            mol.GetAtomWithIdx(n_int + rank).SetIsotope(200 + rank)
        _assign_stereochemistry_from_3d(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return (
        tuple(
            (a.GetIdx(), int(a.GetChiralTag()))
            for a in mol.GetAtoms()
            if a.GetIdx() < n_int
            and a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        ),
        tuple(
            (b.GetIdx(), int(b.GetStereo()), tuple(b.GetStereoAtoms()))
            for b in mol.GetBonds()
            if b.GetStereo() != Chem.BondStereo.STEREONONE
        ),
    )


def _validate_multimodel_ligand_stereochemistry(  # noqa: C901
    structure, prepared_names, *, chemical=None
) -> None:
    """Require all models in an AtomArrayStack to agree on prepared ligand stereo."""
    if not prepared_names or len(structure) <= 1:
        return
    from atomworks.constants import METAL_ELEMENTS

    tmpl = structure[0]
    all_b = _empty_bonds() if tmpl.bonds is None else tmpl.bonds.as_array()
    if not len(all_b) and chemical is None:
        return
    els = tmpl.element
    starts = struc.get_residue_starts(tmpl, add_exclusive_stop=True)
    bt_enum, sgl = struc.BondType, int(struc.BondType.SINGLE)
    if chemical is not None:
        from tmol_core.chemical.bond_orders import _bond_type_name
    for start, end in zip(starts[:-1], starts[1:]):
        rname = str(tmpl.res_name[start])
        if rname not in prepared_names:
            continue
        if len(all_b):
            a_in = (all_b[:, 0] >= start) & (all_b[:, 0] < end)
            b_in = (all_b[:, 1] >= start) & (all_b[:, 1] < end)
            ibonds, cmask = all_b[a_in & b_in], a_in ^ b_in
        else:
            ibonds, cmask = _empty_bonds(), ()
        if chemical is not None and (
            cands := [
                r for r in chemical.residues if r.name == rname or r.base_name == rname
            ]
        ):
            at_idx = {
                str(n).strip(): int(start) + off
                for off, n in enumerate(tmpl.atom_name[start:end])
            }
            best = max(
                cands,
                key=lambda r: (r.name == rname, sum(a.name in at_idx for a in r.atoms)),
            )
            seen = {(min(int(a), int(b)), max(int(a), int(b))) for a, b, _ in ibonds}
            extra = [
                (ia, ib, int(getattr(bt_enum, _bond_type_name(bond), sgl)))
                for bond in best.bonds
                if (ia := at_idx.get(bond[0])) is not None
                and (ib := at_idx.get(bond[1])) is not None
                and ia != ib
                and (min(ia, ib), max(ia, ib)) not in seen
            ]
            if extra:
                ex = np.asarray(extra, dtype=int)
                ibonds = np.vstack([ibonds, ex]) if len(ibonds) else ex
        cbonds, eset = [], set()
        for a, b, btype in all_b[cmask] if np.any(cmask) else ():
            ia, ie = (int(a), int(b)) if start <= a < end else (int(b), int(a))
            el = str(els[ie]).upper()
            if el not in ("H", "D") and el not in METAL_ELEMENTS:
                eset.add(ie)
                cbonds.append((ia, ie, int(btype)))
        if not len(ibonds) and not cbonds:
            continue
        hood = (start, end, ibonds, sorted(eset), cbonds)
        ref_res, n_ext = _residue_with_covalent_neighbors(tmpl, *hood)
        ref_sig = _ligand_stereochemistry_signature(ref_res, rname, n_ext)
        for m_idx in range(1, len(structure)):
            m_res, _ = _residue_with_covalent_neighbors(structure[m_idx], *hood)
            if _ligand_stereochemistry_signature(m_res, rname, n_ext) != ref_sig:
                raise ValueError(
                    "Multi-model AtomArrayStack has inconsistent ligand "
                    f"stereochemistry for {tmpl.chain_id[start]}:"
                    f"{tmpl.res_id[start]}{tmpl.ins_code[start]}:{rname} "
                    f"between model 0 and model {m_idx}"
                )


def prepare_structure_context(
    structure,
    *,
    parameter_database,
    default_database,
    prepare_ligands,
    ligand_ph,
    strict_atom_types,
    strict_ligands,
    ligand_params_files,
    ligand_params_output=None,
    chem_comp_types,
    ligand_seed,
    ligand_hydrogens,
    ligand_preparer,
):
    """Prepare chemistry once, retaining the caller's database and strict policy."""
    from tmol_core.io.missing_atoms import validate_ligand_hydrogens

    validate_ligand_hydrogens(ligand_hydrogens)
    db, default_db = parameter_database, default_database()
    if ligand_params_files and not prepare_ligands:
        from tmol_core.ligand import inject_params_files

        db = inject_params_files(
            default_db if db is None else db,
            ligand_params_files,
            strict_atom_types=strict_atom_types,
        )
    active = default_db if db is None else db
    chem = active.chemical
    pre = _PRE_PROTONATED_INPUT.get()
    already_prot = (
        pre is not None
        and pre[0] is structure
        and pre[1] is chem
        and pre[2] == float(ligand_ph)
    )
    structure = _normalize_input_identifiers(
        structure, {a.name3: a.read_as for a in chem.name3_aliases}
    )
    metals = _metal_atom_names(chemdb=chem)
    if not prepare_ligands:
        structure = _with_chelated_metals_split(structure, metals)
        _check_multimodel_stereo(structure, active, default_db)
        return ContextPreparation(structure, active, None, (), frozenset(), db is None)
    norm_same = already_prot and structure is pre[0]
    structure = _with_input_chemistry_normalized(structure, metals)
    if not (norm_same and structure is pre[0]):
        structure = _with_input_hydrogens(structure, ligand_ph, None, chem, True)
    structure, coord_atoms = _without_metal_coordination_bonds(structure)
    out_db, ordering, frags, cut = ligand_preparer(
        _template_array(structure),
        param_db=active,
        ph=ligand_ph,
        strict_atom_types=strict_atom_types,
        params_files=ligand_params_files,
        params_output=ligand_params_output,
        strict_ligands=strict_ligands,
        return_fragment_definitions=True,
        return_cut_partners=True,
        chem_comp_types=chem_comp_types,
        seed=ligand_seed,
        coordinating_atoms=coord_atoms,
        input_hydrogen_names=ligand_hydrogens != "rebuild",
    )
    _check_multimodel_stereo(structure, out_db, default_db)
    # Ligand preparation already built the ordering for this chemistry.
    # Reuse it across contexts without caching caller-supplied overrides.
    if isinstance(ordering, CanonicalOrdering):
        ordering = type(ordering)._cached_for_chemdb(out_db.chemical, prepared=ordering)
    return ContextPreparation(
        structure,
        out_db,
        ordering,
        frags,
        cut,
        db is None and out_db is default_db and not frags,
    )


def detected_metal_bonds_for_canonical(structure, co, chemdb, cf):
    """Map shared metal/disulfide decisions back to original input atom indices."""
    from tmol_core.io.disulfides import prepare_disulfide_search, resolve_disulfides
    from tmol_core.io.metal_detection import declared_metal_sites, find_metal_geometries

    tmpl = _validated_template(structure)
    if not (cf.res_types >= 0).all():
        return None
    decl, req = declared_metal_sites(cf.metal_sites, cf.metal_coordination)
    cys = co.cys_inds
    plan = prepare_disulfide_search(
        cys.cys_co_aa_inds,
        cf.res_types,
        cf.disulfides,
        True,
        cys.sg_atoms_for_co_cys if cys.sg_atom_for_co_cys < 0 else None,
    )
    _, dslf = resolve_disulfides(
        plan, cf.coords if plan.search else None, cys.sg_atom_for_co_cys
    )
    _, assigns = find_metal_geometries(
        co,
        chemdb,
        cf.res_types,
        cf.coords,
        excluded_donor_residues=dslf != 0,
        declared_sites=decl,
        find_additional=True,
        required_donors=req,
    )
    idx = {
        k: i
        for i, k in enumerate(
            zip(tmpl.chain_id, tmpl.res_id, tmpl.ins_code, tmpl.atom_name)
        )
    }
    metallic = np.isin(_upper_el(tmpl), _ion_elements(_metal_atom_names(chemdb=chemdb)))
    pairs = []
    for (pose, metal), got in assigns:
        if pose != 0:
            continue
        ms = np.flatnonzero(
            metallic
            & (tmpl.chain_id == cf.chain_labels[0, metal])
            & (tmpl.res_id == int(cf.res_labels[0, metal]))
        )
        if not len(ms):
            continue
        for res, atom in got.donor_atoms:
            name = co.restypes_ordered_atom_names[
                co.restype_io_equiv_classes[int(cf.res_types[0, res])]
            ][atom]
            donor = idx.get(
                (
                    cf.chain_labels[0, res],
                    int(cf.res_labels[0, res]),
                    str(cf.residue_insertion_codes[0, res] or ""),
                    name,
                )
            )
            if donor is not None:
                d = np.linalg.norm(tmpl.coord[ms] - tmpl.coord[donor], axis=-1)
                pairs.append((int(ms[np.argmin(d)]), donor))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)
