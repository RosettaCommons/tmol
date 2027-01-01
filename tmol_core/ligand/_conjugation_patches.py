"""Patches giving a residue a connection where a covalent bond attaches."""

import attr
import biotite.structure as struc
import networkx
import numpy as np
from atomworks.io.utils.link_chemistry import get_leaving_atom_groups

from tmol_core.chemical import (
    Atom,
    ChiSamples,
    Connection,
    Icoor,
    IcoorVariant,
    Torsion,
    UnresolvedAtom,
    VariantScope,
    VariantType,
)
from tmol_core.chemical.constants import CONJUGATION_PREFIX as CONNECTION_PREFIX
from tmol_core.chemical.icoor_tree import _signed_dihedral_angle, _vertex_angle
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.ligand._detect import (
    _leaving_atom_mask,
    _lookup_custom_ccd_templates,
    _match_atom_names,
)
from tmol_core.ligand._graph_utils import (
    _atom_type_elements,
    _bond_adjacency,
    _reserve_chi_name,
)
from tmol_core.ligand._input_repair import _get_absent_substitution_leaving_groups

LINKAGE_SAMPLES = (60.0, -60.0, 180.0)


def _connection_name(atom: str) -> str:
    """The name a conjugation connection takes at an atom."""
    return CONNECTION_PREFIX + atom


def _element_for_atom(residue_type, chemdb):
    el = _atom_type_elements(chemdb)
    return {a.name: el.get(a.atom_type) for a in residue_type.atoms}


def _hydrogen_lookup(residue_type, chemdb):
    el = _element_for_atom(residue_type, chemdb)
    adj = _bond_adjacency(residue_type.bonds)
    return lambda atom: sorted(n for n in adj.get(atom, ()) if el.get(n) == "H")


def _hydrogens_on(residue_type, atom: str, chemdb):
    """The hydrogens bonded to ``atom``, by name."""
    return _hydrogen_lookup(residue_type, chemdb)(atom)


def _refs(ic):
    return ic.parent, ic.grand_parent, ic.great_grand_parent


def _peel_hydrogens(residue_type, candidates, n_leaving):
    """Remove leaves first so surviving hydrogens retain their coordinate frames."""
    if not candidates:
        return None
    atoms, removed, gone = {a.name for a in residue_type.atoms}, [], set()
    for _ in range(max(min(n_leaving, len(candidates)), 0)):
        if not (rem := [h for h in candidates if h not in gone]):
            break
        used = {
            r for ic in residue_type.icoors if ic.name not in gone for r in _refs(ic)
        }
        leaves = (atoms - gone) - used
        pick = next((h for h in rem if h in leaves), rem[0])
        removed.append(pick)
        gone.add(pick)
    return tuple(removed)


def _colliding_stripped_names(names) -> frozenset[str]:
    seen, dup = set(), set()
    for n in names:
        s = str(n).strip()
        (dup if s in seen else seen).add(s)
    return frozenset(dup)


def _declared_heavy_leaving_groups(atom_array, chemdb):
    """Absent heavy leaving groups at connected sites, by (residue name, atom)."""
    if atom_array.bonds is None:
        return {}
    types = {rt.name: rt for rt in chemdb.residues if rt.name == rt.base_name}
    in_db = {rt.name for rt in chemdb.residues}
    reg = getattr(atom_array, "_custom_ccd_registry", None) or {}
    templates = {
        k: t for k, t in reg.items() if k not in in_db and str(k).strip() not in in_db
    }
    element, meta_cache, present, result = _atom_type_elements(chemdb), {}, {}, {}
    starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    bonds = atom_array.bonds.as_array()[:, :2]
    res_idx = np.searchsorted(starts, bonds, side="right") - 1
    for idx in np.unique(bonds[res_idx[:, 0] != res_idx[:, 1]]):
        raw, ri = str(atom_array.res_name[idx]), int(
            np.searchsorted(starts, idx, side="right") - 1
        )
        name, sl = raw.strip(), slice(starts[ri], starts[ri + 1])
        restype = types.get(raw) or types.get(name)
        if restype is not None:
            ckey = ("db", restype.name)
            if ckey not in meta_cache:
                kn = [a.name for a in restype.atoms]
                el = [element[a.atom_type] for a in restype.atoms]
                meta_cache[ckey] = (kn, el, _colliding_stripped_names(kn), None)
        else:
            if (
                tpl := _lookup_custom_ccd_templates(atom_array.res_name[sl], templates)
            ) is None:
                continue
            ckey = ("tpl", id(tpl))
            if ckey not in meta_cache:
                if "is_leaving_atom" in tpl.get_annotation_categories():
                    _leaving_atom_mask(tpl)
                heavy = set(
                    map(str, tpl.atom_name[~np.isin(tpl.element, ("H", "D", "T"))])
                )
                sites = {
                    s: tuple(frozenset(g) & heavy for g in lv)
                    for s, lv in get_leaving_atom_groups(tpl).items()
                }
                col = _colliding_stripped_names(tpl.atom_name)
                meta_cache[ckey] = (
                    tpl.atom_name,
                    tpl.element,
                    col,
                    (tpl, heavy, sites),
                )
        known, known_el, colliding, extra = meta_cache[ckey]
        pkey = (ri, ckey)
        if pkey not in present:
            matched = _match_atom_names(
                atom_array.atom_name[sl], known, atom_array.element[sl], known_el
            )
            keep = [(k, m) for k, m in enumerate(matched) if m is not None]
            res_slice = None
            if extra is not None:
                res_slice = struc.AtomArray(len(keep))
                res_slice.atom_name = np.array([m for _, m in keep], dtype=str)
                res_slice.coord = (
                    atom_array.coord[[starts[ri] + k for k, _ in keep]]
                    if keep
                    else np.zeros((0, 3), dtype=atom_array.coord.dtype)
                )
            present[pkey] = (matched, {m for _, m in keep}, res_slice)
        matched, obs_present, res_slice = present[pkey]
        if (matom := matched[int(idx - starts[ri])]) is None:
            continue
        site_atom = matom if matom.strip() in colliding else matom.strip()
        if extra is None:
            removed = _database_leaving_atoms(restype, matom, element, obs_present)
        else:
            tpl, heavy, sites = extra
            removed = frozenset(
                m for g in sites.get(matom, ()) if g.isdisjoint(obs_present) for m in g
            )
            absent = _get_absent_substitution_leaving_groups(tpl, res_slice, {matom})
            removed |= frozenset(absent.get(matom, ())) & heavy
        if result.setdefault(key := (name, site_atom), removed) != removed:
            raise ValueError(f"Incompatible declared leaving groups at {key}")
    return result


def _database_leaving_atoms(restype, atom, element, present):
    """Heavy atoms bonded only to ``atom`` in ``restype`` that are not ``present``."""
    heavy = {a.name for a in restype.atoms if element[a.atom_type] != "H"}
    adj = _bond_adjacency(restype.bonds, as_set=True)
    return frozenset(
        n
        for n in adj.get(atom, set()) & heavy
        if n not in present and adj[n] & heavy == {atom}
    )


def _displaced_atoms(residue_type, atom, chemdb, n_hydrogens, heavy_leaving=()):
    bonded = _hydrogen_lookup(residue_type, chemdb)
    present = bonded(atom)
    n_leaving = 1 if n_hydrogens is None else len(present) - n_hydrogens
    if n_leaving < 0:
        raise ValueError(f"Attachment adds hydrogens at {residue_type.name}.{atom}")
    removed = list(_peel_hydrogens(residue_type, present, n_leaving) or ())
    if heavy := set(heavy_leaving):
        heavy.intersection_update(a.name for a in residue_type.atoms)
    for name in sorted(heavy):
        removed.extend((name, *bonded(name)))
    return tuple(dict.fromkeys(removed))


def _noncollinear(xyz, center, a, b):
    return np.linalg.norm(np.cross(xyz[a] - xyz[center], xyz[b] - xyz[center])) > 1e-6


def _frame_angles(pt, p_xyz, gp_xyz, ggp_xyz):
    return (
        -_signed_dihedral_angle(pt, p_xyz, gp_xyz, ggp_xyz),
        float(np.pi - _vertex_angle(pt, p_xyz, gp_xyz)),
    )


def _open_valence_frame(residue_type, atom, chemdb, distance, geometry=None):
    """Build a connection frame from prepared geometry when no hydrogen leaves."""
    el = _element_for_atom(residue_type, chemdb)
    adj = _bond_adjacency(residue_type.bonds, as_set=True)
    nbs = sorted(adj.get(atom, ()), key=lambda n: (el[n] == "H", n))
    if len(nbs) == 1 and geometry is not None:
        parent, target_angle, target_length = geometry
        gp, xyz = nbs[0], full_ideal_coords(residue_type)
        refs = sorted(n for n in adj.get(gp, ()) if n != atom and el[n] != "H")
        ggp = next((n for n in refs if _noncollinear(xyz, gp, atom, n)), None)
        if gp == parent and ggp is not None:
            d = float(target_length if distance is None else distance)
            return Icoor(
                _connection_name(atom), 0.0, np.pi - target_angle, d, atom, gp, ggp
            )
    if len(nbs) not in (2, 3):
        raise ValueError(
            f"No unambiguous open attachment frame at {residue_type.name}.{atom}"
        )
    xyz = full_ideal_coords(residue_type)
    vecs = np.stack([xyz[n] - xyz[atom] for n in nbs])
    lens = np.linalg.norm(vecs, axis=-1)
    if not np.isfinite(lens).all() or (lens < 1e-8).any():
        raise ValueError(f"Degenerate attachment frame at {residue_type.name}.{atom}")
    unit = vecs / lens[:, None]
    direction = -unit.sum(axis=0)
    norm = np.linalg.norm(direction)
    bad_dir = (
        norm < 1e-6
        or np.linalg.norm(np.cross(unit[0], unit[1])) < 1e-6
        or (len(nbs) == 3 and abs(np.linalg.det(unit)) < 1e-4)
    )
    if bad_dir:
        raise ValueError(
            f"No unoccupied attachment direction at {residue_type.name}.{atom}"
        )
    gp, ggp = nbs[:2]
    phi, theta = _frame_angles(
        xyz[atom] + direction / norm, xyz[atom], xyz[gp], xyz[ggp]
    )
    d = float(lens.mean() if distance is None else distance)
    return Icoor(_connection_name(atom), phi, theta, d, atom, gp, ggp)


def _linkage_torsion(name, frame, atom, chi_name, across_connection=False):
    """A bonded attachment torsion, with a connection-spanning axis if needed."""
    local = (frame.grand_parent, atom)
    if not across_connection:
        local = (frame.great_grand_parent, *local)
    rem = (
        UnresolvedAtom(connection=name, bond_sep_from_conn=i)
        for i in range(4 - len(local))
    )
    tors = Torsion(chi_name, *(UnresolvedAtom(atom=n) for n in local), *rem)
    return tors, ChiSamples(chi_name, LINKAGE_SAMPLES, (), is_proton=False)


def _retained_atom_frames(residue_type, gone, chemdb):
    """Reframe retained atoms whose icoors reference a departing atom."""
    rt, el = residue_type, _element_for_atom(residue_type, chemdb)
    adj, xyz, out = _bond_adjacency(rt.bonds, as_set=True), None, []
    pos = {ic.name: i for i, ic in enumerate(rt.icoors)}
    for idx, ic in enumerate(rt.icoors):
        if (
            idx < 3
            or ic.name in gone
            or ic.parent in gone
            or gone.isdisjoint(_refs(ic))
        ):
            continue
        xyz = full_ideal_coords(rt) if xyz is None else xyz
        p, nbs = ic.parent, adj.get(ic.parent, set()) - gone - {ic.name}
        cands = (
            n
            for n, k in pos.items()
            if k < idx and n not in gone and n != p and el.get(n) not in (None, "H")
        )
        heavy = sorted(
            cands, key=lambda n: (n != ic.grand_parent, n not in nbs, pos[n])
        )
        pair = next(
            (
                (a, b)
                for a in heavy
                for b in heavy
                if a != b and _noncollinear(xyz, p, a, b)
            ),
            None,
        )
        if pair is None:
            continue
        gp, ggp = pair
        dih, ang = _frame_angles(xyz[ic.name], xyz[p], xyz[gp], xyz[ggp])
        d, nm = float(np.linalg.norm(xyz[ic.name] - xyz[p])), f"<{ic.name}>"
        out.append(IcoorVariant(nm, nm, dih, ang, d, f"<{p}>", f"<{gp}>", f"<{ggp}>"))
    return tuple(out)


def _frame_variant(frame, name, reference):
    return IcoorVariant(
        name, None, frame.phi, frame.theta, frame.d, *map(reference, _refs(frame))
    )


def _conjugation_patch(residue_type, atom: str, chemdb, *args, **kwargs):
    return _patch_and_displaced_atoms(residue_type, atom, chemdb, *args, **kwargs)[0]


def _patch_and_displaced_atoms(
    residue_type,
    atom: str,
    chemdb,
    distance=None,
    chi_name=None,
    n_hydrogens=None,
    bond_type="SINGLE",
    heavy_leaving=(),
    open_geometry=None,
):
    """Add an attachment, removing displaced H and declared heavy leaving groups."""
    leaving_all = _displaced_atoms(
        residue_type, atom, chemdb, n_hydrogens, heavy_leaving
    )
    if not leaving_all and n_hydrogens is None:
        return None, leaving_all
    gone = set(leaving_all)
    ic_by_name = {}
    for ic in residue_type.icoors:
        ic_by_name.setdefault(ic.name, ic)
    if leaving_all:
        leaving, frame = leaving_all[-1], ic_by_name.get(leaving_all[-1])
        for cand in reversed(leaving_all):
            if (f := ic_by_name.get(cand)) is not None and gone.isdisjoint(_refs(f)):
                leaving, frame = cand, f
                break
    else:
        leaving = None
        frame = _open_valence_frame(residue_type, atom, chemdb, distance, open_geometry)
    if frame is None:
        return None, leaving_all

    name = _connection_name(atom)
    cur = next(a.atom_type for a in residue_type.atoms if a.name == atom)
    becomes = next(
        (t.conjugated_type for t in chemdb.atom_types if t.name == cur), None
    )
    mod_atoms = (Atom(name=f"<{atom}>", atom_type=becomes),) if becomes else ()
    if leaving is None:
        icoors = (_frame_variant(frame, name, "<{}>".format),)
    else:
        relink = (
            IcoorVariant(f"<{ic.name}>", source=f"<{ic.name}>", great_grand_parent=name)
            for ic in residue_type.icoors
            if ic.name not in gone
            and ic.parent not in gone
            and ic.grand_parent == atom
            and ic.great_grand_parent == leaving
        )
        icoors = (IcoorVariant(name=name, source=f"<{leaving}>", d=distance), *relink)
    retained = _retained_atom_frames(residue_type, gone, chemdb)
    reframed = {ic.name for ic in retained}
    icoors = tuple(ic for ic in icoors if ic.name not in reframed) + retained

    torsions, chi_samples = (), ()
    if chi_name is not None and frame.grand_parent and frame.great_grand_parent:
        graph = networkx.Graph(
            (a, b, {"order": o}) for a, b, o, *_ in residue_type.bonds
        )
        graph.remove_nodes_from(gone)
        el = _element_for_atom(residue_type, chemdb)
        if nbs := sorted(n for n in graph[atom] if el[n] != "H"):
            b = frame.grand_parent if frame.grand_parent in nbs else nbs[0]
            refs = sorted(
                (n for n in graph[b] if n != atom), key=lambda n: (el[n] == "H", n)
            )
            bridges = {frozenset(e) for e in networkx.bridges(graph)}
            across = (
                graph[b][atom]["order"] != "SINGLE"
                or frozenset((b, atom)) not in bridges
                or not refs
            )
            a = (
                frame.great_grand_parent
                if frame.great_grand_parent in refs
                else (refs[0] if refs else b)
            )
            if not across or bond_type == "SINGLE":
                tf = attr.evolve(frame, grand_parent=b, great_grand_parent=a)
                t, s = _linkage_torsion(
                    name, tf, atom, chi_name, across_connection=across
                )
                torsions, chi_samples = (t,), (s,)

    patch = VariantType(
        f"{CONNECTION_PREFIX}{residue_type.base_name}_{atom}",
        name,
        "",
        tuple(f"<{n}>" for n in leaving_all),
        (),
        (),
        mod_atoms,
        (Connection(name=name, atom=f"<{atom}>", type=bond_type),),
        (),
        icoors,
        torsions,
        chi_samples,
        VariantScope(base_names=(residue_type.base_name,)),
    )
    return patch, leaving_all


def _conjugation_patches(prep, atoms, chemdb, lengths, site_data):
    """One patch per attachment site, using the supplied bonded hydrogen count."""
    rt, base_q = prep.residue_type, prep.partial_charges or {}
    taken, patches, charges = {t.name for t in rt.torsions}, [], {}
    for atom in sorted(atoms):
        d, chi = lengths.get((rt.name, atom)), _reserve_chi_name(taken)
        patch, displaced = _patch_and_displaced_atoms(
            rt, atom, chemdb, d, chi, **site_data(rt.io_equiv_class, atom)
        )
        if patch is not None:
            patches.append(patch)
        if delta := _attachment_charge(atom, displaced, base_q):
            charges[f"{rt.name}:{_connection_name(atom)}"] = delta
    return tuple(patches), charges


def _combined_terminal_conjugation_patch(
    residue_type, terminal_type, conjugation, chemdb
):
    """Compose a terminal form and N attachment as one base-relative patch."""
    from tmol_core.chemical.patching import RestypeGraphBuilder, _do_patch

    rt, ev = residue_type, attr.evolve
    builder = RestypeGraphBuilder(_atom_type_elements(chemdb))
    targets, _ = _do_patch(
        terminal_type,
        ev(conjugation, modify_atoms=()),
        builder.from_raw_res(terminal_type),
        None,
        [],
    )
    if len(targets) != 1:
        return None
    tgt = targets[0]
    oa, na = {a.name: a for a in rt.atoms}, {a.name: a for a in tgt.atoms}
    oc, nc = {c.name for c in rt.connections}, {c.name for c in tgt.connections}
    ret = oa.keys() & na.keys()
    if {b for b in rt.bonds if set(b[:2]) <= ret} != {
        b for b in tgt.bonds if set(b[:2]) <= ret
    }:
        raise ValueError(f"Terminal conjugation changes retained bonds in {rt.name}")
    added, old_refs = na.keys() - oa.keys(), oa.keys() | oc

    def ref(n):
        return f"<{n}>" if n in old_refs else n

    oic, disp = {ic.name: ic for ic in rt.icoors}, conjugation.display_name
    rem = tuple(ref(n) for n in (*sorted(oa.keys() - na.keys()), *sorted(oc - nc)))
    add_at = tuple(a for a in tgt.atoms if a.name in added)
    add_al = tuple(
        al for al in tgt.atom_aliases if al.name in added and al not in rt.atom_aliases
    )
    mod_at = tuple(
        ev(a, name=ref(a.name)) for a in tgt.atoms if a.name in ret and a != oa[a.name]
    )
    add_co = tuple(ev(c, atom=ref(c.atom)) for c in tgt.connections if c.name not in oc)
    add_bo = tuple(
        (ref(a), ref(b), *rest) for a, b, *rest in tgt.bonds if a in added or b in added
    )
    icoors = tuple(
        _frame_variant(ic, ref(ic.name), ref)
        for ic in tgt.icoors
        if ic != oic.get(ic.name)
    )
    tors = tuple(t for t in tgt.torsions if t not in rt.torsions)
    chis = tuple(s for s in tgt.chi_samples if s not in rt.chi_samples)
    return VariantType(
        f"{CONNECTION_PREFIX}terminal_{rt.base_name}_{disp}",
        f"{disp}:nterm",
        "",
        rem,
        add_at,
        add_al,
        mod_at,
        add_co,
        add_bo,
        icoors,
        tors,
        chis,
        VariantScope(base_names=(rt.base_name,)),
    )


def _attachment_charge(atom, leaving, base_charges):
    """Transfer departing atoms' charges to the attachment without rounding."""
    if not leaving or any(n not in base_charges for n in (atom, *leaving)):
        return {}
    return {atom: base_charges[atom] + sum(base_charges[n] for n in leaving)}


def _charges_for_database_residue(param_db, res_name):
    """The unpatched partial charges of a residue already in the database."""
    return {
        e.atom: e.charge
        for e in param_db.scoring.elec.atom_charge_parameters
        if e.res == res_name
    }
