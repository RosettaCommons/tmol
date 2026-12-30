"""Terminus patches generated for one nonstandard polymer residue.

Adapt alpha-backbone templates to the residue's available names and terminal
chemistry. For example, a gamma-linked acid keeps its alpha carbonyl O, and
an aromatic amine may remain neutral. Dimorphite, ligand typing and MMFF94
provide protonation, atom types and charges without a conformer.
"""

import logging
import math

import attr
from rdkit import Chem

from tmol_core.chemical import Atom, VariantScope
from tmol_core.chemical.patching import (
    RestypeGraphBuilder,
    _compile_nx_resgraph,
    _pattern_namemaps,
)
from tmol_core.extern.pysmiles import read_smiles
from tmol_core.ligand import (
    _atom_typing,
    _detect,
    _polymer_profile,
    _structure_to_smiles,
)
from tmol_core.ligand._graph_utils import (
    _atom_type_elements,
    _bond_adjacency,
    _component,
    _reserve_chi_name,
    _residue_types,
)
from tmol_core.ligand._rdkit_backend import mmff94_charges

logger = logging.getLogger(__name__)

_PLACEHOLDER = "<"
_PLANAR_ANGLE = 120.0
_PLANAR_HYBS = (Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP)
_ICOOR_REFS = ("name", "parent", "grand_parent", "great_grand_parent")


def _terminus_templates(chemdb, profile):
    base, grouped = profile.terminus_template_backbone, {}
    for v in chemdb.variants:
        sc = v.applies_to
        if (
            sc.backbone_types is None
            or base not in sc.backbone_types
            or sc.base_names is not None
        ):
            continue
        rem = " ".join(map(str, v.remove_atoms))
        conn = (
            profile.down if "{down}" in rem else (profile.up if "{up}" in rem else None)
        )
        if conn is not None:
            grouped.setdefault((v.display_name, conn), []).append(v)
    return grouped


def _added_elements(template, element_of):
    return [element_of.get(a.atom_type, "") for a in template.add_atoms]


def _connection_placeholder(template, add_atoms):
    added = {a.name for a in add_atoms}
    return next(
        (
            ic.parent
            for ic in template.icoors
            if ic.name in added and str(ic.parent).startswith(_PLACEHOLDER)
        ),
        None,
    )


def _rename_patch(
    template, residue_type, renames, add_atoms, chemistry, site, chi_taken
):
    ev, rt, tpl = attr.evolve, residue_type, template
    added = {a.name for a in add_atoms}
    omitted = {
        a.name for a in tpl.add_atoms if not a.name.startswith(_PLACEHOLDER)
    } - added
    st = chemistry["site_type"]
    mod = tuple({a.name: ev(a, atom_type=st) for a in tpl.modify_atoms}.values())
    if not mod and _residue_types(rt).get(site) != st:
        if (ph := _connection_placeholder(tpl, add_atoms)) is not None:
            mod = (Atom(name=ph, atom_type=st),)
    renum = {
        t.name: _reserve_chi_name(chi_taken)
        for t in tpl.add_torsions
        if t.name.startswith("chi")
    }
    theta = math.radians(180.0 - _PLANAR_ANGLE) if chemistry["site_is_planar"] else None

    def rn(x):
        return (
            renames.get(x, x)
            if isinstance(x, str) and not x.startswith(_PLACEHOLDER)
            else x
        )

    def rn_ic(ic):
        kw = {f: rn(getattr(ic, f)) for f in _ICOOR_REFS}
        return ev(ic, **kw, theta=ic.theta if theta is None else theta)

    return ev(
        tpl,
        name=f"{rt.name}_{tpl.name}",
        add_torsions=tuple(
            ev(t, name=renum.get(t.name, t.name)) for t in tpl.add_torsions
        ),
        add_chi_samples=tuple(
            ev(c, chi_dihedral=renum.get(c.chi_dihedral, c.chi_dihedral))
            for c in tpl.add_chi_samples
        ),
        add_atoms=tuple(ev(a, name=rn(a.name)) for a in add_atoms),
        add_atom_aliases=tuple(
            ev(a, name=rn(a.name)) for a in tpl.add_atom_aliases if a.name in added
        ),
        modify_atoms=mod,
        add_bonds=tuple(
            tuple(rn(x) for x in b) for b in tpl.add_bonds if omitted.isdisjoint(b[:2])
        ),
        icoors=tuple(
            rn_ic(ic)
            for ic in tpl.icoors
            if ic.name.startswith(_PLACEHOLDER) or ic.name in added
        ),
        applies_to=VariantScope(base_names=(rt.name,)),
    )


def _terminal_chemistry(  # noqa: C901
    atom_array, residue_type, profile, template, connection, ph, *, element_of, binding
):
    """Compute protonation, atom types, and MMFF94 charges of the terminal form."""
    partner = profile.down_partner if connection == profile.down else profile.up_partner
    if partner is None:
        return None
    by_parent = {partner: []}
    for cap in profile.caps:
        by_parent.setdefault(cap.bond_to, []).append(cap.name)
        by_parent.setdefault(cap.name, [])
    dropped = _component(by_parent, partner)
    kept = [c for c in profile.caps if c.name not in dropped]
    added_non_h = set(_added_elements(template, element_of)) - {"H"}
    added_heavy = added_non_h - {""}
    if added_non_h:
        if len(added_non_h) != 1:
            return None
        stub = next(c for c in profile.caps if c.name == partner)
        kept.append(
            attr.evolve(stub, element=next(iter(added_non_h)), bond_order="SINGLE")
        )
    capped, _ = _polymer_profile._cap_residue(
        atom_array, attr.evolve(profile, caps=tuple(kept))
    )
    site_name = connection[1]
    if binding is not None:
        types, keep = _residue_types(residue_type), added_heavy | {"", "H"}
        rem = {binding.get(str(a)) for a in template.remove_atoms}
        if stripped := {
            n for n in rem & types.keys() if element_of.get(types[n], "") not in keep
        }:
            capped = capped[[str(n) not in stripped for n in capped.atom_name]]
        if (
            ph_name := _connection_placeholder(template, template.add_atoms)
        ) is not None:
            site_name = binding.get(str(ph_name), site_name)

    names = [str(n) for n in capped.atom_name]
    if site_name not in names:
        return None
    smi = _structure_to_smiles.ligand_smiles_from_atom_array(capped, with_atom_map=True)
    if (
        mol := Chem.MolFromSmiles(_detect._dimorphite_protonate_smiles(smi, ph=ph))
    ) is None:
        return None
    mol = Chem.AddHs(mol)
    _atom_typing._sanitize_tolerant(mol)
    # Compute charges before typing, which may rewrite bond orders in place.
    if (charges := mmff94_charges(mol)) is None:
        return None
    by_idx = {t.index: t for t in _atom_typing._assign_tmol_atom_types(mol)}
    target_map = names.index(site_name) + 1
    site = next((a for a in mol.GetAtoms() if a.GetAtomMapNum() == target_map), None)
    if site is None:
        return None
    hs = [n for n in site.GetNeighbors() if n.GetAtomicNum() == 1]
    first_h = hs[0].GetIdx() if hs else None
    heavy_q, h_q = {}, {}
    for atom in mol.GetAtoms():
        is_h = atom.GetAtomicNum() == 1
        p = (
            next((n for n in atom.GetNeighbors() if n.GetAtomicNum() != 1), None)
            if is_h
            else atom
        )
        if p is not None and 0 <= (src := p.GetAtomMapNum() - 1) < len(names):
            if is_h:
                h_q.setdefault(names[src], []).append(charges[atom.GetIdx()])
            else:
                heavy_q[names[src]] = charges[atom.GetIdx()]
    src_names = list(atom_array.atom_name)
    displaced = {
        str(atom_array.atom_name[i]): str(atom_array.element[i])
        for i in atom_array.bonds.get_bonds(src_names.index(site_name))[0]
        if atom_array.element[i] != "H" and atom_array.atom_name[i] not in names
    }
    base_names, heavy = {a.name for a in residue_type.atoms}, []
    for nbr in site.GetNeighbors():
        if nbr.GetAtomicNum() == 1 or (typed := by_idx.get(nbr.GetIdx())) is None:
            continue
        src, el = nbr.GetAtomMapNum() - 1, nbr.GetSymbol()
        name = names[src] if 0 <= src < len(names) else None
        in_name = name if name in src_names else None
        if (
            in_name is None
            and len(cands := [n for n, e in displaced.items() if e == el]) == 1
        ):
            in_name = cands[0]
            del displaced[in_name]
        heavy.append(
            dict(
                name=name,
                input_name=in_name,
                in_base=name in base_names,
                element=el,
                atom_type=typed.atom_type,
                charge=charges[nbr.GetIdx()],
            )
        )
    return dict(
        measured=True,
        element_of=element_of,
        mainchain=frozenset(profile.mainchain_atoms or ()),
        added_elements=added_heavy,
        n_hydrogens=len(hs),
        hydrogen_type=by_idx[first_h].atom_type if hs else None,
        hydrogen_charge=charges[first_h] if hs else 0.0,
        site_type=by_idx[site.GetIdx()].atom_type,
        site_charge=charges[site.GetIdx()],
        site_is_planar=site.GetHybridization() in _PLANAR_HYBS,
        heavy=heavy,
        heavy_charge=heavy_q,
        hydrogen_charge_by_parent=h_q,
    )


def _fallback_chemistry(residue_type, base_charges, template, site, element_of):
    """Describe a terminal group from the residue's own atoms when capping fails."""
    types, added = _residue_types(residue_type), _added_elements(template, element_of)
    added_el = set(added) - {"", "H"}
    nbrs = _bond_adjacency(residue_type.bonds).get(site, ())
    els = {n: element_of.get(t, "") for n, t in types.items()}
    heavy_src = next((n for n in nbrs if els.get(n) in added_el), None)
    h_src = next((n for n in nbrs if els.get(n) == "H"), None) or next(
        (n for n, e in els.items() if e == "H"), None
    )
    if (heavy_src if added_el else h_src) is None:
        return None
    entry = (
        None
        if heavy_src is None
        else dict(
            name=None,
            in_base=False,
            element=els[heavy_src],
            atom_type=types[heavy_src],
            charge=base_charges.get(heavy_src, 0.0),
        )
    )
    return dict(
        measured=False,
        element_of=element_of,
        added_elements=added_el,
        n_hydrogens=added.count("H"),
        hydrogen_type=types.get(h_src),
        hydrogen_charge=base_charges.get(h_src, 0.0),
        site_type=types.get(site),
        site_charge=base_charges.get(site, 0.0),
        site_is_planar=False,
        heavy=[dict(entry) for _ in range(sum(e in added_el for e in added))],
    )


def _select_template(candidates, residue_type, site):
    if len(candidates) == 1:
        return candidates[0]
    hs = {a.name for a in residue_type.atoms if a.atom_type.startswith("H")}
    prot = any(site in b[:2] and not hs.isdisjoint(b[:2]) for b in residue_type.bonds)
    return next(
        (
            c
            for c in candidates
            if any(r.strip("<>").startswith("H") for r in c.remove_atoms) == prot
        ),
        candidates[0],
    )


def _terminus_patches(
    chemdb, residue_type, profile, atom_array=None, ph=7.4, base_charges=None
):
    """Build per-end terminus patches and chemistry records for one polymer residue."""
    if profile.down is None or profile.up is None:
        return []
    element_of = _atom_type_elements(chemdb)
    base_names = {a.name for a in residue_type.atoms}
    added_names, generated, graph = set(), [], None
    chi_taken = {t.name for t in residue_type.torsions}
    for (display_name, conn), cands in _terminus_templates(chemdb, profile).items():
        site = conn[1]
        tpl = _select_template(cands, residue_type, site)
        pat = read_smiles(tpl.pattern, explicit_hydrogen=True, do_fill_valence=False)
        if graph is None:
            el_map = {a.atom_type: "" for a in residue_type.atoms} | element_of
            graph = _compile_nx_resgraph(
                RestypeGraphBuilder(el_map).from_raw_res(residue_type)
            )
        maps = _pattern_namemaps(tpl, graph, pat, residue_type)
        binding = maps[0] if len(maps) == 1 else None
        chem = None
        if atom_array is not None:
            try:
                chem = _terminal_chemistry(
                    atom_array,
                    residue_type,
                    profile,
                    tpl,
                    conn,
                    ph,
                    element_of=element_of,
                    binding=binding,
                )
            except Exception as err:  # noqa: BLE001 - reported, and no patch
                logger.warning(
                    "%s %s patch: building the terminal molecule failed (%s). "
                    "Dimorphite, the atom typer and the charge model never saw "
                    "it; falling back to the residue's own atoms.",
                    residue_type.name,
                    display_name,
                    err,
                )
        if chem is None:
            chem = _fallback_chemistry(
                residue_type, base_charges or {}, tpl, site, element_of
            )
            if chem is None:
                logger.warning(
                    "%s %s patch: fallback failed. The residue has no atom of "
                    "the kind this terminus adds to model one on, so it cannot "
                    "sit at that end.",
                    residue_type.name,
                    display_name,
                )
                continue
            logger.warning(
                "%s %s patch: built from the residue, not from its terminal "
                "form. Types and charges come from the residue's own atoms of "
                "the same kind; the proton count is the database patch's and "
                "assumes an alpha backbone, which may not be this residue's.",
                residue_type.name,
                display_name,
            )

        add_atoms = _terminal_add_atoms(tpl, chem)
        removed = {(binding or {}).get(str(a)) for a in tpl.remove_atoms}
        taken = (base_names - removed) | added_names
        heavy = [a for a in add_atoms if not a.atom_type.startswith("H")]
        h_names = (
            {
                a.name: e.get("input_name")
                for a, e in zip(heavy, _terminal_group_heavy(chem, heavy))
            }
            if heavy
            else {}
        )
        reserved, renames = set(h_names.values()) - {None}, {}
        for atom in add_atoms:
            src = h_names.get(atom.name)
            if src is not None and src not in taken:
                free = src
            else:
                opts = (atom.name, *(f"{atom.name}{s}" for s in range(1, 10)))
                free = next(
                    (c for c in opts if c not in taken and c not in reserved), None
                )
                if free is None:
                    raise ValueError(f"no free name for {atom.name}")
            taken.add(free)
            added_names.add(free)
            if free != atom.name:
                renames[atom.name] = free
        patch = _rename_patch(
            tpl, residue_type, renames, add_atoms, chem, site, chi_taken
        )
        generated.append((patch, tpl, chem))
    return generated


def _terminal_group_heavy(chemistry, atoms):
    """Include replaced atoms such as the C-terminal carbonyl oxygen."""
    mc = chemistry.get("mainchain", ())
    heavy = sorted(
        (e for e in chemistry["heavy"] if e["element"] in chemistry["added_elements"]),
        key=lambda e: (e["in_base"], e["name"] in mc, e["name"] or ""),
    )
    names = [a.name for a in atoms if not a.atom_type.startswith("H")]
    if len(heavy) <= 1 or len(heavy) < len(names):
        return heavy
    n_slots, matched = len(heavy), {}
    for i, name in enumerate(names):
        entry = next((e for e in heavy if e.get("input_name") == name), None)
        if entry is not None:
            matched[i] = entry
            heavy.remove(entry)
    rem = iter(heavy)
    return [matched[i] if i in matched else next(rem) for i in range(n_slots)]


def _terminal_add_atoms(template, chemistry):
    spare = iter(_terminal_group_heavy(chemistry, template.add_atoms))
    out, hs = [], []
    for atom in template.add_atoms:
        if atom.atom_type.startswith("H"):
            hs.append(atom)
        else:
            rep = next(spare, None)
            out.append(
                attr.evolve(atom, atom_type=rep["atom_type"] if rep else atom.atom_type)
            )
    return out + [
        attr.evolve(atom, atom_type=chemistry["hydrogen_type"] or atom.atom_type)
        for atom in hs[: chemistry["n_hydrogens"]]
    ]


def _patches_with_charges(patched_chemdb, residue_type, generated):
    """Keep only terminal patches with mapped charges, sharing the variant index."""
    by_name = {r.name: r for r in patched_chemdb.residues}
    entries, cands = {}, []
    for patch, _tpl, chem in generated:
        vname = f"{residue_type.name}:{patch.display_name}"
        cands.append((vname, patch))
        var, delta, nbrs = by_name.get(vname), None, None
        if var is not None and chem is not None:
            spare = _terminal_group_heavy(chem, patch.add_atoms)
            hs = {
                a.name for a in patch.add_atoms if a.atom_type == chem["hydrogen_type"]
            }
            h_names = [a.name for a in patch.add_atoms if a.name not in hs]
            if spare and len(spare) < len(h_names):
                spare.extend([spare[-1]] * (len(h_names) - len(spare)))
            added_h = {n: e["charge"] for n, e in zip(h_names, spare)}
            if not chem["measured"]:
                present = {a.name for a in var.atoms}
                delta = {n: chem["hydrogen_charge"] for n in hs if n in present} | {
                    n: q for n, q in added_h.items() if n in present
                }
            else:
                hq = {**chem["heavy_charge"], **added_h}
                by_p, el_of = chem["hydrogen_charge_by_parent"], chem["element_of"]
                delta, taken, nbrs = {}, {}, _bond_adjacency(var.bonds)
                for atom in var.atoms:
                    if atom.name in hq:
                        delta[atom.name] = hq[atom.name]
                    elif el_of.get(atom.atom_type, atom.atom_type[:1]) == "H":
                        for p in nbrs.get(atom.name, ()):
                            if src := by_p.get(p):
                                if (idx := taken.get(p, 0)) < len(src):
                                    delta[atom.name], taken[p] = src[idx], idx + 1
                                break
        if delta:
            if not all(a.name in delta for a in patch.add_atoms):
                types, el_of = _residue_types(var), chem["element_of"]
                nbrs = _bond_adjacency(var.bonds) if nbrs is None else nbrs
                for a in patch.add_atoms:
                    if a.name not in types or a.name in delta:
                        continue
                    if el_of.get(types[a.name], "") == "H":
                        delta[a.name] = chem["hydrogen_charge"]
                    else:
                        p = next((n for n in nbrs.get(a.name, ()) if n in delta), None)
                        delta[a.name] = delta[p] if p else chem["site_charge"]
            entries[vname] = delta
    # Two templates may target the same variant. Finish mapping before filtering.
    kept = []
    for name, patch in cands:
        if name in entries:
            kept.append(patch)
            continue
        reason = (
            "charges could not be mapped onto it. The terminal molecule did "
            "not match the patched residue atom for atom"
            if name in by_name
            else "applying it produced no variant. Its pattern did not match the "
            "residue it was generated for"
        )
        logger.warning(
            "%s %s patch: %s, so the residue cannot sit at that end.",
            residue_type.name,
            patch.display_name,
            reason,
        )
    return tuple(kept), entries
