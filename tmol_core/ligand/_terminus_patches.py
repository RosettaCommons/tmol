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
_PLANAR_HYBS = (
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP,
)


def _terminus_templates(chemdb, profile):
    base, grouped = profile.terminus_template_backbone, {}
    for variant in chemdb.variants:
        scope = variant.applies_to
        if (
            scope.backbone_types is None
            or base not in scope.backbone_types
            or scope.base_names is not None
        ):
            continue
        removed = " ".join(map(str, variant.remove_atoms))
        conn = (
            profile.down
            if "{down}" in removed
            else profile.up if "{up}" in removed else None
        )
        if conn is not None:
            grouped.setdefault((variant.display_name, conn), []).append(variant)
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
    added_names = {a.name for a in add_atoms}
    omitted = {a.name for a in template.add_atoms} - added_names
    site_type = chemistry["site_type"]
    modify_atoms = list(
        {
            a.name: attr.evolve(a, atom_type=site_type) for a in template.modify_atoms
        }.values()
    )
    if (
        not modify_atoms
        and _residue_types(residue_type).get(site) != site_type
        and (ph := _connection_placeholder(template, add_atoms)) is not None
    ):
        modify_atoms = [Atom(name=ph, atom_type=site_type)]
    renumbered = {
        t.name: _reserve_chi_name(chi_taken)
        for t in template.add_torsions
        if t.name.startswith("chi")
    }
    planar_theta = (
        math.radians(180.0 - _PLANAR_ANGLE) if chemistry["site_is_planar"] else None
    )

    def rn(x):
        return (
            renames.get(x, x)
            if isinstance(x, str) and not x.startswith(_PLACEHOLDER)
            else x
        )

    return attr.evolve(
        template,
        name=f"{residue_type.name}_{template.name}",
        add_torsions=tuple(
            attr.evolve(t, name=renumbered.get(t.name, t.name))
            for t in template.add_torsions
        ),
        add_chi_samples=tuple(
            attr.evolve(c, chi_dihedral=renumbered.get(c.chi_dihedral, c.chi_dihedral))
            for c in template.add_chi_samples
        ),
        add_atoms=tuple(attr.evolve(a, name=rn(a.name)) for a in add_atoms),
        add_atom_aliases=tuple(
            attr.evolve(a, name=rn(a.name))
            for a in template.add_atom_aliases
            if a.name in added_names
        ),
        modify_atoms=tuple(modify_atoms),
        add_bonds=tuple(
            tuple(rn(x) for x in bond)
            for bond in template.add_bonds
            if all(
                not isinstance(x, str) or x.startswith(_PLACEHOLDER) or x not in omitted
                for x in bond[:2]
            )
        ),
        icoors=tuple(
            attr.evolve(
                ic,
                name=rn(ic.name),
                parent=rn(ic.parent),
                grand_parent=rn(ic.grand_parent),
                great_grand_parent=rn(ic.great_grand_parent),
                theta=ic.theta if planar_theta is None else planar_theta,
            )
            for ic in template.icoors
            if ic.name.startswith(_PLACEHOLDER) or ic.name in added_names
        ),
        applies_to=VariantScope(base_names=(residue_type.name,)),
    )


def _terminal_chemistry(  # noqa: C901
    atom_array,
    residue_type,
    profile,
    template,
    connection,
    ph,
    *,
    element_of,
    binding,
):
    """Compute protonation, atom types, and MMFF94 charges of the terminal form."""
    partner = profile.down_partner if connection == profile.down else profile.up_partner
    if partner is None:
        return None
    by_parent: dict = {partner: []}
    for cap in profile.caps:
        by_parent.setdefault(cap.bond_to, []).append(cap.name)
        by_parent.setdefault(cap.name, [])
    dropped = _component(by_parent, partner)
    kept = [cap for cap in profile.caps if cap.name not in dropped]
    added_non_h = set(_added_elements(template, element_of)) - {"H"}
    added_heavy = added_non_h - {""}
    if added_non_h:
        if len(added_non_h) != 1:
            return None
        stub = next(cap for cap in profile.caps if cap.name == partner)
        kept.append(
            attr.evolve(stub, element=next(iter(added_non_h)), bond_order="SINGLE")
        )
    capped, _ = _polymer_profile._cap_residue(
        atom_array, attr.evolve(profile, caps=tuple(kept))
    )
    site_name = connection[1]
    if binding is not None:
        types, keep = _residue_types(residue_type), added_heavy | {"", "H"}
        removed = {binding.get(str(a)) for a in template.remove_atoms}
        if stripped := {
            n
            for n in removed & types.keys()
            if element_of.get(types[n], "") not in keep
        }:
            capped = capped[[str(n) not in stripped for n in capped.atom_name]]
        if (
            ph_name := _connection_placeholder(template, template.add_atoms)
        ) is not None:
            site_name = binding.get(str(ph_name), site_name)

    names = [str(n) for n in capped.atom_name]
    if site_name not in names:
        return None
    smiles = _structure_to_smiles.ligand_smiles_from_atom_array(
        capped, with_atom_map=True
    )
    if (
        mol := Chem.MolFromSmiles(_detect._dimorphite_protonate_smiles(smiles, ph=ph))
    ) is None:
        return None
    mol = Chem.AddHs(mol)
    _atom_typing._sanitize_tolerant(mol)
    # Compute charges before typing, which may rewrite bond orders in place.
    if (charges := mmff94_charges(mol)) is None:
        return None
    by_index = {t.index: t for t in _atom_typing._assign_tmol_atom_types(mol)}
    target_map = names.index(site_name) + 1
    if (
        site := next(
            (a for a in mol.GetAtoms() if a.GetAtomMapNum() == target_map), None
        )
    ) is None:
        return None
    hydrogens = [n for n in site.GetNeighbors() if n.GetAtomicNum() == 1]
    first_h = hydrogens[0].GetIdx() if hydrogens else None
    heavy_charge, hydrogen_charge = {}, {}
    for atom in mol.GetAtoms():
        is_h = atom.GetAtomicNum() == 1
        parent = (
            next((n for n in atom.GetNeighbors() if n.GetAtomicNum() != 1), None)
            if is_h
            else atom
        )
        if parent is not None and 0 <= (src := parent.GetAtomMapNum() - 1) < len(names):
            if is_h:
                hydrogen_charge.setdefault(names[src], []).append(
                    charges[atom.GetIdx()]
                )
            else:
                heavy_charge[names[src]] = charges[atom.GetIdx()]
    source_names = list(atom_array.atom_name)
    displaced = {
        str(atom_array.atom_name[i]): str(atom_array.element[i])
        for i in atom_array.bonds.get_bonds(source_names.index(site_name))[0]
        if atom_array.element[i] != "H" and atom_array.atom_name[i] not in names
    }
    base_names, heavy = {a.name for a in residue_type.atoms}, []
    for nbr in site.GetNeighbors():
        if nbr.GetAtomicNum() == 1 or (typed := by_index.get(nbr.GetIdx())) is None:
            continue
        source, element = nbr.GetAtomMapNum() - 1, nbr.GetSymbol()
        name = names[source] if 0 <= source < len(names) else None
        input_name = name if name in source_names else None
        if (
            input_name is None
            and len(cands := [n for n, e in displaced.items() if e == element]) == 1
        ):
            input_name = cands[0]
            del displaced[input_name]
        heavy.append(
            {
                "name": name,
                "input_name": input_name,
                "in_base": name in base_names,
                "element": element,
                "atom_type": typed.atom_type,
                "charge": charges[nbr.GetIdx()],
            }
        )
    return {
        "measured": True,
        "element_of": element_of,
        "mainchain": frozenset(profile.mainchain_atoms or ()),
        "added_elements": added_heavy,
        "n_hydrogens": len(hydrogens),
        "hydrogen_type": by_index[first_h].atom_type if hydrogens else None,
        "hydrogen_charge": charges[first_h] if hydrogens else 0.0,
        "site_type": by_index[site.GetIdx()].atom_type,
        "site_charge": charges[site.GetIdx()],
        "site_is_planar": site.GetHybridization() in _PLANAR_HYBS,
        "heavy": heavy,
        "heavy_charge": heavy_charge,
        "hydrogen_charge_by_parent": hydrogen_charge,
    }


def _fallback_chemistry(residue_type, base_charges, template, site, element_of):
    """Describe a terminal group from the residue's own atoms when capping fails."""
    types, added = _residue_types(residue_type), _added_elements(template, element_of)
    added_elements = set(added) - {"", "H"}
    neighbours = _bond_adjacency(residue_type.bonds).get(site, ())
    elements = {n: element_of.get(t, "") for n, t in types.items()}
    heavy_src = next((n for n in neighbours if elements.get(n) in added_elements), None)
    h_src = next((n for n in neighbours if elements.get(n) == "H"), None) or next(
        (n for n, e in elements.items() if e == "H"), None
    )
    if (heavy_src if added_elements else h_src) is None:
        return None
    return {
        "measured": False,
        "element_of": element_of,
        "added_elements": added_elements,
        "n_hydrogens": added.count("H"),
        "hydrogen_type": types.get(h_src),
        "hydrogen_charge": base_charges.get(h_src, 0.0),
        "site_type": types.get(site),
        "site_charge": base_charges.get(site, 0.0),
        "site_is_planar": False,
        "heavy": [
            {
                "name": None,
                "in_base": False,
                "element": elements[heavy_src],
                "atom_type": types[heavy_src],
                "charge": base_charges.get(heavy_src, 0.0),
            }
            for _ in range(sum(e in added_elements for e in added))
        ],
    }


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
    for (display_name, connection), candidates in _terminus_templates(
        chemdb, profile
    ).items():
        site = connection[1]
        if len(candidates) == 1:
            template = candidates[0]
        else:
            hs = {a.name for a in residue_type.atoms if a.atom_type.startswith("H")}
            prot = any(
                site in b[:2] and not hs.isdisjoint(b[:2]) for b in residue_type.bonds
            )
            template = next(
                (
                    c
                    for c in candidates
                    if any(r.strip("<>").startswith("H") for r in c.remove_atoms)
                    == prot
                ),
                candidates[0],
            )
        pattern = read_smiles(
            template.pattern, explicit_hydrogen=True, do_fill_valence=False
        )
        if graph is None:
            graph = _compile_nx_resgraph(
                RestypeGraphBuilder(
                    {a.atom_type: "" for a in residue_type.atoms} | element_of
                ).from_raw_res(residue_type)
            )
        maps = _pattern_namemaps(template, graph, pattern, residue_type)
        binding = maps[0] if len(maps) == 1 else None
        chemistry = None
        if atom_array is not None:
            try:
                chemistry = _terminal_chemistry(
                    atom_array,
                    residue_type,
                    profile,
                    template,
                    connection,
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
        if chemistry is None:
            chemistry = _fallback_chemistry(
                residue_type, base_charges or {}, template, site, element_of
            )
            if chemistry is None:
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

        add_atoms = _terminal_add_atoms(template, chemistry)
        removed = {(binding or {}).get(str(a)) for a in template.remove_atoms}
        taken = (base_names - removed) | added_names
        heavy = [a for a in add_atoms if not a.atom_type.startswith("H")]
        heavy_names = (
            {
                a.name: e.get("input_name")
                for a, e in zip(heavy, _terminal_group_heavy(chemistry, heavy))
            }
            if heavy
            else {}
        )
        reserved, renames = set(heavy_names.values()) - {None}, {}
        for atom in add_atoms:
            source = heavy_names.get(atom.name)
            if source is not None and source not in taken:
                free = source
            else:
                free = (
                    atom.name
                    if atom.name not in taken and atom.name not in reserved
                    else next(
                        (
                            c
                            for s in range(1, 10)
                            if (c := f"{atom.name}{s}") not in taken
                            and c not in reserved
                        ),
                        None,
                    )
                )
                if free is None:
                    raise ValueError(f"no free name for {atom.name}")
            taken.add(free)
            added_names.add(free)
            if free != atom.name:
                renames[atom.name] = free
        generated.append(
            (
                _rename_patch(
                    template,
                    residue_type,
                    renames,
                    add_atoms,
                    chemistry,
                    site,
                    chi_taken,
                ),
                template,
                chemistry,
            )
        )
    return generated


def _terminal_group_heavy(chemistry, atoms):
    """Include replaced atoms such as the C-terminal carbonyl oxygen."""
    mainchain = chemistry.get("mainchain", ())
    heavy = sorted(
        (e for e in chemistry["heavy"] if e["element"] in chemistry["added_elements"]),
        key=lambda e: (e["in_base"], e["name"] in mainchain, e["name"] or ""),
    )
    names = [a.name for a in atoms if not a.atom_type.startswith("H")]
    if len(heavy) <= 1 or len(heavy) < len(names):
        return heavy
    n_slots, matched = len(heavy), {}
    for i, name in enumerate(names):
        if (
            entry := next((e for e in heavy if e.get("input_name") == name), None)
        ) is not None:
            matched[i] = entry
            heavy.remove(entry)
    remaining = iter(heavy)
    return [matched[i] if i in matched else next(remaining) for i in range(n_slots)]


def _terminal_add_atoms(template, chemistry):
    spare = iter(_terminal_group_heavy(chemistry, template.add_atoms))
    out, hydrogens = [], []
    for atom in template.add_atoms:
        if atom.atom_type.startswith("H"):
            hydrogens.append(atom)
        else:
            rep = next(spare, None)
            out.append(
                attr.evolve(atom, atom_type=rep["atom_type"] if rep else atom.atom_type)
            )
    return out + [
        attr.evolve(atom, atom_type=chemistry["hydrogen_type"] or atom.atom_type)
        for atom in hydrogens[: chemistry["n_hydrogens"]]
    ]


def _patches_with_charges(patched_chemdb, residue_type, generated):
    """Keep only terminal patches with mapped charges, sharing the variant index."""
    by_name = {r.name: r for r in patched_chemdb.residues}
    entries, candidates = {}, []
    for patch, _template, chemistry in generated:
        variant_name = f"{residue_type.name}:{patch.display_name}"
        candidates.append((variant_name, patch))
        variant = by_name.get(variant_name)
        delta, nbrs = None, None
        if variant is not None and chemistry is not None:
            spare = _terminal_group_heavy(chemistry, patch.add_atoms)
            hydrogens = {
                a.name
                for a in patch.add_atoms
                if a.atom_type == chemistry["hydrogen_type"]
            }
            heavy_names = [a.name for a in patch.add_atoms if a.name not in hydrogens]
            if spare and len(spare) < len(heavy_names):
                spare.extend([spare[-1]] * (len(heavy_names) - len(spare)))
            added_heavy = {n: e["charge"] for n, e in zip(heavy_names, spare)}
            if not chemistry["measured"]:
                present = {a.name for a in variant.atoms}
                delta = {
                    **{
                        n: chemistry["hydrogen_charge"]
                        for n in hydrogens
                        if n in present
                    },
                    **{n: q for n, q in added_heavy.items() if n in present},
                }
            else:
                heavy_charge = {**chemistry["heavy_charge"], **added_heavy}
                by_parent, el_of = (
                    chemistry["hydrogen_charge_by_parent"],
                    chemistry["element_of"],
                )
                delta, taken, nbrs = {}, {}, _bond_adjacency(variant.bonds)
                for atom in variant.atoms:
                    if atom.name in heavy_charge:
                        delta[atom.name] = heavy_charge[atom.name]
                    elif el_of.get(atom.atom_type, atom.atom_type[:1]) == "H":
                        for parent in nbrs.get(atom.name, ()):
                            if source := by_parent.get(parent):
                                if (idx := taken.get(parent, 0)) < len(source):
                                    delta[atom.name], taken[parent] = (
                                        source[idx],
                                        idx + 1,
                                    )
                                break
        if delta:
            if not all(atom.name in delta for atom in patch.add_atoms):
                types, el_of = _residue_types(variant), chemistry["element_of"]
                nbrs = _bond_adjacency(variant.bonds) if nbrs is None else nbrs
                for atom in patch.add_atoms:
                    if atom.name not in types or atom.name in delta:
                        continue
                    if el_of.get(types[atom.name], "") == "H":
                        delta[atom.name] = chemistry["hydrogen_charge"]
                    else:
                        parent = next(
                            (n for n in nbrs.get(atom.name, ()) if n in delta), None
                        )
                        delta[atom.name] = (
                            delta[parent] if parent else chemistry["site_charge"]
                        )
            entries[variant_name] = delta
    # Two templates may target the same variant. Finish mapping before filtering.
    kept = []
    for name, patch in candidates:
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
