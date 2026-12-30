"""Harmonic attachment parameters derived from complete capped chemistry.

Ideal targets come from the conformer generator with ordinary ligand Cartesian
stiffness; the alternate MMFF harmonic source is retained for diagnostics.
"""

import json
import math

from atomworks.experimental.protonation.dimorphite import protonate_at_ph, site_rules
from attr import evolve
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from tmol_core.database.cartbonded import AngleGroup, ConnectionCartRes, LengthGroup
from tmol_core.database.content_hash import _content_hash
from tmol_core.ligand._conjugate_model import _iter_capped_conjugate_models
from tmol_core.ligand._conjugation_patches import CONNECTION_PREFIX
from tmol_core.ligand._conformer_generation import _mmff_bonds_angles
from tmol_core.ligand._graph_utils import _atom_type_elements, _bond_adjacency
from tmol_core.ligand._rdkit_mol import _TETRAHEDRAL_TAGS
from tmol_core.ligand._registry import GENERATED_ANGLE_K, GENERATED_LENGTH_K

# RDKit MMFF/Params.h, MDYNE_A_TO_KCAL_MOL: equilibrium bond/angle Hessians.
MMFF_HARMONIC_CONVERSION = 143.9325

_PARAMETER_SOURCES = ("generator-ideals", "mmff94-harmonic")
_IDENTITY_ANNOTATIONS = (
    "res_name",
    "atom_name",
    "element",
    "charge",
    "tmol_aromatic",
    "tmol_source_subtype",
)


def _validate_parameter_source(parameter_source: str) -> None:
    if parameter_source not in _PARAMETER_SOURCES:
        raise ValueError(f"Unknown conjugate parameter source: {parameter_source}")


def _canonical_path(path: tuple) -> tuple:
    return min(path, path[::-1])


def _protonated_model(model, ph):
    mol = Chem.Mol(model.molecule)
    if mol.GetNumAtoms() != len(model.atom_array):
        raise ValueError("Conjugate conversion changed the heavy-atom inventory")
    for idx, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(idx + 1)
    protonated = protonate_at_ph(mol, ph)
    if protonated is None:
        raise ValueError("Conjugate protonation produced no chemical state")
    mol = Chem.AddHs(protonated)
    mapping = {
        a.GetAtomMapNum() - 1: a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() > 1
    }
    if set(mapping) != set(range(len(model.atom_array))):
        raise ValueError("Conjugate protonation changed mapped heavy-atom identity")
    return mol, mapping


def _parameterized_model(model, ph):
    mol, mapping = _protonated_model(model, ph)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if props is None:
        raise ValueError("MMFF94 does not cover this capped conjugate")
    return mol, props, mapping


def _neighbors(restype):
    adj = _bond_adjacency(restype.bonds, [a.name for a in restype.atoms], as_set=True)
    return {name: sorted(adjacent) for name, adjacent in adj.items()}


def _hydrogens(mol, index):
    return sorted(
        n.GetIdx()
        for n in mol.GetAtomWithIdx(index).GetNeighbors()
        if n.GetAtomicNum() == 1
    )


def _residue_mapping(model, mol, heavy_map, locals_, restype, elements, neighbors):
    """Map source heavy atoms and equivalent hydrogens by their bonded parent."""
    aliases = {a.alt_name: a.name for a in restype.atom_aliases}
    present = {a.name for a in restype.atoms}
    result = {}
    for local in locals_:
        name = str(model.atom_array.atom_name[local])
        name = name if name in present else aliases.get(name, name)
        if name in present:
            result[name] = heavy_map[local]
    atom_elements = {a.name: elements[a.atom_type] for a in restype.atoms}
    for name, index in list(result.items()):
        hydrogens = [n for n in neighbors[name] if atom_elements[n] == "H"]
        generated = _hydrogens(mol, index)
        # Terminal variants may differ at distant backbone atoms; skip mismatched H sets.
        if len(hydrogens) == len(generated):
            result.update(zip(hydrogens, generated))
    return result


def _attachment_target(mol, props, ideals, atoms, kind):
    is_bond = kind == "bond"
    if ideals is None:
        method = "GetMMFFBondStretchParams" if is_bond else "GetMMFFAngleBendParams"
        values = getattr(props, method)(mol, *atoms)
        if values is None:
            raise ValueError(f"Missing MMFF94 attachment {kind} parameter")
        target, stiffness = values[2], MMFF_HARMONIC_CONVERSION * values[1]
    else:
        target = ideals[0 if is_bond else 1].get(_canonical_path(atoms))
        if target is None:
            raise ValueError(f"Missing conformer-generator attachment {kind} target")
        stiffness = GENERATED_LENGTH_K if is_bond else GENERATED_ANGLE_K
    if is_bond:
        if not math.isfinite(target) or target <= 0:
            raise ValueError("Generated attachment bond has degenerate geometry")
        return target, stiffness
    angle = math.radians(target)
    if not math.isfinite(angle) or not 0 < angle <= math.pi:
        raise ValueError("Generated attachment angle has invalid ideal geometry")
    return angle, stiffness


def _connection_record(mol, props, first, second, maps, names, adjacency, ideals=None):
    pair = (first, second)
    connections = [
        next(c for c in rt.connections if c.name == name)
        for rt, name in zip(pair, names)
    ]
    roots = [c.atom for c in connections]
    try:
        indices = tuple(mapping[root] for mapping, root in zip(maps, roots))
        neighbors = [adj[root] for adj, root in zip(adjacency, roots)]
        for side in (0, 1):
            expected = {maps[side][n] for n in neighbors[side]} | {indices[1 - side]}
            actual = {
                n.GetIdx() for n in mol.GetAtomWithIdx(indices[side]).GetNeighbors()
            }
            extra = actual - expected
            # Accept only unmapped cap neighbors from another polymer port on this atom.
            ports = sum(
                c.atom == roots[side]
                and c.name in ("up", "down")
                and c.name != names[side]
                for c in pair[side].connections
            )
            if expected - actual or (
                extra
                and not (len(extra) <= ports and extra.isdisjoint(maps[side].values()))
            ):
                raise ValueError(
                    "Attachment neighborhood differs from its patched residue type, "
                    "or an angle spans three blocks"
                )
    except KeyError as err:
        raise ValueError(
            "Attachment atom/hydrogen mapping differs from its patched residue type"
        ) from err

    bond_type = str(mol.GetBondBetweenAtoms(*indices).GetBondType())
    # Polymer ports use AROMATIC for partial-double peptides; RDKit uses SINGLE.
    if any(
        c.type != bond_type
        and not (
            c.name in ("up", "down") and c.type == "AROMATIC" and bond_type == "SINGLE"
        )
        for c in connections
    ):
        raise ValueError(
            "Attachment bond order differs from its patched connection type"
        )

    length, length_k = _attachment_target(mol, props, ideals, indices, "bond")
    lengths = (LengthGroup(roots[0], "+" + roots[1], x0=length, K=length_k),)
    angles = []
    for side in (0, 1):
        prefix, far = ("", "+") if side == 0 else ("+", "")
        for nbr in neighbors[side]:
            triple = (maps[side][nbr], indices[side], indices[1 - side])
            angle, angle_k = _attachment_target(mol, props, ideals, triple, "angle")
            angles.append(
                AngleGroup(
                    prefix + nbr,
                    prefix + roots[side],
                    far + roots[1 - side],
                    x0=angle,
                    K=angle_k,
                )
            )
    return ConnectionCartRes(
        first.name, names[0], second.name, names[1], lengths, tuple(angles)
    )


def _model_members(model, candidates_by_site):
    from tmol_core.ligand._conjugate_context import _model_attachment_contexts

    source_local, locals_by_residue = {}, {}
    for local, source in enumerate(model.source_atom_indices):
        if source >= 0:
            source_local[int(source)] = local
            locals_by_residue.setdefault(
                int(model.source_residue_indices[local]), []
            ).append(local)
    sites, links = {}, []
    for (a, b, _), names in zip(model.connections, model.connection_names, strict=True):
        pair = []
        for source, name in zip((a, b), names):
            ri = int(model.source_residue_indices[source_local[source]])
            sites.setdefault(ri, set()).add(name)
            pair.append((ri, name))
        links.append(pair)
    candidates = {}
    for ri, names in sites.items():
        key = (
            str(model.atom_array.res_name[locals_by_residue[ri][0]]),
            frozenset(n for n in names if n.startswith(CONNECTION_PREFIX)),
        )
        candidates[ri] = [
            rt
            for rt in candidates_by_site.get(key, ())
            if names <= {c.name for c in rt.connections}
        ]
    contexts = _model_attachment_contexts(model)
    for ri, types in candidates.items():
        if any(rt.conjugation_context for rt in types):
            candidates[ri] = [
                rt for rt in types if rt.conjugation_context == contexts[ri]
            ]
    if any(candidates.values()) and not all(candidates.values()):
        raise ValueError("No compatible patched residue type for a conjugate member")
    return locals_by_residue, sites, links, candidates


def _named_chirality(atom, named):
    """Tetrahedral handedness in residue-name order, independent of CIP priority."""
    tag = atom.GetChiralTag()
    if tag == Chem.ChiralType.CHI_UNSPECIFIED:
        return 0
    if tag not in _TETRAHEDRAL_TAGS:
        raise ValueError("Unsupported non-tetrahedral conjugate stereochemistry")
    neighbors = [
        (
            (0, named[n.GetIdx()])
            if n.GetIdx() in named
            else (1, n.GetAtomicNum(), n.GetIsotope())
        )
        for n in atom.GetNeighbors()
    ]
    if len(set(neighbors)) != len(neighbors):
        raise ValueError("Ambiguous external neighbors at a conjugate stereocenter")
    inversions = sum(a > b for i, a in enumerate(neighbors) for b in neighbors[i + 1 :])
    return (-1 if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW else 1) * (-1) ** inversions


def _context_signature(model, mol, props, heavy_map, locals_):
    named = {heavy_map[i]: str(model.atom_array.atom_name[i]) for i in locals_}
    rows = []
    for idx, name in named.items():
        atom = mol.GetAtomWithIdx(idx)
        bonds = tuple(
            sorted(
                (named[o], str(b.GetBondType()))
                for b in atom.GetBonds()
                if (o := b.GetOtherAtomIdx(idx)) in named
            )
        )
        n_h = sum(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
        rows.append(
            (
                name,
                atom.GetAtomicNum(),
                atom.GetIsotope(),
                atom.GetFormalCharge(),
                _named_chirality(atom, named),
                props.GetMMFFAtomType(idx),
                n_h,
                bonds,
            )
        )
    return tuple(sorted(rows))


def _check_context_signature(contexts, identity, signature, instance):
    previous, previous_instance = contexts.setdefault(identity, (signature, instance))
    if previous == signature:
        return
    old = {row[0]: row[1:] for row in previous}
    new = {row[0]: row[1:] for row in signature}
    changed = sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))
    raise ValueError(
        f"Incompatible conjugate chemistry shares residue identity {identity}: "
        f"{previous_instance} and {instance} differ at {', '.join(changed)}. "
        "Correct the source stereochemistry/chemistry or supply distinct residue identities."
    )


def _model_records(
    model,
    candidates_by_site,
    elements,
    adjacency,
    contexts,
    ph,
    consumer=None,
    *,
    parameter_source="generator-ideals",
    existing=frozenset(),
):
    locals_by_residue, sites, links, candidates = _model_members(
        model, candidates_by_site
    )
    if not any(candidates.values()):
        return
    pairs = [
        (ra, ca, first, rb, cb, second)
        for (ra, ca), (rb, cb) in links
        for first in candidates[ra]
        for second in candidates[rb]
        if frozenset(((first.name, ca), (second.name, cb))) not in existing
    ]
    if not pairs:
        return
    mol, props, heavy_map = _parameterized_model(model, ph)
    mappings, arr = {}, model.atom_array
    for ri, types in candidates.items():
        first_idx = locals_by_residue[ri][0]
        identity = (
            types[0].base_name,
            tuple(sorted(sites[ri])),
            types[0].conjugation_context,
        )
        instance = f"{arr.chain_id[first_idx]}:{arr.res_id[first_idx]}{arr.ins_code[first_idx]}"
        _check_context_signature(
            contexts,
            identity,
            _context_signature(model, mol, props, heavy_map, locals_by_residue[ri]),
            instance,
        )
        for rt in types:
            if rt.name not in adjacency:
                adjacency[rt.name] = _neighbors(rt)
            adj = adjacency[rt.name]
            mappings[ri, rt.name] = _residue_mapping(
                model, mol, heavy_map, locals_by_residue[ri], rt, elements, adj
            )
    if consumer is not None:
        consumer(model, mol, props, heavy_map, candidates, mappings, adjacency)
    ideals = None
    if parameter_source == "generator-ideals":
        bonds, angles = _mmff_bonds_angles(mol, props)
        ideals = (
            {_canonical_path((i, j)): value for i, j, value in bonds},
            {_canonical_path((i, j, k)): value for i, j, k, value in angles},
        )
    unmapped = Chem.Mol(mol)
    for atom in unmapped.GetAtoms():
        atom.SetAtomMapNum(0)
    chemical_smiles = Chem.MolToSmiles(Chem.RemoveHs(unmapped))
    for ra, ca, first, rb, cb, second in pairs:
        rts, names = (first, second), (ca, cb)
        maps = (mappings[ra, first.name], mappings[rb, second.name])
        if (first.name, ca) > (second.name, cb):
            rts, names, maps = rts[::-1], names[::-1], maps[::-1]
        yield (
            _connection_record(
                mol,
                props,
                *rts,
                maps,
                names,
                [adjacency[rt.name] for rt in rts],
                ideals,
            ),
            chemical_smiles,
        )


def _model_identity(model):
    # Include chemistry annotations plus names and relative residue/cap identity.
    array = model.atom_array
    categories = array.get_annotation_categories()
    items = [
        (name, array.get_annotation(name))
        for name in _IDENTITY_ANNOTATIONS
        if name in categories
    ] + [
        ("bonds", array.bonds.as_array()),
        ("source", model.source_atom_indices >= 0),
        ("residue", np.unique(model.source_residue_indices, return_inverse=True)[1]),
    ]
    return _content_hash(
        (
            Chem.MolToSmiles(model.molecule),
            tuple((n, str(v.dtype), v.shape, v.tobytes()) for n, v in items),
        )
    )


def _generate_conjugate_connection_params(
    atom_array,
    parameter_database,
    *,
    ph=7.4,
    seed=0,
    parameter_source="generator-ideals",
    existing=(),
    _model_consumer=None,
    _models=None,
):
    """Generate complete two-block bond/angle records for prepared attachments."""
    if not math.isfinite(ph):
        raise ValueError("Conjugate protonation pH must be finite")
    _validate_parameter_source(parameter_source)
    chem = parameter_database.chemical
    candidates, adjacency = {}, {}
    for rt in chem.residues:
        sites = frozenset(
            c.name for c in rt.connections if c.name.startswith(CONNECTION_PREFIX)
        )
        for base in dict.fromkeys((rt.base_name, rt.io_equiv_class)):
            candidates.setdefault((base, sites), []).append(rt)
    if not any(sites for _, sites in candidates):
        return ()
    for alias in chem.name3_aliases:
        for (base, sites), types in list(candidates.items()):
            if base == alias.read_as:
                candidates.setdefault((alias.name3, sites), types)
    elements = _atom_type_elements(chem)
    records, contexts, provenance, seen = {}, {}, {}, set()
    existing = frozenset(
        frozenset(((r.block_type1, r.connection1), (r.block_type2, r.connection2)))
        for r in existing
    )
    models = (
        _iter_capped_conjugate_models(atom_array, chem) if _models is None else _models
    )
    for model in models:
        identity = _model_identity(model)
        if identity in seen:
            continue
        for record, smiles in _model_records(
            model,
            candidates,
            elements,
            adjacency,
            contexts,
            ph,
            _model_consumer,
            parameter_source=parameter_source,
            existing=existing,
        ):
            key = (
                record.block_type1,
                record.connection1,
                record.block_type2,
                record.connection2,
            )
            if key in records and records[key] != record:
                raise ValueError(
                    f"Conflicting generated connection parameters for {key}"
                )
            records[key] = record
            provenance.setdefault(key, set()).add(smiles)
        if len(seen) == 128:
            seen.clear()
        seen.add(identity)

    if not records:
        return ()
    base_meta = {
        **(
            {
                "method": "tmol-generator-ideals-cartbonded-v1",
                "geometry_source": "_conformer_generation._mmff_bonds_angles",
                "length_K": GENERATED_LENGTH_K,
                "angle_K": GENERATED_ANGLE_K,
            }
            if parameter_source == "generator-ideals"
            else {
                "method": "tmol-mmff94-harmonic-v1",
                "approximation": "equilibrium curvature; no anharmonic or stretch-bend terms",
            }
        ),
        "rdkit": rdBase.rdkitVersion,
        "ph": ph,
        "protonation": {
            "engine": "atomworks Dimorphite-DL",
            "selection": "first ordered variant",
            "pka_precision": 0.1,
            "max_variants": 128,
            "rules_sha256": _content_hash(site_rules()),
        },
        "model": "complete conjugate with polymer caps",
    }
    return tuple(
        evolve(
            records[key],
            provenance=json.dumps(
                {**base_meta, "capped_smiles": sorted(provenance[key])}, sort_keys=True
            ),
        )
        for key in sorted(records)
    )
