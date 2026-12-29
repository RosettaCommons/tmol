"""Local conjugate corrections from connected/disconnected capped models.

The generator-ideals source uses ordinary ligand Cartesian constants and keeps
the patched residue charges. The private MMFF harmonic diagnostic adds charge
deltas and uses equilibrium curvatures. Both share typing and construction.
Comparison fragments are valence-completed references, not physical reactants.
Default preparation installs the generator-ideals corrections and exports them
as guarded replacements.
"""

from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from itertools import combinations
import json
import math

import attr
from rdkit import Chem

from tmol_core.chemical import RawResidueType
from tmol_core.chemical.bond_orders import _order_name
from tmol_core.chemical.ideal_coords import _frame_from_coords, full_ideal_coords
from tmol_core.database.cartbonded import (
    AngleGroup,
    CartRes,
    ConnectionCartRes,
    LengthGroup,
)
from tmol_core.ligand import _connection_params as connection
from tmol_core.ligand._atom_typing import _assign_tmol_atom_types
from tmol_core.ligand._conjugation_patches import CONNECTION_PREFIX
from tmol_core.ligand._connection_params import _hydrogens
from tmol_core.ligand._graph_utils import _atom_type_elements
from tmol_core.ligand._parameter_replacements import (
    _atom_charge_index,
    _baseline_charges,
    _local_identity,
)
from tmol_core.ligand._residue_builder import _is_planar_resonance_bond


@dataclass(frozen=True)
class LocalConjugateParameters:
    residue_type: RawResidueType
    partial_charges: dict[str, float]
    cartbonded_params: CartRes
    baseline_sha256: str


@dataclass(frozen=True)
class ConjugateParameters:
    residues: tuple[LocalConjugateParameters, ...]
    connections: tuple[ConnectionCartRes, ...]
    charge_model: str = "conserved-patched-residue-v1"


class ConjugateContextConflict(ValueError):
    def __init__(self, residue_name):
        self.residue_name = residue_name
        super().__init__(f"Conflicting local conjugate parameters for {residue_name}")


def _disconnected_model(model):
    array, molecule = model.atom_array.copy(), Chem.RWMol(model.molecule)
    Chem.Kekulize(molecule, clearAromaticFlags=True)
    mapping = {int(i): j for j, i in enumerate(model.source_atom_indices) if i >= 0}
    for a, b, _ in model.connections:
        ia, ib = mapping[a], mapping[b]
        array.bonds.remove_bond(ia, ib)
        molecule.RemoveBond(ia, ib)
        for index in (ia, ib):
            atom = molecule.GetAtomWithIdx(index)
            halide = atom.GetDegree() == 0 and atom.GetAtomicNum() in (9, 17, 35, 53)
            atom.SetNoImplicit(halide)
            if halide:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(0)
    Chem.SanitizeMol(molecule)
    return replace(model, atom_array=array, molecule=molecule.GetMol())


def _reference_mapping(after, before, mapping, restype, neighbors, elements):
    mol, props, heavy_map = after
    free_mol, free_props, free_heavy = before
    to_source = {v: k for k, v in heavy_map.items()}
    free_mapping, removed = {}, {}
    atom_elements = {a.name: elements[a.atom_type] for a in restype.atoms}
    for name, index in mapping.items():
        if mol.GetAtomWithIdx(index).GetAtomicNum() == 1:
            continue
        other = free_mapping[name] = free_heavy[to_source[index]]
        full_h, free_h = _hydrogens(mol, index), _hydrogens(free_mol, other)
        if any(
            len(
                {
                    (pr.GetMMFFAtomType(i), round(pr.GetMMFFPartialCharge(i), 12))
                    for i in hs
                }
            )
            > 1
            for pr, hs in ((props, full_h), (free_props, free_h))
        ):
            raise ValueError(
                "Conjugate reference hydrogens are not parameter-equivalent"
            )
        if len(free_h) < len(full_h):
            raise ValueError(
                f"Conjugate chemistry adds hydrogens at {restype.name},{name}"
            )
        names = sorted(n for n in neighbors[name] if atom_elements[n] == "H")
        if len(names) == len(full_h):
            free_mapping.update(zip(names, free_h))
        removed[name] = sum(
            free_props.GetMMFFPartialCharge(i) for i in free_h[len(full_h) :]
        )
    return free_mapping, removed


def _install_conjugate_parameters(parameter_database, result):
    """Install private generated parameters with the shared baseline guard."""
    from tmol_core.ligand._parameter_replacements import _install_replacements

    return _install_replacements(
        parameter_database, result.residues, result.connections
    )


def _correct_bonds(rt, mol, mapping, typing, roots):
    """Localize surviving non-ring bonds after attachment, retaining unmapped caps."""
    bonds, bond_changes = [], set()
    for first, second, order, *flags in rt.bonds:
        if first not in mapping or second not in mapping:
            bonds.append((first, second, order, *flags))
            continue
        i, j = mapping[first], mapping[second]
        bond, order = mol.GetBondBetweenAtoms(i, j), _order_name(order)
        target = order if bond.GetIsAromatic() else str(bond.GetBondType())
        # Recheck acyclic resonance at the attachment and at previously
        # delocalized bonds without letting lookup order change physical types.
        attachment = order == "SINGLE" and (first in roots or second in roots)
        if (
            target == "SINGLE"
            and (order == "AROMATIC" or (attachment and not bond.IsInRing()))
            and _is_planar_resonance_bond(
                mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j), typing[i], typing[j]
            )
        ):
            target = "AROMATIC"
        elif target != order:
            bond_changes.update((first, second))
        bonds.append((first, second, target, *flags))
    return tuple(bonds), bond_changes


def _correct_atoms(
    mols, typings, maps, rt, neighbors, rosetta, roots, bond_changes, preserve
):
    mol, free_mol = mols
    typing, free_typing = typings
    mapping, free_mapping = maps
    orig = {a.name: a.atom_type for a in rt.atoms}

    def state_diff(i, j):
        s0, s1 = (
            (
                a.GetFormalCharge(),
                str(a.GetHybridization()),
                a.GetIsAromatic(),
                tuple(sorted(str(b.GetBondType()) for b in a.GetBonds())),
            )
            for a in (mol.GetAtomWithIdx(i), free_mol.GetAtomWithIdx(j))
        )
        return s0 != s1

    local = (
        roots
        | bond_changes
        | {
            name
            for name, i in mapping.items()
            if (j := free_mapping.get(name)) is not None
            and (
                (orig[name] not in rosetta and typing[i] != free_typing[j])
                or state_diff(i, j)
            )
        }
    )
    # Every torsion involving a changed central atom has endpoints within 2 bonds.
    for _ in range(2):
        local |= {n for name in tuple(local) for n in neighbors[name]}
    atoms = []
    for atom in rt.atoms:
        name = atom.name
        if name not in local or name not in mapping:
            atoms.append(atom)
            continue
        i, j, physical = mapping[name], free_mapping.get(name), atom.atom_type
        if (
            name in bond_changes
            or (name in roots and not preserve)
            or physical not in rosetta
            or (name not in roots and j is not None and state_diff(i, j))
        ):
            physical = typing[i]
        atoms.append(
            attr.evolve(
                atom,
                atom_type=physical,
                genbonded_type=typing[i] if typing[i] != physical else None,
            )
        )
    return tuple(atoms)


_BONDED_FIELDS = (
    ("length_parameters", 2),
    ("angle_parameters", 3),
    ("torsion_parameters", 4),
    ("hxltorsion_parameters", 4),
    ("improper_parameters", 4),
)


def _correct_bonded(
    after, before, maps, rt, atoms, neighbors, baseline, rosetta, source, bond_changes
):
    mol, props, _ = after
    free_mol, free_props, _ = before
    mapping, free_mapping = maps
    use_harmonic = source == "mmff94-harmonic"
    changed = {2: {}, 3: {}}
    bond_paths = ((a, b) for a, adj in neighbors.items() for b in adj if a < b)
    angle_paths = (
        (a, c, b) for c, adj in neighbors.items() for a, b in combinations(adj, 2)
    )
    for size, paths, method, rowtype, default_k in (
        (
            2,
            bond_paths,
            "GetMMFFBondStretchParams",
            LengthGroup,
            connection.GENERATED_LENGTH_K,
        ),
        (
            3,
            angle_paths,
            "GetMMFFAngleBendParams",
            AngleGroup,
            connection.GENERATED_ANGLE_K,
        ),
    ):
        get_full, get_free = getattr(props, method), getattr(free_props, method)
        for path in paths:
            if any(n not in mapping or n not in free_mapping for n in path):
                continue
            full = get_full(mol, *(mapping[n] for n in path))
            free = get_free(free_mol, *(free_mapping[n] for n in path))
            if full is None or free is None:
                raise ValueError(f"Missing local MMFF parameter for {rt.name},{path}")
            if full != free or bond_changes.intersection(path):
                changed[size][min(path, path[::-1])] = rowtype(
                    *path,
                    x0=full[2] if size == 2 else math.radians(full[2]),
                    K=(
                        connection.MMFF_HARMONIC_CONVERSION * full[1]
                        if use_harmonic
                        else default_k
                    ),
                )
    physical = {a.name: a.atom_type for a in atoms}
    transferred = {
        a.name
        for a in rt.atoms
        if a.atom_type in rosetta and physical[a.name] not in rosetta
    }
    fields = {}
    for field, size in _BONDED_FIELDS:
        retained = []
        for row in getattr(baseline, field):
            path = tuple(getattr(row, f"atm{i}") for i in range(1, size + 1))
            if (
                any(not n.startswith("+") and n not in physical for n in path)
                or (size < 4 and min(path, path[::-1]) in changed[size])
                or (
                    size == 4
                    and transferred.intersection(
                        path[2:3] if field == "improper_parameters" else path[1:3]
                    )
                )
            ):
                continue
            retained.append(row)
        if size < 4:
            retained.extend(changed[size][key] for key in sorted(changed[size]))
        fields[field] = tuple(retained)
    return attr.evolve(baseline, **fields)


def _correct_icoors(rt, mol, props, mapping, neighbors, atoms, bonded, baseline):
    """Use local atom targets and residue-local connection frames for construction."""
    prev_len, prev_ang = set(baseline.length_parameters), set(baseline.angle_parameters)
    lengths = {
        frozenset((r.atm1, r.atm2)): r.x0
        for r in bonded.length_parameters
        if r not in prev_len
    }
    angles = {
        min((r.atm1, r.atm2, r.atm3), (r.atm3, r.atm2, r.atm1)): r.x0
        for r in bonded.angle_parameters
        if r not in prev_ang
    }
    icoors = {ic.name: ic for ic in rt.icoors}
    chem_type = {a.name: a.genbonded_type or a.atom_type for a in atoms}
    for ic in rt.icoors:
        vals = {}
        if (length := lengths.get(frozenset((ic.name, ic.parent)))) is not None:
            vals["d"] = length
        key = (ic.name, ic.parent, ic.grand_parent)
        if (angle := angles.get(min(key, key[::-1]))) is not None:
            vals["theta"] = math.pi - angle
        if vals:
            icoors[ic.name] = attr.evolve(ic, **vals)

    def is_h(name):
        return mol.GetAtomWithIdx(mapping[name]).GetAtomicNum() == 1

    for conn in rt.connections:
        if not conn.name.startswith(CONNECTION_PREFIX):
            continue
        root, ic = mapping[conn.atom], icoors[conn.name]
        heavy = [n for n in neighbors[conn.atom] if not is_h(n)]
        hydrogens = [n for n in neighbors[conn.atom] if is_h(n)]
        grand = ic.grand_parent if ic.grand_parent in heavy else next(iter(heavy), None)
        is_nad = chem_type[conn.atom] == "Nad"
        if grand is None:
            if is_nad:
                raise ValueError(
                    f"No heavy attachment construction frame at {rt.name},{conn.name}"
                )
            if len(neighbors[conn.atom]) == 1:
                h = neighbors[conn.atom][0]
                icoors[h] = attr.evolve(
                    icoors[h],
                    grand_parent=conn.name,
                    great_grand_parent=conn.atom,
                    theta=ic.theta,
                )
            continue
        if grand != ic.grand_parent or (is_nad and ic.great_grand_parent in hydrogens):
            great = next(
                (
                    n
                    for n in neighbors[grand]
                    if n != conn.atom and n in mapping and not is_h(n)
                ),
                None,
            )
            if great is None:
                raise ValueError(
                    f"No heavy attachment plane reference at {rt.name},{conn.name}"
                )
            xyz = full_ideal_coords(rt)
            frame = _frame_from_coords(xyz[great], xyz[grand], xyz[conn.atom])
            vec = xyz[conn.name] - xyz[conn.atom]
            phi = math.atan2(-float(vec @ frame[:3, 0]), float(vec @ frame[:3, 1]))
            ic = attr.evolve(ic, grand_parent=grand, great_grand_parent=great, phi=phi)
        icoors[conn.name] = ic
        if is_nad and len(hydrogens) == 1 and len(heavy) == 1:
            name = hydrogens[0]
            bond = props.GetMMFFBondStretchParams(mol, root, mapping[name])
            angle = props.GetMMFFAngleBendParams(
                mol, mapping[grand], root, mapping[name]
            )
            icoors[name] = attr.evolve(
                icoors[name],
                parent=conn.atom,
                grand_parent=grand,
                great_grand_parent=conn.name,
                phi=math.pi,
                theta=math.pi - math.radians(angle[2]),
                d=bond[2],
            )
    anchors = {ic.name for ic in rt.icoors[:3]}
    order = TopologicalSorter(
        {
            n: {ic.parent, ic.grand_parent, ic.great_grand_parent} - anchors
            for n, ic in icoors.items()
            if n not in anchors
        }
    ).static_order()
    return tuple(icoors[ic.name] for ic in rt.icoors[:3]) + tuple(
        icoors[n] for n in order
    )


def _generate_conjugate_parameters(  # noqa: C901
    atom_array,
    parameter_database,
    *,
    ph=7.4,
    parameter_source="generator-ideals",
    existing=(),
    _models=None,
):
    """Generate consistent local and connection parameters, without installing.

    ``generator-ideals`` retains the already patched charges and uses the
    ordinary ligand bond/angle constants. The private ``mmff94-harmonic`` source
    adds connected-minus-disconnected charge deltas, undoing reference-H charges
    folded onto parents, and rejects artificial-cap charge changes.
    Connections in ``existing`` retain their supplied parameters and protect
    both endpoint residue types from local changes. Other residue types must
    have an uncorrected baseline.
    """
    if parameter_source not in ("generator-ideals", "mmff94-harmonic"):
        raise ValueError(f"Unknown conjugate parameter source: {parameter_source}")
    charge_delta = parameter_source == "mmff94-harmonic"
    existing = tuple(existing)
    protected = {name for r in existing for name in (r.block_type1, r.block_type2)}
    elements = _atom_type_elements(parameter_database.chemical)
    charge_index = _atom_charge_index(parameter_database)
    rosetta = parameter_database.scoring.genbonded.rosetta_typed
    records = parameter_database.scoring.cartbonded.residue_params
    rows, previously_corrected = {}, set()
    for record in parameter_database.scoring.cartbonded.connection_params:
        try:
            metadata = json.loads(record.provenance)
        except (ValueError, TypeError):
            continue
        if isinstance(metadata, dict) and "local_conjugate" in metadata:
            previously_corrected.update((record.block_type1, record.block_type2))

    def consume(model, mol, props, heavy_map, candidates, mappings, adjacency):
        targets = [
            (ri, rt)
            for ri, types in candidates.items()
            for rt in types
            if rt.name not in protected
        ]
        if not targets:
            return
        after = (mol, props, heavy_map)
        before = connection._parameterized_model(_disconnected_model(model), ph)
        free_mol, free_props, free_heavy = before
        typings = tuple(
            {a.index: a.atom_type for a in _assign_tmol_atom_types(Chem.Mol(m))}
            for m in (mol, free_mol)
        )
        if charge_delta:
            cap_delta = sum(
                props.GetMMFFPartialCharge(i)
                - free_props.GetMMFFPartialCharge(j)
                + sum(props.GetMMFFPartialCharge(h) for h in _hydrogens(mol, i))
                - sum(
                    free_props.GetMMFFPartialCharge(h) for h in _hydrogens(free_mol, j)
                )
                for local, source in enumerate(model.source_atom_indices)
                if source < 0
                for i, j in ((heavy_map[local], free_heavy[local]),)
            )
            if abs(cap_delta) > 1e-8:
                raise ValueError(
                    "Local conjugate charge correction changes artificial cap charges"
                )
        for ri, rt in targets:
            if rt.name in previously_corrected:
                raise ValueError(
                    f"Conjugate parameters already corrected for {rt.name}; "
                    "generate from the uncorrected baseline"
                )
            mapping, neighbors = mappings[ri, rt.name], adjacency[rt.name]
            free_mapping, removed = _reference_mapping(
                after, before, mapping, rt, neighbors, elements
            )
            base_q = _baseline_charges(charge_index, rt)
            charges = base_q.copy() if charge_delta else base_q
            if charge_delta:
                for name, i in mapping.items():
                    if (j := free_mapping.get(name)) is not None and abs(
                        delta := (
                            props.GetMMFFPartialCharge(i)
                            - free_props.GetMMFFPartialCharge(j)
                            - removed.get(name, 0.0)
                        )
                    ) > 1e-12:
                        charges[name] += delta
            roots = {
                c.atom for c in rt.connections if c.name.startswith(CONNECTION_PREFIX)
            }
            bonds, bchg = _correct_bonds(rt, mol, mapping, typings[0], roots)
            maps = (mapping, free_mapping)
            atoms = _correct_atoms(
                (mol, free_mol),
                typings,
                maps,
                rt,
                neighbors,
                rosetta,
                roots,
                bchg,
                not charge_delta,
            )
            if (baseline := records.get(rt.name, records.get(rt.base_name))) is None:
                raise ValueError(f"Missing baseline bonded parameters for {rt.name}")
            bonded = _correct_bonded(
                after,
                before,
                maps,
                rt,
                atoms,
                neighbors,
                baseline,
                rosetta,
                parameter_source,
                bchg,
            )
            icoors = _correct_icoors(
                rt, mol, props, mapping, neighbors, atoms, bonded, baseline
            )
            row = LocalConjugateParameters(
                attr.evolve(rt, atoms=atoms, bonds=bonds, icoors=icoors),
                charges,
                bonded,
                _local_identity(rt, base_q, baseline),
            )
            if rt.name in rows and rows[rt.name] != row:
                raise ConjugateContextConflict(rt.name)
            rows[rt.name] = row

    connections = connection._generate_conjugate_connection_params(
        atom_array,
        parameter_database,
        ph=ph,
        _model_consumer=consume,
        parameter_source=parameter_source,
        existing=existing,
        _models=_models,
    )
    charge_model = (
        "curated-baseline-plus-mmff94-delta-v1"
        if charge_delta
        else "conserved-patched-residue-v1"
    )
    annotated = []
    for record in connections:
        if baselines := {
            n: rows[n].baseline_sha256
            for n in (record.block_type1, record.block_type2)
            if n in rows
        }:
            meta = json.loads(record.provenance)
            meta["local_conjugate"] = {
                "charge_model": charge_model,
                "baseline_sha256": baselines,
            }
            record = attr.evolve(record, provenance=json.dumps(meta, sort_keys=True))
        annotated.append(record)
    return ConjugateParameters(
        tuple(rows[name] for name in sorted(rows)), tuple(annotated), charge_model
    )
