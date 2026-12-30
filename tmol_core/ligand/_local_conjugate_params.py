"""Local conjugate corrections from connected/disconnected capped models.

The generator-ideals source uses ordinary ligand Cartesian constants and keeps
patched residue charges; the private MMFF harmonic diagnostic adds charge deltas
and equilibrium curvatures.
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
from tmol_core.ligand._connection_params import (
    MMFF_HARMONIC_CONVERSION,
    _canonical_path,
    _hydrogens,
)
from tmol_core.ligand._graph_utils import _atom_type_elements, _residue_types
from tmol_core.ligand._parameter_replacements import (
    _atom_charge_index,
    _baseline_charges,
    _install_replacements,
    _local_identity,
)
from tmol_core.ligand._registry import GENERATED_ANGLE_K, GENERATED_LENGTH_K
from tmol_core.ligand._residue_builder import _is_planar_resonance_bond

_BONDED_FIELDS = (
    ("length_parameters", 2),
    ("angle_parameters", 3),
    ("torsion_parameters", 4),
    ("hxltorsion_parameters", 4),
    ("improper_parameters", 4),
)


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


@dataclass(frozen=True)
class _ModelState:
    mol: Chem.Mol
    props: object
    heavy_map: dict[int, int]
    typing: dict[int, str]

    @classmethod
    def from_model(cls, mol, props, heavy_map):
        typing = {a.index: a.atom_type for a in _assign_tmol_atom_types(Chem.Mol(mol))}
        return cls(mol, props, heavy_map, typing)

    def group_charge(self, local: int) -> float:
        idx = self.heavy_map[local]
        return self.props.GetMMFFPartialCharge(idx) + sum(
            self.props.GetMMFFPartialCharge(h) for h in _hydrogens(self.mol, idx)
        )


@dataclass(frozen=True)
class _ResidueContext:
    after: _ModelState
    before: _ModelState
    rt: RawResidueType
    mapping: dict[str, int]
    free_mapping: dict[str, int]
    neighbors: dict[str, list[str]]
    bond_changes: set[str]


def _row_path(row, size: int) -> tuple[str, ...]:
    return tuple(getattr(row, f"atm{i}") for i in range(1, size + 1))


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
    to_source = {v: k for k, v in after.heavy_map.items()}
    free_mapping, removed = {}, {}
    atom_elements = {a.name: elements[a.atom_type] for a in restype.atoms}
    for name, index in mapping.items():
        if after.mol.GetAtomWithIdx(index).GetAtomicNum() == 1:
            continue
        other = free_mapping[name] = before.heavy_map[to_source[index]]
        full_h, free_h = _hydrogens(after.mol, index), _hydrogens(before.mol, other)
        for props, hs in ((after.props, full_h), (before.props, free_h)):
            sigs = {
                (props.GetMMFFAtomType(i), round(props.GetMMFFPartialCharge(i), 12))
                for i in hs
            }
            if len(sigs) > 1:
                raise ValueError(
                    "Conjugate reference hydrogens are not parameter-equivalent"
                )
        if len(free_h) < len(full_h):
            raise ValueError(
                f"Conjugate chemistry adds hydrogens at {restype.name},{name}"
            )
        names = [n for n in neighbors[name] if atom_elements[n] == "H"]
        if len(names) == len(full_h):
            free_mapping.update(zip(names, free_h))
        removed[name] = sum(
            before.props.GetMMFFPartialCharge(i) for i in free_h[len(full_h) :]
        )
    return free_mapping, removed


def _install_conjugate_parameters(parameter_database, result):
    """Install private generated parameters with the shared baseline guard."""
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
        # Recheck acyclic resonance at attachment and previously delocalized bonds.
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


def _atom_state(mol, index):
    atom = mol.GetAtomWithIdx(index)
    return (
        atom.GetFormalCharge(),
        str(atom.GetHybridization()),
        atom.GetIsAromatic(),
        tuple(sorted(str(b.GetBondType()) for b in atom.GetBonds())),
    )


def _correct_atoms(ctx: _ResidueContext, rosetta, roots, preserve):
    orig = _residue_types(ctx.rt)
    state_changed, type_changed = set(), set()
    for name, i in ctx.mapping.items():
        if (j := ctx.free_mapping.get(name)) is None:
            continue
        if _atom_state(ctx.after.mol, i) != _atom_state(ctx.before.mol, j):
            state_changed.add(name)
        if orig[name] not in rosetta and ctx.after.typing[i] != ctx.before.typing[j]:
            type_changed.add(name)
    local = roots | ctx.bond_changes | state_changed | type_changed
    # Every torsion involving a changed central atom has endpoints within 2 bonds.
    for _ in range(2):
        local |= {n for name in tuple(local) for n in ctx.neighbors[name]}
    atoms = []
    for atom in ctx.rt.atoms:
        name = atom.name
        if name not in local or name not in ctx.mapping:
            atoms.append(atom)
            continue
        gen = ctx.after.typing[ctx.mapping[name]]
        physical = atom.atom_type
        if (
            name in ctx.bond_changes
            or (name in roots and not preserve)
            or physical not in rosetta
            or (name not in roots and name in state_changed)
        ):
            physical = gen
        atoms.append(
            attr.evolve(
                atom,
                atom_type=physical,
                genbonded_type=gen if gen != physical else None,
            )
        )
    return tuple(atoms)


def _correct_bonded(ctx: _ResidueContext, atoms, baseline, rosetta, source):
    use_harmonic = source == "mmff94-harmonic"
    changed = {2: {}, 3: {}}
    bond_paths = ((a, b) for a, adj in ctx.neighbors.items() for b in adj if a < b)
    angle_paths = (
        (a, c, b) for c, adj in ctx.neighbors.items() for a, b in combinations(adj, 2)
    )
    for size, paths, method, rowtype, default_k in (
        (2, bond_paths, "GetMMFFBondStretchParams", LengthGroup, GENERATED_LENGTH_K),
        (3, angle_paths, "GetMMFFAngleBendParams", AngleGroup, GENERATED_ANGLE_K),
    ):
        get_full = getattr(ctx.after.props, method)
        get_free = getattr(ctx.before.props, method)
        for path in paths:
            if any(n not in ctx.mapping or n not in ctx.free_mapping for n in path):
                continue
            full = get_full(ctx.after.mol, *(ctx.mapping[n] for n in path))
            free = get_free(ctx.before.mol, *(ctx.free_mapping[n] for n in path))
            if full is None or free is None:
                raise ValueError(
                    f"Missing local MMFF parameter for {ctx.rt.name},{path}"
                )
            if full != free or ctx.bond_changes.intersection(path):
                x0 = full[2] if size == 2 else math.radians(full[2])
                k = MMFF_HARMONIC_CONVERSION * full[1] if use_harmonic else default_k
                changed[size][_canonical_path(path)] = rowtype(*path, x0=x0, K=k)

    physical = {a.name: a.atom_type for a in atoms}
    transferred = {
        a.name
        for a in ctx.rt.atoms
        if a.atom_type in rosetta and physical[a.name] not in rosetta
    }
    fields = {}
    for field, size in _BONDED_FIELDS:
        retained = []
        for row in getattr(baseline, field):
            path = _row_path(row, size)
            drop = (
                any(not n.startswith("+") and n not in physical for n in path)
                or (size < 4 and _canonical_path(path) in changed[size])
                or (
                    size == 4
                    and transferred.intersection(
                        path[2:3] if field == "improper_parameters" else path[1:3]
                    )
                )
            )
            if not drop:
                retained.append(row)
        if size < 4:
            retained.extend(changed[size][key] for key in sorted(changed[size]))
        fields[field] = tuple(retained)
    return attr.evolve(baseline, **fields)


def _correct_icoors(ctx: _ResidueContext, atoms, bonded, baseline):
    """Use local atom targets and residue-local connection frames for construction."""
    rt, mol, props, mapping = ctx.rt, ctx.after.mol, ctx.after.props, ctx.mapping
    targets = {}
    for field, size in _BONDED_FIELDS[:2]:
        prev = set(getattr(baseline, field))
        for row in getattr(bonded, field):
            if row not in prev:
                targets[_canonical_path(_row_path(row, size))] = row.x0

    icoors = {ic.name: ic for ic in rt.icoors}
    chem_type = {a.name: a.genbonded_type or a.atom_type for a in atoms}
    for ic in rt.icoors:
        vals = {}
        if (d := targets.get(_canonical_path((ic.name, ic.parent)))) is not None:
            vals["d"] = d
        if (
            angle := targets.get(_canonical_path((ic.name, ic.parent, ic.grand_parent)))
        ) is not None:
            vals["theta"] = math.pi - angle
        if vals:
            icoors[ic.name] = attr.evolve(ic, **vals)

    def is_h(name):
        return mol.GetAtomWithIdx(mapping[name]).GetAtomicNum() == 1

    for conn in rt.connections:
        if not conn.name.startswith(CONNECTION_PREFIX):
            continue
        root, ic, root_nbrs = (
            mapping[conn.atom],
            icoors[conn.name],
            ctx.neighbors[conn.atom],
        )
        heavy = [n for n in root_nbrs if not is_h(n)]
        hydrogens = [n for n in root_nbrs if is_h(n)]
        grand = ic.grand_parent if ic.grand_parent in heavy else next(iter(heavy), None)
        is_nad = chem_type[conn.atom] == "Nad"
        if grand is None:
            if is_nad:
                raise ValueError(
                    f"No heavy attachment construction frame at {rt.name},{conn.name}"
                )
            if len(root_nbrs) == 1:
                h = root_nbrs[0]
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
                    for n in ctx.neighbors[grand]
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
    deps = {
        n: {ic.parent, ic.grand_parent, ic.great_grand_parent} - anchors
        for n, ic in icoors.items()
        if n not in anchors
    }
    return tuple(icoors[ic.name] for ic in rt.icoors[:3]) + tuple(
        icoors[n] for n in TopologicalSorter(deps).static_order()
    )


def _previously_corrected_residues(parameter_database):
    corrected = set()
    for record in parameter_database.scoring.cartbonded.connection_params:
        try:
            meta = json.loads(record.provenance)
        except (ValueError, TypeError):
            continue
        if isinstance(meta, dict) and "local_conjugate" in meta:
            corrected.update((record.block_type1, record.block_type2))
    return corrected


def _annotate_connections(connections, rows, charge_model):
    annotated = []
    for record in connections:
        baselines = {
            n: rows[n].baseline_sha256
            for n in (record.block_type1, record.block_type2)
            if n in rows
        }
        if baselines:
            meta = json.loads(record.provenance)
            meta["local_conjugate"] = {
                "charge_model": charge_model,
                "baseline_sha256": baselines,
            }
            record = attr.evolve(record, provenance=json.dumps(meta, sort_keys=True))
        annotated.append(record)
    return tuple(annotated)


def _generate_conjugate_parameters(
    atom_array,
    parameter_database,
    *,
    ph=7.4,
    parameter_source="generator-ideals",
    existing=(),
    _models=None,
):
    """Generate consistent local and connection parameters, without installing."""
    connection._validate_parameter_source(parameter_source)
    charge_delta = parameter_source == "mmff94-harmonic"
    existing = tuple(existing)
    protected = {name for r in existing for name in (r.block_type1, r.block_type2)}
    elements = _atom_type_elements(parameter_database.chemical)
    charge_index = _atom_charge_index(parameter_database)
    rosetta = parameter_database.scoring.genbonded.rosetta_typed
    records = parameter_database.scoring.cartbonded.residue_params
    previously_corrected = _previously_corrected_residues(parameter_database)
    rows = {}

    def consume(model, mol, props, heavy_map, candidates, mappings, adjacency):
        targets = [
            (ri, rt)
            for ri, types in candidates.items()
            for rt in types
            if rt.name not in protected
        ]
        if not targets:
            return
        after = _ModelState.from_model(mol, props, heavy_map)
        before = _ModelState.from_model(
            *connection._parameterized_model(_disconnected_model(model), ph)
        )
        if charge_delta:
            cap_delta = sum(
                after.group_charge(local) - before.group_charge(local)
                for local, source in enumerate(model.source_atom_indices)
                if source < 0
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
                    if (j := free_mapping.get(name)) is None:
                        continue
                    delta = (
                        after.props.GetMMFFPartialCharge(i)
                        - before.props.GetMMFFPartialCharge(j)
                        - removed.get(name, 0.0)
                    )
                    if abs(delta) > 1e-12:
                        charges[name] += delta
            roots = {
                c.atom for c in rt.connections if c.name.startswith(CONNECTION_PREFIX)
            }
            bonds, bchg = _correct_bonds(rt, mol, mapping, after.typing, roots)
            ctx = _ResidueContext(
                after, before, rt, mapping, free_mapping, neighbors, bchg
            )
            atoms = _correct_atoms(ctx, rosetta, roots, not charge_delta)
            if (baseline := records.get(rt.name, records.get(rt.base_name))) is None:
                raise ValueError(f"Missing baseline bonded parameters for {rt.name}")
            bonded = _correct_bonded(ctx, atoms, baseline, rosetta, parameter_source)
            icoors = _correct_icoors(ctx, atoms, bonded, baseline)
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
    return ConjugateParameters(
        tuple(rows[name] for name in sorted(rows)),
        _annotate_connections(connections, rows, charge_model),
        charge_model,
    )
