"""Ligand chemistry from SMILES with RDKit.

- :func:`smiles_to_charged_mol2`: SMILES -> 3D, charged mol2 text plus exact
  formal and partial charges.
- :func:`mmff94_charges`: MMFF94 partial charges for an RDKit molecule.
- :func:`_source_atom_order_from_mapped_smiles`: heavy-atom source order of a
  mapped SMILES.

The mol2 carries Tripos (Sybyl) atom and bond types, which ligand typing and CHI
classification read; :func:`_sybyl_atom_type` and :func:`_sybyl_bond_type`
assign them from RDKit perception.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.ligand._conformer_generation import _embed_ligand
from tmol_core.ligand.execution import (
    current_conformer_execution,
    use_conformer_execution,
)

logger = logging.getLogger(__name__)

# Force-field cleanup after the distance-geometry embed.
MINIMIZE_STEPS = 400

_UNSET = object()
_CACHE_MISS = object()
_LAST_FF_CONVERGED = threading.local()

# Partial charges partition the molecule's formal charge, so their sum has to
# reproduce it. Allow only for floating-point accumulation.
_NET_CHARGE_TOLERANCE = 1e-3

# Tripos MOLECULE record fields this backend writes.
_MOL2_MOLECULE_NAME = "*****"
_MOL2_SUBSTRUCTURE = "UNL1"


@dataclass(frozen=True)
class ChargedMol2:
    """A generated ligand: mol2 text plus the charges the text cannot carry exactly."""

    mol2: str
    formal_charges: tuple[int, ...]
    partial_charges: tuple[float, ...]
    ff_converged: bool = False


def _normalize_azide(smiles: str) -> str:
    """Rewrite the neutral cumulated azide N=[N]=N (CACTVS notation) to N=[N+]=[N-]."""
    return smiles.replace("N=[N]=N", "N=[N+]=[N-]")


def _source_atom_order_from_mapped_smiles(smiles: str) -> Optional[tuple[int, ...]]:
    """Heavy-atom source indices in SMILES/mol2 order, or None if one is unmapped."""
    mol = Chem.MolFromSmiles(_normalize_azide(smiles))
    if mol is None:
        return None
    order: list[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        mapnum = atom.GetAtomMapNum()
        if mapnum <= 0:
            return None
        order.append(mapnum - 1)
    return tuple(order)


def _smiles_to_mol(smiles: str) -> Chem.Mol:
    """Sanitized molecule with explicit hydrogens appended after the heavy atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse ligand chemistry for SMILES {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.AddHs(mol)


# Conformer generation
def _forcefield(mol: Chem.Mol, *, mmff_props=_UNSET):
    """Return MMFF94 or UFF and the centers whose coordination must stay fixed.

    UFF leaves out the terms of atoms it cannot type (e.g. the octahedral S of
    SF5); None if it types no atom or cannot be set up without them.
    """
    hypervalent = {a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() in (5, 6)}
    props = (
        AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    if props is not None:
        return AllChem.MMFFGetMoleculeForceField(mol, props), hypervalent
    untyped = {
        i
        for i in range(mol.GetNumAtoms())
        if AllChem.GetUFFVdWParams(mol, i, i) is None
    }
    if len(untyped) == mol.GetNumAtoms():
        return None, untyped
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol)
    except RuntimeError:
        return None, untyped
    if untyped:
        logger.warning(
            "no force field types atoms %s; holding them and their neighbors at "
            "their built positions",
            sorted(i + 1 for i in untyped),
        )
    # Force fields can distort trigonal-bipyramidal and octahedral coordination.
    # Protect the same coordination shells during embedding cleanup and relaxation.
    return ff, untyped | hypervalent


def _forcefield_minimize(mol: Chem.Mol, *, steps: int, mmff_props=_UNSET) -> bool:
    """Minimize in place while holding fixed centers and their bonded neighbors.

    Returns True when the RDKit force-field minimizer reports convergence (status 0).
    """
    ff, centers = _forcefield(mol, mmff_props=mmff_props)
    if ff is None:
        raise ValueError("no force field could minimize the ligand")
    held = set(centers)
    for i in centers:
        held.update(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors())
    for i in held:
        ff.AddFixedPoint(i)
    ff.Initialize()
    return ff.Minimize(maxIts=steps) == 0


_SEEDED_COORDINATES_GENERATION = 0
_MMFF94_CHARGES_CACHE: OrderedDict[tuple, Optional[tuple[float, ...]]] = OrderedDict()
_MMFF94_CHARGES_CACHE_LOCK = threading.Lock()
_MMFF94_CHARGES_CACHE_MAXSIZE = 128


def _mmff94_charge_cache_key(smiles: str, mol: Chem.Mol) -> tuple:
    return (
        smiles,
        tuple((a.GetAtomicNum(), a.GetFormalCharge()) for a in mol.GetAtoms()),
        tuple(
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType()))
            for b in mol.GetBonds()
        ),
    )


def _cache_mmff94_charges(smiles: str, mol: Chem.Mol, mmff_props) -> None:
    charges = (
        None
        if mmff_props is None
        else tuple(mmff_props.GetMMFFPartialCharge(i) for i in range(mol.GetNumAtoms()))
    )
    key = _mmff94_charge_cache_key(smiles, mol)
    with _MMFF94_CHARGES_CACHE_LOCK:
        if _MMFF94_CHARGES_CACHE_MAXSIZE <= 0:
            _MMFF94_CHARGES_CACHE.clear()
            return
        _MMFF94_CHARGES_CACHE[key] = charges
        _MMFF94_CHARGES_CACHE.move_to_end(key)
        while len(_MMFF94_CHARGES_CACHE) > _MMFF94_CHARGES_CACHE_MAXSIZE:
            _MMFF94_CHARGES_CACHE.popitem(last=False)


def _get_cached_mmff94_charges(smiles: str, mol: Chem.Mol):
    key = _mmff94_charge_cache_key(smiles, mol)
    with _MMFF94_CHARGES_CACHE_LOCK:
        cached = _MMFF94_CHARGES_CACHE.get(key, _CACHE_MISS)
        if cached is not _CACHE_MISS:
            _MMFF94_CHARGES_CACHE.move_to_end(key)
    return cached


@lru_cache(maxsize=128)
def _seeded_coordinates_cached(
    smiles: str, seed: int, conformer_execution=None
) -> tuple[np.ndarray, bool]:
    _LAST_FF_CONVERGED.value = False
    with use_conformer_execution(conformer_execution):
        coords = _generate_coordinates(smiles, seed)
    return coords, bool(getattr(_LAST_FF_CONVERGED, "value", False))


def _seeded_coordinates(smiles: str, seed: int, conformer_execution=None) -> np.ndarray:
    return _seeded_coordinates_cached(smiles, seed, conformer_execution)[0]


def _clear_seeded_coordinates_cache() -> None:
    global _SEEDED_COORDINATES_GENERATION
    _SEEDED_COORDINATES_GENERATION += 1
    with _MMFF94_CHARGES_CACHE_LOCK:
        _MMFF94_CHARGES_CACHE.clear()
    _seeded_coordinates_cached.cache_clear()


_seeded_coordinates.cache_info = _seeded_coordinates_cached.cache_info
_seeded_coordinates.cache_clear = _clear_seeded_coordinates_cache
_seeded_coordinates.cache_parameters = _seeded_coordinates_cached.cache_parameters
_seeded_coordinates.__wrapped__ = _seeded_coordinates_cached.__wrapped__


def _generate_coordinates(
    smiles: str, seed: Optional[int], conformer_execution=None
) -> np.ndarray:
    """Embedded and force-field cleaned coordinates in _smiles_to_mol atom order."""
    execution = (
        current_conformer_execution()
        if conformer_execution is None
        else conformer_execution
    )
    mol = _smiles_to_mol(smiles)
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    _cache_mmff94_charges(smiles, mol, mmff_props)
    coords = _embed_ligand(
        mol, smiles, seed=seed, execution=execution, mmff_props=mmff_props
    )
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.SetPositions(np.asarray(coords, dtype=np.float64))
    mol.AddConformer(conformer, assignId=True)
    converged = _forcefield_minimize(mol, steps=MINIMIZE_STEPS, mmff_props=mmff_props)
    _LAST_FF_CONVERGED.value = converged
    positions = mol.GetConformer().GetPositions()
    positions.setflags(write=False)
    return positions


def _conformer(smiles: str, seed: Optional[int], conformer_execution=None) -> Chem.Mol:
    """The molecule of smiles carrying one generated conformer."""
    execution = (
        current_conformer_execution()
        if conformer_execution is None
        else conformer_execution
    )
    mol = _smiles_to_mol(smiles)
    if seed is None:
        _LAST_FF_CONVERGED.value = False
        with use_conformer_execution(execution):
            coords = _generate_coordinates(smiles, seed)
        converged = bool(getattr(_LAST_FF_CONVERGED, "value", False))
    else:
        coords, converged = _seeded_coordinates_cached(smiles, seed, execution)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.SetPositions(np.array(coords, dtype=np.float64))
    mol.AddConformer(conformer, assignId=True)
    mol.SetBoolProp("_tmol_ff_converged", converged)
    return mol


# Partial charges
def _mmff94_partial_charges(
    mol: Chem.Mol, *, mmff_props=_UNSET
) -> Optional[list[float]]:
    props = (
        AllChem.MMFFGetMoleculeProperties(Chem.Mol(mol), mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    if props is None:
        return None
    return [props.GetMMFFPartialCharge(i) for i in range(mol.GetNumAtoms())]


_DEFAULT_MMFF94_PARTIAL_CHARGES = _mmff94_partial_charges


# Electronegativity equalization (Bultinck et al., J. Phys. Chem. A 2002, 106,
# 7895): per element (A, B); elements without their own row take the default.
_EEM_KAPPA = 0.529176
_EEM_DEFAULT = (0.20606, 1.31942)
_EEM_PARAMETERS = {
    "H": (0.20606, 1.31942),
    "Li": (0.36237, 0.65932),
    "B": (0.36237, 0.65932),
    "C": (0.36237, 0.65932),
    "N": (0.49279, 0.69038),
    "O": (0.73013, 1.08856),
    "F": (0.72052, 1.45328),
    "Na": (0.36237, 0.65932),
    "Mg": (0.36237, 0.65932),
    "Si": (0.36237, 0.65932),
    "P": (0.36237, 0.65932),
    "S": (0.62020, 0.41280),
    "Cl": (0.36237, 0.65932),
    "K": (0.36237, 0.65932),
    "Ca": (0.36237, 0.65932),
    "Fe": (0.36237, 0.65932),
    "Cu": (0.36237, 0.65932),
    "Zn": (0.36237, 0.65932),
    "Br": (0.70052, 1.09108),
    "I": (0.68052, 0.61328),
}


def _eem_partial_charges(mol: Chem.Mol) -> Optional[list[float]]:
    """EEM charges on the molecule's conformer, summing to its formal charge.

    Solves A_i + B_i q_i + kappa sum_j q_j / r_ij = chi for every atom i, with
    the q_i summing to the formal charge; None without a conformer.
    """
    if mol.GetNumConformers() == 0:
        return None
    n = mol.GetNumAtoms()
    xyz = mol.GetConformer().GetPositions()
    a, b = np.array(
        [_EEM_PARAMETERS.get(atom.GetSymbol(), _EEM_DEFAULT) for atom in mol.GetAtoms()]
    ).T
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    np.fill_diagonal(distance, 1.0)
    if not np.isfinite(distance).all() or np.any(distance <= 1e-8):
        return None
    system = np.zeros((n + 1, n + 1))
    system[:n, :n] = _EEM_KAPPA / distance
    np.fill_diagonal(system[:n, :n], b)
    system[:n, n] = -1.0
    system[n, :n] = 1.0
    rhs = np.append(-a, Chem.GetFormalCharge(mol))
    try:
        return np.linalg.solve(system, rhs)[:n].tolist()
    except np.linalg.LinAlgError:
        return None


def _usable(charges, mol: Chem.Mol) -> bool:
    """Complete, finite charges that sum to the molecule's formal charge."""
    return (
        charges is not None
        and len(charges) == mol.GetNumAtoms()
        and all(math.isfinite(q) for q in charges)
        and abs(sum(charges) - Chem.GetFormalCharge(mol)) <= _NET_CHARGE_TOLERANCE
    )


def _partial_charges(mol: Chem.Mol, smiles: str) -> tuple[str, list[float]]:
    """(mol2 charge_type, charges): MMFF94 where it types the molecule, else EEM.

    EEM charges are labelled USER_CHARGES: they are this generator's own
    charges and downstream must keep them, as it does MMFF94.

    Raises:
        ValueError: If neither model gives usable charges.
    """
    if _mmff94_partial_charges is _DEFAULT_MMFF94_PARTIAL_CHARGES:
        cached = _get_cached_mmff94_charges(smiles, mol)
    else:
        cached = _CACHE_MISS
    if cached is not _CACHE_MISS:
        charges = None if cached is None else list(cached)
    else:
        charges = _mmff94_partial_charges(mol)
    if _usable(charges, mol):
        return "MMFF94_CHARGES", charges
    charges = _eem_partial_charges(mol)
    if _usable(charges, mol):
        logger.warning(
            "MMFF94 cannot charge SMILES %r; using EEM charges, which are "
            "not directly comparable to MMFF94 charges.",
            smiles,
        )
        return "USER_CHARGES", charges
    raise ValueError(f"could not compute partial charges for SMILES {smiles!r}")


def mmff94_charges(mol: Chem.Mol) -> Optional[list[float]]:
    """Per-atom MMFF94 charges, indexed as mol indexes its atoms; None if unusable.

    MMFF94 charges are bond-charge increments, so no conformer is needed. No
    fallback model is taken here. Charges must be finite and conserve the
    molecule's formal charge; callers explicitly choose any alternative model.
    """
    try:
        charges = _mmff94_partial_charges(mol)
    except Exception as err:  # noqa: BLE001 - report and let the caller fall back
        logger.warning("MMFF94 charges unavailable: %s", err)
        return None
    return charges if _usable(charges, mol) else None


# Tripos atom and bond types
def _terminal_oxygens(atom: Chem.Atom) -> list[Chem.Atom]:
    return [
        n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8 and n.GetDegree() == 1
    ]


def _is_oxyanion_center(atom: Chem.Atom) -> bool:
    """A carboxylate carbon or a phosphate phosphorus with a charged terminal oxygen."""
    if atom.GetIsAromatic() or atom.GetAtomicNum() not in (6, 15):
        return False
    terminal = _terminal_oxygens(atom)
    return len(terminal) >= 2 and any(o.GetFormalCharge() < 0 for o in terminal)


def _is_amide_bond(bond: Chem.Bond, oxo=(8, 16)) -> bool:
    """A single C-N bond whose carbon is double bonded to an element in oxo."""
    if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic():
        return False
    pair = {
        bond.GetBeginAtom().GetAtomicNum(): bond.GetBeginAtom(),
        bond.GetEndAtom().GetAtomicNum(): bond.GetEndAtom(),
    }
    if set(pair) != {6, 7}:
        return False
    carbon = pair[6]
    return any(
        b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetOtherAtom(carbon).GetAtomicNum() in oxo
        for b in carbon.GetBonds()
    )


def _is_unsaturated(atom: Chem.Atom) -> bool:
    """Aromatic, or carrying a non-aromatic double or triple bond."""
    return atom.GetIsAromatic() or any(
        b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
        for b in atom.GetBonds()
    )


def _is_conjugated_nitrogen(atom: Chem.Atom) -> bool:
    """A nitrogen bonded to an unsaturated carbon or nitrogen."""
    return any(
        n.GetAtomicNum() in (6, 7) and _is_unsaturated(n) for n in atom.GetNeighbors()
    )


def _has_single_bonded_oxygen(atom: Chem.Atom) -> bool:
    return any(
        b.GetBondType() == Chem.BondType.SINGLE
        and b.GetOtherAtom(atom).GetAtomicNum() == 8
        for b in atom.GetBonds()
    )


def _has_bond(atom: Chem.Atom, bond_type) -> bool:
    return any(
        b.GetBondType() == bond_type and not b.GetIsAromatic() for b in atom.GetBonds()
    )


def _is_sp3_carbon(atom: Chem.Atom) -> bool:
    return (
        atom.GetAtomicNum() == 6
        and not atom.GetIsAromatic()
        and atom.GetHybridization() == Chem.HybridizationType.SP3
    )


_HYBRIDIZATION_SUFFIX = {
    Chem.HybridizationType.SP: "1",
    Chem.HybridizationType.SP2: "2",
    Chem.HybridizationType.SP3: "3",
}


def _carbon_type(atom: Chem.Atom) -> str:
    if atom.GetIsAromatic():
        return "C.ar"
    nitrogens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 7]
    if (
        len(nitrogens) == 3
        and atom.GetDegree() == 3
        and any(n.GetFormalCharge() > 0 for n in nitrogens)
    ):
        return "C.cat"
    return "C." + _HYBRIDIZATION_SUFFIX.get(atom.GetHybridization(), "3")


def _nitrogen_type(atom: Chem.Atom) -> str:
    if atom.GetIsAromatic():
        return "N.ar"
    if _has_bond(atom, Chem.BondType.TRIPLE):
        return "N.1"
    heavy = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
    if atom.GetFormalCharge() > 0 and atom.GetDegree() == 4:
        if any(n.GetAtomicNum() == 8 for n in heavy):
            return "N.3"
        if not any(_is_unsaturated(n) for n in heavy):
            return "N.4"
        return "N.pl3"
    if any(_is_amide_bond(b) for b in atom.GetBonds()):
        return "N.am"
    if atom.GetDegree() == 3:
        if _has_single_bonded_oxygen(atom) and _double_bond_partner(atom, 8) is None:
            return "N.3"
        iminium_carbon = _double_bond_partner(atom, 6)
        if iminium_carbon is not None:
            return "N.pl3" if _is_acyclic_guanidinium(iminium_carbon) else "N.2"
        if _has_bond(atom, Chem.BondType.DOUBLE) or _is_conjugated_nitrogen(atom):
            return "N.pl3"
        return "N.3"
    if _has_bond(atom, Chem.BondType.DOUBLE):
        return "N.2"
    return "N.3"


def _double_bond_partner(atom: Chem.Atom, element: int) -> Optional[Chem.Atom]:
    """The neighbor of the given element joined by a non-aromatic double bond, if any."""
    for b in atom.GetBonds():
        other = b.GetOtherAtom(atom)
        if (
            b.GetBondType() == Chem.BondType.DOUBLE
            and not b.GetIsAromatic()
            and other.GetAtomicNum() == element
        ):
            return other
    return None


def _is_acyclic_guanidinium(carbon: Chem.Atom) -> bool:
    """A chain carbon bonded to three nitrogens."""
    return (
        not carbon.IsInRing()
        and sum(n.GetAtomicNum() == 7 for n in carbon.GetNeighbors()) == 3
    )


def _is_enol_oxygen(atom: Chem.Atom) -> bool:
    """An O on a C or N double bonded to C or N; not beside an aromatic or C=O atom."""
    if any(
        n.GetIsAromatic()
        or (n.GetAtomicNum() == 6 and _double_bond_partner(n, 8) is not None)
        for n in atom.GetNeighbors()
    ):
        return False
    for n in atom.GetNeighbors():
        if n.GetAtomicNum() in (6, 7):
            if any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and not b.GetIsAromatic()
                and b.GetOtherAtom(n).GetAtomicNum() in (6, 7)
                for b in n.GetBonds()
            ):
                return True
    return False


def _oxygen_type(atom: Chem.Atom) -> str:
    if atom.GetIsAromatic():
        return "O.2"
    if atom.GetDegree() == 1:
        center = atom.GetNeighbors()[0]
        if center.GetAtomicNum() == 6 and _is_oxyanion_center(center):
            return "O.co2"
        if atom.GetFormalCharge() < 0 and not _is_sp3_carbon(center):
            return "O.co2"
    if _has_bond(atom, Chem.BondType.DOUBLE) or _is_enol_oxygen(atom):
        return "O.2"
    return "O.3"


def _sulfur_type(atom: Chem.Atom) -> str:
    terminal = _terminal_oxygens(atom)
    if any(o.GetFormalCharge() < 0 for o in terminal):
        return "S.3"
    mol = atom.GetOwningMol()
    n_oxo = sum(
        mol.GetBondBetweenAtoms(atom.GetIdx(), o.GetIdx()).GetBondType()
        == Chem.BondType.DOUBLE
        for o in terminal
    )
    if n_oxo == 1:
        return "S.O"
    if n_oxo >= 2:
        return "S.O2"
    if atom.GetIsAromatic() or _has_bond(atom, Chem.BondType.DOUBLE):
        return "S.2"
    return "S.3"


def _sybyl_atom_type(atom: Chem.Atom) -> str:
    """Tripos atom type from RDKit perception (aromaticity, hybridization, groups)."""
    z = atom.GetAtomicNum()
    if z == 1:
        return "H"
    if z == 6:
        return _carbon_type(atom)
    if z == 7:
        return _nitrogen_type(atom)
    if z == 8:
        return _oxygen_type(atom)
    if z == 16:
        return _sulfur_type(atom)
    if z == 15:
        return "P.3"
    return atom.GetSymbol()


def _sybyl_bond_type(bond: Chem.Bond) -> str:
    """Tripos bond type: ar for aromatic and oxyanion bonds, am for amides, else order."""
    if bond.GetIsAromatic():
        return "ar"
    for center, other in (
        (bond.GetBeginAtom(), bond.GetEndAtom()),
        (bond.GetEndAtom(), bond.GetBeginAtom()),
    ):
        if (
            other.GetAtomicNum() == 8
            and other.GetDegree() == 1
            and center.GetAtomicNum() == 6
            and _is_oxyanion_center(center)
        ):
            return "ar"
    if _is_amide_bond(bond, oxo=(8,)):
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        nitrogen = begin if begin.GetAtomicNum() == 7 else end
        if nitrogen.GetFormalCharge() == 0:
            return "am"
    return {
        Chem.BondType.SINGLE: "1",
        Chem.BondType.DOUBLE: "2",
        Chem.BondType.TRIPLE: "3",
    }.get(bond.GetBondType(), "1")


def _generic_atom_names(mol: Chem.Mol) -> list[str]:
    """<element><1-based per-element index>, in atom order."""
    counts: dict[str, int] = {}
    names = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        counts[symbol] = counts.get(symbol, 0) + 1
        names.append(f"{symbol}{counts[symbol]}")
    return names


def _write_mol2(mol: Chem.Mol, charges, charge_type: str) -> str:
    """Tripos mol2 text for mol's first conformer with the given partial charges."""
    positions = mol.GetConformer().GetPositions()
    names = _generic_atom_names(mol)
    lines = [
        "@<TRIPOS>MOLECULE",
        _MOL2_MOLECULE_NAME,
        f" {mol.GetNumAtoms()} {mol.GetNumBonds()} 0 0 0",
        "SMALL",
        charge_type,
        "",
        "@<TRIPOS>ATOM",
    ]
    for atom, name, (x, y, z), q in zip(mol.GetAtoms(), names, positions, charges):
        lines.append(
            f"{atom.GetIdx() + 1:7d} {name:<6s} {x:12.4f} {y:10.4f} {z:10.4f} "
            f"{_sybyl_atom_type(atom):<5s} {1:3d}  {_MOL2_SUBSTRUCTURE:<8s}{q:10.4f}"
        )
    charged = [a for a in mol.GetAtoms() if a.GetFormalCharge() != 0]
    if charged:
        lines.append("@<TRIPOS>UNITY_ATOM_ATTR")
        for atom in charged:
            lines.append(f"{atom.GetIdx() + 1} 1")
            lines.append(f"charge {atom.GetFormalCharge()}")
    lines.append("@<TRIPOS>BOND")
    for bond in mol.GetBonds():
        lines.append(
            f"{bond.GetIdx() + 1:6d}{bond.GetBeginAtomIdx() + 1:6d}"
            f"{bond.GetEndAtomIdx() + 1:6d}{_sybyl_bond_type(bond):>5s}"
        )
    return "\n".join(lines) + "\n\n"


def smiles_to_charged_mol2(
    smiles: str, *, seed: Optional[int] = None, conformer_execution=None
) -> ChargedMol2:
    """Parse a SMILES, 3D-embed, charge, and name atoms; return the mol2 and charges.

    Coordinates come from the distance-geometry builder plus a short MMFF94 (or
    UFF) cleanup; MMFF94 charges are topological, so the conformer does not
    affect them, but the EEM fallback's do. Atoms keep SMILES order with hydrogens appended.

    Args:
        seed: Fixed RNG seed for reproducible coordinates; None is random.

    Raises:
        ValueError: If RDKit rejects the chemistry, 3D generation fails, or no
            partial charges can be computed.
    """
    smiles = _normalize_azide(smiles)
    try:
        mol = _conformer(smiles, seed, conformer_execution=conformer_execution)
    except Exception as exc:
        raise ValueError(
            f"failed to generate 3D coordinates for SMILES {smiles!r}"
        ) from exc
    charge_type, charges = _partial_charges(mol, smiles)
    ff_converged = bool(
        mol.HasProp("_tmol_ff_converged") and mol.GetBoolProp("_tmol_ff_converged")
    )
    return ChargedMol2(
        mol2=_write_mol2(mol, charges, charge_type),
        formal_charges=tuple(a.GetFormalCharge() for a in mol.GetAtoms()),
        partial_charges=tuple(float(q) for q in charges),
        ff_converged=ff_converged,
    )
