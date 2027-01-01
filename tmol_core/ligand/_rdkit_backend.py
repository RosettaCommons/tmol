"""Ligand chemistry from SMILES with RDKit (3D conformers, charges, Tripos mol2)."""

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
from rdkit.Chem import AllChem, BondType

from tmol_core.ligand._conformer_generation import _embed_ligand
from tmol_core.ligand.execution import (
    current_conformer_execution,
    use_conformer_execution,
)

logger = logging.getLogger(__name__)

MINIMIZE_STEPS = 400

_UNSET, _CACHE_MISS = object(), object()
_LAST_FF_CONVERGED = threading.local()
_NET_CHARGE_TOLERANCE, _MOL2_MOLECULE_NAME, _MOL2_SUBSTRUCTURE = 1e-3, "*****", "UNL1"


@dataclass(frozen=True)
class ChargedMol2:
    """A generated ligand: mol2 text plus exact formal and partial charges."""

    mol2: str
    formal_charges: tuple[int, ...]
    partial_charges: tuple[float, ...]
    ff_converged: bool = False


def _source_atom_order_from_mapped_smiles(smiles: str) -> Optional[tuple[int, ...]]:
    """Heavy-atom source indices in SMILES/mol2 order, or None if one is unmapped."""
    if (mol := Chem.MolFromSmiles(smiles.replace("N=[N]=N", "N=[N+]=[N-]"))) is None:
        return None
    order = tuple(
        a.GetAtomMapNum() - 1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1
    )
    return None if any(i < 0 for i in order) else order


def _smiles_to_mol(smiles: str) -> Chem.Mol:
    """Sanitized molecule with explicit hydrogens appended after the heavy atoms."""
    if (mol := Chem.MolFromSmiles(smiles)) is None:
        raise ValueError(f"could not parse ligand chemistry for SMILES {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.AddHs(mol)


def _forcefield_minimize(mol: Chem.Mol, *, steps: int, mmff_props=_UNSET) -> bool:
    """Minimize in place while holding untyped/hypervalent centers and neighbors."""
    centers = {a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() in (5, 6)}
    props = (
        AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props is not None else None
    if props is None:
        n_atoms = mol.GetNumAtoms()
        untyped = {
            i for i in range(n_atoms) if AllChem.GetUFFVdWParams(mol, i, i) is None
        }
        if len(untyped) < n_atoms:
            try:
                ff = AllChem.UFFGetMoleculeForceField(mol)
            except RuntimeError:
                pass
        if ff is not None and untyped:
            logger.warning(
                "no force field types atoms %s; holding them and their neighbors at "
                "their built positions",
                sorted(i + 1 for i in untyped),
            )
        centers |= untyped
    del props
    if ff is None:
        raise ValueError("no force field could minimize the ligand")
    for i in {
        idx
        for c in centers
        for idx in (c, *(n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors()))
    }:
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


def _uncached_coordinates(smiles, seed, conformer_execution):
    _LAST_FF_CONVERGED.value = False
    with use_conformer_execution(conformer_execution):
        coords = _generate_coordinates(smiles, seed)
    return coords, bool(getattr(_LAST_FF_CONVERGED, "value", False))


@lru_cache(maxsize=128)
def _seeded_coordinates_cached(
    smiles: str, seed: int, conformer_execution=None
) -> tuple[np.ndarray, bool]:
    return _uncached_coordinates(smiles, seed, conformer_execution)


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


def _attach_conformer(mol: Chem.Mol, coords) -> None:
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.SetPositions(np.asarray(coords, dtype=np.float64))
    mol.AddConformer(conformer, assignId=True)


def _resolve_exec(exe):
    return current_conformer_execution() if exe is None else exe


def _generate_coordinates(
    smiles: str, seed: Optional[int], conformer_execution=None
) -> np.ndarray:
    """Embedded and force-field cleaned coordinates in _smiles_to_mol atom order."""
    exe, mol = _resolve_exec(conformer_execution), _smiles_to_mol(smiles)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    _cache_mmff94_charges(smiles, mol, props)
    _attach_conformer(
        mol, _embed_ligand(mol, smiles, seed=seed, execution=exe, mmff_props=props)
    )
    _LAST_FF_CONVERGED.value = _forcefield_minimize(
        mol, steps=MINIMIZE_STEPS, mmff_props=props
    )
    positions = mol.GetConformer().GetPositions()
    positions.setflags(write=False)
    return positions


def _conformer(smiles: str, seed: Optional[int], conformer_execution=None) -> Chem.Mol:
    """The molecule of smiles carrying one generated conformer."""
    exe, mol = _resolve_exec(conformer_execution), _smiles_to_mol(smiles)
    fn = _uncached_coordinates if seed is None else _seeded_coordinates_cached
    coords, converged = fn(smiles, seed, exe)
    _attach_conformer(mol, coords)
    mol.SetBoolProp("_tmol_ff_converged", converged)
    return mol


def _mmff94_partial_charges(
    mol: Chem.Mol, *, mmff_props=_UNSET
) -> Optional[list[float]]:
    props = (
        AllChem.MMFFGetMoleculeProperties(Chem.Mol(mol), mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    return (
        None
        if props is None
        else [props.GetMMFFPartialCharge(i) for i in range(mol.GetNumAtoms())]
    )


_DEFAULT_MMFF94_PARTIAL_CHARGES = _mmff94_partial_charges
_EEM_KAPPA = 0.529176
_EEM_DEFAULT = (0.20606, 1.31942)
_EEM_CARBON_LIKE = (0.36237, 0.65932)
_EEM_PARAMETERS = {
    "H": _EEM_DEFAULT,
    "N": (0.49279, 0.69038),
    "O": (0.73013, 1.08856),
    "F": (0.72052, 1.45328),
    "S": (0.62020, 0.41280),
    "Br": (0.70052, 1.09108),
    "I": (0.68052, 0.61328),
    **dict.fromkeys(
        ("Li", "B", "C", "Na", "Mg", "Si", "P", "Cl", "K", "Ca", "Fe", "Cu", "Zn"),
        _EEM_CARBON_LIKE,
    ),
}


def _eem_partial_charges(mol: Chem.Mol) -> Optional[list[float]]:
    """EEM charges on the molecule's conformer summing to formal charge, or None."""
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
    system[:n, n], system[n, :n] = -1.0, 1.0
    try:
        return np.linalg.solve(system, np.append(-a, Chem.GetFormalCharge(mol)))[
            :n
        ].tolist()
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
    """(mol2 charge_type, charges): MMFF94 where it types the molecule, else EEM."""
    cached = _CACHE_MISS
    if _mmff94_partial_charges is _DEFAULT_MMFF94_PARTIAL_CHARGES:
        key = _mmff94_charge_cache_key(smiles, mol)
        with _MMFF94_CHARGES_CACHE_LOCK:
            cached = _MMFF94_CHARGES_CACHE.get(key, _CACHE_MISS)
            if cached is not _CACHE_MISS:
                _MMFF94_CHARGES_CACHE.move_to_end(key)
        del key
    charges = (
        _mmff94_partial_charges(mol)
        if cached is _CACHE_MISS
        else (None if cached is None else list(cached))
    )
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
    """Per-atom MMFF94 charges, indexed as mol indexes its atoms; None if unusable."""
    try:
        charges = _mmff94_partial_charges(mol)
    except Exception as err:  # noqa: BLE001 - report and let the caller fall back
        logger.warning("MMFF94 charges unavailable: %s", err)
        return None
    return charges if _usable(charges, mol) else None


def _terminal_oxygens(atom: Chem.Atom) -> list[Chem.Atom]:
    return [
        n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8 and n.GetDegree() == 1
    ]


def _is_oxyanion_center(atom: Chem.Atom) -> bool:
    return (
        not atom.GetIsAromatic()
        and atom.GetAtomicNum() in (6, 15)
        and len(terminal := _terminal_oxygens(atom)) >= 2
        and any(o.GetFormalCharge() < 0 for o in terminal)
    )


def _is_amide_bond(bond: Chem.Bond, oxo=(8, 16)) -> bool:
    if bond.GetBondType() != BondType.SINGLE or bond.GetIsAromatic():
        return False
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if {a.GetAtomicNum(), b.GetAtomicNum()} != {6, 7}:
        return False
    c = a if a.GetAtomicNum() == 6 else b
    return any(
        bd.GetBondType() == BondType.DOUBLE and bd.GetOtherAtom(c).GetAtomicNum() in oxo
        for bd in c.GetBonds()
    )


def _bonds_of(
    atom: Chem.Atom, bond_type, elems=None, *, non_aromatic: bool = True
) -> list[Chem.Atom]:
    out = [
        b.GetOtherAtom(atom)
        for b in atom.GetBonds()
        if b.GetBondType() == bond_type and not (non_aromatic and b.GetIsAromatic())
    ]
    return out if elems is None else [a for a in out if a.GetAtomicNum() in elems]


_HYBRIDIZATION_SUFFIX = {
    Chem.HybridizationType.SP: "1",
    Chem.HybridizationType.SP2: "2",
    Chem.HybridizationType.SP3: "3",
}


def _sybyl_atom_type(atom: Chem.Atom) -> str:  # noqa: C901
    """Tripos atom type from RDKit perception (aromaticity, hybridization, groups)."""
    z = atom.GetAtomicNum()
    if z in (1, 15):
        return "H" if z == 1 else "P.3"
    if z == 6:
        if atom.GetIsAromatic():
            return "C.ar"
        ns = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 7]
        if (
            len(ns) == 3
            and atom.GetDegree() == 3
            and any(n.GetFormalCharge() > 0 for n in ns)
        ):
            return "C.cat"
        return "C." + _HYBRIDIZATION_SUFFIX.get(atom.GetHybridization(), "3")
    if z == 7:
        if atom.GetIsAromatic():
            return "N.ar"
        if _bonds_of(atom, BondType.TRIPLE):
            return "N.1"
        deg, nbs = atom.GetDegree(), atom.GetNeighbors()
        dbl = _bonds_of(atom, BondType.DOUBLE)

        def unsat(a):
            return a.GetIsAromatic() or any(
                b.GetBondType() in (BondType.DOUBLE, BondType.TRIPLE)
                for b in a.GetBonds()
            )

        if atom.GetFormalCharge() > 0 and deg == 4:
            heavy = [n for n in nbs if n.GetAtomicNum() > 1]
            if any(n.GetAtomicNum() == 8 for n in heavy):
                return "N.3"
            return "N.pl3" if any(map(unsat, heavy)) else "N.4"
        if any(_is_amide_bond(b) for b in atom.GetBonds()):
            return "N.am"
        if deg == 3:
            if _bonds_of(atom, BondType.SINGLE, (8,), non_aromatic=False) and not any(
                a.GetAtomicNum() == 8 for a in dbl
            ):
                return "N.3"
            if c := next((a for a in dbl if a.GetAtomicNum() == 6), None):
                is_guan = (
                    not c.IsInRing()
                    and sum(n.GetAtomicNum() == 7 for n in c.GetNeighbors()) == 3
                )
                return "N.pl3" if is_guan else "N.2"
            if dbl or any(n.GetAtomicNum() in (6, 7) and unsat(n) for n in nbs):
                return "N.pl3"
            return "N.3"
        return "N.2" if dbl else "N.3"
    if z == 8:
        if atom.GetIsAromatic():
            return "O.2"
        nbs = atom.GetNeighbors()
        if atom.GetDegree() == 1:
            c = nbs[0]
            sp3_c = (
                c.GetAtomicNum() == 6
                and not c.GetIsAromatic()
                and c.GetHybridization() == Chem.HybridizationType.SP3
            )
            if (c.GetAtomicNum() == 6 and _is_oxyanion_center(c)) or (
                atom.GetFormalCharge() < 0 and not sp3_c
            ):
                return "O.co2"
        if _bonds_of(atom, BondType.DOUBLE):
            return "O.2"
        is_enol = not any(
            n.GetIsAromatic()
            or (n.GetAtomicNum() == 6 and _bonds_of(n, BondType.DOUBLE, (8,)))
            for n in nbs
        ) and any(
            n.GetAtomicNum() in (6, 7) and _bonds_of(n, BondType.DOUBLE, (6, 7))
            for n in nbs
        )
        return "O.2" if is_enol else "O.3"
    if z == 16:
        if any(o.GetFormalCharge() < 0 for o in _terminal_oxygens(atom)):
            return "S.3"
        dbl_all = _bonds_of(atom, BondType.DOUBLE, non_aromatic=False)
        if n_oxo := sum(a.GetAtomicNum() == 8 and a.GetDegree() == 1 for a in dbl_all):
            return "S.O" if n_oxo == 1 else "S.O2"
        return (
            "S.2" if atom.GetIsAromatic() or _bonds_of(atom, BondType.DOUBLE) else "S.3"
        )
    return atom.GetSymbol()


def _sybyl_bond_type(bond: Chem.Bond) -> str:
    """Tripos bond type: ar for aromatic and oxyanion bonds, am for amides, else order."""
    if bond.GetIsAromatic():
        return "ar"
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if any(
        o.GetAtomicNum() == 8
        and o.GetDegree() == 1
        and c.GetAtomicNum() == 6
        and _is_oxyanion_center(c)
        for c, o in ((a, b), (b, a))
    ):
        return "ar"
    if (
        _is_amide_bond(bond, oxo=(8,))
        and (a if a.GetAtomicNum() == 7 else b).GetFormalCharge() == 0
    ):
        return "am"
    return {BondType.DOUBLE: "2", BondType.TRIPLE: "3"}.get(bond.GetBondType(), "1")


def _write_mol2(mol: Chem.Mol, charges, charge_type: str) -> str:
    """Tripos mol2 text for mol's first conformer with the given partial charges."""
    positions, counts = mol.GetConformer().GetPositions(), {}
    lines = [
        f"@<TRIPOS>MOLECULE\n{_MOL2_MOLECULE_NAME}\n"
        f" {mol.GetNumAtoms()} {mol.GetNumBonds()} 0 0 0\nSMALL",
        charge_type,
        "\n@<TRIPOS>ATOM",
    ]
    for atom, (x, y, z), q in zip(mol.GetAtoms(), positions, charges):
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        lines.append(
            f"{atom.GetIdx() + 1:7d} {f'{sym}{counts[sym]}':<6s} "
            f"{x:12.4f} {y:10.4f} {z:10.4f} {_sybyl_atom_type(atom):<5s} "
            f"{1:3d}  {_MOL2_SUBSTRUCTURE:<8s}{q:10.4f}"
        )
    if charged := [a for a in mol.GetAtoms() if a.GetFormalCharge() != 0]:
        lines.append("@<TRIPOS>UNITY_ATOM_ATTR")
        lines.extend(
            f"{a.GetIdx() + 1} 1\ncharge {a.GetFormalCharge()}" for a in charged
        )
    lines.append("@<TRIPOS>BOND")
    lines.extend(
        f"{b.GetIdx() + 1:6d}{b.GetBeginAtomIdx() + 1:6d}"
        f"{b.GetEndAtomIdx() + 1:6d}{_sybyl_bond_type(b):>5s}"
        for b in mol.GetBonds()
    )
    return "\n".join(lines) + "\n\n"


def smiles_to_charged_mol2(
    smiles: str, *, seed: Optional[int] = None, conformer_execution=None
) -> ChargedMol2:
    """Parse a SMILES, 3D-embed, charge, and name atoms; return the mol2 and charges.

    Args:
        seed: Fixed RNG seed for reproducible coordinates; None is random.

    Raises:
        ValueError: If RDKit rejects the chemistry, 3D generation fails, or no
            partial charges can be computed.
    """
    smiles = smiles.replace("N=[N]=N", "N=[N+]=[N-]")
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
