"""Atom type assignment for ligand atoms.

Assigns Rosetta generic_potential atom types to atoms in an RDKit Mol.
The classification logic is a faithful port of Rosetta's AtomTypeClassifier
(from mol2genparams / generic_potential) and produces identical atom types
and atom names, including the polar-carbon modifier and the Rosetta hydrogen
naming convention (H<bonded_element><count>).
"""

import logging
import math
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from rdkit import Chem

from tmol_core.ligand._chemistry_tables import _get_polar_classes

logger = logging.getLogger(__name__)


# Rosetta hybridization convention (matches mol2genparams)
HYB_SP = 1
HYB_SP2 = 2
HYB_SP3 = 3
HYB_AMIDE = 8
HYB_AROMATIC = 9

# Rosetta Types.CONJUGATING_ACLASSES
_CONJUGATING_ATOM_CLASSES = frozenset(
    "CD CD1 CD2 CR CDp CRp Nad Nin Nim Ngu1 Ngu2 NG2 NG21 NG22 Nad3 Ofu OG2 Ssl SG2".split()
)

_HYB_MAP = {Chem.HybridizationType.SP: HYB_SP, Chem.HybridizationType.SP2: HYB_SP2}


class AtomTypeAssignment(NamedTuple):
    """Atom-type result for a single atom: name, type, element, and index."""

    atom_name: str
    atom_type: str
    element: str
    index: int


@dataclass
class RosettaTypingState:
    """Precomputed state consumed by Rosetta-style classifiers."""

    source_subtype_by_idx: dict[int, str]
    hyb_by_idx: dict[int, int]
    atms_aro: set[int] = field(default_factory=set)
    atms_strained: set[int] = field(default_factory=set)
    rings: list[tuple[int, ...]] = field(default_factory=list)
    ring_membership_by_idx: dict[int, set[int]] = field(default_factory=dict)
    neighbor_counts_by_idx: dict[int, tuple[int, int, int, int, int, int]] = field(
        default_factory=dict
    )


# Tripos and GAFF/Rosetta SPECIAL_HYBRIDS grouped by their perceived hybridization.
_SUBTYPE_HYB_MAP = {
    subtype: code
    for code, subtypes in (
        (HYB_AROMATIC, "ar ca na"),
        (
            HYB_SP2,
            "aro 2 pl3 cat co2 o c c2 cc cd ce cf cp cx cz n nb nc nd ne nf no n2 s4",
        ),
        (HYB_SP, "1 c1 ch cg n1"),
        (HYB_SP3, "3 4 c3 cy n3 n4 n.4 os oh s ss sh"),
        (HYB_AMIDE, "am"),
        (5, "o2 s.o2 s6 sy"),
        (0, "nh"),
    )
    for subtype in subtypes.split()
}


_SANITIZE_ERRORS = (
    Chem.rdchem.KekulizeException,
    Chem.rdchem.AtomKekulizeException,
    Chem.rdchem.AtomValenceException,
)


def _sanitize_tolerant(mol: Chem.Mol) -> None:
    """Run ``Chem.SanitizeMol`` with a Kekulé/valence-tolerant fallback."""
    from tmol_core.ligand._rdkit_mol import (
        _normalize_non_ring_aromatic_bonds,
        _source_carried_kekule,
        _source_has_aromatic_annotations,
    )

    if _source_carried_kekule(mol) or _source_has_aromatic_annotations(mol):
        ops = Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY
        for normalize in (False, True):
            if normalize:
                _normalize_non_ring_aromatic_bonds(mol)
            try:
                Chem.SanitizeMol(mol, sanitizeOps=ops)
                return
            except _SANITIZE_ERRORS:
                pass
    try:
        Chem.SanitizeMol(mol)
    except _SANITIZE_ERRORS:
        _normalize_non_ring_aromatic_bonds(mol)
        ops = (
            Chem.SANITIZE_ALL
            ^ Chem.SANITIZE_KEKULIZE
            ^ Chem.SANITIZE_SETAROMATICITY
            ^ Chem.SANITIZE_PROPERTIES
        )
        Chem.SanitizeMol(mol, sanitizeOps=ops)


def _hyb_from_atom_and_subtype(atom: Chem.Atom, subtype: str) -> int:
    """Map subtype + atom perception to Rosetta-style hybridization code."""
    hyb = _SUBTYPE_HYB_MAP.get(subtype.lower())
    if hyb is not None:
        return hyb
    if atom.GetIsAromatic():
        return HYB_AROMATIC
    return _HYB_MAP.get(atom.GetHybridization(), HYB_SP3)


def _is_ring_planar(
    mol: Chem.Mol, ring: tuple[int, ...], threshold: float = 1.0e-2
) -> bool:
    """Rosetta-like planarity gate for long aromatic rings."""
    if mol.GetNumConformers() == 0 or len(ring) < 3:
        return False
    conf = mol.GetConformer()
    xyz = np.asarray(
        [tuple(conf.GetAtomPosition(idx)) for idx in ring], dtype=np.float64
    )
    xyz -= xyz.mean(axis=0)
    return float(np.linalg.eigvalsh(np.cov(xyz, rowvar=False)).min()) <= threshold


def _dihedral_deg(conf: Chem.Conformer | None, i: int, j: int, k: int, m: int) -> float:
    """Return signed dihedral angle in degrees for four atom indices."""
    if conf is None:
        return 180.0
    p1, p2, p3, p4 = (
        np.asarray(tuple(conf.GetAtomPosition(idx)), dtype=np.float64)
        for idx in (i, j, k, m)
    )
    b0, b1, b2 = p1 - p2, p3 - p2, p4 - p3
    b1n = float(np.linalg.norm(b1))
    if b1n < 1.0e-8:
        return 180.0
    b1u = b1 / b1n
    v, w = np.cross(b0, b1u), np.cross(b2, b1u)
    nv, nw = float(np.linalg.norm(v)), float(np.linalg.norm(w))
    if nv < 1.0e-8 or nw < 1.0e-8:
        return 180.0
    v /= nv
    w /= nw
    x = max(-1.0, min(1.0, float(np.dot(v, w))))
    y = float(np.dot(np.cross(v, w), b1u))
    return math.degrees(math.atan2(y, x))


def _assign_missing_hybridization(  # noqa: C901
    mol: Chem.Mol, hyb_by_idx: dict[int, int], atms_aro: set[int]
) -> None:
    """Port Rosetta assign_hybridization_if_missing for hyb==0 cases."""
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if hyb_by_idx.get(idx) != 0:
            continue
        attached_to_aro = False
        attached_to_nonaro = False
        n_h_attached = 0
        for nbr in atom.GetNeighbors():
            if nbr.GetIdx() in atms_aro:
                attached_to_aro = True
            elif nbr.GetAtomicNum() == 1:
                n_h_attached += 1
            else:
                attached_to_nonaro = True
        if atom.GetAtomicNum() == 7 and attached_to_aro:
            hyb_by_idx[idx] = (
                HYB_SP2 if (n_h_attached == 2 or not attached_to_nonaro) else HYB_SP3
            )
            continue
        neigh = [n.GetIdx() for n in atom.GetNeighbors()][:3]
        if len(neigh) < 3:
            hyb_by_idx[idx] = HYB_SP2
            continue
        imp = abs(_dihedral_deg(conf, neigh[0], neigh[1], neigh[2], idx))
        hyb_by_idx[idx] = HYB_SP2 if imp < 10.0 else HYB_SP3


def _is_rosetta_aromatic_ring(
    mol: Chem.Mol, ring: tuple[int, ...], hyb_by_idx: dict[int, int]
) -> bool:
    """Mirror Rosetta `classify_ring_type` aromatic eligibility."""
    ring_size = len(ring)
    if ring_size <= 4:
        return False
    if ring_size > 6:
        return _is_ring_planar(mol, ring)

    if ring_size == 6:
        return all(hyb_by_idx[i] != HYB_SP3 for i in ring)
    # Five-membered exception: all sp3 atoms are O/S, or exactly two sp2 N.
    return (
        all(
            hyb_by_idx[i] != HYB_SP3 or mol.GetAtomWithIdx(i).GetAtomicNum() in (8, 16)
            for i in ring
        )
        or sum(
            hyb_by_idx[i] == HYB_SP2 and mol.GetAtomWithIdx(i).GetAtomicNum() == 7
            for i in ring
        )
        == 2
    )


def _build_rosetta_typing_state(mol: Chem.Mol) -> RosettaTypingState:
    """Construct Rosetta-like typing state consumed by all classifiers."""
    from tmol_core.ligand._rdkit_mol import _source_subtype

    source_subtype_by_idx: dict[int, str] = {}
    hyb_by_idx: dict[int, int] = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        subtype = _source_subtype(atom)
        source_subtype_by_idx[idx] = subtype
        hyb_by_idx[idx] = _hyb_from_atom_and_subtype(atom, subtype)

    # Rosetta's ring construction is conservative (cycle-edge based),
    # closer to RDKit's canonical SSSR than SymmSSSR's expanded set.
    # Using AtomRings here avoids over-marking aromatic ring membership
    # on bridged/fused systems, which directly affects Nin/Ofu typing.
    rings = list(mol.GetRingInfo().AtomRings())

    ring_membership_by_idx: dict[int, set[int]] = {}
    atms_strained: set[int] = set()
    atms_aro: set[int] = set()
    for ring_id, ring in enumerate(rings):
        ring_size = len(ring)
        for idx in ring:
            ring_membership_by_idx.setdefault(idx, set()).add(ring_id)
        if ring_size <= 4:
            atms_strained.update(ring)
        if _is_rosetta_aromatic_ring(mol, ring, hyb_by_idx):
            atms_aro.update(ring)

    # The initial aromatic set informs missing (e.g. nh) hybridizations.
    if 0 in hyb_by_idx.values():
        _assign_missing_hybridization(mol, hyb_by_idx, atms_aro)
        atms_aro = {
            i
            for ring in rings
            if _is_rosetta_aromatic_ring(mol, ring, hyb_by_idx)
            for i in ring
        }

    return RosettaTypingState(
        source_subtype_by_idx=source_subtype_by_idx,
        hyb_by_idx=hyb_by_idx,
        atms_aro=atms_aro,
        atms_strained=atms_strained,
        rings=rings,
        ring_membership_by_idx=ring_membership_by_idx,
        neighbor_counts_by_idx={
            atom.GetIdx(): _neighbor_counts(atom) for atom in mol.GetAtoms()
        },
    )


def _state_for_atom(
    atom: Chem.Atom, state: RosettaTypingState | None
) -> RosettaTypingState:
    """Return ``state`` or construct one lazily from ``atom.GetOwningMol()``."""
    return (
        state if state is not None else _build_rosetta_typing_state(atom.GetOwningMol())
    )


def _prepare_mol_for_typing(mol: Chem.Mol) -> Chem.Mol:
    """Normalize RDKit perception (explicit H, sanitization, rings, stereo)."""
    from tmol_core.ligand._rdkit_mol import _source_carried_kekule

    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol, addCoords=mol.GetNumConformers() > 0)
    _sanitize_tolerant(mol)
    if _source_carried_kekule(mol):
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except (Chem.rdchem.KekulizeException, Chem.rdchem.AtomKekulizeException):
            pass
    Chem.GetSSSR(mol)
    if mol.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(mol)
    else:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def _neighbor_counts(
    atom: Chem.Atom, state: RosettaTypingState | None = None
) -> tuple[int, int, int, int, int, int]:
    """Return (nC, nH, nO, nN, nS, ntot) for neighbors of atom."""
    if state is not None:
        idx = atom.GetIdx()
        if idx in state.neighbor_counts_by_idx:
            return state.neighbor_counts_by_idx[idx]

    neighbors = [n.GetAtomicNum() for n in atom.GetNeighbors()]
    return (
        neighbors.count(6),
        neighbors.count(1),
        neighbors.count(8),
        neighbors.count(7),
        neighbors.count(16),
        len(neighbors),
    )


def _get_hyb(atom: Chem.Atom, state: RosettaTypingState | None = None) -> int:
    """Map RDKit hybridization to Rosetta mol2 convention.

    Returns: 1=sp, 2=sp2, 3=sp3, 9=aromatic.
    Aromatic is checked first via GetIsAromatic(); other hybridizations
    map through _HYB_MAP with sp3 (3) as the default for unknown types.
    """
    if state is not None:
        idx = atom.GetIdx()
        if idx in state.hyb_by_idx:
            return state.hyb_by_idx[idx]

    from tmol_core.ligand._rdkit_mol import _source_subtype

    return _hyb_from_atom_and_subtype(atom, _source_subtype(atom))


def _has_sp2_oxygen_neighbor(
    atom: Chem.Atom, state: RosettaTypingState | None = None
) -> bool:
    """Rosetta amide proxy: carbon attached to any O(sp2) neighbor."""
    for bond in atom.GetBonds():
        nbr = bond.GetOtherAtom(atom)
        if nbr.GetAtomicNum() == 8 and _get_hyb(nbr, state) == 2:
            return True
    return False


# ---------------------------------------------------------------------------
# Per-element classifiers — ported 1:1 from Rosetta AtomTypeClassifier
# ---------------------------------------------------------------------------


_H_TYPE_BY_NEIGHBOR_Z = {7: "HN", 8: "HO", 16: "HS"}
_HALOGEN_BASE_BY_Z = {9: "F", 17: "Cl", 35: "Br", 53: "I"}


def _classify_H(
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify hydrogen atom type from its bonded heavy atom."""
    state = _state_for_atom(atom, state)
    for nbr in atom.GetNeighbors():
        z = nbr.GetAtomicNum()
        if z == 6:
            return "HR" if _get_hyb(nbr, state) == 9 else "HC"
        return _H_TYPE_BY_NEIGHBOR_Z.get(z, "HG")
    return "HG"


def _classify_C(  # noqa: C901
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify carbon atom type using Rosetta-like rules."""
    state = _state_for_atom(atom, state)
    hyb = _get_hyb(atom, state)
    nbonds = atom.GetDegree()
    nC, nH, nO, nN, nS, ntot = _neighbor_counts(atom, state)

    sub = state.source_subtype_by_idx.get(atom.GetIdx(), "")
    if sub == "ar" or (not sub and hyb == HYB_AROMATIC):
        prefix = "CR"
    elif atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED or nbonds == 4:
        prefix = "CS"
    elif nbonds == 3:
        prefix = "CD"
    elif nbonds <= 2:
        prefix = "CT"
    else:
        return "CS"

    if prefix == "CS" and atom.GetIdx() in state.atms_strained:
        return "CSQ"
    if prefix == "CS" and nH == 4:
        raise ValueError(
            "Methane needs an explicit parameter set: the Rosetta generic "
            "potential has no CS4 atom type"
        )
    if prefix in ("CS", "CD") and nH > 0:
        return f"{prefix}{nH}"
    return prefix


def _classify_N_hetero(  # noqa: C901
    atom: Chem.Atom,
    hyb: int,
    nC: int,
    nH: int,
    nO: int,
    nN: int,
    ntot: int,
    state: RosettaTypingState | None = None,
) -> str:
    """Classify nitrogen with non-C/H neighbors (lone pairs, heteroatoms)."""
    state = _state_for_atom(atom, state)

    if hyb == 3:
        return _sp3_n_type(nH, ntot)

    if hyb in (2, 8, 9):
        if nO >= 2:
            return "NG2"
        if nH == 0 and nN >= 1:
            # Rosetta AtomTypeClassifier assigns Nad3 for hetero-connected
            # sp2/aromatic N with no H and at least one N neighbor.
            return "Nad3"
        if nH == 0:
            return "NG2"
        if nH == 1:
            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() == 6 and _get_hyb(nbr, state) == 2:
                    if _has_sp2_oxygen_neighbor(nbr, state):
                        return "Nad"
            return "NG21"
        return "NG22"

    return "NG2"


def _n_sp2_context_flags(
    atom: Chem.Atom, state: RosettaTypingState | None = None
) -> tuple[bool, bool, int]:
    """Return (is_amide, is_guanidinium, nCaro_like) around an sp2 N."""
    state = _state_for_atom(atom, state)
    is_guanidinium = False
    is_amide = False
    nCaro = 0

    for nbr in atom.GetNeighbors():
        if nbr.GetAtomicNum() != 6:
            continue
        nbr_hyb = _get_hyb(nbr, state)
        if nbr_hyb in (2, 9):
            nCaro += 1
            nOsp2_j = 0
            nNsp2_j = 0
            for nbr_k in nbr.GetNeighbors():
                if nbr_k.GetIdx() == atom.GetIdx():
                    continue
                if nbr_k.GetAtomicNum() == 8 and _get_hyb(nbr_k, state) == 2:
                    nOsp2_j += 1
                elif nbr_k.GetAtomicNum() == 7 and _get_hyb(nbr_k, state) in (2, 8, 9):
                    nNsp2_j += 1
            if nOsp2_j == 1:
                is_amide = True
            if nNsp2_j == 2:
                is_guanidinium = True

    return is_amide, is_guanidinium, nCaro


def _sp3_n_type(nH: int, degree: int) -> str:
    if nH == 0:
        return "NG3"
    return "Nam2" if degree <= 3 else "Nam"


def _sp2_n_type(nH: int) -> str:
    return "NG2" if nH == 0 else "NG21" if nH == 1 else "NG22"


def _classify_N_sp2(  # noqa: C901
    atom: Chem.Atom, nC: int, nH: int, state: RosettaTypingState | None = None
) -> str:
    """Classify sp2 nitrogen connected only to C/H."""
    state = _state_for_atom(atom, state)
    is_amide, is_guanidinium, nCaro = _n_sp2_context_flags(atom, state)

    if is_amide:
        if nC == 3:
            return "Nad3"
        return "Nad" if nH >= 1 else "NG2"

    if is_guanidinium:
        if nH == 2:
            return "Ngu2"
        return "Ngu1" if nH == 1 else "NG2"

    if nC == 2 and nCaro >= 1:
        # Pyrrole-type N-H sits in a Hückel-aromatic 5-ring. We must
        # use Rosetta-like aromatic ring membership from typing state.
        is_aro_ring_n = atom.GetIdx() in state.atms_aro
        if nH == 1 and is_aro_ring_n:
            return "Nin"
        if nH == 1:
            return "NG21"
        if nH == 0:
            return "Nim"
        return "NG22"

    if nC == 3 and nCaro >= 1:
        return "Nad3"

    return _sp2_n_type(nH)


def _classify_N(  # noqa: C901
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify nitrogen atom type using Rosetta-like rules."""
    state = _state_for_atom(atom, state)
    hyb = _get_hyb(atom, state)
    nC, nH, nO, nN, nS, ntot = _neighbor_counts(atom, state)

    if hyb == 1:
        return "NG1"

    # Rosetta infer_atomtypes anomaly path:
    # hyb==2, ntot==4, nH==3 => Nam; otherwise protonated sp2 N => Nam2.
    if hyb == 2 and ntot == 4 and nH == 3:
        return "Nam"
    if hyb == 2 and ntot == 4 and 1 <= nH < 3:
        return "Nam2"
    # Protonated amide tertiary N follows the same Nam2 assignment in Rosetta.
    if hyb == 8 and nC == 3 and nH == 1:
        return "Nam2"

    if nC + nH < ntot:
        return _classify_N_hetero(atom, hyb, nC, nH, nO, nN, ntot, state)

    if hyb == 8:
        return "Nad3" if nC == 3 or nH == 0 else "Nad"

    if hyb == 2:
        return _classify_N_sp2(atom, nC, nH, state)

    if hyb == 9:
        if ntot == 3 and nC == 2 and nH == 1:
            return "Nin"
        if ntot == 3 and nC == 3:
            return "Nad3"
        if ntot == 2 and nC == 2:
            return "Nim"
        return _sp2_n_type(nH)

    if hyb == 3:
        return _sp3_n_type(nH, ntot)

    return "NG2"


def _is_oxime_oxygen(
    atom: Chem.Atom, nH: int, nN: int, ntot: int, state: RosettaTypingState
) -> bool:
    """Rosetta infer_atomtypes oxime rescue: O(sp2)-N(sp2)-H."""
    if nH < 1 or nN < 1 or ntot != 2:
        return False
    return (
        sum(
            1
            for nbr in atom.GetNeighbors()
            if nbr.GetAtomicNum() == 7 and _get_hyb(nbr, state) == 2
        )
        == 1
    )


def _classify_O_no_carbon(
    atom: Chem.Atom,
    hyb: int,
    nH: int,
    nN: int,
    ntot: int,
    state: RosettaTypingState | None = None,
) -> str:
    """Classify oxygen not bonded to any carbon."""
    state = _state_for_atom(atom, state)
    if hyb == 3:
        if nH >= 1:
            is_PO4H = ntot == 2 and any(
                nbr.GetAtomicNum() == 15 for nbr in atom.GetNeighbors()
            )
            return "Ohx" if is_PO4H else "OG31"
        return "OG3"
    if hyb == 2:
        if _is_oxime_oxygen(atom, nH, nN, ntot, state):
            return "OG31"
        return "Ont" if nN == 1 and ntot == 1 else "OG2"
    return "OG2"


def _classify_O_sp2(  # noqa: C901
    atom: Chem.Atom, nC: int, state: RosettaTypingState | None = None
) -> str:
    """Classify sp2 oxygen bonded to at least one carbon."""
    state = _state_for_atom(atom, state)
    if nC == 2:
        # Rosetta classify_O: sp2 oxygen attached to two carbons => Ofu.
        return "Ofu"

    bonds = list(atom.GetBonds())
    if not bonds:
        return "OG2"
    first_nbr = bonds[0].GetOtherAtom(atom)
    if first_nbr.GetAtomicNum() != 6:
        return "OG2"
    c_nbr = first_nbr

    nC_j, nH_j, nO_j, nN_j, _, _ = _neighbor_counts(c_nbr, state)
    nO_j -= 1

    if nN_j >= 1:
        return "Oad"
    if nC_j == 2 or nC_j + nH_j == 2:
        return "Oal"

    if nO_j == 1:
        for nbr in c_nbr.GetNeighbors():
            if nbr.GetIdx() == atom.GetIdx():
                continue
            if nbr.GetAtomicNum() == 8:
                deg = nbr.GetDegree()
                if deg == 2:
                    return "Oal"
                if deg == 1:
                    return "Oat"
                return "OG2"

    return "OG2"


def _classify_O(  # noqa: C901
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify oxygen atom type using Rosetta-like rules."""
    state = _state_for_atom(atom, state)
    hyb = _get_hyb(atom, state)
    nC, nH, nO, nN, nS, ntot = _neighbor_counts(atom, state)
    sub = state.source_subtype_by_idx.get(atom.GetIdx(), "")

    if nC == 0:
        return _classify_O_no_carbon(atom, hyb, nH, nN, ntot, state)
    if ntot > 2:
        return "OG2"

    if sub != "2" and ntot == 2 and nH >= 1 and nC == 1:
        c_nbr = next(n for n in atom.GetNeighbors() if n.GetAtomicNum() == 6)
        if c_nbr.GetIdx() in state.atms_aro:
            return "Ohx"
    if sub == "2":
        if _is_oxime_oxygen(atom, nH, nN, ntot, state):
            return "OG31"
        return _classify_O_sp2(atom, nC, state)
    if sub == "3" or hyb == 3:
        if nH >= 1:
            return "Ohx"
        if ntot == 2 and nC == 2:
            return "Ofu" if atom.GetIdx() in state.atms_aro else "Oet"
        return "OG3"
    if hyb in (2, 9):
        return _classify_O_sp2(atom, nC, state)
    return "OG2"


def _classify_S(
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify sulfur atom type using Rosetta-like rules."""
    state = _state_for_atom(atom, state)
    nC, nH, _, _, nS, ntot = _neighbor_counts(atom, state)
    if nC == 1 and nH == 1 and ntot == 2:
        return "Sth"
    if nC + nS == 2 and ntot == 2:
        return "SR" if atom.GetIdx() in state.atms_aro else "Ssl"
    if ntot == 1:
        return "SG2"
    return "SG5" if _get_hyb(atom, state) == 5 else "SG3"


def _classify_P(
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify phosphorus atom type from Rosetta hybridization code."""
    return "PG5" if _get_hyb(atom, _state_for_atom(atom, state)) == 5 else "PG3"


def _classify_halogen(
    atom: Chem.Atom, mol: Chem.Mol, state: RosettaTypingState | None = None
) -> str:
    """Classify halogen atom type."""
    state = _state_for_atom(atom, state)
    base = _HALOGEN_BASE_BY_Z[atom.GetAtomicNum()]
    if atom.GetDegree() == 1 and any(
        nbr.GetAtomicNum() == 6 and nbr.GetIdx() in state.atms_aro
        for nbr in atom.GetNeighbors()
    ):
        return base + "R"
    return base


def _modify_polar_c(
    assignments: list[AtomTypeAssignment],
    mol: Chem.Mol,
) -> list[AtomTypeAssignment]:
    """Convert CS/CD/CR/CT -> CSp/CDp/CRp/CTp for polar-adjacent carbons."""
    type_by_idx = {a.index: a.atom_type for a in assignments}
    polar_classes = _get_polar_classes()
    result = []
    for a in assignments:
        atom = mol.GetAtomWithIdx(a.index)
        prefix = a.atom_type[:2]
        if (
            atom.GetAtomicNum() == 6
            and prefix in ("CS", "CD", "CR", "CT")
            and sum(1 for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() != 1) > 1
            and any(
                type_by_idx.get(nbr.GetIdx()) in polar_classes
                for nbr in atom.GetNeighbors()
            )
        ):
            result.append(a._replace(atom_type=prefix + "p"))
        else:
            result.append(a)
    return result


def _split_sulfur_oxygens(
    assignments: list[AtomTypeAssignment],
    mol: Chem.Mol,
) -> list[AtomTypeAssignment]:
    """Retype OG2/OG3 bonded to sulfur as OS2/OS3."""
    split = {"OG2": "OS2", "OG3": "OS3"}
    return [
        (
            a._replace(atom_type=target)
            if (target := split.get(a.atom_type)) is not None
            and any(
                nbr.GetAtomicNum() == 16
                for nbr in mol.GetAtomWithIdx(a.index).GetNeighbors()
            )
            else a
        )
        for a in assignments
    ]


def _correct_ring_nitrogen(
    assignments: list[AtomTypeAssignment],
    mol: Chem.Mol,
    state: RosettaTypingState | None = None,
) -> list[AtomTypeAssignment]:
    """Override nitrogen type to Nim for sp2/aromatic N in 5/6-membered rings."""
    if state is None:
        state = _build_rosetta_typing_state(mol)
    result = list(assignments)
    pos_by_idx = {a.index: i for i, a in enumerate(result)}
    for ring in mol.GetRingInfo().AtomRings():
        if not (5 <= len(ring) <= 6):
            continue
        for idx in ring:
            pos = pos_by_idx.get(idx)
            if pos is None:
                continue
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() != 7 or _get_hyb(atom, state) not in (
                HYB_SP2,
                HYB_AMIDE,
                HYB_AROMATIC,
            ):
                continue
            _, nH, _, nN, _, ntot = _neighbor_counts(atom, state)
            if ntot < 3 and nH == 0 and nN >= 1:
                result[pos] = result[pos]._replace(atom_type="Nim")
    return result


def _correct_amide_bond_orders(
    assignments: list[AtomTypeAssignment],
    mol: Chem.Mol,
) -> None:
    """Rosetta-style amide bond correction.

    When a Nad/Nad3 nitrogen is single-bonded to CDp carbon, promote the
    bond order to double for typing and tag it AMIDE_BOND_PROP; the residue
    type writes tagged bonds as aromatic (Rosetta's amide order 4).
    """
    type_by_idx = {a.index: a.atom_type for a in assignments}

    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        ti = type_by_idx.get(i, "")
        tj = type_by_idx.get(j, "")
        is_amide = (ti in {"Nad", "Nad3"} and tj == "CDp") or (
            tj in {"Nad", "Nad3"} and ti == "CDp"
        )
        if is_amide:
            bond.SetBondType(Chem.BondType.DOUBLE)
            bond.SetIsAromatic(False)
            bond.SetBoolProp(AMIDE_BOND_PROP, True)


# RDKit bond property marking a Rosetta-corrected amide C-N bond.
AMIDE_BOND_PROP = "tmol_rosetta_amide"

# Rosetta search_special_biaryl_ring special_biaryl_to_ring: ordered (a2, a3) class
# pairs, a2 a non-ring atom bonded to aromatic ring atom a1 and a3 a further
# neighbour of a2. A match (with a3 connected on) makes a1-a2 a rotatable pivot.
SPECIAL_BIARYL_PAIRS = frozenset(
    (center, neighbor)
    for center, neighbors in (
        ("CDp", "OG2 Oal Oad Nad Nam2 NG2 Nin CR"),
        ("NG21", "CR CRp CD CDp CSp CS CS1 CS2 SG5"),
        ("Nad", "CDp"),
        ("CD1", "CD1 CD CR"),
        ("CD", "CD CD1 CR F Cl Br I"),
    )
    for neighbor in neighbors.split()
)


def _find_special_biaryl_pivots(
    mol: Chem.Mol,
    atype_by_idx: dict[int, str],
    aromatic_atoms: Collection[int],
    ring_membership: dict[int, set[int]],
    retained_atoms: Collection[int] | None = None,
) -> set[frozenset[int]]:
    """Ring-to-functional-group pivot bonds, as Rosetta search_special_biaryl_ring.

    Pivots stay rotatable and are never conjugated.
    """
    pivots: set[frozenset[int]] = set()
    for a1 in aromatic_atoms:
        for nb2 in mol.GetAtomWithIdx(a1).GetNeighbors():
            a2 = nb2.GetIdx()
            if retained_atoms is not None and a2 not in retained_atoms:
                continue
            if ring_membership.get(a1, set()) & ring_membership.get(a2, set()):
                continue
            a2c = atype_by_idx.get(a2)
            special = False
            further_connected = False
            for nb3 in nb2.GetNeighbors():
                a3 = nb3.GetIdx()
                if a3 == a1:
                    continue
                if (a2c, atype_by_idx.get(a3)) in SPECIAL_BIARYL_PAIRS:
                    special = True
                if nb3.GetDegree() > 1:
                    further_connected = True
            if special and further_connected:
                pivots.add(frozenset((a1, a2)))
    return pivots


def _correct_conjugated_single_bond_orders(  # noqa: C901
    assignments: list[AtomTypeAssignment],
    mol: Chem.Mol,
    state: RosettaTypingState,
) -> None:
    """Promote Rosetta-conjugated single bonds to double for params output.

    Equivalent to Rosetta BondClass.order_in_params behavior after
    assign_bond_conjugation: single + conjugated => output bond order 2.
    """
    type_by_idx = {a.index: a.atom_type for a in assignments}
    pivots = _find_special_biaryl_pivots(
        mol, type_by_idx, state.atms_aro, state.ring_membership_by_idx
    )

    puckering = {
        i for i, ring in enumerate(state.rings) if not state.atms_aro.issuperset(ring)
    }

    def _is_ring_ncnh(i: int, j: int) -> bool:
        """Return whether a bond matches Rosetta's ring(N=C)-N-H exception."""
        # Rosetta special case: [ring N=C]-N-H.
        i_aro = i in state.atms_aro
        j_aro = j in state.atms_aro
        if i_aro == j_aro:
            return False
        ring_idx, branch_idx = (i, j) if i_aro else (j, i)
        ring_atom = mol.GetAtomWithIdx(ring_idx)
        branch_atom = mol.GetAtomWithIdx(branch_idx)
        if ring_atom.GetAtomicNum() != 6 or branch_atom.GetAtomicNum() != 7:
            return False
        _, nH_branch, _, _, _, _ = _neighbor_counts(branch_atom, state)
        if nH_branch < 1:
            return False

        ring_ids = state.ring_membership_by_idx.get(ring_idx, set())
        for nbr in ring_atom.GetNeighbors():
            k = nbr.GetIdx()
            if k == branch_idx:
                continue
            if nbr.GetAtomicNum() != 7 or _get_hyb(nbr, state) == HYB_SP3:
                continue
            if k not in state.atms_aro:
                continue
            if ring_ids & state.ring_membership_by_idx.get(k, set()):
                return True
        return False

    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        ai = mol.GetAtomWithIdx(i)
        aj = mol.GetAtomWithIdx(j)
        if ai.GetAtomicNum() == 1 or aj.GetAtomicNum() == 1:
            continue

        # SetupTopology: skip if either endpoint is sp3.
        hi = _get_hyb(ai, state)
        hj = _get_hyb(aj, state)
        if hi == HYB_SP3 or hj == HYB_SP3:
            continue

        ti = type_by_idx.get(i, "")
        tj = type_by_idx.get(j, "")
        if ti not in _CONJUGATING_ATOM_CLASSES or tj not in _CONJUGATING_ATOM_CLASSES:
            continue

        ring_ids_i = state.ring_membership_by_idx.get(i, set())
        ring_ids_j = state.ring_membership_by_idx.get(j, set())
        shared_ring_ids = ring_ids_i & ring_ids_j

        # Rosetta: skip conjugation when the bond belongs to a non-aromatic
        # (puckering/strained) ring.
        if shared_ring_ids & puckering:
            continue
        # A large ring only blocks conjugation if no smaller ring is shared.
        min_ring = min(
            (len(state.rings[i]) for i in shared_ring_ids if i < len(state.rings)),
            default=100,
        )
        if 6 < min_ring < 100:
            continue

        # Rosetta biaryl/special pivots: avoid forcing conjugation across
        # ring-to-ring aromatic junctions or ring-to-group pivots, except the
        # ring(N=C)-N-H exception.
        if not shared_ring_ids and (i in state.atms_aro or j in state.atms_aro):
            i_in_ring = bool(state.ring_membership_by_idx.get(i, set()))
            j_in_ring = bool(state.ring_membership_by_idx.get(j, set()))
            pivot = (i_in_ring and j_in_ring) or frozenset((i, j)) in pivots
            if pivot and not _is_ring_ncnh(i, j):
                continue

        bond.SetBondType(Chem.BondType.DOUBLE)
        bond.SetIsAromatic(False)


_ELEMENT_CLASSIFIERS = {
    1: _classify_H,
    6: _classify_C,
    7: _classify_N,
    8: _classify_O,
    9: _classify_halogen,
    15: _classify_P,
    16: _classify_S,
    17: _classify_halogen,
    35: _classify_halogen,
    53: _classify_halogen,
}


ELEMENT_SYMBOLS = {
    z: Chem.GetPeriodicTable().GetElementSymbol(z) for z in _ELEMENT_CLASSIFIERS
}


def _assign_tmol_atom_types(
    mol: Chem.Mol, return_state: bool = False
) -> "list[AtomTypeAssignment] | tuple[list[AtomTypeAssignment], RosettaTypingState]":
    """Assign Rosetta generic_potential atom types to each atom in ``mol``."""
    mol = _prepare_mol_for_typing(mol)
    state = _build_rosetta_typing_state(mol)

    assignments: list[AtomTypeAssignment] = []
    h_atoms: list[tuple[int, int, str]] = []
    elem_counts: dict[str, int] = {}

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        z = atom.GetAtomicNum()
        classifier = _ELEMENT_CLASSIFIERS.get(z)
        if classifier is None:
            supported = ", ".join(sorted(ELEMENT_SYMBOLS.values()))
            symbol = Chem.GetPeriodicTable().GetElementSymbol(z)
            raise ValueError(
                f"No atom types for element {symbol} (Z={z}) on atom "
                f"{idx}; tmol types {supported}"
            )
        atom_type = classifier(atom, mol, state)
        if z == 1:
            nbrs = atom.GetNeighbors()
            bonded_heavy_idx = nbrs[0].GetIdx() if nbrs else -1
            h_atoms.append((idx, bonded_heavy_idx, atom_type))
        else:
            elem = ELEMENT_SYMBOLS[z]
            elem_counts[elem] = elem_counts.get(elem, 0) + 1
            assignments.append(
                AtomTypeAssignment(f"{elem}{elem_counts[elem]}", atom_type, elem, idx)
            )

    heavy_elem_by_idx = {a.index: a.element for a in assignments}
    h_name_counts: dict[str, int] = {}
    for h_idx, heavy_idx, h_type in h_atoms:
        h_prefix = f"H{heavy_elem_by_idx.get(heavy_idx, '')}"
        h_name_counts[h_prefix] = h_name_counts.get(h_prefix, 0) + 1
        assignments.append(
            AtomTypeAssignment(
                f"{h_prefix}{h_name_counts[h_prefix]}", h_type, "H", h_idx
            )
        )

    assignments = _modify_polar_c(assignments, mol)
    _correct_amide_bond_orders(assignments, mol)
    assignments = _correct_ring_nitrogen(assignments, mol, state)
    assignments = _split_sulfur_oxygens(assignments, mol)
    _correct_conjugated_single_bond_orders(assignments, mol, state)

    return (assignments, state) if return_state else assignments
