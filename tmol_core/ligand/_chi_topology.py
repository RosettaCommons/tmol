"""Rotatable-bond (CHI / PROTON_CHI) classification for ligand residue types.

Ports RosettaVS ``generic_potential`` ``define_rotable_torsions`` and
``PROTON_CHI`` sample tables using default flags (``report_Hapol_chi=False``,
``report_amide_chi=False``, ``report_nbonded_chi=False``,
``report_ringring_chi=True``, ``report_puckering_chi=False``, ``max_confs=5000``).
"""

from __future__ import annotations

import math

from rdkit import Chem

from tmol_core.chemical import ChiSamples, Torsion, UnresolvedAtom
from tmol_core.ligand._atom_typing import (
    _CONJUGATING_ATOM_CLASSES,
    _find_special_biaryl_pivots,
)

MAX_CONFS = 5000
_POLAR_HEAVY = {7, 8, 16}
_CONJUGATING_ACLASSES = _CONJUGATING_ATOM_CLASSES | {"OS2"}
_BOND_ORDERS = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
}


def _is_polar_hydrogen(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetAtomicNum() == 1 and any(
        nbr.GetAtomicNum() in _POLAR_HEAVY for nbr in atom.GetNeighbors()
    )


def _symmetry_order(mol: Chem.Mol, b: int, c: int) -> int:
    """Return rotational symmetry order of terminal substituents on ``c`` past ``b``."""
    others = [
        n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors() if n.GetIdx() != b
    ]
    if len(others) < 2:
        return 1
    elements = set()
    for idx in others:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetDegree() != 1:
            return 1
        elements.add(atom.GetAtomicNum())
    return len(others) if len(elements) == 1 else 1


def _build_chi_topology(  # noqa: C901
    mol: Chem.Mol,
    order: list[int],
    parent: dict[int, int],
    grandparents: dict[int, tuple[int, int]],
    atom_names: list,
    typing_state,
    *,
    atype_by_idx: dict[int, str] | None = None,
    original_single_bonds: frozenset[frozenset[str]] | None = None,
    assign_ring_chis: bool = False,
    generate_heavy_chi_samples: bool = False,
    logger=None,
) -> tuple[tuple[Torsion, ...], tuple[ChiSamples, ...]]:
    """Classify rotatable bonds and return ``(torsions, chi_samples)``."""
    valid, ts = set(order), typing_state
    atype_by_idx = atype_by_idx or {}
    biaryl_pivots = _find_special_biaryl_pivots(
        mol, atype_by_idx, ts.atms_aro, ts.ring_membership_by_idx, valid
    )
    children: dict[int, list[int]] = {i: [] for i in order}
    for c in order:
        b = parent.get(c, c)
        if b != c and b in children:
            children[b].append(c)

    def _conjugated(b: int, c: int) -> bool:
        return (
            ts.hyb_by_idx.get(b, 3) != 3
            and ts.hyb_by_idx.get(c, 3) != 3
            and atype_by_idx.get(b) in _CONJUGATING_ACLASSES
            and atype_by_idx.get(c) in _CONJUGATING_ACLASSES
        )

    def _all_but_one_h(idx: int) -> bool:
        atom = mol.GetAtomWithIdx(idx)
        return (
            sum(nb.GetAtomicNum() == 1 for nb in atom.GetNeighbors())
            == atom.GetDegree() - 1
        )

    def _pick_a(b: int, c: int) -> int | None:
        gp = grandparents.get(c, (b, b))[0]
        if gp in valid and gp not in (b, c) and atom_names[gp] is not None:
            return gp
        nbrs = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(b).GetNeighbors()
            if n.GetIdx() in valid
            and n.GetIdx() != c
            and atom_names[n.GetIdx()] is not None
        ]
        nbrs.sort(key=lambda n: (mol.GetAtomWithIdx(n).GetAtomicNum() == 1, n))
        return nbrs[0] if nbrs else None

    def _trace(c: int, b: int, msg: str) -> None:
        if logger is not None:
            logger.debug("chi-edge %s-%s: %s", atom_names[b], atom_names[c], msg)

    # Pass 1: collect candidates and pre-skip polar-H conformer factors (RosettaVS SetupTopology.py:862-873).
    candidates = []
    polar_h_factors: dict[frozenset, int] = {}
    rm = ts.ring_membership_by_idx
    for c in order:
        b = parent.get(c, c)
        if b == c or b not in valid:
            continue
        bond = mol.GetBondBetweenAtoms(b, c)
        if bond is None:
            _trace(c, b, "skip: no rdkit bond")
            continue
        if atom_names[b] is None or atom_names[c] is None:
            _trace(c, b, "skip: dropped atom name")
            continue

        c_children = children.get(c, [])
        heavy = [x for x in c_children if mol.GetAtomWithIdx(x).GetAtomicNum() != 1]
        if assign_ring_chis and not heavy:
            # Last atom of a ring reaches the rest via a back edge.
            heavy = [
                x.GetIdx()
                for x in mol.GetAtomWithIdx(c).GetNeighbors()
                if x.GetIdx() != b and x.GetIdx() in valid and x.GetAtomicNum() != 1
            ]
        polar_h = [x for x in c_children if _is_polar_hydrogen(mol, x)]
        if heavy:
            is_proton, d = False, heavy[0]
        elif mol.GetAtomWithIdx(c).GetAtomicNum() in _POLAR_HEAVY and polar_h:
            is_proton, d = True, polar_h[0]
        else:
            _trace(
                c, b, f"skip: no tip (c_children={[atom_names[x] for x in c_children]})"
            )
            continue

        if atom_names[d] is None:
            _trace(c, b, "skip: tip dropped")
            continue
        a = _pick_a(b, c)
        if a is None:
            _trace(c, b, "skip: no 'a' atom on b's side")
            continue
        if mol.GetAtomWithIdx(a).GetAtomicNum() == 1 and not _is_polar_hydrogen(mol, a):
            _trace(c, b, "skip: apolar-H reference atom (hapol)")
            continue

        is_sp2 = (
            is_proton
            and ts.hyb_by_idx.get(c, 3) == 2
            and mol.GetAtomWithIdx(c).GetDegree() < 3
        )
        if is_proton:
            polar_h_factors[frozenset((b, c))] = 6 if is_sp2 else 9

        border = _BOND_ORDERS.get(bond.GetBondType(), 2)
        if (
            original_single_bonds
            and frozenset((atom_names[b], atom_names[c])) in original_single_bonds
        ):
            border = 1
        same_ring = bool(rm.get(b, set()) & rm.get(c, set()))
        in_aro = b in ts.atms_aro and c in ts.atms_aro

        if same_ring and b in ts.atms_strained and c in ts.atms_strained:
            _trace(c, b, "skip: strained ring")
            continue
        if in_aro and border > 1:
            _trace(c, b, "skip: aromatic border>1 (biaryl gap)")
            continue
        if same_ring and (in_aro or not assign_ring_chis):
            _trace(
                c,
                b,
                (
                    "skip: same aromatic ring"
                    if in_aro
                    else "skip: non-aromatic ring-internal"
                ),
            )
            continue
        if border > 1 and frozenset((b, c)) not in biaryl_pivots:
            _trace(c, b, "skip: border>1 (amide/nbonded default off)")
            continue
        if is_proton and _conjugated(b, c) and (_all_but_one_h(b) or _all_but_one_h(c)):
            _trace(c, b, "skip: conjugated polar-H")
            continue
        if len({a, b, c, d}) != 4:
            _trace(c, b, "skip: non-distinct quad")
            continue

        _trace(
            c,
            b,
            f"EMIT {'proton' if is_proton else 'heavy'} a={atom_names[a]} d={atom_names[d]}",
        )
        candidates.append((b, c, a, d, is_proton, is_sp2))

    # Pass 2: EXTRA expansion factor ("1 20" => +/-20 deg when num_h_confs <= MAX_CONFS).
    extra: tuple[float, ...] = (
        (20.0,) if math.prod(polar_h_factors.values()) <= MAX_CONFS else ()
    )

    # Pass 3: build torsions and chi samples.
    torsions: list[Torsion] = []
    chi_samples: list[ChiSamples] = []
    for n, (b, c, a, d, is_proton, is_sp2) in enumerate(candidates, start=1):
        name = f"chi{n}"
        torsions.append(
            Torsion(
                name,
                UnresolvedAtom(atom=atom_names[a]),
                UnresolvedAtom(atom=atom_names[b]),
                UnresolvedAtom(atom=atom_names[c]),
                UnresolvedAtom(atom=atom_names[d]),
            )
        )
        samples = (0.0, 180.0) if is_sp2 else (60.0, -60.0, 180.0)
        if is_proton:
            chi_samples.append(ChiSamples(name, samples, extra, is_proton=True))
        elif (
            generate_heavy_chi_samples
            and (bond := mol.GetBondBetweenAtoms(b, c)) is not None
            and not bond.IsInRing()
        ):
            step = 360.0 / _symmetry_order(mol, b, c) / len(samples)
            chi_samples.append(
                ChiSamples(
                    name,
                    tuple(samples[0] + i * step for i in range(len(samples))),
                    extra,
                    is_proton=False,
                )
            )

    return tuple(torsions), tuple(chi_samples)
