"""Rotatable-bond (CHI / PROTON_CHI) classification for ligand residue types.

Ports RosettaVS ``generic_potential`` ``define_rotable_torsions`` and
``PROTON_CHI`` sample tables into tmol's ligand-preparation pipeline using
default flags (``report_Hapol_chi=False``, ``report_amide_chi=False``,
``report_nbonded_chi=False``, ``report_ringring_chi=True``,
``report_puckering_chi=False``, ``max_confs=5000``).
"""

from __future__ import annotations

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


def _is_heavy(mol: Chem.Mol, idx: int) -> bool:
    return mol.GetAtomWithIdx(idx).GetAtomicNum() != 1


def _is_polar_hydrogen(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetAtomicNum() == 1 and any(
        nbr.GetAtomicNum() in _POLAR_HEAVY for nbr in atom.GetNeighbors()
    )


def _bond_order(bond: Chem.Bond) -> int:
    return _BOND_ORDERS.get(bond.GetBondType(), 2)


def _share_ring(ring_membership: dict[int, set[int]], a: int, b: int) -> bool:
    return bool(ring_membership.get(a, set()) & ring_membership.get(b, set()))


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
    """Classify rotatable bonds and return ``(torsions, chi_samples)``.

    ``order``/``parent``/``grandparents`` are the kept-atom tree from
    ``_build_residue_type`` (indices are RDKit atom indices; ``parent[root]``
    is the root itself).  ``atom_names[idx]`` is the final residue atom name
    (or ``None`` for dropped atoms).  ``typing_state`` is a
    :class:`~tmol_core.ligand._atom_typing.RosettaTypingState`.

    ``assign_ring_chis`` keeps single bonds inside a non-aromatic ring as chi,
    the way proline's chi2/chi3 are defined. Polymer residues set it; ligands
    do not.

    ``original_single_bonds`` (optional) is a set of ``frozenset({name_a,
    name_b})`` pairs that the source mol2 records as literal single bonds.
    For those bonds the bond order is forced to 1 — overriding RDKit's
    post-kekulization promotion of some aromatic/conjugated single bonds to
    DOUBLE — so the ``border > 1`` skips match Rosetta's ``mol2genparams``,
    which reads the literal mol2 order.
    """
    valid = set(order)
    ring_membership = typing_state.ring_membership_by_idx
    atms_aro = typing_state.atms_aro
    atms_strained = typing_state.atms_strained
    hyb_by_idx = typing_state.hyb_by_idx
    atype_by_idx = atype_by_idx or {}

    def _rosetta_bond_conjugated(b: int, c: int) -> bool:
        """Approximate RosettaVS ``assign_bond_conjugation`` for a single bond.

        A bond is conjugated only when neither atom is sp3 and BOTH atom
        classes are in :data:`_CONJUGATING_ACLASSES`. This excludes hydroxyl
        ``Ohx`` and most carbonyl oxygens, so phenol C-OH / aniline C-NH are NOT
        conjugated (kept as rotatable chis), matching mol2genparams — unlike the
        blanket RDKit ``GetIsConjugated()`` this replaces. (Geometry-based
        planarity and biaryl-pivot refinements are not yet ported.)
        """
        if hyb_by_idx.get(b, 3) == 3 or hyb_by_idx.get(c, 3) == 3:
            return False
        return (
            atype_by_idx.get(b) in _CONJUGATING_ACLASSES
            and atype_by_idx.get(c) in _CONJUGATING_ACLASSES
        )

    def _all_but_one_h(idx: int) -> bool:
        """True if all but one of ``idx``'s bonds are to hydrogen (Rosetta nH test)."""
        atom = mol.GetAtomWithIdx(idx)
        n_h = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
        return n_h == atom.GetDegree() - 1

    biaryl_pivots = _find_special_biaryl_pivots(
        mol, atype_by_idx, atms_aro, ring_membership, valid
    )

    # Map each atom to its tree children (atoms whose parent is this atom).
    children: dict[int, list[int]] = {i: [] for i in order}
    for c in order:
        b = parent.get(c, c)
        if b != c and b in children:
            children[b].append(c)

    def pick_a(b: int, c: int) -> int | None:
        """An atom on ``b``'s side of the bond, distinct from ``c``."""
        gp = grandparents.get(c, (b, b))[0]
        if gp in valid and gp not in (b, c) and atom_names[gp] is not None:
            return gp
        # Fall back to a deterministic neighbor of b (heavy preferred).
        nbrs = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(b).GetNeighbors()
            if n.GetIdx() in valid
            and n.GetIdx() != c
            and atom_names[n.GetIdx()] is not None
        ]
        nbrs.sort(key=lambda n: (mol.GetAtomWithIdx(n).GetAtomicNum() == 1, n))
        return nbrs[0] if nbrs else None

    def _trace(c, b, msg):
        if logger is not None:
            nb = atom_names[b] if b is not None else "?"
            nc = atom_names[c] if c is not None else "?"
            logger.debug("chi-edge %s-%s: %s", nb, nc, msg)

    # Pass 1: collect candidate chis (after the RosettaVS default-flag skips).
    # Each candidate: (b, c, a, d, is_proton, is_sp2).
    # polar_h_factors keys every polar-H rotatable bond to its H-conformer
    # factor (6 for sp2, 9 for sp3) BEFORE the later CHI skip filters, matching
    # RosettaVS num_H_confs (SetupTopology.py:862-873 counts the hpol torsion
    # set before applying ring-cut/conjugation/puckering skips).
    candidates: list[tuple[int, int, int, int, bool, bool]] = []
    polar_h_factors: dict[frozenset, int] = {}
    for c in order:
        b = parent.get(c, c)
        if b == c or b not in valid:
            continue  # root has no parent bond
        bond = mol.GetBondBetweenAtoms(b, c)
        if bond is None:
            _trace(c, b, "skip: no rdkit bond")
            continue
        if atom_names[b] is None or atom_names[c] is None:
            _trace(c, b, "skip: dropped atom name")
            continue

        # Determine the tip atom d (on c's side) and the chi kind.
        c_children = children.get(c, [])
        heavy_children = [x for x in c_children if _is_heavy(mol, x)]
        if assign_ring_chis and not heavy_children:
            # the last atom of a ring reaches the rest of it by a back edge, so
            #    its tip is a neighbour rather than a tree child
            heavy_children = [
                x.GetIdx()
                for x in mol.GetAtomWithIdx(c).GetNeighbors()
                if x.GetIdx() != b
                and x.GetIdx() in valid
                and _is_heavy(mol, x.GetIdx())
            ]
        polar_h_children = [x for x in c_children if _is_polar_hydrogen(mol, x)]
        if heavy_children:
            is_proton = False
            d = heavy_children[0]
        elif mol.GetAtomWithIdx(c).GetAtomicNum() in _POLAR_HEAVY and polar_h_children:
            is_proton = True
            d = polar_h_children[0]
        else:
            # Terminal heavy atom (no rotatable tip) or apolar-H-only rotation.
            # report_Hapol_chi=False -> apolar-H chis are not emitted.
            _trace(
                c,
                b,
                f"skip: no tip (c_children={[atom_names[x] for x in c_children]})",
            )
            continue

        if atom_names[d] is None:
            _trace(c, b, "skip: tip dropped")
            continue
        a = pick_a(b, c)
        if a is None:
            _trace(c, b, "skip: no 'a' atom on b's side")
            continue
        # If the only reference atom on b's side is an apolar hydrogen, every
        # torsion across this bond has an apolar-H endpoint (e.g. a methyl
        # carbon's bond to a ring). RosettaVS classifies these as apolar-H
        # (hapol) torsions and skips them with report_Hapol_chi=False.
        if mol.GetAtomWithIdx(a).GetAtomicNum() == 1 and not _is_polar_hydrogen(mol, a):
            _trace(c, b, "skip: apolar-H reference atom (hapol)")
            continue

        # RosettaVS sp2 proton-chi requires the heteroatom (stem) be 2-coordinate
        # sp2 (`stem.hyb == 2 and len(stem.bonds) < 3`); otherwise it is sp3.
        is_sp2 = is_proton and (
            hyb_by_idx.get(c, 3) == 2 and mol.GetAtomWithIdx(c).GetDegree() < 3
        )
        # Record this polar-H stem's conformer factor for num_H_confs BEFORE the
        # later skip filters, so EXTRA matches RosettaVS even when a polar-H chi
        # is present but later skipped (e.g. conjugated).
        if is_proton:
            polar_h_factors[frozenset((b, c))] = 6 if is_sp2 else 9

        # --- RosettaVS define_rotable_torsions skip rules (default flags) ---
        border = _bond_order(bond)
        # Honor the source mol2's literal single-bond order: RDKit kekulization
        # promotes some aromatic/conjugated single bonds (e.g. aryl-Ngu1) to
        # DOUBLE, which the border>1 rule would wrongly skip. Rosetta reads the
        # mol2 order verbatim, so restore border=1 for those bonds.
        if original_single_bonds and (
            frozenset((atom_names[b], atom_names[c])) in original_single_bonds
        ):
            border = 1
        is_pivot = frozenset((b, c)) in biaryl_pivots

        # strained torsion inside a ring
        if (
            _share_ring(ring_membership, b, c)
            and b in atms_strained
            and c in atms_strained
        ):
            _trace(c, b, "skip: strained ring")
            continue

        if b in atms_aro and c in atms_aro:
            if border > 1:
                # biaryl border>1 chi: requires biaryl_pivot detection (gap).
                _trace(c, b, "skip: aromatic border>1 (biaryl gap)")
                continue
            if _share_ring(ring_membership, b, c):
                _trace(c, b, "skip: same aromatic ring")
                continue
            # ring-ring single bond: report_ringring_chi=True -> keep
        elif _share_ring(ring_membership, b, c) and not assign_ring_chis:
            _trace(c, b, "skip: non-aromatic ring-internal")
            continue

        if border > 1 and not is_pivot:
            # amide/nbonded border>1: default flags skip these
            # (report_amide_chi=False, report_nbonded_chi=False). Biaryl pivots
            # (ring<->conjugated functional group) are kept (report_ringring_chi).
            _trace(c, b, "skip: border>1 (amide/nbonded default off)")
            continue

        # RosettaVS: skip a conjugated polar-H chi only when the bond is
        # conjugated (both atom classes conjugating) AND one central atom is
        # all-but-one hydrogen. Phenol C-OH / aniline C-NH are NOT conjugated
        # (Ohx / amine-N outside CONJUGATING_ACLASSES), so they survive.
        if (
            is_proton
            and _rosetta_bond_conjugated(b, c)
            and (_all_but_one_h(b) or _all_but_one_h(c))
        ):
            _trace(c, b, "skip: conjugated polar-H")
            continue

        # Enforce four distinct atoms in the bonded torsion path.
        if len({a, b, c, d}) != 4:
            _trace(c, b, "skip: non-distinct quad")
            continue

        _trace(
            c,
            b,
            f"EMIT {'proton' if is_proton else 'heavy'} "
            f"a={atom_names[a]} d={atom_names[d]}",
        )
        candidates.append((b, c, a, d, is_proton, is_sp2))

    # Pass 2: EXTRA expansion factor. num_H_confs is the product over every
    # (pre-skip) polar-H rotatable bond of its conformer factor (sp2->6, sp3->9).
    num_h_confs = 1
    for factor in polar_h_factors.values():
        num_h_confs *= factor
    # "1 20" => one extra sample expanded by +/-20 degrees; "0" => none.
    extra_expansions: tuple[float, ...] = (20.0,) if num_h_confs <= MAX_CONFS else ()

    # Pass 3: build torsions + proton-chi samples.
    torsions: list[Torsion] = []
    chi_samples: list[ChiSamples] = []
    for n, (b, c, a, d, is_proton, is_sp2) in enumerate(candidates, start=1):
        name = f"chi{n}"
        torsions.append(
            Torsion(
                name=name,
                a=UnresolvedAtom(atom=atom_names[a]),
                b=UnresolvedAtom(atom=atom_names[b]),
                c=UnresolvedAtom(atom=atom_names[c]),
                d=UnresolvedAtom(atom=atom_names[d]),
            )
        )
        # sp2 (2-coordinate) heteroatom -> samples 0/180; sp3 -> 60/-60/180.
        samples = (0.0, 180.0) if is_sp2 else (60.0, -60.0, 180.0)
        if is_proton:
            chi_samples.append(
                ChiSamples(
                    chi_dihedral=name,
                    samples=samples,
                    expansions=extra_expansions,
                    is_proton=True,
                )
            )
        elif generate_heavy_chi_samples:
            # a ring torsion cannot be turned on its own without tearing the
            #    ring open, whatever the chi definition says
            bond = mol.GetBondBetweenAtoms(b, c)
            if bond is not None and not bond.IsInRing():
                # spread the samples over the distinct part of the circle, so a
                #    symmetric tip is covered once rather than repeatedly
                step = 360.0 / _symmetry_order(mol, b, c) / len(samples)
                chi_samples.append(
                    ChiSamples(
                        chi_dihedral=name,
                        samples=tuple(
                            samples[0] + i * step for i in range(len(samples))
                        ),
                        expansions=extra_expansions,
                        is_proton=False,
                    )
                )

    return tuple(torsions), tuple(chi_samples)
