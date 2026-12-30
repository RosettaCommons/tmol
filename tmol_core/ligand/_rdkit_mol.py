"""RDKit molecule construction for ligands.

Builds an RDKit ``Mol`` from a ligand ``AtomArray`` while preserving explicit
bond orders and aromatic/subtype annotations. Protonation and partial charges
are handled upstream, so this module does not protonate or recompute chemistry.
"""

from collections.abc import Collection, Mapping
import logging

import biotite.structure as struc
import networkx
import numpy as np
from atomworks.io.tools.rdkit import (
    BIOTITE_BOND_TYPE_TO_RDKIT,
    atom_array_to_rdkit,
    fix_charge_based_on_valence,
)
from atomworks.io.utils.ccd import get_custom_ccd_entries
from rdkit import Chem

from tmol_core.ligand._detect import NonStandardResidueInfo, _strip_metals
from tmol_core.ligand._graph_utils import _HYDROGEN_ELEMENTS
from tmol_core.ligand._input_repair import (
    _localize_overvalent_centers,
    _remove_misplaced_hydrogens,
)

logger = logging.getLogger(__name__)

_SOURCE_KEKULE_PROP = "_tmol_source_kekule"
_SOURCE_AROMATIC_PROP = "_tmol_source_aromatic"
_SOURCE_SUBTYPE_PROP = "_tmol_source_subtype"

_NEUTRAL_VALENCE = {7: 3, 8: 2}
_UNSPECIFIED = Chem.ChiralType.CHI_UNSPECIFIED
_TETRAHEDRAL_TAGS = (
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
_KEKULE_BOND_TYPES = frozenset(
    (
        int(struc.BondType.AROMATIC_SINGLE),
        int(struc.BondType.AROMATIC_DOUBLE),
        int(struc.BondType.AROMATIC_TRIPLE),
    )
)


def _refresh_stereo(mol: Chem.Mol) -> None:
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def _bond_order_sum(atom: Chem.Atom) -> int:
    return int(round(sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())))


def _prop(obj: Chem.Mol | Chem.Atom, key: str) -> str | None:
    return obj.GetProp(key) if obj.HasProp(key) else None


def _apply_source_subtypes(
    mol: Chem.Mol,
    atom_array: struc.AtomArray,
    arr_indices: list[int] | None = None,
) -> None:
    """Stamp ``tmol_source_subtype`` annotations from ``atom_array`` onto ``mol``."""
    if not hasattr(atom_array, "tmol_source_subtype"):
        return
    subtypes = atom_array.tmol_source_subtype
    indices = range(mol.GetNumAtoms()) if arr_indices is None else arr_indices
    for mol_idx, arr_idx in enumerate(indices):
        if arr_idx < len(subtypes):
            sub = str(subtypes[arr_idx])
            if sub and sub != "?":
                mol.GetAtomWithIdx(mol_idx).SetProp(_SOURCE_SUBTYPE_PROP, sub)


def _normalize_non_ring_aromatic_bonds(mol: Chem.Mol) -> None:
    """Demote aromatic bonds that do not belong to any cycle of aromatic bonds."""
    graph = networkx.Graph(
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if b.GetIsAromatic()
    )
    for i, j in networkx.bridges(graph):
        bond = mol.GetBondBetweenAtoms(i, j)
        bond.SetIsAromatic(False)
        bond.SetBondType(Chem.BondType.SINGLE)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(any(b.GetIsAromatic() for b in atom.GetBonds()))


def _apply_atom_array_annotations(
    mol: Chem.Mol, atom_array: struc.AtomArray, arr_indices: list[int]
) -> None:
    """Apply source CIF/mol2 subtype and aromatic annotations onto ``mol``."""
    if mol.GetNumAtoms() != len(arr_indices):
        return
    _apply_source_subtypes(mol, atom_array, arr_indices)
    if not hasattr(atom_array, "tmol_aromatic"):
        return
    flags = atom_array.tmol_aromatic
    for mol_idx, arr_idx in enumerate(arr_indices):
        atom = mol.GetAtomWithIdx(mol_idx)
        arom_bond = any(
            b.GetBondType() == Chem.BondType.AROMATIC for b in atom.GetBonds()
        )
        atom.SetIsAromatic((bool(flags[arr_idx]) or arom_bond) and atom.IsInRing())
    for bond in mol.GetBonds():
        bond.SetIsAromatic(
            bond.IsInRing()
            and bond.GetBeginAtom().GetIsAromatic()
            and bond.GetEndAtom().GetIsAromatic()
        )
    mol.SetProp(_SOURCE_AROMATIC_PROP, "1")


def _source_subtype(atom: Chem.Atom) -> str:
    """Return the source mol2 atom-type subtype tag when present, else ``""``."""
    return _prop(atom, _SOURCE_SUBTYPE_PROP) or ""


def _source_carried_kekule(mol: Chem.Mol) -> bool:
    """Return whether ``mol`` was built from explicit Kekulé ring bond orders."""
    return mol.HasProp(_SOURCE_KEKULE_PROP) and mol.GetProp(_SOURCE_KEKULE_PROP) == "1"


def _source_has_aromatic_annotations(mol: Chem.Mol) -> bool:
    """Return whether aromatic atom flags were provided by the source input."""
    return (
        mol.HasProp(_SOURCE_AROMATIC_PROP) and mol.GetProp(_SOURCE_AROMATIC_PROP) == "1"
    )


def _remove_hs_tolerant(mol: Chem.Mol) -> Chem.Mol:
    """Remove explicit hydrogens, falling back to ``sanitize=False`` to keep bond orders."""
    options = Chem.RemoveHsParameters()
    options.removeDegreeZero = True
    try:
        return Chem.RemoveHs(mol, options)
    except (
        Chem.rdchem.KekulizeException,
        Chem.rdchem.AtomKekulizeException,
        Chem.rdchem.AtomValenceException,
    ):
        return Chem.RemoveHs(mol, options, sanitize=False)


def _normalize_exocyclic_aromatic_imine(mol: Chem.Mol) -> None:
    """Demote exocyclic aromatic C=N bonds to single (amino tautomer)."""
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.IsInRing():
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if any(
            x.GetAtomicNum() == 6 and x.GetIsAromatic() and y.GetAtomicNum() == 7
            for x, y in ((a, b), (b, a))
        ):
            bond.SetBondType(Chem.BondType.SINGLE)


def _is_counterion_oxygen(atom: Chem.Atom) -> bool:
    """True for a terminal O bonded to a cationic N (nitro / N-oxide oxygen)."""
    if atom.GetAtomicNum() != 8 or atom.GetDegree() != 1:
        return False
    nbr = atom.GetNeighbors()[0]
    return nbr.GetAtomicNum() == 7 and (nbr.GetIsAromatic() or _bond_order_sum(nbr) > 3)


def _assign_formal_charges_from_valence(mol: Chem.Mol) -> None:
    """Infer formal charge from explicit bond orders (Lewis rule).

    Without explicit H, negative charges are skipped unless the atom is a
    nitro/N-oxide counterion oxygen so Dimorphite handles omitted-H states.
    """
    has_explicit_h = any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    for atom in mol.GetAtoms():
        neutral = _NEUTRAL_VALENCE.get(atom.GetAtomicNum())
        if neutral is None or atom.GetFormalCharge() != 0:
            continue
        if any(b.GetBondType() == Chem.BondType.AROMATIC for b in atom.GetBonds()):
            continue
        charge = _bond_order_sum(atom) - neutral
        if charge < 0 and not has_explicit_h and not _is_counterion_oxygen(atom):
            continue
        if charge != 0:
            atom.SetFormalCharge(charge)


def _heavy_atom_indices(atom_array: struc.AtomArray) -> list[int]:
    """Match RDKit's heavy atom order, excluding deuterium (atomic number 1)."""
    return [
        i for i, e in enumerate(atom_array.element) if str(e) not in _HYDROGEN_ELEMENTS
    ]


def _rdkit_mol_from_ligand_atom_array(
    atom_array: struc.AtomArray,
    *,
    res_name: str = "ligand",
    keep_hydrogens: bool = False,
    repair_chemistry: bool = False,
) -> Chem.Mol:
    """Build an RDKit Mol from a ligand AtomArray's explicit bond table.

    Preserves source explicit bond orders and aromatic/subtype annotations;
    geometry-based bond perception is unsupported.
    """
    has_bonds = atom_array.bonds is not None and atom_array.bonds.get_bond_count() > 0
    if len(atom_array) == 0:
        raise ValueError(f"{res_name}: empty atom array")
    if not has_bonds and len(atom_array) != 1:
        raise ValueError(
            f"{res_name}: ligand bond inference is unsupported. "
            "Input must provide explicit bond orders (CIF with "
            "_chem_comp_bond.value_order / aromatic annotations). "
            "PDB/topology-only ligand chemistry is not supported."
        )

    raw_types = (
        {int(t) for _, _, t in atom_array.bonds.as_array()} if has_bonds else set()
    )
    if unsupported := sorted(raw_types - BIOTITE_BOND_TYPE_TO_RDKIT.keys()):
        logger.warning(
            "%s: unsupported bond type codes %s in ligand input; "
            "preserving original to_mol bond typing for those edges.",
            res_name,
            unsupported,
        )
    # BondType.ANY (0) marks topology-only bonds; explicit SINGLE (1) is valid.
    if int(struc.BondType.ANY) in raw_types and not hasattr(
        atom_array, "tmol_aromatic"
    ):
        raise ValueError(
            f"{res_name}: ligand has topology-only bonds with no "
            "chemistry-level bond-order/aromatic annotations. "
            "PDB ligand chemistry inference is unsupported; provide ligand as CIF "
            "with explicit bond orders."
        )

    try:
        mol = atom_array_to_rdkit(
            atom_array,
            set_coord=True,
            hydrogen_policy="keep",
            annotations_to_keep=[],
            sanitize=False,
            attempt_fixing_corrupted_molecules=False,
            infer_bonds=False,
        )
        if keep_hydrogens:
            for atom in mol.GetAtoms():
                atom.SetNoImplicit(True)
    except Exception as exc:
        raise ValueError(
            f"{res_name}: failed to read explicit ligand bond chemistry "
            f"from input ({exc}). Provide a CIF with explicit bond orders."
        ) from exc

    if raw_types & _KEKULE_BOND_TYPES:
        mol.SetProp(_SOURCE_KEKULE_PROP, "1")
    _normalize_non_ring_aromatic_bonds(mol)
    _apply_source_subtypes(mol, atom_array)
    _localize_overvalent_centers(mol)
    if repair_chemistry:
        _normalize_exocyclic_aromatic_imine(mol)
        mol = fix_charge_based_on_valence(mol)
    _assign_formal_charges_from_valence(mol)
    _assign_stereochemistry_from_3d(mol)

    if keep_hydrogens:
        arr_indices = list(range(len(atom_array)))
    else:
        arr_indices = _heavy_atom_indices(atom_array)
        mol = _remove_hs_tolerant(_remove_misplaced_hydrogens(mol))

    _apply_atom_array_annotations(mol, atom_array, arr_indices)
    mol = _strip_metals(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"{res_name}: failed to build RDKit Mol")
    return mol


def _ligand_atom_array_to_rdkit_mol(
    ligand_info: NonStandardResidueInfo, *, keep_hydrogens: bool = False
) -> Chem.Mol:
    """Build an RDKit Mol from a detected ligand's AtomArray."""
    return _rdkit_mol_from_ligand_atom_array(
        ligand_info.atom_array,
        res_name=ligand_info.res_name,
        keep_hydrogens=keep_hydrogens,
    )


def _transfer_tetrahedral_stereochemistry(
    mol: Chem.Mol,
    reference: Chem.Mol,
    atom_mapping: Mapping[int, int],
    *,
    replaced_atoms: Collection[int] = (),
) -> int:
    """Copy ``reference``'s tetrahedral centres to ``mol``'s undefined ones by neighbour
    parity via ``atom_mapping`` (``replaced_atoms`` may differ); returns the count.
    """
    if (
        not set(replaced_atoms) <= atom_mapping.keys()
        or len(set(atom_mapping.values())) != len(atom_mapping)
        or any(
            not 0 <= src < reference.GetNumAtoms() or not 0 <= dst < mol.GetNumAtoms()
            for src, dst in atom_mapping.items()
        )
    ):
        raise ValueError("Stereo correspondence requires valid, distinct atom indices")
    pending = []
    for source, target in atom_mapping.items():
        if source in replaced_atoms:
            continue
        left, right = reference.GetAtomWithIdx(source), mol.GetAtomWithIdx(target)
        if (left.GetAtomicNum(), left.GetIsotope()) != (
            right.GetAtomicNum(),
            right.GetIsotope(),
        ):
            raise ValueError(
                f"Stereo correspondence maps different elements/isotopes: {source} -> {target}"
            )
        if (
            left.GetChiralTag() not in _TETRAHEDRAL_TAGS
            or right.GetChiralTag() != _UNSPECIFIED
        ):
            continue
        neighbors = [atom_mapping.get(a.GetIdx()) for a in left.GetNeighbors()]
        target_neighbors = [a.GetIdx() for a in right.GetNeighbors()]
        if (
            len(neighbors) not in (3, 4)
            or set(neighbors) != set(target_neighbors)
            or left.GetTotalNumHs() != right.GetTotalNumHs()
            or any(
                bond.GetBondType() != mol.GetBondBetweenAtoms(target, nbr).GetBondType()
                for bond, nbr in zip(left.GetBonds(), neighbors, strict=True)
            )
        ):
            continue
        order = [target_neighbors.index(nbr) for nbr in neighbors]
        invert = sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2
        pending.append((right, left.GetChiralTag(), invert))
    for atom, tag, invert in pending:
        atom.SetChiralTag(tag)
        if invert:
            atom.InvertChirality()
    if pending:
        _refresh_stereo(mol)
    return sum(atom.GetChiralTag() != _UNSPECIFIED for atom, _, _ in pending)


def _clear_undetermined_double_bond_stereo(mol: Chem.Mol, finite) -> None:
    """Drop cis/trans that rests on an unresolved atom, with its bond directions."""
    for bond in mol.GetBonds():
        if (
            bond.GetBondType() != Chem.BondType.DOUBLE
            or bond.GetIsAromatic()
            or bond.GetStereo() == Chem.BondStereo.STEREONONE
        ):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if finite[[i, j, *bond.GetStereoAtoms()]].all():
            continue
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        for end in (i, j):
            for adjacent in mol.GetAtomWithIdx(end).GetBonds():
                adjacent.SetBondDir(Chem.BondDir.NONE)


def _assign_stereochemistry_from_3d(mol: Chem.Mol) -> None:
    """Assign stereo from resolved geometry, leaving coordinates unchanged: three placed
    neighbours fix a centre, placed stereo atoms fix a double bond."""
    coords = mol.GetConformer().GetPositions()
    finite = np.isfinite(coords).all(axis=1)
    Chem.AssignStereochemistryFrom3D(mol)
    if not finite.all():
        _clear_undetermined_double_bond_stereo(mol, finite)
    # Record chiral H count without adding atoms so ring-root SMILES stereo stays intact.
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() != _UNSPECIFIED and (
            hydrogens := atom.GetNumImplicitHs()
        ):
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + hydrogens)
            atom.SetNoImplicit(True)
    if finite.all():
        return
    probe = None
    for atom in mol.GetAtoms():
        center = atom.GetIdx()
        neighbors = np.array([n.GetIdx() for n in atom.GetNeighbors()], dtype=int)
        known = finite[neighbors]
        if finite[center] and known.all():
            continue
        atom.SetChiralTag(_UNSPECIFIED)
        if finite[center] and len(neighbors) == 4 and known.sum() == 3:
            if probe is None:
                probe = Chem.Mol(mol)
            conf = probe.GetConformer()
            conf.SetPositions(coords)
            missing = int(neighbors[~known][0])
            conf.SetAtomPosition(
                missing, 2 * coords[center] - coords[neighbors[known]].mean(axis=0)
            )
            Chem.AssignStereochemistryFrom3D(probe)
            atom.SetChiralTag(probe.GetAtomWithIdx(center).GetChiralTag())
    _refresh_stereo(mol)


def _ccd_template_to_rdkit(atom_array: struc.AtomArray) -> Chem.Mol:
    """A complete component template, hydrogens removed, with stereo from its geometry
    and then its declared R/S labels; raises if a declared label cannot be met."""
    if len(atom_array) == 0:
        raise ValueError("A CCD template must contain atoms")
    ccd_code = str(atom_array.res_name[0])
    mol = atom_array_to_rdkit(atom_array, set_coord=True, hydrogen_policy="remove")
    try:
        _assign_stereochemistry_from_3d(mol)
    except (ValueError, RuntimeError):
        logger.warning(
            f"Failed to assign geometry-derived stereochemistry to {ccd_code}."
        )
    if "stereo" not in atom_array.get_annotation_categories():
        return mol

    declared = dict(zip(atom_array.atom_name, atom_array.stereo, strict=True))
    pending = [
        (atom, name, code)
        for atom in mol.GetAtoms()
        if (name := _prop(atom, "atom_name")) is not None
        and (code := declared.get(name)) in ("R", "S")
        and atom.GetChiralTag() == _UNSPECIFIED
    ]
    if not pending:
        return mol

    for atom, _, _ in pending:
        atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    _refresh_stereo(mol)
    for atom, _, expected in pending:
        if (cip := _prop(atom, "_CIPCode")) is not None and cip != expected:
            atom.InvertChirality()
    _refresh_stereo(mol)
    # An unmet R/S is an error, except dictionary labels on atoms RDKit never perceives.
    is_registered = ccd_code.upper() in get_custom_ccd_entries()
    unperceived = []
    for atom, name, expected in pending:
        if (cip := _prop(atom, "_CIPCode")) == expected:
            continue
        if cip is not None or is_registered:
            raise ValueError(
                f"Cannot assign declared {expected} configuration to {ccd_code}.{name}"
            )
        atom.SetChiralTag(_UNSPECIFIED)
        unperceived.append(name)
    if unperceived:
        logger.warning(
            "%s declares stereochemistry on %s, which RDKit does not perceive as stereocenters; "
            "leaving them unspecified.",
            ccd_code,
            ", ".join(unperceived),
        )
        _refresh_stereo(mol)
    return mol
