"""Detection of non-standard residues in biotite AtomArrays.

Identifies residues that are not represented in tmol's ChemicalDatabase
and classifies them as either true ligands (non-polymer) or modified amino
acids / nucleotides (polymer-linked). The input file decides: mmCIF gives a
polymer residue a label_seq_id and a non-polymer one a "."; failing that the
file's own _chem_comp.type says. Nothing is read from the Chemical Component
Dictionary, so a residue under a code no dictionary defines is classified the
same as one under its deposited code.
"""

import logging
from pathlib import Path
from typing import Optional

from atomworks.constants import METAL_ELEMENTS
from atomworks.experimental.protonation.dimorphite import protonate_at_ph
import attr
import biotite.structure as struc
import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import RWMol

from tmol_core.chemical import ProtonationProperties
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.ligand._input_repair import (
    _fit_missing_coordinates,
    _infer_oxyacid_bonds,
    _misplaced_hydrogens,
    _normalize_radical_oxygens,
)
from tmol_core.ligand._mol2_names import _apply_disambiguated_mol2_names
from tmol_core.ligand._mol2_reader import (
    _drop_mol2_atoms,
    _kekulize_with_charges,
    _mol2_atom_rows,
    _mol2_formal_charges,
    _mol2_skeleton,
)
from tmol_core.ligand._rdkit_backend import (
    _source_atom_order_from_mapped_smiles,
    smiles_to_charged_mol2,
)
from tmol_core.ligand.execution import ConformerExecution

logger = logging.getLogger(__name__)

SKIP_RESIDUES = frozenset({"HOH", "WAT", "DOD", "VRT"})
_HALOGEN_ELEMENTS = frozenset({"F", "Cl", "Br", "I", "At", "Ts"})
_SOURCE_FORMAL_CHARGE_ANNOTATION = "tmol_source_formal_charge"
_FORMAL_CHARGE_SPECIFIED_ANNOTATION = "tmol_formal_charge_specified"


@attr.s(auto_attribs=True, frozen=True)
class NonStandardResidueInfo:
    """Detected non-standard residue requiring preparation.

    Any residue not in tmol's standard database is represented here,
    regardless of whether it is a true ligand, modified amino acid,
    or modified nucleotide.

    Attributes:
        res_name: Three-letter residue code (e.g. "ATP", "NAG").
        component_type: Chemical component type the input file declares, or
            "UNKNOWN" where it declares none.
        in_polymer_entity: Whether the input file places this residue in a
            polymer entity (mmCIF label_seq_id). ``None`` where the source
            cannot say, as a bare SMILES cannot.
        chemistry_problem: Why this residue's chemistry cannot be established,
            or None. A residue carrying one is refused rather than prepared
            from atoms that may not be the whole molecule.
        atom_names: Atom names for one representative instance.
        elements: Element symbols for each atom.
        coords: Cartesian coordinates of shape (n_atoms, 3).
        atom_array: The sub-AtomArray (with bonds if available).
        connection_atom_names: Names of the atoms bonded to a neighbouring
            residue, which is where this residue's polymer connections attach.
            ``None`` where the source cannot say, as a bare SMILES cannot.
        partial_charges: Authoritative ``{atom_name: charge}`` map (the
            generator's MMFF94 charges). Set only on the mol2 / SMILES-via-mol2 reader path,
            where ``prepare_single_ligand`` consumes them directly. ``None`` for
            raw CIF/atom-array detections (the unified path re-derives charges
            from the SMILES).
        protonate: If True (default), the ligand is protonated anew
            (Dimorphite-DL). False preserves the explicit hydrogens from the
            input (mol2); paired with ``partial_charges`` on the mol2 /
            SMILES-via-mol2 path.
        protonation: Requested pH and method for a SMILES-derived molecule.
        original_single_bonds: Optional set of ``frozenset({name_a, name_b})``
            pairs that the source mol2 records as literal single (order ``'1'``)
            bonds, keyed by disambiguated atom name. ``_build_chi_topology`` uses
            these to honor the mol2 bond order (Rosetta-faithful) instead of
            RDKit's post-kekulization order. Only set on the mol2 / SMILES-via-
            mol2 paths; ``None`` elsewhere.
    """

    res_name: str
    component_type: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    coords: np.ndarray = attr.ib(eq=False, hash=False)
    atom_array: struc.AtomArray = attr.ib(eq=False, hash=False)
    covalently_linked: bool = attr.ib(default=False, kw_only=True)
    partial_charges: Optional[dict[str, float]] = attr.ib(default=None, kw_only=True)
    protonate: bool = attr.ib(default=True, kw_only=True)
    protonation: Optional[ProtonationProperties] = attr.ib(default=None, kw_only=True)
    original_single_bonds: Optional[frozenset[frozenset[str]]] = attr.ib(
        default=None, kw_only=True
    )
    # source atom-array index per mol2 heavy atom (SMILES-via-mol2 path only)
    source_atom_order: Optional[tuple[int, ...]] = attr.ib(default=None, kw_only=True)
    # atoms bonded to a neighbouring residue; empty when the residue stands
    #    alone, None when the source cannot say (a bare SMILES)
    connection_atom_names: Optional[frozenset[str]] = attr.ib(
        default=None, kw_only=True
    )
    # whether the input file places this residue in a polymer entity
    in_polymer_entity: Optional[bool] = attr.ib(default=None, kw_only=True)
    # why this residue's chemistry cannot be trusted, or None
    chemistry_problem: Optional[str] = attr.ib(default=None, kw_only=True)
    # {own connection atom: {(partner residue name, partner atom name)}}
    connection_partners: Optional[dict] = attr.ib(
        default=None, eq=False, hash=False, kw_only=True
    )
    # Chemistry+geometry fingerprint when coordinates already converged under FF.
    _ff_minimized_fingerprint: Optional[tuple] = attr.ib(
        init=False, default=None, eq=False, hash=False, repr=False
    )


def _ff_minimization_fingerprint(atom_array: struc.AtomArray) -> tuple:
    """Compact chemistry and coordinate fingerprint for FF minimization reuse."""
    categories = atom_array.get_annotation_categories()
    charges = (
        np.ascontiguousarray(
            atom_array.get_annotation("charge"), dtype=np.int64
        ).tobytes()
        if "charge" in categories
        else b""
    )
    aromatic = (
        np.ascontiguousarray(
            atom_array.get_annotation("tmol_aromatic"), dtype=bool
        ).tobytes()
        if "tmol_aromatic" in categories
        else b""
    )
    subtypes = (
        tuple(str(s) for s in atom_array.get_annotation("tmol_subtype"))
        if "tmol_subtype" in categories
        else ()
    )
    source_subtypes = (
        tuple(str(s) for s in atom_array.get_annotation("tmol_source_subtype"))
        if "tmol_source_subtype" in categories
        else ()
    )
    bonds = (
        np.ascontiguousarray(atom_array.bonds.as_array()).tobytes()
        if atom_array.bonds is not None
        else b""
    )
    quantized_coords = np.round(np.asarray(atom_array.coord, dtype=np.float64), 4) + 0.0
    return (
        np.ascontiguousarray(quantized_coords, dtype=np.float64).tobytes(),
        tuple(str(e) for e in atom_array.element),
        bonds,
        charges,
        aromatic,
        subtypes,
        source_subtypes,
    )


def _missing_declared_atoms(residue):
    """Refuse a truncated free component, such as 184L I4B without its ring C1."""
    template = getattr(residue, "_custom_ccd_registry", {}).get(
        str(residue.res_name[0])
    )
    if template is None:
        return None
    required = ~np.isin(template.element, ("H", "D", "T"))
    if "is_leaving_atom" in template.get_annotation_categories():
        required &= ~template.is_leaving_atom
    missing = set(template.atom_name[required]) - set(residue.atom_name)
    if missing:
        return f"{residue.res_name[0]}: missing declared heavy atoms: {', '.join(sorted(missing))}"
    return None


def _formal_charge(residue: struc.AtomArray, index: int = 0) -> int:
    """Formal charge of one atom, or zero when the array declares none.

    ``charge`` is an optional Biotite annotation: an array built by hand, or
    read by a path that never saw a formal-charge column, simply does not have
    it. Treat that as uncharged rather than raising, which is what the callers
    below already do for the two tmol-specific charge annotations.
    """
    if "charge" not in residue.get_annotation_categories():
        return 0
    return int(residue.charge[index])


def _formal_charge_is_specified(residue: struc.AtomArray) -> bool:
    """Whether a monatomic residue carries an authoritative formal charge."""
    if _FORMAL_CHARGE_SPECIFIED_ANNOTATION in residue.get_annotation_categories():
        return bool(residue.get_annotation(_FORMAL_CHARGE_SPECIFIED_ANNOTATION)[0])
    if _SOURCE_FORMAL_CHARGE_ANNOTATION in residue.get_annotation_categories():
        source_text = str(
            residue.get_annotation(_SOURCE_FORMAL_CHARGE_ANNOTATION)[0]
        ).strip()
        if source_text not in ("", ".", "?"):
            return True
    return _formal_charge(residue) != 0


def _isolated_atom_charge_problem(
    atom_array: struc.AtomArray,
    residue: struc.AtomArray,
    *,
    covalently_linked: bool,
) -> Optional[str]:
    """Explain why an isolated atom's charge cannot be safely regenerated."""
    if covalently_linked or len(residue) != 1:
        return None

    res_name = str(residue.res_name[0]).strip()
    atom_name = str(residue.atom_name[0]).strip()
    element = str(residue.element[0]).strip().capitalize()
    if not _formal_charge_is_specified(residue):
        return (
            f"{res_name}: formal charge is unspecified for isolated {element} atom "
            f"{atom_name}; no bond or hydrogen valence can establish its charge. "
            "Supply _atom_site.pdbx_formal_charge or _chem_comp_atom.charge, use a "
            "CCD component code, or load its prepared .tmol parameters"
        )

    if element not in _HALOGEN_ELEMENTS or _formal_charge(residue) != 0:
        return None

    source_text = (
        str(residue.get_annotation(_SOURCE_FORMAL_CHARGE_ANNOTATION)[0]).strip()
        if _SOURCE_FORMAL_CHARGE_ANNOTATION in residue.get_annotation_categories()
        else ""
    )
    try:
        source_charge = int(source_text)
    except ValueError:
        source_charge = _formal_charge(residue)

    template = getattr(atom_array, "_custom_ccd_registry", {}).get(res_name.upper())
    ccd_charge = None
    if template is not None:
        selected = np.flatnonzero(template.atom_name.astype(str) == atom_name)
        if len(selected) == 1:
            ccd_charge = int(template.charge[selected[0]])

    disagreement = (
        f", while the CCD component definition declares {ccd_charge}"
        if ccd_charge is not None and ccd_charge != source_charge
        else ""
    )
    return (
        f"{res_name}: source explicitly declares formal charge {source_charge} "
        f"for isolated {element}{disagreement}. Neutral monatomic {element} "
        "cannot be safely regenerated as an aqueous ligand because closed-shell "
        "preparation may create HCl-like hydrogen-halide chemistry. Correct the "
        "source formal charge, supply explicit HCl/hydrogen-halide chemistry, "
        "provide prepared parameters with params_files, or skip the residue with "
        "strict_ligands=False."
    )


def _get_chem_comp_type(
    res_name: str, chem_comp_types: Optional[dict] = None
) -> Optional[str]:
    """The chemical component type the input file declares for a residue.

    Args:
        res_name: Three-letter residue code.
        chem_comp_types: Types declared by the input file.

    Returns:
        The type string (e.g. "NON-POLYMER", "L-PEPTIDE LINKING"), or None
        where the file declares none.
    """
    if not chem_comp_types:
        return None
    declared = chem_comp_types.get(res_name.upper())
    return declared.upper() if declared else None


def _chem_comp_types_from_cif(cif_path) -> dict:
    """Read the _chem_comp.type of every component declared by a CIF file.

    A file that does not number its residues along a polymer sequence can still
    declare their types, which is what says whether they are polymer-linking.
    """
    from atomworks.io.utils.io_utils import read_any

    cif = read_any(cif_path)
    types = {}
    for block in cif.values():
        if "chem_comp" not in block:
            continue
        category = block["chem_comp"]
        if "id" not in category or "type" not in category:
            continue
        ids = category["id"].as_array()
        values = category["type"].as_array()
        for comp_id, comp_type in zip(ids, values):
            comp_id = str(comp_id).strip().upper()
            comp_type = str(comp_type).strip().upper()
            if comp_id and comp_type and comp_type != "?":
                types[comp_id] = comp_type
    return types


def _strip_metals(mol: Chem.Mol) -> Chem.Mol:
    """Remove metal atoms from an RDKit Mol.

    Metals are dropped during ligand preparation (CCD EMC's Hg too).
    """
    metals = [
        a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol().upper() in METAL_ELEMENTS
    ]
    if metals:
        em = RWMol(mol)
        for idx in sorted(metals, reverse=True):
            em.RemoveAtom(idx)
        return em.GetMol()
    return mol


def _rdkit_bond_to_biotite_type(bond: Chem.Bond) -> int:
    """Map an RDKit bond to a Biotite ``BondType`` integer."""
    btype = bond.GetBondType()
    if bond.GetIsAromatic() and btype == Chem.BondType.SINGLE:
        return int(struc.BondType.AROMATIC_SINGLE)
    if bond.GetIsAromatic() and btype == Chem.BondType.DOUBLE:
        return int(struc.BondType.AROMATIC_DOUBLE)
    if bond.GetIsAromatic() or btype == Chem.BondType.AROMATIC:
        return int(struc.BondType.AROMATIC)
    if btype == Chem.BondType.SINGLE:
        return int(struc.BondType.SINGLE)
    if btype == Chem.BondType.DOUBLE:
        return int(struc.BondType.DOUBLE)
    if btype == Chem.BondType.TRIPLE:
        return int(struc.BondType.TRIPLE)
    if btype == Chem.BondType.QUADRUPLE:
        return int(struc.BondType.QUADRUPLE)
    return int(struc.BondType.ANY)


def _infer_res_name_from_mol2(mol: Chem.Mol, fallback: str) -> str:
    """Best-effort residue-name extraction from a Mol2-loaded RDKit Mol."""
    for atom in mol.GetAtoms():
        if atom.HasProp("_TriposSubstName"):
            subst = atom.GetProp("_TriposSubstName").strip()
            if subst:
                return subst
    return fallback


def _source_subtype_from_mol2_atom_type(mol2_type: str) -> str:
    """Return the subtype suffix from Tripos atom type (e.g. ``C.ar`` -> ``ar``)."""
    if not mol2_type:
        return "?"
    parts = mol2_type.split(".")
    if len(parts) < 2:
        return "?"
    return parts[1] or "?"


def _mol2_charge_model_from_text(mol2_text: str) -> str:
    """Return the Tripos charge model from mol2 text (e.g. ``GASTEIGER``)."""
    in_molecule = False
    lines_after_molecule = 0
    for line in mol2_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("@<TRIPOS>MOLECULE"):
            in_molecule = True
            lines_after_molecule = 0
            continue
        if not in_molecule:
            continue
        if stripped.startswith("@<TRIPOS>"):
            break
        if not stripped:
            continue
        lines_after_molecule += 1
        # TRIPOS MOLECULE block order: mol_name, counts, mol_type,
        # charge_type, [status_bits], [comment]. The charge type is the
        # 4th non-blank line (optional status/comment follow it).
        if lines_after_molecule == 4:
            return stripped.upper()
    return ""


def _mol2_single_bond_ids(mol2_text: str) -> frozenset[frozenset[int]]:
    """Literal single bonds, expressed as 1-based atom-row indices.

    Tripos IDs need not be consecutive or ordered. Preserve literal singles
    before aromaticity perception for Rosetta-compatible chi classification.
    """
    atom_ids = {}
    pairs = []
    section = ""
    for line in mol2_text.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        elif section == "@<TRIPOS>ATOM":
            atom_ids[int(fields[0])] = len(atom_ids) + 1
        elif section == "@<TRIPOS>BOND" and len(fields) >= 4 and fields[3] == "1":
            try:
                pairs.append((int(fields[1]), int(fields[2])))
            except ValueError:
                continue
    if atom_ids:
        missing = sorted({a for pair in pairs for a in pair} - set(atom_ids))
        if missing:
            raise ValueError(
                f"MOL2 bond records reference undeclared atom IDs {missing}; Tripos "
                "IDs need not be consecutive, so an unmatched ID is not an index"
            )
    # A fragment carrying no ATOM section declares nothing to resolve against,
    # so its own numbering is all it can mean.
    return frozenset(
        frozenset(
            (
                atom_ids.get(a, a),
                atom_ids.get(b, b),
            )
        )
        for a, b in pairs
    )


_MOL2_CHARGE_TOLERANCE = 1e-3


def _charge_model_is_authoritative(model: str) -> bool:
    """Recognized prepared charges; unknown and population-analysis models regenerate."""
    return model.upper().removesuffix("_CHARGES") in {
        "MMFF94",
        "MMFF94S",
        "AM1BCC",
        "AM1-BCC",
        "AMBER",
        "EEM",
        "USER",
    }


def _apply_mol2_metadata(mol, text):
    """Preserve source properties and explicit formal charges across either reader.

    Returns the charges the file declared and, separately, the charges oxyacid
    localization had to synthesize. Keeping them apart is what lets the caller
    still tell a rewritten molecule from a merely perceived one: folding the
    synthesized ones into the declared map makes the comparison below true by
    construction.
    """
    indices = {}
    declared_charges = {}
    delocalized_bonds = set()
    coordinates = []
    section = ""
    atom_id = None
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        elif section == "@<TRIPOS>ATOM":
            if int(fields[0]) in indices:
                raise ValueError(f"Duplicate MOL2 atom ID {fields[0]}")
            atom = mol.GetAtomWithIdx(len(indices))
            indices[int(fields[0])] = len(indices)
            coordinates.append([float(v) for v in fields[2:5]])
            atom.SetProp("_TriposAtomName", fields[1])
            atom.SetProp("_TriposAtomType", fields[5])
            if len(fields) >= 9:
                atom.SetDoubleProp("_TriposPartialCharge", float(fields[8]))
        elif section == "@<TRIPOS>BOND":
            if fields[3] not in ("1", "2", "3", "4", "ar", "am"):
                raise ValueError(
                    f"Undefined MOL2 bond order {fields[3]!r} between atom IDs "
                    f"{fields[1]} and {fields[2]}; supply explicit chemical bond orders"
                )
            if fields[3] == "ar":
                delocalized_bonds.add(
                    frozenset((indices[int(fields[1])], indices[int(fields[2])]))
                )
        elif section == "@<TRIPOS>UNITY_ATOM_ATTR":
            if fields[0] == "charge":
                index, charge = indices[atom_id], int(fields[1])
                mol.GetAtomWithIdx(index).SetFormalCharge(charge)
                declared_charges[index] = charge
            elif fields[0].isdigit():
                atom_id = int(fields[0])

    mol.GetConformer().SetPositions(np.asarray(coordinates, dtype=np.float64))
    synthesized_charges: dict = {}
    _infer_oxyacid_bonds(mol, declared_charges, delocalized_bonds, synthesized_charges)
    # O.co2 also states an oxyanion when its bonds are already localized.
    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        if (
            index not in declared_charges
            and atom.GetProp("_TriposAtomType") == "O.co2"
            and atom.GetDegree() == 1
        ):
            bond = atom.GetBonds()[0]
            if bond.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
                charge = int(bond.GetBondTypeAsDouble()) - 2
                atom.SetFormalCharge(charge)
                synthesized_charges[index] = charge
    return declared_charges, synthesized_charges


def nonstandard_residue_info_from_mol2(
    mol2_path: str | Path,
    res_name: str | None = None,
) -> NonStandardResidueInfo:
    """Construct ``NonStandardResidueInfo`` from a ligand Mol2 file.

    Low-level reader retained for the DUD-80 SMILES->params parity harness
    (it reads both the generated and Rosetta ground-truth mol2 files). Preserves Tripos aromatic flags, atom-type subtypes, and per-atom
    partial charges, avoiding lossy rdkit<->biotite round-trips.
    """
    try:
        return _nonstandard_residue_info_from_mol2_block(
            Path(mol2_path).read_text(), res_name=res_name
        )
    except ValueError as error:
        raise ValueError(f"{mol2_path}: {error}") from error


def _nonstandard_residue_info_from_file(
    path: str | Path, res_name: str | None = None
) -> NonStandardResidueInfo:
    """``NonStandardResidueInfo`` from a MOL2 or an SDF/MOL file (PDBbind 3GE7)."""
    sdf = Path(path).suffix.lower() in (".sdf", ".mol")
    read = (
        _nonstandard_residue_info_from_sdf
        if sdf
        else nonstandard_residue_info_from_mol2
    )
    return read(path, res_name=res_name)


def _nonstandard_residue_info_from_sdf(
    sdf_path: str | Path,
    res_name: str | None = None,
) -> NonStandardResidueInfo:
    """Construct ``NonStandardResidueInfo`` from the first molecule of an MDL SDF/MOL file.

    A file with hydrogens states all of them. Aromatic bonds are read as from any
    source, and a charge its atom's bonds cannot carry (the Sybyl C.cat carbon's
    in PDBbind 3GE7) goes where the valences put it.
    """
    from atomworks.io.tools.rdkit import fix_charge_based_on_valence

    from tmol_core.ligand._rdkit_mol import (
        _SOURCE_KEKULE_PROP,
        _normalize_non_ring_aromatic_bonds,
    )

    mol = next(iter(Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=False)))
    if mol is None:
        raise ValueError(f"{sdf_path}: no readable molecule")
    explicit_h = any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    _normalize_non_ring_aromatic_bonds(mol)
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(explicit_h)
    mol.UpdatePropertyCache(strict=False)
    fix_charge_based_on_valence(mol)
    if not any(bond.GetIsAromatic() for bond in mol.GetBonds()):
        # PoseBusters 6T88: Kekule bonds state the tautomer a heavy-atom file implies
        mol.SetProp(_SOURCE_KEKULE_PROP, "1")
    return _nonstandard_residue_info_from_mol2_mol(
        mol, None, res_name, source=str(sdf_path)
    )


def _oxyacid_aromatic_bonds(mol: Chem.Mol, types: list[str]) -> dict[int, list[int]]:
    """{center atom: indices of its AROMATIC bonds to O.co2 oxygens}."""
    groups: dict[int, list[int]] = {}
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.AROMATIC:
            continue
        for oxygen, center in (
            (bond.GetBeginAtom(), bond.GetEndAtom()),
            (bond.GetEndAtom(), bond.GetBeginAtom()),
        ):
            if types[oxygen.GetIdx()] == "O.co2":
                groups.setdefault(center.GetIdx(), []).append(bond.GetIdx())
    return groups


def _without_misplaced_mol2_hydrogens(mol2_block: str) -> str:
    """The block without hydrogens that leave an atom at a valence it cannot take.

    Bonds are read as written. An O.co2 bond counts 1.5, as one double bond
    shared by the group. Atoms with a declared formal charge, atoms one bond
    past their lowest valence (the onium cations), and atoms with other
    aromatic bonds are left alone (PDBbind 3OPR's sulfinate S-H is removed).
    """
    mol = _mol2_skeleton(mol2_block)
    rows = _mol2_atom_rows(mol2_block)
    declared = _mol2_formal_charges(mol2_block)
    for atom, row in zip(mol.GetAtoms(), rows):
        atom.SetFormalCharge(declared.get(int(row[0]), 0))
    types = [row[5] for row in rows]
    table = Chem.GetPeriodicTable()
    oxyacid = {
        b for bonds in _oxyacid_aromatic_bonds(mol, types).values() for b in bonds
    }
    drop = set()
    for atom in mol.GetAtoms():
        bonds = atom.GetBonds()
        if atom.GetAtomicNum() == 1 or any(
            b.GetBondType() == Chem.BondType.AROMATIC and b.GetIdx() not in oxyacid
            for b in bonds
        ):
            continue
        valence = int(round(sum(b.GetBondTypeAsDouble() for b in bonds)))
        allowed = [v for v in table.GetValenceList(atom.GetAtomicNum()) if v >= 0]
        if allowed and valence == min(allowed) + 1:
            continue
        drop.update(int(rows[i][0]) for i in _misplaced_hydrogens(atom, valence))
    return _drop_mol2_atoms(mol2_block, drop) if drop else mol2_block


def _nonstandard_residue_info_from_mol2_block(
    mol2_block: str,
    res_name: str | None = None,
    *,
    repair_hydrogens: bool = True,
) -> NonStandardResidueInfo:
    """Construct ``NonStandardResidueInfo`` from an in-memory mol2 *string*.

    In-memory analogue of :func:`nonstandard_residue_info_from_mol2` — parses a
    TRIPOS mol2 block directly, with no temp-file write/read. Preferred for
    high-throughput SMILES batches (see
    :func:`nonstandard_residue_info_from_smiles_via_mol2`).


    Args:
        repair_hydrogens: Drop hydrogens drawn past an atom's valence; off for
            generated mol2s, whose atoms must stay one-to-one with the generator's.
    """
    if mol2_block.count("@<TRIPOS>MOLECULE") != 1:
        raise ValueError("Expected exactly one MOL2 molecule record")
    if repair_hydrogens:
        mol2_block = _without_misplaced_mol2_hydrogens(mol2_block)
    mol = _mol2_skeleton(mol2_block)
    declared_charges, synthesized_charges = _apply_mol2_metadata(mol, mol2_block)
    types = [row[5] for row in _mol2_atom_rows(mol2_block)]
    oxyacids = _oxyacid_aromatic_bonds(mol, types)
    for atom in mol.GetAtoms():
        # N.4 denotes the cation; its charge stands unless a trusted total overrules it
        if types[atom.GetIdx()] == "N.4" and atom.GetIdx() not in declared_charges:
            atom.SetFormalCharge(1)
    charge_model = _mol2_charge_model_from_text(mol2_block)
    # Prepared partial charges fix the total; without them the fewest charges
    # the bonds require are placed.
    prepared_net = None
    if _charge_model_is_authoritative(charge_model) and all(
        atom.HasProp("_TriposPartialCharge") for atom in mol.GetAtoms()
    ):
        total = sum(
            atom.GetDoubleProp("_TriposPartialCharge") for atom in mol.GetAtoms()
        )
        if np.isfinite(total) and abs(total - round(total)) <= _MOL2_CHARGE_TOLERANCE:
            prepared_net = round(total)
            # A metal's whole-number partial charge is its formal charge.
            for atom in mol.GetAtoms():
                q = atom.GetDoubleProp("_TriposPartialCharge")
                if (
                    atom.GetIdx() not in declared_charges
                    and atom.GetSymbol().upper() in METAL_ELEMENTS
                    and np.isfinite(q)
                    and round(q) != 0
                    and abs(q - round(q)) <= _MOL2_CHARGE_TOLERANCE
                ):
                    atom.SetFormalCharge(round(q))
                    declared_charges[atom.GetIdx()] = round(q)
    invalid = "MOL2 atom and bond types do not define a sanitizable chemical graph"
    try:
        _kekulize_with_charges(mol, declared_charges, prepared_net)
    except ValueError as error:
        raise ValueError(
            f"{invalid} ({error}); supply corrected aromatic bond orders and "
            "protonation"
        ) from error
    for center, bonds in oxyacids.items():
        # as in RDKit, each O.co2 group keeps one double bond to an oxygen
        if all(
            mol.GetBondWithIdx(b).GetBondType() != Chem.BondType.DOUBLE for b in bonds
        ):
            raise ValueError(
                f"{invalid} (atom {center + 1}'s O.co2 oxygens leave it no double "
                "bond to oxygen); supply corrected bond orders"
            )
    if Chem.SanitizeMol(Chem.Mol(mol), catchErrors=True):
        raise ValueError(
            f"{invalid}; supply corrected aromatic bond orders and protonation"
        )
    return _nonstandard_residue_info_from_mol2_mol(
        mol,
        prepared_net,
        res_name,
        source="<mol2 block>",
        single_bond_ids=_mol2_single_bond_ids(mol2_block),
    )


def _nonstandard_residue_info_from_mol2_mol(
    mol: Chem.Mol,
    prepared_net: int | None,
    res_name: str | None,
    *,
    source: str,
    single_bond_ids: frozenset[frozenset[int]] = frozenset(),
) -> NonStandardResidueInfo:
    """Build ``NonStandardResidueInfo`` from an already-parsed mol2 RDKit mol.

    ``prepared_net`` is the rounded sum of complete, trusted partial charges,
    or None when charges must be generated. ``source`` labels the input in error
    messages. ``single_bond_ids`` is the set of 1-based atom-row pairs
    the source records as literal single bonds (see :func:`_mol2_single_bond_ids`);
    these are mapped to disambiguated atom names and stored as
    ``original_single_bonds`` so the CHI classifier can honor the mol2 bond order.
    """
    from tmol_core.ligand._atom_typing import _sanitize_tolerant

    _sanitize_tolerant(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Mol2 input has no 3D coordinates: {source}")
    disambiguated_names = _apply_disambiguated_mol2_names(mol)
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()

    atom_names: list[str] = []
    elements: list[str] = []
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    aromatic_flags = np.zeros(n_atoms, dtype=bool)
    source_subtypes: list[str] = []
    partial_charges: dict[str, float] = {}

    for i, atom in enumerate(mol.GetAtoms()):
        name = disambiguated_names[i]
        atom_names.append(name)
        elements.append(atom.GetSymbol())
        p = conf.GetAtomPosition(i)
        coords[i] = [float(p.x), float(p.y), float(p.z)]
        mol2_type = (
            atom.GetProp("_TriposAtomType") if atom.HasProp("_TriposAtomType") else ""
        )
        subtype = _source_subtype_from_mol2_atom_type(mol2_type)
        source_subtypes.append(subtype)
        aromatic_flags[i] = subtype == "ar" or atom.GetIsAromatic()
        if atom.HasProp("_TriposPartialCharge"):
            partial_charges[name] = float(atom.GetProp("_TriposPartialCharge"))

    atom_array = struc.AtomArray(n_atoms)
    atom_array.coord = coords
    atom_array.atom_name = np.array(atom_names, dtype=str)
    atom_array.element = np.array(elements, dtype="U4")
    inferred_res_name = (
        _infer_res_name_from_mol2(mol, fallback="L_1") if res_name is None else res_name
    )
    atom_array.res_name = np.array([inferred_res_name] * n_atoms, dtype=str)
    atom_array.chain_id = np.array(["A"] * n_atoms, dtype="U4")
    atom_array.res_id = np.array([1] * n_atoms, dtype=np.int32)
    atom_array.hetero = np.array([True] * n_atoms, dtype=bool)
    atom_array.set_annotation(
        "charge",
        np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()], dtype=np.int32),
    )
    atom_array.set_annotation("tmol_aromatic", aromatic_flags.astype(bool))
    atom_array.set_annotation(
        "tmol_source_subtype", np.array(source_subtypes, dtype="U8")
    )

    # Kekulé orders, so no bond reaches AtomWorks' protonation as plain AROMATIC
    kekule = Chem.Mol(mol)
    try:
        Chem.Kekulize(kekule, clearAromaticFlags=False)
    except Chem.KekulizeException:
        kekule = mol
    bond_array = np.array(
        [
            (
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                _rdkit_bond_to_biotite_type(bond),
            )
            for bond in kekule.GetBonds()
        ],
        dtype=np.int32,
    )
    atom_array.bonds = struc.BondList(n_atoms, bond_array.reshape(-1, 3))

    complete = Chem.Mol(mol)
    for atom in complete.GetAtoms():
        atom.SetNoImplicit(False)
    complete.UpdatePropertyCache(strict=False)
    missing_hydrogens = any(
        atom.GetNumImplicitHs() or atom.GetNumRadicalElectrons()
        for atom in complete.GetAtoms()
    )
    # Some prepared charge models intentionally neutralize charged species.
    use_input_charges = not missing_hydrogens and prepared_net in (
        0,
        Chem.GetFormalCharge(mol),
    )
    authoritative_q = partial_charges if use_input_charges else None

    # Map source atom rows to the names retained through preparation.
    original_single_bonds: frozenset[frozenset[str]] = frozenset(
        frozenset((disambiguated_names[i - 1], disambiguated_names[j - 1]))
        for i, j in (tuple(pair) for pair in single_bond_ids)
        if 1 <= i <= n_atoms and 1 <= j <= n_atoms
    )

    return NonStandardResidueInfo(
        res_name=inferred_res_name,
        component_type="UNKNOWN",
        atom_names=tuple(atom_names),
        elements=tuple(elements),
        coords=coords,
        atom_array=atom_array,
        covalently_linked=False,
        partial_charges=authoritative_q,
        protonate=authoritative_q is None,
        original_single_bonds=original_single_bonds or None,
        source_atom_order=tuple(
            i for i, element in enumerate(elements) if element != "H"
        ),
    )


def _normalize_radical_oxygens_in_smiles(smiles: str) -> str:
    """Restore the formal charge on bare radical oxygens (e.g. DUD ``[O]``).

    Some source databases write anionic oxygens (carboxylate, sulfonate,
    phosphate) as a bare ``[O]`` — a neutral, singly-bonded oxygen with no
    hydrogen, which RDKit reads as a radical. Dimorphite cannot act on it
    (its acid rules need an explicit ``-O-H``), and downstream 3D tools fill
    the open valence inconsistently. Convert
    each such oxygen to the proper anion ``[O-]`` so the protonation state is
    well-defined end to end. Returns the input unchanged if nothing matches or
    the SMILES cannot be parsed. Reject any remaining radical electrons.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    fixed = _normalize_radical_oxygens(mol)
    if any(a.GetNumRadicalElectrons() for a in fixed.GetAtoms()):
        raise ValueError("Open-shell ligands are unsupported")
    return smiles if fixed is mol else Chem.MolToSmiles(fixed)


def _dimorphite_protonate_smiles(smiles: str, ph: float = 7.4) -> str:
    """The SMILES protonated at ``ph`` by AtomWorks' Dimorphite-DL, or the input
    SMILES if RDKit cannot parse it or Dimorphite gives no state."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        protonated = protonate_at_ph(mol, ph)
    except Exception:
        logger.warning(
            "Dimorphite protonation failed for SMILES %r; using input", smiles
        )
        return smiles
    if protonated is None:
        return smiles
    return Chem.MolToSmiles(protonated)


def nonstandard_residue_info_from_smiles_via_mol2(
    smiles: str,
    res_name: str | None = None,
    *,
    ph: float = 7.4,
    seed: int | None = None,
    protonate: bool = True,
    conformer_execution: ConformerExecution | None = None,
) -> NonStandardResidueInfo:
    """Construct ``NonStandardResidueInfo`` from a SMILES via the mol2 route.

    Implements the canonical ligand-prep protocol end to end:

    0. normalize bare radical oxygens (``[O]`` -> ``[O-]``) so source
       carboxylate/sulfonate notation has a well-defined charge,
    1. optionally pKa-protonate the SMILES with Dimorphite-DL (``protonate``),
    2. generate a 3D mol2 with MMFF94 partial charges (EEM where MMFF94
       cannot type the molecule), kept in memory as a string, then
    3. read that mol2 with :func:`_nonstandard_residue_info_from_mol2_block`.

    This never builds a biotite atom-array from an RDKit embedding and never
    recomputes MMFF on a reconstructed graph — the generated charges
    flow through untouched (``protonate=False`` / authoritative charges are
    set by the mol2 reader), so fused-ring aromatics keep correct charges.

    Args:
        smiles: Ligand SMILES string.
        res_name: Residue name (default inferred / ``"L_1"``).
        ph: Target pH for the Dimorphite protonation step.
        protonate: When ``True`` (default) run Dimorphite on ``smiles`` first;
            set ``False`` to pin an already-protonated SMILES verbatim.
        seed: Fixed RNG seed for reproducible 3D coordinates; ``None`` is random.

    Raises:
        ValueError: If no charged mol2 can be built for ``smiles``.
    """
    smiles = _normalize_radical_oxygens_in_smiles(smiles)
    prep_smiles = _dimorphite_protonate_smiles(smiles, ph) if protonate else smiles
    source_order = _source_atom_order_from_mapped_smiles(prep_smiles)
    generated = smiles_to_charged_mol2(
        prep_smiles, seed=seed, conformer_execution=conformer_execution
    )
    # The generated atoms must stay one-to-one with generated.formal_charges.
    info = _nonstandard_residue_info_from_mol2_block(
        generated.mol2, res_name=res_name, repair_hydrogens=False
    )
    # Mol2 preserves partial charges, but its atom types can lose formal charge
    # on fully deprotonated species. Keep the already protonated atom state.
    info.atom_array.set_annotation(
        "charge", np.array(generated.formal_charges, dtype=np.int8)
    )
    result = attr.evolve(
        info,
        source_atom_order=source_order,
        protonation=ProtonationProperties(
            protonated_atoms=(),
            protonation_state="neutral",
            pH=float(ph),
            method="dimorphite" if protonate else "input",
        ),
        # The mol2 text rounds charges to four decimals. Keep the computed
        # values so rounding error cannot accumulate over larger ligands.
        partial_charges=dict(zip(info.atom_array.atom_name, generated.partial_charges)),
    )
    if generated.ff_converged:
        object.__setattr__(
            result,
            "_ff_minimized_fingerprint",
            _ff_minimization_fingerprint(result.atom_array),
        )
    return result


def _component_types_from_annotations(atom_array, explicit=None):
    """Consume per-atom chemistry supplied by AtomWorks or another reader.

    An explicit mapping overrides annotations. A component name must otherwise
    identify one type; conflicting annotations cannot define a reusable tmol
    residue type and are rejected before parameter generation.
    """
    result = dict(explicit or {})
    if "chem_comp_type" not in atom_array.get_annotation_categories():
        return result
    names = atom_array.res_name.astype(str)
    values = atom_array.get_annotation("chem_comp_type").astype(str)
    # Most annotations repeat across every atom of a residue. Collapse runs
    # before sorting, while still detecting contradictory values within a run.
    starts = np.r_[True, (names[1:] != names[:-1]) | (values[1:] != values[:-1])]
    pairs = (
        np.unique(np.stack((names[starts], values[starts]), axis=1), axis=0)
        if len(names)
        else []
    )
    declared = {}
    for name, value in pairs:
        name, value = name.strip().upper(), value.strip().upper()
        if not value or value in {".", "?", "UNKNOWN"} or name in result:
            continue
        previous = declared.setdefault(name, value)
        if previous != value:
            raise ValueError(
                f"Conflicting chem_comp_type annotations for {name}: "
                f"{previous!r} and {value!r}"
            )
    declared.update(result)
    return declared


def _detect_nonstandard_residues(
    atom_array: struc.AtomArray,
    canonical_ordering: CanonicalOrdering,
    chem_comp_types: Optional[dict] = None,
) -> list[NonStandardResidueInfo]:
    """Detect residues in an AtomArray that are not in tmol's database.

    Any residue whose 3-letter code is not in the canonical ordering
    is returned for preparation, regardless of whether it is a ligand,
    modified amino acid, or modified nucleotide.

    Args:
        atom_array: Biotite AtomArray from a CIF or PDB file.
        canonical_ordering: The current tmol CanonicalOrdering, which
            defines known residue types.
        chem_comp_types: ``{comp_id: type}`` declared by the input file,
            consulted where it does not number residues along a sequence.

    Returns:
        A list of NonStandardResidueInfo objects, one per unique unknown
        residue name.
    """
    chem_comp_types = _component_types_from_annotations(atom_array, chem_comp_types)
    known_names = set(canonical_ordering.restype_io_equiv_classes) | SKIP_RESIDUES
    residue_starts = struc.get_residue_starts(atom_array)
    unknown_starts = [
        start
        for start in residue_starts
        if atom_array.res_name[start].strip() not in known_names
    ]
    if not unknown_starts:
        return []
    heavy_counts = np.add.reduceat(
        ~np.isin(atom_array.element, ("H", "D")), residue_starts
    )
    seen: set[str] = set()
    results: list[NonStandardResidueInfo] = []
    polymer_names = _polymer_entity_residues(atom_array)

    cross_residue_atoms, cross_residue_partners = _cross_residue_bond_atoms(atom_array)
    covalently_linked_names = frozenset(
        res_name for _chain, _res_id, res_name in cross_residue_atoms
    )
    # collect by name, since all copies of a residue share one residue type.
    #    A copy at the end of a chain is only bonded on one side.
    connection_atoms_by_name: dict[str, set[str]] = {}
    for (_chain, _res_id, res_name), atoms in cross_residue_atoms.items():
        connection_atoms_by_name.setdefault(res_name, set()).update(atoms)
    partners_by_name: dict[str, dict[str, set[tuple]]] = {}
    for (_chain, _res_id, res_name), by_atom in cross_residue_partners.items():
        for atom, far_side in by_atom.items():
            partners_by_name.setdefault(res_name, {}).setdefault(atom, set()).update(
                far_side
            )

    for start in unknown_starts:
        res_name = atom_array.res_name[start].strip()

        if res_name in seen:
            continue
        seen.add(res_name)

        connections = connection_atoms_by_name.get(res_name, ())
        sub = _representative_instance(
            atom_array, residue_starts, start, connections, heavy_counts
        )
        component_type = _get_chem_comp_type(res_name, chem_comp_types) or "UNKNOWN"
        covalently_linked = res_name in covalently_linked_names

        logger.info(
            "Detected non-standard residue %s (declared type: %s, polymer "
            "entity: %s, %d atoms)",
            res_name,
            component_type,
            "unstated" if polymer_names is None else res_name in polymer_names,
            len(sub),
        )

        # Chemistry (bond orders) and charges are intentionally *not* trusted
        # from the input here: the unified path re-derives a SMILES from the
        # atoms and generates MMFF94 charges. Detection only needs
        # connectivity, atom names, and coordinates.
        results.append(
            NonStandardResidueInfo(
                res_name=res_name,
                component_type=component_type,
                atom_names=tuple(sub.atom_name),
                elements=tuple(sub.element),
                coords=sub.coord.copy(),
                atom_array=sub,
                covalently_linked=covalently_linked,
                connection_atom_names=frozenset(
                    connection_atoms_by_name.get(res_name, ())
                ),
                in_polymer_entity=(
                    None if polymer_names is None else res_name in polymer_names
                ),
                connection_partners={
                    atom: frozenset(far_side)
                    for atom, far_side in partners_by_name.get(res_name, {}).items()
                },
                chemistry_problem=(
                    _isolated_atom_charge_problem(
                        atom_array, sub, covalently_linked=covalently_linked
                    )
                    or (None if covalently_linked else _missing_declared_atoms(sub))
                ),
            )
        )

    return results


def _representative_instance(
    atom_array, residue_starts, start, connection_atoms=(), heavy_counts=None
):
    """The copy of this residue to describe the type from.

    Prefer copies carrying all connection atoms, then the fuller heavy-atom
    inventory, then resolved coordinates.
    A fully observed internal sugar has lost its anomeric leaving oxygen; using
    it ahead of a fuller terminal copy would omit an atom the shared base type
    must describe.
    """
    wanted = set(connection_atoms)

    ends = np.append(residue_starts[1:], atom_array.array_length())
    if heavy_counts is None:
        is_h = np.isin(atom_array.element, ("H", "D"))
        heavy_counts = np.add.reduceat(~is_h, residue_starts)
    copies = np.flatnonzero(
        atom_array.res_name[residue_starts] == atom_array.res_name[start]
    )
    copies = copies[np.lexsort((copies, -heavy_counts[copies]))]
    fallback, best_count = None, -1
    for i in copies:
        if fallback is not None and heavy_counts[i] < best_count:
            break
        candidate = atom_array[residue_starts[i] : ends[i]]
        if not wanted <= set(candidate.atom_name):
            continue
        if np.isfinite(candidate.coord).all():
            return candidate.copy()
        if fallback is None:
            fallback, best_count = candidate, heavy_counts[i]
    if fallback is not None:
        return fallback.copy()
    # Slicing an AtomArray yields a view; the caller owns what it gets back.
    return atom_array[start : ends[np.searchsorted(residue_starts, start)]].copy()


def _with_resolved_coordinates(atom_array, res_name: str):
    """Resolve scratch geometry for parameter generation from declared chemistry.

    Input-scoped AtomWorks templates take precedence over the bundled CCD.
    Partially observed components require three anchors for alignment. A wholly
    unresolved component returns None because template geometry cannot place it
    in the pose. Supplied coordinates and the caller's NaNs remain unchanged.
    """
    unresolved = np.isnan(atom_array.coord).any(axis=-1)
    if not unresolved.any():
        return atom_array
    if unresolved.all():
        return None
    template = getattr(atom_array, "_custom_ccd_registry", {}).get(res_name.upper())
    from atomworks.io.utils.ccd import atom_array_from_ccd_code, custom_ccd_residues

    try:
        with custom_ccd_residues({res_name: template} if template is not None else {}):
            component = atom_array_from_ccd_code(res_name, ccd_mirror_path=None)
    except (ValueError, KeyError):
        return None

    ideal = {
        name: xyz
        for name, xyz in zip(component.atom_name, component.coord)
        if np.isfinite(xyz).all()
    }
    names = atom_array.atom_name
    observed = dict(zip(names[~unresolved], atom_array.coord[~unresolved]))
    graph = nx.Graph()
    graph.add_nodes_from(names)
    topology = component if component.bonds is not None else atom_array
    if topology.bonds is not None:
        for i, j, _ in topology.bonds.as_array():
            a, b = topology.atom_name[i], topology.atom_name[j]
            if a in graph and b in graph:
                graph.add_edge(a, b)
    placed = _fit_missing_coordinates(graph, set(names[unresolved]), ideal, observed)
    if placed is None:
        return None
    filled = atom_array.copy()
    filled.coord[unresolved] = [placed[n] for n in names[unresolved]]
    return filled


def _is_polymer_linking_component_type(component_type: Optional[str]) -> bool:
    """Whether a declared chemical-component type denotes a polymer residue.

    Returns True for modified amino acids, nucleotides, and saccharides
    (e.g. "L-PEPTIDE LINKING", "DNA LINKING", "D-SACCHARIDE"), which are
    expected to be covalently attached to a chain. Returns False for
    "NON-POLYMER" small-molecule ligands and where nothing is declared.
    """
    if not component_type:
        return False
    return "LINKING" in component_type or "SACCHARIDE" in component_type


def _polymer_entity_residues(atom_array: struc.AtomArray) -> Optional[frozenset[str]]:
    """Names of the residues the input file places in a polymer entity.

    An mmCIF says which of its entities are polymers, and that is what
    separates a chain from a ligand, a glycan or solvent -- including for a
    terminal cap, which is typed NON-POLYMER despite being part of the chain.
    :func:`tmol.atom_array_from_file` records it per atom.

    Failing that, ``label_seq_id`` is read as a proxy: a polymer entity numbers
    its residues along its sequence. It is only a proxy -- a generated file may
    number a ligand that belongs to no sequence -- so it is used only where the
    entities themselves are not recorded. Returns None when neither is.
    """
    categories = atom_array.get_annotation_categories()
    names = atom_array.res_name.astype(str)
    for annotation in ("tmol_polymer_entity", "is_polymer"):
        if annotation in categories:
            flag = atom_array.get_annotation(annotation).astype(bool)
            return frozenset(str(n).strip() for n in names[flag])
    if "label_seq_id" not in categories:
        return None
    seq = atom_array.get_annotation("label_seq_id").astype(str)
    numbered = np.char.strip(seq) != "."
    if not numbered.any():
        return None
    return frozenset(str(n).strip() for n in names[numbered])


def _cross_residue_bond_atoms(
    atom_array: struc.AtomArray,
) -> tuple[dict[tuple, frozenset[str]], dict[tuple, dict[str, frozenset[tuple]]]]:
    """Atoms of each residue instance that bond to a different residue.

    Returns the atoms alongside, for each of them, the (residue name, atom
    name) pairs on the far side of the bond. Which residue an attachment lands
    on is what separates a chain link from a conjugation.

    Keyed by ``(chain_id, res_id, res_name)``. These atoms are where the
    residue's polymer connections attach, which is what says where its backbone
    ends; classifying a backbone from atom names instead mistakes a residue
    linked through a sidechain carbon for one linked through its carbonyl.

    A "different residue" is identified by (chain_id, res_id, res_name) — so
    distinct instances of the same residue name (e.g. two NAGs in a glycan
    chain) also count as cross-residue bonds. Used to flag ligands that are
    covalently attached to a polymer or to other ligand instances.

    Use the supplied bond graph, independent of coordinates and component type.
    Readers own polymer/link inference. Preparation must not turn close contacts
    into covalent links or generate unused conjugation types from those contacts.
    Supply explicit connectivity before preparation when a file omits link data.
    """
    chain_ids = atom_array.chain_id if hasattr(atom_array, "chain_id") else None
    res_ids = atom_array.res_id
    res_names = atom_array.res_name

    linked: dict[tuple, set[str]] = {}
    partners: dict[tuple, dict[str, set[tuple[str, str]]]] = {}
    atom_names = atom_array.atom_name

    def _key(idx: int) -> tuple:
        chain = chain_ids[idx] if chain_ids is not None else None
        return (chain, res_ids[idx], res_names[idx].strip())

    def _record(idx: int, partner: Optional[int] = None) -> None:
        name = str(atom_names[idx]).strip()
        linked.setdefault(_key(idx), set()).add(name)
        if partner is None:
            return
        partners.setdefault(_key(idx), {}).setdefault(name, set()).add(
            (res_names[partner].strip(), str(atom_names[partner]).strip())
        )

    def _spans_residues(a: int, b: int) -> bool:
        """Whether atoms ``a`` and ``b`` belong to different residues."""
        same_chain = chain_ids is None or chain_ids[a] == chain_ids[b]
        if (
            same_chain
            and res_ids[a] == res_ids[b]
            and res_names[a] == res_names[b]
            and atom_array.ins_code[a] == atom_array.ins_code[b]
        ):
            return False
        return True

    if atom_array.bonds is not None and atom_array.bonds.get_bond_count() > 0:
        for a, b, _ in atom_array.bonds.as_array():
            a, b = int(a), int(b)
            if _spans_residues(a, b):
                _record(a, b)
                _record(b, a)

    return (
        {key: frozenset(names) for key, names in linked.items()},
        {
            key: {atom: frozenset(seen) for atom, seen in by_atom.items()}
            for key, by_atom in partners.items()
        },
    )


def _residue_names_with_cross_residue_bonds(
    atom_array: struc.AtomArray,
) -> frozenset[str]:
    """Names of the residues that have at least one bond to a different residue."""
    return frozenset(
        res_name
        for _chain, _res_id, res_name in _cross_residue_bond_atoms(atom_array)[0]
    )
