"""Detect nonstandard residues using input sequence and component annotations.

Classification is independent of the bundled Chemical Component Dictionary.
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
from tmol_core.ligand._graph_utils import _HYDROGEN_ELEMENTS
from tmol_core.ligand._input_repair import (
    _fit_missing_coordinates,
    _infer_oxyacid_bonds,
    _misplaced_hydrogens,
    _normalize_radical_oxygens,
)
from tmol_core.ligand._mol2_names import _apply_disambiguated_mol2_names
from tmol_core.ligand._mol2_reader import (
    _drop_mol2_atoms,
    _iter_mol2_records,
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
    """Detected non-standard residue requiring ligand or polymer preparation."""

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
    source_atom_order: Optional[tuple[int, ...]] = attr.ib(default=None, kw_only=True)
    connection_atom_names: Optional[frozenset[str]] = attr.ib(
        default=None, kw_only=True
    )
    in_polymer_entity: Optional[bool] = attr.ib(default=None, kw_only=True)
    chemistry_problem: Optional[str] = attr.ib(default=None, kw_only=True)
    connection_partners: Optional[dict] = attr.ib(
        default=None, eq=False, hash=False, kw_only=True
    )
    _ff_minimized_fingerprint: Optional[tuple] = attr.ib(
        init=False, default=None, eq=False, hash=False, repr=False
    )


def _ff_minimization_fingerprint(atom_array: struc.AtomArray) -> tuple:
    """Compact chemistry and coordinate fingerprint for FF minimization reuse."""
    cats, bonds = atom_array.get_annotation_categories(), atom_array.bonds

    def ann(name, dtype):
        return (
            np.ascontiguousarray(atom_array.get_annotation(name), dtype=dtype).tobytes()
            if name in cats
            else b""
        )

    return (
        np.ascontiguousarray(
            np.round(np.asarray(atom_array.coord, dtype=np.float64), 4) + 0.0,
            dtype=np.float64,
        ).tobytes(),
        tuple(map(str, atom_array.element)),
        bonds.as_array().tobytes() if bonds is not None else b"",
        ann("charge", np.int64),
        ann("tmol_aromatic", bool),
        *(
            tuple(map(str, atom_array.get_annotation(n))) if n in cats else ()
            for n in ("tmol_subtype", "tmol_source_subtype")
        ),
    )


def _residue_chemistry_problem(
    atom_array: struc.AtomArray, residue: struc.AtomArray, *, covalently_linked: bool
) -> Optional[str]:
    if covalently_linked:
        return None
    raw_name = str(residue.res_name[0])
    name = raw_name.strip()
    if len(residue) == 1:
        cats = frozenset(residue.get_annotation_categories())

        def _charge() -> int:
            return int(residue.charge[0]) if "charge" in cats else 0

        src = (
            str(residue.get_annotation(_SOURCE_FORMAL_CHARGE_ANNOTATION)[0]).strip()
            if _SOURCE_FORMAL_CHARGE_ANNOTATION in cats
            else ""
        )
        atom_name = str(residue.atom_name[0]).strip()
        el = str(residue.element[0]).strip().capitalize()
        specified = (
            bool(residue.get_annotation(_FORMAL_CHARGE_SPECIFIED_ANNOTATION)[0])
            if _FORMAL_CHARGE_SPECIFIED_ANNOTATION in cats
            else src not in ("", ".", "?") or _charge() != 0
        )
        if not specified:
            return (
                f"{name}: formal charge is unspecified for isolated {el} atom "
                f"{atom_name}; no bond or hydrogen valence can establish its charge. "
                "Supply _atom_site.pdbx_formal_charge or _chem_comp_atom.charge, use a "
                "CCD component code, or load its prepared .tmol parameters"
            )
        if el in _HALOGEN_ELEMENTS and _charge() == 0:
            src_q = int(src) if src.lstrip("+-").isdigit() else 0
            tpl = getattr(atom_array, "_custom_ccd_registry", {}).get(name.upper())
            note = (
                f", while the CCD component definition declares {ccd_q}"
                if tpl is not None
                and len(sel := np.flatnonzero(tpl.atom_name.astype(str) == atom_name))
                == 1
                and (ccd_q := int(tpl.charge[sel[0]])) != src_q
                else ""
            )
            return (
                f"{name}: source explicitly declares formal charge {src_q} "
                f"for isolated {el}{note}. Neutral monatomic {el} "
                "cannot be safely regenerated as an aqueous ligand because closed-shell "
                "preparation may create HCl-like hydrogen-halide chemistry. Correct the "
                "source formal charge, supply explicit HCl/hydrogen-halide chemistry, "
                "provide prepared parameters with params_files, or skip the residue with "
                "strict_ligands=False."
            )
    if (tpl := getattr(residue, "_custom_ccd_registry", {}).get(raw_name)) is None:
        return None
    req = ~np.isin(tpl.element, ("H", "D", "T"))
    if "is_leaving_atom" in tpl.get_annotation_categories():
        req &= ~tpl.is_leaving_atom
    if missing := set(tpl.atom_name[req]) - set(residue.atom_name):
        return f"{raw_name}: missing declared heavy atoms: {', '.join(sorted(missing))}"
    return None


_RDKIT_TO_BIOTITE_BOND = {
    getattr(Chem.BondType, name): int(getattr(struc.BondType, name))
    for name in ("SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE", "AROMATIC")
}


def _get_chem_comp_type(
    res_name: str, chem_comp_types: Optional[dict] = None
) -> Optional[str]:
    """Return the declared ``_chem_comp.type`` for ``res_name``, or None."""
    declared = chem_comp_types.get(res_name.upper()) if chem_comp_types else None
    return declared.upper() if declared else None


def _chem_comp_types_from_cif(cif_path) -> dict:
    """Read ``_chem_comp.type`` for every component declared in ``cif_path``."""
    from atomworks.io.utils.io_utils import read_any

    types = {}
    for block in read_any(cif_path).values():
        cat = block.get("chem_comp")
        if cat is not None and "id" in cat and "type" in cat:
            for cid, ctype in zip(cat["id"].as_array(), cat["type"].as_array()):
                cid, ctype = str(cid).strip().upper(), str(ctype).strip().upper()
                if cid and ctype and ctype != "?":
                    types[cid] = ctype
    return types


def _strip_metals(mol: Chem.Mol) -> Chem.Mol:
    """Remove metal atoms from an RDKit Mol."""
    metals = [
        a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol().upper() in METAL_ELEMENTS
    ]
    if not metals:
        return mol
    em = RWMol(mol)
    for idx in reversed(metals):
        em.RemoveAtom(idx)
    return em.GetMol()


def _rdkit_bond_to_biotite_type(bond: Chem.Bond) -> int:
    """Map an RDKit bond to a Biotite ``BondType`` integer."""
    btype = bond.GetBondType()
    if bond.GetIsAromatic():
        if btype == Chem.BondType.SINGLE:
            return int(struc.BondType.AROMATIC_SINGLE)
        if btype == Chem.BondType.DOUBLE:
            return int(struc.BondType.AROMATIC_DOUBLE)
        return int(struc.BondType.AROMATIC)
    return _RDKIT_TO_BIOTITE_BOND.get(btype, int(struc.BondType.ANY))


def _infer_res_name_from_mol2(mol: Chem.Mol, fallback: str) -> str:
    """Best-effort residue-name extraction from a Mol2-loaded RDKit Mol."""
    return next(
        (
            subst
            for atom in mol.GetAtoms()
            if atom.HasProp("_TriposSubstName")
            and (subst := atom.GetProp("_TriposSubstName").strip())
        ),
        fallback,
    )


def _source_subtype_from_mol2_atom_type(mol2_type: str) -> str:
    """Return the subtype suffix from Tripos atom type (e.g. ``C.ar`` -> ``ar``)."""
    parts = (mol2_type or "").split(".", 2)
    return parts[1] if len(parts) > 1 and parts[1] else "?"


def _mol2_charge_model_from_text(mol2_text: str) -> str:
    """Return the Tripos charge model from mol2 text (e.g. ``GASTEIGER``)."""
    remaining = 0
    for line in mol2_text.splitlines():
        if not (stripped := line.strip()):
            continue
        if stripped.startswith("@<TRIPOS>MOLECULE"):
            remaining = 4  # name, counts, molecule type, charge model
        elif remaining:
            if stripped.startswith("@<TRIPOS>"):
                break
            remaining -= 1
            if not remaining:
                return stripped.upper()
    return ""


def _mol2_single_bond_ids(mol2_text: str) -> frozenset[frozenset[int]]:
    """Literal single bonds, expressed as 1-based atom-row indices."""
    atom_ids, pairs = {}, []
    for section, fields in _iter_mol2_records(mol2_text):
        if section == "@<TRIPOS>ATOM":
            atom_ids[int(fields[0])] = len(atom_ids) + 1
        elif section == "@<TRIPOS>BOND" and len(fields) >= 4 and fields[3] == "1":
            try:
                pairs.append((int(fields[1]), int(fields[2])))
            except ValueError:
                continue
    if atom_ids and (
        missing := sorted({a for pair in pairs for a in pair} - set(atom_ids))
    ):
        raise ValueError(
            f"MOL2 bond records reference undeclared atom IDs {missing}; Tripos "
            "IDs need not be consecutive, so an unmatched ID is not an index"
        )
    return frozenset(
        frozenset((atom_ids.get(a, a), atom_ids.get(b, b))) for a, b in pairs
    )


_MOL2_CHARGE_TOLERANCE = 1e-3
_PREPARED_CHARGE_MODELS = frozenset(
    "MMFF94 MMFF94S AM1BCC AM1-BCC AMBER EEM USER".split()
)


def _integer_charge(q: float) -> int | None:
    return (
        round(q)
        if np.isfinite(q) and abs(q - round(q)) <= _MOL2_CHARGE_TOLERANCE
        else None
    )


def _charge_model_is_authoritative(model: str) -> bool:
    """Recognize prepared charges. Regenerate unknown or population models."""
    return model.upper().removesuffix("_CHARGES") in _PREPARED_CHARGE_MODELS


def _apply_mol2_metadata(mol, text):
    """Keep declared and synthesized charges separate to detect chemistry rewrites."""
    indices, declared, deloc, coords, atom_id = {}, {}, set(), [], None
    for section, fields in _iter_mol2_records(text):
        if section == "@<TRIPOS>ATOM":
            if (aid := int(fields[0])) in indices:
                raise ValueError(f"Duplicate MOL2 atom ID {fields[0]}")
            idx = indices[aid] = len(indices)
            atom = mol.GetAtomWithIdx(idx)
            coords.append([float(v) for v in fields[2:5]])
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
                deloc.add(frozenset((indices[int(fields[1])], indices[int(fields[2])])))
        elif section == "@<TRIPOS>UNITY_ATOM_ATTR":
            if fields[0] == "charge":
                idx, charge = indices[atom_id], int(fields[1])
                mol.GetAtomWithIdx(idx).SetFormalCharge(charge)
                declared[idx] = charge
            elif fields[0].isdigit():
                atom_id = int(fields[0])

    mol.GetConformer().SetPositions(np.asarray(coords, dtype=np.float64))
    del coords
    synthesized: dict = {}
    _infer_oxyacid_bonds(mol, declared, deloc, synthesized)
    for atom in mol.GetAtoms():
        if (
            (idx := atom.GetIdx()) not in declared
            and atom.GetProp("_TriposAtomType") == "O.co2"
            and atom.GetDegree() == 1
            and (b := atom.GetBonds()[0]).GetBondType()
            in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
        ):
            synthesized[idx] = charge = int(b.GetBondTypeAsDouble()) - 2
            atom.SetFormalCharge(charge)
    return declared, synthesized


def nonstandard_residue_info_from_mol2(
    mol2_path: str | Path,
    res_name: str | None = None,
) -> NonStandardResidueInfo:
    """Read a MOL2 ligand preserving Tripos aromaticity, subtypes and partial charges."""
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
    if Path(path).suffix.lower() not in (".sdf", ".mol"):
        return nonstandard_residue_info_from_mol2(path, res_name=res_name)
    from atomworks.io.tools.rdkit import fix_charge_based_on_valence
    from tmol_core.ligand._rdkit_mol import (
        _SOURCE_KEKULE_PROP,
        _normalize_non_ring_aromatic_bonds,
    )

    mol = next(iter(Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)))
    if mol is None:
        raise ValueError(f"{path}: no readable molecule")
    explicit_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    _normalize_non_ring_aromatic_bonds(mol)
    for a in mol.GetAtoms():
        a.SetNoImplicit(explicit_h)
    mol.UpdatePropertyCache(strict=False)
    fix_charge_based_on_valence(mol)
    if not any(b.GetIsAromatic() for b in mol.GetBonds()):
        mol.SetProp(_SOURCE_KEKULE_PROP, "1")
    return _nonstandard_residue_info_from_mol2_mol(
        mol, None, res_name, source=str(path)
    )


def _oxyacid_aromatic_bonds(mol: Chem.Mol, types: list[str]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.AROMATIC:
            for o in (b.GetBeginAtomIdx(), b.GetEndAtomIdx()):
                if types[o] == "O.co2":
                    groups.setdefault(b.GetOtherAtomIdx(o), []).append(b.GetIdx())
    return groups


def _nonstandard_residue_info_from_mol2_block(  # noqa: C901
    mol2_block: str,
    res_name: str | None = None,
    *,
    repair_hydrogens: bool = True,
) -> NonStandardResidueInfo:
    """Read one MOL2 block. Disable hydrogen repair to retain generated atom order."""
    if mol2_block.count("@<TRIPOS>MOLECULE") != 1:
        raise ValueError("Expected exactly one MOL2 molecule record")
    mol, rows = _mol2_skeleton(mol2_block), _mol2_atom_rows(mol2_block)
    types = [r[5] for r in rows]
    if repair_hydrogens:
        declared_pre = _mol2_formal_charges(mol2_block)
        for atom, row in zip(mol.GetAtoms(), rows):
            atom.SetFormalCharge(declared_pre.get(int(row[0]), 0))
        table = Chem.GetPeriodicTable()
        oxy = {b for bs in _oxyacid_aromatic_bonds(mol, types).values() for b in bs}
        drop = set()
        for atom in mol.GetAtoms():
            bonds = atom.GetBonds()
            if atom.GetAtomicNum() == 1 or any(
                b.GetBondType() == Chem.BondType.AROMATIC and b.GetIdx() not in oxy
                for b in bonds
            ):
                continue
            val = int(round(sum(b.GetBondTypeAsDouble() for b in bonds)))
            allowed = [v for v in table.GetValenceList(atom.GetAtomicNum()) if v >= 0]
            if not (allowed and val == min(allowed) + 1):
                drop.update(int(rows[i][0]) for i in _misplaced_hydrogens(atom, val))
        if drop:
            mol2_block = _drop_mol2_atoms(mol2_block, drop)
            mol, rows = _mol2_skeleton(mol2_block), _mol2_atom_rows(mol2_block)
            types = [r[5] for r in rows]
    declared, _ = _apply_mol2_metadata(mol, mol2_block)
    oxyacids = _oxyacid_aromatic_bonds(mol, types)
    for idx, atom_type in enumerate(types):
        if atom_type == "N.4" and idx not in declared:
            mol.GetAtomWithIdx(idx).SetFormalCharge(1)
    prepared_net = None
    if _charge_model_is_authoritative(_mol2_charge_model_from_text(mol2_block)) and all(
        a.HasProp("_TriposPartialCharge") for a in mol.GetAtoms()
    ):
        charges = [a.GetDoubleProp("_TriposPartialCharge") for a in mol.GetAtoms()]
        if (prepared_net := _integer_charge(sum(charges))) is not None:
            for atom, q in zip(mol.GetAtoms(), charges):
                if (
                    (idx := atom.GetIdx()) not in declared
                    and atom.GetSymbol().upper() in METAL_ELEMENTS
                    and (charge := _integer_charge(q))
                ):
                    atom.SetFormalCharge(charge)
                    declared[idx] = charge
    invalid = "MOL2 atom and bond types do not define a sanitizable chemical graph"
    correction = "supply corrected aromatic bond orders and protonation"
    try:
        _kekulize_with_charges(mol, declared, prepared_net)
    except ValueError as error:
        raise ValueError(f"{invalid} ({error}); {correction}") from error
    for center, bonds in oxyacids.items():
        if all(
            mol.GetBondWithIdx(b).GetBondType() != Chem.BondType.DOUBLE for b in bonds
        ):
            raise ValueError(
                f"{invalid} (atom {center + 1}'s O.co2 oxygens leave it no double "
                "bond to oxygen); supply corrected bond orders"
            )
    if Chem.SanitizeMol(Chem.Mol(mol), catchErrors=True):
        raise ValueError(f"{invalid}; {correction}")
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
    """Use the trusted net charge and map source single bonds to unique atom names."""
    from tmol_core.ligand._atom_typing import _sanitize_tolerant

    _sanitize_tolerant(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Mol2 input has no 3D coordinates: {source}")
    atom_names = _apply_disambiguated_mol2_names(mol)
    n, coords = mol.GetNumAtoms(), mol.GetConformer().GetPositions()
    elements, partial_charges = [], {}
    formal, aromatic, subtypes = (
        np.empty(n, dtype=np.int32),
        np.empty(n, dtype=bool),
        np.empty(n, dtype="U8"),
    )
    for i, a in enumerate(mol.GetAtoms()):
        elements.append(a.GetSymbol())
        formal[i] = a.GetFormalCharge()
        sub = _source_subtype_from_mol2_atom_type(
            a.GetProp("_TriposAtomType") if a.HasProp("_TriposAtomType") else ""
        )
        subtypes[i], aromatic[i] = sub, sub == "ar" or a.GetIsAromatic()
        if a.HasProp("_TriposPartialCharge"):
            partial_charges[atom_names[i]] = float(a.GetProp("_TriposPartialCharge"))

    if res_name is None:
        res_name = _infer_res_name_from_mol2(mol, fallback="L_1")
    atom_array = struc.AtomArray(n)
    atom_array.coord = coords
    atom_array.atom_name = np.array(atom_names, dtype=str)
    atom_array.element = np.array(elements, dtype="U4")
    atom_array.res_name = np.full(n, res_name, dtype=f"U{max(1, len(res_name))}")
    atom_array.chain_id = np.full(n, "A", dtype="U4")
    atom_array.res_id = np.ones(n, dtype=np.int32)
    atom_array.hetero = np.ones(n, dtype=bool)
    atom_array.set_annotation("charge", formal)
    atom_array.set_annotation("tmol_aromatic", aromatic)
    atom_array.set_annotation("tmol_source_subtype", subtypes)

    kekule = Chem.Mol(mol)
    try:
        Chem.Kekulize(kekule, clearAromaticFlags=False)
    except Chem.KekulizeException:
        kekule = mol
    atom_array.bonds = struc.BondList(
        n,
        np.asarray(
            [
                (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _rdkit_bond_to_biotite_type(b))
                for b in kekule.GetBonds()
            ],
            dtype=np.int32,
        ).reshape(-1, 3),
    )
    del kekule
    complete = Chem.Mol(mol)
    for a in complete.GetAtoms():
        a.SetNoImplicit(False)
    complete.UpdatePropertyCache(strict=False)
    use_input = not any(
        a.GetNumImplicitHs() or a.GetNumRadicalElectrons() for a in complete.GetAtoms()
    ) and prepared_net in (0, Chem.GetFormalCharge(mol))
    del complete
    return NonStandardResidueInfo(
        res_name,
        "UNKNOWN",
        tuple(atom_names),
        tuple(elements),
        coords,
        atom_array,
        partial_charges=partial_charges if use_input else None,
        protonate=not use_input,
        original_single_bonds=frozenset(
            frozenset((atom_names[i - 1], atom_names[j - 1]))
            for i, j in single_bond_ids
            if 1 <= i <= n and 1 <= j <= n
        )
        or None,
        source_atom_order=tuple(i for i, e in enumerate(elements) if e != "H"),
    )


def _normalize_radical_oxygens_in_smiles(smiles: str) -> str:
    """Convert bare radical oxygens (``[O]``) to anions and reject other radicals."""
    if (mol := Chem.MolFromSmiles(smiles)) is None:
        return smiles
    fixed = _normalize_radical_oxygens(mol)
    if any(a.GetNumRadicalElectrons() for a in fixed.GetAtoms()):
        raise ValueError("Open-shell ligands are unsupported")
    return smiles if fixed is mol else Chem.MolToSmiles(fixed)


def _dimorphite_protonate_smiles(smiles: str, ph: float = 7.4) -> str:
    """Protonate ``smiles`` at ``ph`` with Dimorphite-DL or return unchanged."""
    if (mol := Chem.MolFromSmiles(smiles)) is None:
        return smiles
    try:
        protonated = protonate_at_ph(mol, ph)
    except Exception:
        logger.warning(
            "Dimorphite protonation failed for SMILES %r; using input", smiles
        )
        return smiles
    return smiles if protonated is None else Chem.MolToSmiles(protonated)


def nonstandard_residue_info_from_smiles_via_mol2(
    smiles: str,
    res_name: str | None = None,
    *,
    ph: float = 7.4,
    seed: int | None = None,
    protonate: bool = True,
    conformer_execution: ConformerExecution | None = None,
) -> NonStandardResidueInfo:
    """Build ``NonStandardResidueInfo`` from ``smiles`` via the charged-mol2 pipeline.

    Raises:
        ValueError: If no charged mol2 can be built for ``smiles``.
    """
    smiles = _normalize_radical_oxygens_in_smiles(smiles)
    prep_smiles = _dimorphite_protonate_smiles(smiles, ph) if protonate else smiles
    source_order = _source_atom_order_from_mapped_smiles(prep_smiles)
    generated = smiles_to_charged_mol2(
        prep_smiles, seed=seed, conformer_execution=conformer_execution
    )
    info = _nonstandard_residue_info_from_mol2_block(
        generated.mol2, res_name=res_name, repair_hydrogens=False
    )
    info.atom_array.set_annotation(
        "charge", np.array(generated.formal_charges, dtype=np.int8)
    )
    result = attr.evolve(
        info,
        source_atom_order=source_order,
        protonation=ProtonationProperties(
            (), "neutral", pH=float(ph), method="dimorphite" if protonate else "input"
        ),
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
    """Reject conflicting component types unless an explicit mapping overrides them."""
    result = dict(explicit or {})
    if "chem_comp_type" not in atom_array.get_annotation_categories() or not len(
        atom_array
    ):
        return result
    names = atom_array.res_name.astype(str)
    values = atom_array.get_annotation("chem_comp_type").astype(str)
    starts = np.r_[True, (names[1:] != names[:-1]) | (values[1:] != values[:-1])]
    declared = {}
    for name, value in sorted(
        set(zip(names[starts].tolist(), values[starts].tolist()))
    ):
        name, value = name.strip().upper(), value.strip().upper()
        if not value or value in {".", "?", "UNKNOWN"} or name in result:
            continue
        if (previous := declared.setdefault(name, value)) != value:
            raise ValueError(
                f"Conflicting chem_comp_type annotations for {name}: "
                f"{previous!r} and {value!r}"
            )
    return {**declared, **result}


def _heavy_atom_counts(atom_array, starts):
    return np.add.reduceat(~np.isin(atom_array.element, _HYDROGEN_ELEMENTS), starts)


def _detect_nonstandard_residues(
    atom_array: struc.AtomArray,
    canonical_ordering: CanonicalOrdering,
    chem_comp_types: Optional[dict] = None,
) -> list[NonStandardResidueInfo]:
    """Return one representative per unknown residue name in input order."""
    chem_comp_types = _component_types_from_annotations(atom_array, chem_comp_types)
    known_names = set(canonical_ordering.restype_io_equiv_classes) | SKIP_RESIDUES
    boundaries = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    residue_starts = boundaries[:-1]
    unknown, residue_names = {}, atom_array.res_name
    for i, start in enumerate(residue_starts):
        raw_name = residue_names[start]
        if (name := raw_name.strip()) not in known_names:
            first_name, copies = unknown.setdefault(name, (raw_name, []))
            if raw_name == first_name:
                copies.append(i)
    if not unknown:
        return []
    heavy_counts = _heavy_atom_counts(atom_array, residue_starts)
    polymer_names = _polymer_entity_residues(atom_array)
    partners_by_name = _cross_residue_partners(atom_array, by_name=True)
    results: list[NonStandardResidueInfo] = []
    for res_name, (_, copies) in unknown.items():
        partners = partners_by_name.get(res_name, {})
        connections = frozenset(partners)
        sub = _select_copy(
            atom_array,
            boundaries,
            np.asarray(copies),
            connections,
            heavy_counts,
            residue_starts[copies[0]],
        )
        component_type = _get_chem_comp_type(res_name, chem_comp_types) or "UNKNOWN"
        linked = bool(connections)
        in_polymer = None if polymer_names is None else res_name in polymer_names
        logger.info(
            "Detected non-standard residue %s (declared type: %s, polymer entity: %s, %d atoms)",
            res_name,
            component_type,
            "unstated" if in_polymer is None else in_polymer,
            len(sub),
        )
        results.append(
            NonStandardResidueInfo(
                res_name,
                component_type,
                tuple(sub.atom_name),
                tuple(sub.element),
                sub.coord.copy(),
                sub,
                covalently_linked=linked,
                connection_atom_names=connections,
                in_polymer_entity=in_polymer,
                connection_partners={a: frozenset(s) for a, s in partners.items()},
                chemistry_problem=_residue_chemistry_problem(
                    atom_array, sub, covalently_linked=linked
                ),
            )
        )
    return results


def _representative_instance(
    atom_array, residue_starts, start, connection_atoms=(), heavy_counts=None
):
    boundaries = np.append(residue_starts, atom_array.array_length())
    counts = (
        _heavy_atom_counts(atom_array, residue_starts)
        if heavy_counts is None
        else heavy_counts
    )
    copies = np.flatnonzero(
        atom_array.res_name[residue_starts] == atom_array.res_name[start]
    )
    return _select_copy(atom_array, boundaries, copies, connection_atoms, counts, start)


def _select_copy(atom_array, boundaries, copies, connection_atoms, heavy_counts, start):
    """Prefer all connection atoms, then heavy-atom count, then resolved geometry."""
    wanted = set(connection_atoms)
    fallback, best_count = None, -1
    for i in copies[np.lexsort((copies, -heavy_counts[copies]))]:
        if fallback is not None and heavy_counts[i] < best_count:
            break
        candidate = atom_array[boundaries[i] : boundaries[i + 1]]
        if wanted and not wanted <= set(candidate.atom_name):
            continue
        if np.isfinite(candidate.coord).all():
            return candidate.copy()
        if fallback is None:
            fallback, best_count = candidate, heavy_counts[i]
    if fallback is not None:
        return fallback.copy()
    return atom_array[
        start : boundaries[1:][np.searchsorted(boundaries[:-1], start)]
    ].copy()


def _with_resolved_coordinates(atom_array, res_name: str):
    """Fit missing coordinates on a copy using custom CCD before bundled CCD."""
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

    names = atom_array.atom_name
    graph = nx.Graph()
    graph.add_nodes_from(names)
    topology = component if component.bonds is not None else atom_array
    if topology.bonds is not None:
        top_names = topology.atom_name
        graph.add_edges_from(
            (a, b)
            for i, j, _ in topology.bonds.as_array()
            if (a := top_names[i]) in graph and (b := top_names[j]) in graph
        )
    placed = _fit_missing_coordinates(
        graph,
        set(names[unresolved]),
        {
            n: xyz
            for n, xyz in zip(component.atom_name, component.coord)
            if np.isfinite(xyz).all()
        },
        dict(zip(names[~unresolved], atom_array.coord[~unresolved])),
    )
    if placed is None:
        return None
    filled = atom_array.copy()
    filled.coord[unresolved] = [placed[n] for n in names[unresolved]]
    return filled


def _is_polymer_linking_component_type(component_type: Optional[str]) -> bool:
    """Check for a polymer-linking or saccharide component type."""
    return bool(component_type) and (
        "LINKING" in component_type or "SACCHARIDE" in component_type
    )


def _polymer_entity_residues(atom_array: struc.AtomArray) -> Optional[frozenset[str]]:
    """Return residue names belonging to a polymer entity, or None if unstated."""
    categories = atom_array.get_annotation_categories()
    names = atom_array.res_name.astype(str)
    for annotation in ("tmol_polymer_entity", "is_polymer"):
        if annotation in categories:
            return frozenset(
                str(n).strip()
                for n in names[atom_array.get_annotation(annotation).astype(bool)]
            )
    if "label_seq_id" not in categories:
        return None
    mask = np.char.strip(atom_array.get_annotation("label_seq_id").astype(str)) != "."
    return frozenset(str(n).strip() for n in names[mask]) or None


def _cross_residue_partners(
    atom_array: struc.AtomArray, *, by_name: bool = False
) -> dict:
    if atom_array.bonds is None or atom_array.bonds.get_bond_count() == 0:
        return {}
    chain_ids = getattr(atom_array, "chain_id", None)
    res_ids, res_names, atom_names = (
        atom_array.res_id,
        atom_array.res_name,
        atom_array.atom_name,
    )
    a_idx, b_idx, _ = atom_array.bonds.as_array().T
    spans = res_ids[a_idx] != res_ids[b_idx]
    for values in (res_names, atom_array.ins_code, chain_ids):
        if values is not None:
            spans |= values[a_idx] != values[b_idx]
    partners = {}
    for a, b in zip(a_idx[spans], b_idx[spans]):
        a, b = int(a), int(b)
        left = (res_names[a].strip(), str(atom_names[a]).strip())
        right = (res_names[b].strip(), str(atom_names[b]).strip())
        for idx, (residue, atom), other in ((a, left, right), (b, right, left)):
            key = (
                residue
                if by_name
                else (
                    None if chain_ids is None else chain_ids[idx],
                    res_ids[idx],
                    residue,
                )
            )
            partners.setdefault(key, {}).setdefault(atom, set()).add(other)
    return partners


def _cross_residue_bond_atoms(
    atom_array: struc.AtomArray,
) -> tuple[dict[tuple, frozenset[str]], dict[tuple, dict[str, frozenset[tuple]]]]:
    """Return linked atoms by residue and partners by residue and atom."""
    partners = _cross_residue_partners(atom_array)
    return (
        {k: frozenset(v) for k, v in partners.items()},
        {k: {a: frozenset(s) for a, s in v.items()} for k, v in partners.items()},
    )


def _residue_names_with_cross_residue_bonds(
    atom_array: struc.AtomArray,
) -> frozenset[str]:
    """Names of the residues that have at least one bond to a different residue."""
    return frozenset(_cross_residue_partners(atom_array, by_name=True))
