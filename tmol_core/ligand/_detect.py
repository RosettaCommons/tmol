"""Detect nonstandard residues using input sequence and component annotations."""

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
from tmol_core.ligand import _input_repair as _ir, _mol2_reader as _m2r
from tmol_core.ligand._graph_utils import _HYDROGEN_ELEMENTS
from tmol_core.ligand._input_repair import _fit_missing_coordinates
from tmol_core.ligand._mol2_names import _apply_disambiguated_mol2_names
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
    cats, bonds = atom_array.get_annotation_categories(), atom_array.bonds
    coords = np.round(np.asarray(atom_array.coord, dtype=np.float64), 4) + 0.0
    ann = atom_array.get_annotation
    return (
        np.ascontiguousarray(coords, dtype=np.float64).tobytes(),
        tuple(map(str, atom_array.element)),
        bonds.as_array().tobytes() if bonds is not None else b"",
        *(
            np.ascontiguousarray(ann(n), dtype=dt).tobytes() if n in cats else b""
            for n, dt in (("charge", np.int64), ("tmol_aromatic", bool))
        ),
        *(
            tuple(map(str, ann(n))) if n in cats else ()
            for n in ("tmol_subtype", "tmol_source_subtype")
        ),
    )


def _ccd_reg(arr):
    return getattr(arr, "_custom_ccd_registry", None)


def _lookup_custom_ccd_template(reg, name: str):
    if not reg:
        return None
    if name in reg:
        return reg[name]
    if not isinstance(name, str):
        return None
    norm = name.strip().upper()
    matches = [k for k in reg if isinstance(k, str) and k.strip().upper() == norm]
    if len(matches) > 1:
        keys = ", ".join(map(repr, sorted(matches)))
        raise ValueError(
            f"Ambiguous custom CCD template lookup for {name!r}: matched {keys}"
        )
    return reg[matches[0]] if matches else None


def _lookup_custom_ccd_templates(names, *registries):
    regs = [r for r in registries if r]
    if not regs or not len(names):
        return None
    spellings = sorted({str(n) for n in names})
    resolved = [
        next(
            (t for r in regs if (t := _lookup_custom_ccd_template(r, s)) is not None),
            None,
        )
        for s in spellings
    ]
    if any(t is not resolved[0] for t in resolved[1:]):
        joined = ", ".join(map(repr, spellings))
        raise ValueError(
            f"Conflicting custom CCD templates for residue spellings {joined}"
        )
    return resolved[0]


def _norm_element(el) -> str:
    s = str(el).strip().capitalize()
    return "H" if s in ("D", "T") else s


def _match_atom_indices(
    src_names, dst_names, src_elements=None, dst_elements=None
) -> list[int | None]:
    raw, dst_list = list(map(str, src_names)), list(map(str, dst_names))
    use_elem = src_elements is not None and dst_elements is not None
    src_el = [_norm_element(e) for e in src_elements] if use_elem else None
    dst_el = [_norm_element(e) for e in dst_elements] if use_elem else None

    def grouped(names, elems, *, strip=False, skip=()):
        out_map: dict[object, list[int]] = {}
        for idx, name in enumerate(names):
            if idx not in skip:
                nm = name.strip() if strip else name
                out_map.setdefault((nm, elems[idx]) if use_elem else nm, []).append(idx)
        return out_map

    src_exact, dst_exact = grouped(raw, src_el), grouped(dst_list, dst_el)
    out: list[int | None] = [None] * len(raw)
    claimed: set[int] = set()
    for key, sids in src_exact.items():
        if len(sids) == 1 and len(dids := dst_exact.get(key, ())) == 1:
            out[sids[0]] = dids[0]
            claimed.add(dids[0])

    unclaimed = grouped(dst_list, dst_el, strip=True, skip=claimed)
    pending: dict[int, list[int]] = {}
    for i, n in enumerate(raw):
        if out[i] is not None:
            continue
        k = (n.strip(), src_el[i]) if use_elem else n.strip()
        if not (matches := unclaimed.get(k)):
            continue
        if len(matches) == 1:
            pending.setdefault(matches[0], []).append(i)
        elif len(uniq := sorted({dst_list[j] for j in matches})) > 1:
            raise ValueError(
                f"Ambiguous atom name {n!r}: matched {', '.join(map(repr, uniq))}"
            )
    for dst_j, sids in pending.items():
        if len(sids) == 1:
            out[sids[0]] = dst_j
    return out


def _match_atoms(src: struc.AtomArray, dst: struc.AtomArray) -> list[int | None]:
    return _match_atom_indices(src.atom_name, dst.atom_name, src.element, dst.element)


def _match_atom_names(
    src_names, dst_names, src_elements=None, dst_elements=None
) -> list[str | None]:
    dst_list = list(map(str, dst_names))
    return [
        None if j is None else dst_list[j]
        for j in _match_atom_indices(src_names, dst_list, src_elements, dst_elements)
    ]


def _int_charge(atom_array: struc.AtomArray, idx: int = 0) -> int | None:
    if "charge" not in atom_array.get_annotation_categories():
        return None
    val = atom_array.charge[idx]
    if isinstance(val, (float, np.floating)) and not np.isfinite(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _leaving_atom_mask(tpl: struc.AtomArray) -> np.ndarray:
    raw = np.asarray(tpl.get_annotation("is_leaving_atom"))
    if raw.ndim != 1:
        raise ValueError(
            f"is_leaving_atom annotation must be 1D, got shape {raw.shape}"
        )
    if raw.dtype == np.bool_:
        return raw
    if raw.dtype.kind in ("i", "u") and ((raw == 0) | (raw == 1)).all():
        return raw.astype(bool)
    raise ValueError(
        "is_leaving_atom annotation must contain boolean or 0/1 integer values, "
        f"got dtype {raw.dtype}"
    )


def _residue_chemistry_problem(
    atom_array: struc.AtomArray, residue: struc.AtomArray, *, covalently_linked: bool
) -> Optional[str]:
    if not len(residue) or (
        covalently_linked and len({str(n) for n in residue.res_name}) <= 1
    ):
        return None
    raw = str(residue.res_name[0])
    name = raw.strip()
    tpl = _lookup_custom_ccd_templates(
        residue.res_name, _ccd_reg(atom_array), _ccd_reg(residue)
    )
    if covalently_linked:
        return None
    if len(residue) == 1:
        cats, get = residue.get_annotation_categories(), residue.get_annotation

        def _charge() -> int:
            return 0 if (q := _int_charge(residue)) is None else q

        src = (
            str(get(_SOURCE_FORMAL_CHARGE_ANNOTATION)[0]).strip()
            if _SOURCE_FORMAL_CHARGE_ANNOTATION in cats
            else ""
        )
        aname = str(residue.atom_name[0]).strip()
        el = str(residue.element[0]).strip().capitalize()
        spec = (
            bool(get(_FORMAL_CHARGE_SPECIFIED_ANNOTATION)[0])
            if _FORMAL_CHARGE_SPECIFIED_ANNOTATION in cats
            else src not in ("", ".", "?") or _charge() != 0
        )
        if not spec:
            return (
                f"{name}: formal charge is unspecified for isolated {el} atom {aname}; "
                "no bond or hydrogen valence can establish its charge. Supply "
                "_atom_site.pdbx_formal_charge or _chem_comp_atom.charge, use a "
                "CCD component code, or load its prepared .tmol parameters"
            )
        if el in _HALOGEN_ELEMENTS and _charge() == 0:
            try:
                src_q = int(src)
            except ValueError:
                src_q = 0
            ccd_q = (
                _int_charge(tpl, int(sel[0]))
                if tpl is not None
                and len(sel := np.flatnonzero(tpl.atom_name.astype(str) == aname)) == 1
                else None
            )
            note = (
                f", while the CCD component definition declares {ccd_q}"
                if ccd_q is not None and ccd_q != src_q
                else ""
            )
            return (
                f"{name}: source explicitly declares formal charge {src_q} for isolated "
                f"{el}{note}. Neutral monatomic {el} cannot be safely regenerated as an "
                "aqueous ligand because closed-shell preparation may create HCl-like "
                "hydrogen-halide chemistry. Correct the source formal charge, supply "
                "explicit HCl/hydrogen-halide chemistry, provide prepared parameters "
                "with params_files, or skip the residue with strict_ligands=False."
            )
    if tpl is None:
        return None
    req = ~np.isin(tpl.element, ("H", "D", "T"))
    if "is_leaving_atom" in tpl.get_annotation_categories():
        req &= ~_leaving_atom_mask(tpl)
    present = {j for j in _match_atoms(residue, tpl) if j is not None}
    if miss := {str(tpl.atom_name[j]) for j in np.flatnonzero(req) if j not in present}:
        return f"{raw}: missing declared heavy atoms: {', '.join(sorted(miss))}"
    return None


_RDKIT_TO_BIOTITE_BOND = {
    getattr(Chem.BondType, name): int(getattr(struc.BondType, name))
    for name in ("SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE", "AROMATIC")
}


class _ComponentTypeMap(dict):
    __slots__ = ("_fallback",)

    def __init__(self, exact: dict, fallback: dict) -> None:
        super().__init__(exact)
        self._fallback = fallback


class _AmbiguousType(tuple):
    pass


def _raise_ctype_conflict(name: str, values) -> None:
    raise ValueError(
        f"Conflicting explicit chem_comp_type values for {name}: "
        f"{', '.join(map(repr, values))}"
    )


def _get_chem_comp_type(
    res_name: str, chem_comp_types: Optional[dict] = None
) -> Optional[str]:
    if not chem_comp_types:
        return None
    table = (
        chem_comp_types
        if isinstance(chem_comp_types, _ComponentTypeMap)
        else _normalize_explicit_component_types(chem_comp_types)
    )
    raw = str(res_name)
    if raw in table:
        declared = table[raw]
    else:
        norm = raw.strip().upper()
        if isinstance(declared := table._fallback.get(norm), _AmbiguousType):
            _raise_ctype_conflict(norm, declared)
    return declared.upper() if declared else None


def _chem_comp_types_from_cif(cif_path) -> dict:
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
    bt, cbt, sbt = bond.GetBondType(), Chem.BondType, struc.BondType
    if bond.GetIsAromatic():
        aro = {cbt.SINGLE: sbt.AROMATIC_SINGLE, cbt.DOUBLE: sbt.AROMATIC_DOUBLE}
        return int(aro.get(bt, sbt.AROMATIC))
    return _RDKIT_TO_BIOTITE_BOND.get(bt, int(sbt.ANY))


def _infer_res_name_from_mol2(mol: Chem.Mol, fallback: str) -> str:
    for a in mol.GetAtoms():
        if a.HasProp("_TriposSubstName") and (
            s := a.GetProp("_TriposSubstName").strip()
        ):
            return s
    return fallback


def _source_subtype_from_mol2_atom_type(mol2_type: str) -> str:
    parts = (mol2_type or "").split(".", 2)
    return parts[1] if len(parts) > 1 and parts[1] else "?"


def _mol2_charge_model_from_text(mol2_text: str) -> str:
    lines = [s for line in mol2_text.splitlines() if (s := line.strip())]
    for i, s in enumerate(lines):
        if s.startswith("@<TRIPOS>MOLECULE"):
            tail = lines[i + 1 : i + 5]
            if len(tail) == 4 and not any(t.startswith("@<TRIPOS>") for t in tail):
                return tail[3].upper()
            break
    return ""


def _mol2_single_bond_ids(mol2_text: str) -> frozenset[frozenset[int]]:
    atom_ids, pairs = {}, []
    for section, fields in _m2r._iter_mol2_records(mol2_text):
        if section == "@<TRIPOS>ATOM":
            atom_ids[int(fields[0])] = len(atom_ids) + 1
        elif section == "@<TRIPOS>BOND" and len(fields) >= 4 and fields[3] == "1":
            try:
                pairs.append((int(fields[1]), int(fields[2])))
            except ValueError:
                pass
    if atom_ids and (missing := sorted({a for p in pairs for a in p} - set(atom_ids))):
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
    if not np.isfinite(q):
        return None
    return r if abs(q - (r := round(q))) <= _MOL2_CHARGE_TOLERANCE else None


def _charge_model_is_authoritative(model: str) -> bool:
    """Recognize prepared charges. Regenerate unknown or population models."""
    return model.upper().removesuffix("_CHARGES") in _PREPARED_CHARGE_MODELS


def _apply_mol2_metadata(mol, text):
    """Keep declared and synthesized charges separate to detect chemistry rewrites."""
    indices, declared, deloc, coords, atom_id = {}, {}, set(), [], None
    for section, f in _m2r._iter_mol2_records(text):
        if section == "@<TRIPOS>ATOM":
            if (aid := int(f[0])) in indices:
                raise ValueError(f"Duplicate MOL2 atom ID {f[0]}")
            idx = indices[aid] = len(indices)
            atom = mol.GetAtomWithIdx(idx)
            coords.append([float(v) for v in f[2:5]])
            atom.SetProp("_TriposAtomName", f[1])
            atom.SetProp("_TriposAtomType", f[5])
            if len(f) >= 9:
                atom.SetDoubleProp("_TriposPartialCharge", float(f[8]))
        elif section == "@<TRIPOS>BOND":
            if f[3] not in ("1", "2", "3", "4", "ar", "am"):
                raise ValueError(
                    f"Undefined MOL2 bond order {f[3]!r} between atom IDs "
                    f"{f[1]} and {f[2]}; supply explicit chemical bond orders"
                )
            if f[3] == "ar":
                deloc.add(frozenset((indices[int(f[1])], indices[int(f[2])])))
        elif section == "@<TRIPOS>UNITY_ATOM_ATTR":
            if f[0] == "charge":
                idx, charge = indices[atom_id], int(f[1])
                mol.GetAtomWithIdx(idx).SetFormalCharge(charge)
                declared[idx] = charge
            elif f[0].isdigit():
                atom_id = int(f[0])

    mol.GetConformer().SetPositions(np.asarray(coords, dtype=np.float64))
    synthesized: dict = {}
    _ir._infer_oxyacid_bonds(mol, declared, deloc, synthesized)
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
    mol2_path: str | Path, res_name: str | None = None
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

    try:
        with Path(path).open("rb") as stream:
            if not any(chunk.strip() for chunk in iter(lambda: stream.read(4096), b"")):
                raise ValueError(f"{path}: empty SDF/MOL file (no readable molecule)")
    except FileNotFoundError as err:
        raise ValueError(f"{path}: no readable molecule") from err
    sup = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
    if (mol := next(iter(sup), None)) is None:
        raise ValueError(f"{path}: no readable molecule")
    atoms = list(mol.GetAtoms())
    explicit_h = any(a.GetAtomicNum() == 1 for a in atoms)
    _normalize_non_ring_aromatic_bonds(mol)
    for a in atoms:
        a.SetNoImplicit(explicit_h)
    mol.UpdatePropertyCache(strict=False)
    fix_charge_based_on_valence(mol)
    if not any(b.GetIsAromatic() for b in mol.GetBonds()):
        mol.SetProp(_SOURCE_KEKULE_PROP, "1")
    info = _nonstandard_residue_info_from_mol2_mol(
        mol, None, res_name, source=str(path)
    )
    if not mol.GetConformer().Is3D():
        # Wedge bonds are lost in AtomArray's bond table. Preserve the
        # assignments independently of any hydrogens placed during preparation.
        stereo = np.full(len(info.atom_array), "", dtype="U1")
        for index, label in Chem.FindMolChiralCenters(mol):
            stereo[index] = label
        info.atom_array.set_annotation("tmol_sdf_stereo", stereo)
    return info


def _oxyacid_aromatic_bonds(mol: Chem.Mol, types: list[str]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.AROMATIC:
            for o in (b.GetBeginAtomIdx(), b.GetEndAtomIdx()):
                if types[o] == "O.co2":
                    groups.setdefault(b.GetOtherAtomIdx(o), []).append(b.GetIdx())
    return groups


def _nonstandard_residue_info_from_mol2_block(  # noqa: C901
    mol2_block: str, res_name: str | None = None, *, repair_hydrogens: bool = True
) -> NonStandardResidueInfo:
    """Read one MOL2 block. Disable hydrogen repair to retain generated atom order."""
    if mol2_block.count("@<TRIPOS>MOLECULE") != 1:
        raise ValueError("Expected exactly one MOL2 molecule record")

    def parse(block: str):
        m, r = _m2r._mol2_skeleton(block), _m2r._mol2_atom_rows(block)
        return m, r, [row[5] for row in r]

    mol, rows, types = parse(mol2_block)
    if repair_hydrogens:
        pre, table = _m2r._mol2_formal_charges(mol2_block), Chem.GetPeriodicTable()
        oxy = {b for bs in _oxyacid_aromatic_bonds(mol, types).values() for b in bs}
        drop = set()
        for atom, row in zip(mol.GetAtoms(), rows):
            atom.SetFormalCharge(pre.get(int(row[0]), 0))
            bonds = atom.GetBonds()
            if atom.GetAtomicNum() == 1 or any(
                b.GetBondType() == Chem.BondType.AROMATIC and b.GetIdx() not in oxy
                for b in bonds
            ):
                continue
            val = int(round(sum(b.GetBondTypeAsDouble() for b in bonds)))
            allowed = [v for v in table.GetValenceList(atom.GetAtomicNum()) if v >= 0]
            if not (allowed and val == min(allowed) + 1):
                drop.update(
                    int(rows[i][0]) for i in _ir._misplaced_hydrogens(atom, val)
                )
        if drop:
            mol2_block = _m2r._drop_mol2_atoms(mol2_block, drop)
            mol, rows, types = parse(mol2_block)
    declared, _ = _apply_mol2_metadata(mol, mol2_block)
    oxyacids, atoms = _oxyacid_aromatic_bonds(mol, types), list(mol.GetAtoms())
    for idx, atom_type in enumerate(types):
        if atom_type == "N.4" and idx not in declared:
            atoms[idx].SetFormalCharge(1)
    prepared_net = None
    if _charge_model_is_authoritative(_mol2_charge_model_from_text(mol2_block)) and all(
        a.HasProp("_TriposPartialCharge") for a in atoms
    ):
        charges = [a.GetDoubleProp("_TriposPartialCharge") for a in atoms]
        if (prepared_net := _integer_charge(sum(charges))) is not None:
            for idx, (atom, q) in enumerate(zip(atoms, charges)):
                if (
                    idx not in declared
                    and atom.GetSymbol().upper() in METAL_ELEMENTS
                    and (charge := _integer_charge(q))
                ):
                    atom.SetFormalCharge(charge)
                    declared[idx] = charge
    invalid = "MOL2 atom and bond types do not define a sanitizable chemical graph"
    correction = "supply corrected aromatic bond orders and protonation"
    try:
        _m2r._kekulize_with_charges(mol, declared, prepared_net)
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
    n, atoms = mol.GetNumAtoms(), list(mol.GetAtoms())
    coords = mol.GetConformer().GetPositions()
    elements = [a.GetSymbol() for a in atoms]
    formal = np.fromiter((a.GetFormalCharge() for a in atoms), np.int32, n)
    raw_sub = [
        (
            _source_subtype_from_mol2_atom_type(a.GetProp("_TriposAtomType"))
            if a.HasProp("_TriposAtomType")
            else "?"
        )
        for a in atoms
    ]
    aromatic = np.fromiter(
        (s == "ar" or a.GetIsAromatic() for s, a in zip(raw_sub, atoms)), bool, n
    )
    partial_charges = {
        nm: a.GetDoubleProp("_TriposPartialCharge")
        for nm, a in zip(atom_names, atoms)
        if a.HasProp("_TriposPartialCharge")
    }
    res_name = _infer_res_name_from_mol2(mol, "L_1") if res_name is None else res_name
    arr = struc.AtomArray(n)
    arr.coord, arr.atom_name = coords, np.array(atom_names, dtype=str)
    arr.element = np.array(elements, dtype="U4")
    arr.res_name = np.full(n, res_name, dtype=f"U{max(1, len(res_name))}")
    arr.chain_id = np.full(n, "A", dtype="U4")
    arr.res_id, arr.hetero = np.ones(n, dtype=np.int32), np.ones(n, dtype=bool)
    arr.set_annotation("charge", formal)
    arr.set_annotation("tmol_aromatic", aromatic)
    arr.set_annotation("tmol_source_subtype", np.array(raw_sub, dtype="U8"))

    kekule = Chem.Mol(mol)
    try:
        Chem.Kekulize(kekule, clearAromaticFlags=False)
    except Chem.KekulizeException:
        kekule = mol
    bl = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _rdkit_bond_to_biotite_type(b))
        for b in kekule.GetBonds()
    ]
    arr.bonds = struc.BondList(n, np.asarray(bl, dtype=np.int32).reshape(-1, 3))
    complete = Chem.Mol(mol)
    for a in complete.GetAtoms():
        a.SetNoImplicit(False)
    complete.UpdatePropertyCache(strict=False)
    ok_h = not any(
        a.GetNumImplicitHs() or a.GetNumRadicalElectrons() for a in complete.GetAtoms()
    )
    use_input = ok_h and prepared_net in (0, Chem.GetFormalCharge(mol))
    orig_single = (
        frozenset(
            frozenset((atom_names[i - 1], atom_names[j - 1]))
            for i, j in single_bond_ids
            if 1 <= i <= n and 1 <= j <= n
        )
        or None
    )
    return NonStandardResidueInfo(
        res_name,
        "UNKNOWN",
        tuple(atom_names),
        tuple(elements),
        coords,
        arr,
        partial_charges=partial_charges if use_input else None,
        protonate=not use_input,
        original_single_bonds=orig_single,
        source_atom_order=tuple(i for i, e in enumerate(elements) if e != "H"),
    )


def _normalize_radical_oxygens_in_smiles(smiles: str) -> str:
    """Convert bare radical oxygens (``[O]``) to anions and reject other radicals."""
    if (mol := Chem.MolFromSmiles(smiles)) is None:
        return smiles
    fixed = _ir._normalize_radical_oxygens(mol)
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
    """Build ``NonStandardResidueInfo`` from ``smiles`` via the charged-mol2 pipeline."""
    smiles = _normalize_radical_oxygens_in_smiles(smiles)
    prep = _dimorphite_protonate_smiles(smiles, ph) if protonate else smiles
    order = _source_atom_order_from_mapped_smiles(prep)
    # MOL2 preserves atom order but assigns chirality from generated coordinates.
    # Keep the input tags (including those derived from observed 3D geometry).
    parsed = Chem.MolFromSmiles(prep) if "@" in prep else None
    gen = smiles_to_charged_mol2(
        prep, seed=seed, conformer_execution=conformer_execution
    )
    info = _nonstandard_residue_info_from_mol2_block(
        gen.mol2, res_name=res_name, repair_hydrogens=False
    )
    info.atom_array.set_annotation(
        "charge", np.array(gen.formal_charges, dtype=np.int8)
    )
    mask = np.zeros(len(info.atom_array), dtype=bool)
    if parsed is not None:
        for atom in parsed.GetAtoms():
            mask[atom.GetIdx()] = atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    info.atom_array.set_annotation("tmol_input_chiral", mask)
    result = attr.evolve(
        info,
        source_atom_order=order,
        protonation=ProtonationProperties(
            (), "neutral", pH=float(ph), method="dimorphite" if protonate else "input"
        ),
        partial_charges=dict(zip(info.atom_array.atom_name, gen.partial_charges)),
    )
    if gen.ff_converged:
        object.__setattr__(
            result,
            "_ff_minimized_fingerprint",
            _ff_minimization_fingerprint(result.atom_array),
        )
    return result


def _normalize_explicit_component_types(explicit) -> _ComponentTypeMap:
    exact, grouped = {}, {}
    for k, v in ({} if explicit is None else explicit).items():
        val = v.strip().upper() if isinstance(v, str) else v
        exact[k] = val
        if isinstance(k, str) and val not in (
            vals := grouped.setdefault(k.strip().upper(), [])
        ):
            vals.append(val)
    fallback = {
        norm: vals[0] if len(vals) == 1 else _AmbiguousType(sorted(vals, key=str))
        for norm, vals in grouped.items()
    }
    return _ComponentTypeMap(exact, fallback)


def _component_types_from_annotations(atom_array, explicit=None):
    """Reject conflicting component types unless an explicit mapping overrides them."""
    result = _normalize_explicit_component_types(explicit)
    if (
        not len(atom_array)
        or "chem_comp_type" not in atom_array.get_annotation_categories()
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
        if not value or value in {".", "?", "UNKNOWN"} or name in result._fallback:
            continue
        if (prev := declared.setdefault(name, value)) != value:
            raise ValueError(
                f"Conflicting chem_comp_type annotations for {name}: {prev!r} and {value!r}"
            )
    return _ComponentTypeMap({**declared, **result}, {**declared, **result._fallback})


def _heavy_atom_counts(atom_array, starts):
    return np.add.reduceat(~np.isin(atom_array.element, _HYDROGEN_ELEMENTS), starts)


def _detect_nonstandard_residues(
    atom_array: struc.AtomArray,
    canonical_ordering: CanonicalOrdering,
    chem_comp_types: Optional[dict] = None,
) -> list[NonStandardResidueInfo]:
    """Return one representative per unknown residue name in input order."""
    chem_comp_types = _component_types_from_annotations(atom_array, chem_comp_types)
    known = set(canonical_ordering.restype_io_equiv_classes) | SKIP_RESIDUES
    bounds = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    starts, unknown, rnames = bounds[:-1], {}, atom_array.res_name
    for i, (start, stop) in enumerate(zip(starts, bounds[1:])):
        raw = str(rnames[start])
        if (name := raw.strip()) not in known:
            first, copies, spellings = unknown.setdefault(name, (raw, [], set()))
            spellings.update(map(str, rnames[start:stop]))
            if raw == first:
                copies.append(i)
    if not unknown:
        return []
    resolved_types = {}
    for res_name, (_, _, spellings) in unknown.items():
        ctypes = {
            _get_chem_comp_type(r, chem_comp_types) or "UNKNOWN"
            for r in sorted(spellings)
        }
        if len(ctypes) > 1:
            _raise_ctype_conflict(res_name.upper(), sorted(ctypes, key=str))
        resolved_types[res_name] = next(iter(ctypes))
    heavy = _heavy_atom_counts(atom_array, starts)
    polymer_names = _polymer_entity_residues(atom_array)
    partners_by_name = _cross_residue_partners(atom_array, by_name=True)
    results: list[NonStandardResidueInfo] = []
    for res_name, (_, copies, spellings) in unknown.items():
        partners = partners_by_name.get(res_name, {})
        conns, linked = frozenset(partners), bool(partners)
        sub = _select_copy(
            atom_array, bounds, np.asarray(copies), conns, heavy, starts[copies[0]]
        )
        if len(spellings) > 1:
            _lookup_custom_ccd_templates(spellings, _ccd_reg(atom_array), _ccd_reg(sub))
        ctype = resolved_types[res_name]
        in_poly = None if polymer_names is None else res_name in polymer_names
        logger.info(
            "Detected non-standard residue %s (declared type: %s, polymer entity: %s, %d atoms)",
            res_name,
            ctype,
            "unstated" if in_poly is None else in_poly,
            len(sub),
        )
        results.append(
            NonStandardResidueInfo(
                res_name,
                ctype,
                tuple(sub.atom_name),
                tuple(sub.element),
                sub.coord.copy(),
                sub,
                covalently_linked=linked,
                connection_atom_names=conns,
                in_polymer_entity=in_poly,
                connection_partners={a: frozenset(s) for a, s in partners.items()},
                chemistry_problem=_residue_chemistry_problem(
                    atom_array, sub, covalently_linked=linked
                ),
            )
        )
    return results


def _copy_registry(dst: struc.AtomArray, reg) -> None:
    if reg is not None and (
        not hasattr(dst, "_custom_ccd_registry") or dst._custom_ccd_registry is reg
    ):
        dst._custom_ccd_registry = dict(reg)


def _representative_instance(
    atom_array, residue_starts, start, connection_atoms=(), heavy_counts=None
):
    rs, bounds = residue_starts, np.append(residue_starts, atom_array.array_length())
    counts = (
        _heavy_atom_counts(atom_array, rs) if heavy_counts is None else heavy_counts
    )
    copies = np.flatnonzero(atom_array.res_name[rs] == atom_array.res_name[start])
    return _select_copy(atom_array, bounds, copies, connection_atoms, counts, start)


def _select_copy(atom_array, boundaries, copies, connection_atoms, heavy_counts, start):
    """Prefer all connection atoms, then heavy-atom count, then resolved geometry."""
    wanted, chosen, fallback, best = set(connection_atoms), None, None, -1
    hc = heavy_counts
    order = copies if len(copies) == 1 else copies[np.lexsort((copies, -hc[copies]))]
    for i in order:
        if fallback is not None and hc[i] < best:
            break
        cand = atom_array[boundaries[i] : boundaries[i + 1]]
        if wanted and not wanted <= set(cand.atom_name):
            continue
        if len(copies) == 1 or np.isfinite(cand.coord).all():
            chosen = cand
            break
        if fallback is None:
            fallback, best = cand, hc[i]
    if (chosen := chosen if chosen is not None else fallback) is None:
        stop = boundaries[1:][np.searchsorted(boundaries[:-1], start)]
        chosen = atom_array[start:stop]
    out = chosen.copy()
    _copy_registry(out, _ccd_reg(atom_array))
    return out


def _has_bonds(arr: struc.AtomArray) -> bool:
    return arr.bonds is not None and bool(arr.bonds.get_bond_count())


def _atom_bond_graph(
    topo: struc.AtomArray, dst: struc.AtomArray | None = None
) -> nx.Graph:
    n = len(topo if dst is None else dst)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    if _has_bonds(topo):
        idx = range(n) if dst is None or dst is topo else _match_atoms(topo, dst)
        graph.add_edges_from(
            (a, b)
            for i, j, _ in topo.bonds.as_array()
            if (a := idx[i]) is not None
            and (b := idx[j]) is not None
            and a < n
            and b < n
        )
    return graph


def _elements_compatible(src: struc.AtomArray, ref: struc.AtomArray) -> bool:
    matched = _match_atoms(src, ref)
    claimed = {j for j in matched if j is not None}
    exact_el: dict[str, set[str]] = {}
    stripped_el: dict[str, set[str]] = {}
    for j, (rn, re) in enumerate(zip(ref.atom_name, ref.element)):
        s, el = str(rn), _norm_element(re)
        exact_el.setdefault(s, set()).add(el)
        if j not in claimed:
            stripped_el.setdefault(s.strip(), set()).add(el)
    for i, j in enumerate(matched):
        s, el = str(src.atom_name[i]), _norm_element(src.element[i])
        allowed = (
            exact_el.get(s)
            if s in exact_el
            else (stripped_el.get(s.strip()) if j is None else None)
        )
        if allowed is not None and el not in allowed:
            return False
    return True


def _topology_compatible(src, ref, *, require_ref_bonds: bool = True) -> bool:
    if not _elements_compatible(src, ref):
        return False
    if not _has_bonds(src):
        return True
    if not _has_bonds(ref):
        return not require_ref_bonds
    g_ref = _atom_bond_graph(ref)
    return all(g_ref.has_edge(u, v) for u, v in _atom_bond_graph(src, ref).edges())


def _compatible_bundled(code: str, comp, atom_array, ccd):
    try:
        bundled = ccd.atom_array_from_bundled_ccd_code(
            code.upper(), ccd_mirror_path=None
        )
    except (ValueError, KeyError):
        return None
    if _topology_compatible(comp, bundled) and _topology_compatible(
        atom_array, bundled
    ):
        return bundled
    return None


def _matched_finite_coords(mapping, coords) -> dict[int, np.ndarray]:
    return {
        j: c for j, c in zip(mapping, coords) if j is not None and np.isfinite(c).all()
    }


def _fill_template_from_bundled(comp, bundled, atom_array, missing) -> None:
    ref = _matched_finite_coords(range(len(bundled)), bundled.coord)
    comp_to_b = _match_atoms(comp, bundled)
    miss_idx = np.flatnonzero(missing)
    if not (fillable := {comp_to_b[i] for i in miss_idx if comp_to_b[i] in ref}):
        return
    obs_to_b = {j for j in _match_atoms(atom_array, bundled) if j is not None}
    obs_ref = _matched_finite_coords(comp_to_b, comp.coord)
    if not (obs_ref.keys() & obs_to_b):
        placed = ref
    else:
        g_comp = _atom_bond_graph(
            comp if _has_bonds(comp) else bundled, bundled
        ).subgraph({j for j in comp_to_b if j in ref})
        placed = {}
        for grp in nx.connected_components(g_comp.subgraph(fillable)):
            if (fit := _fit_missing_coordinates(g_comp, grp, ref, obs_ref)) is not None:
                placed.update(fit)
    for i in miss_idx:
        if comp_to_b[i] in placed:
            comp.coord[i] = placed[comp_to_b[i]]


def _fit_from_component(comp, atom_array, unresolved):
    return _fit_missing_coordinates(
        _atom_bond_graph(comp if _has_bonds(comp) else atom_array, atom_array),
        {int(i) for i in np.flatnonzero(unresolved)},
        _matched_finite_coords(_match_atoms(comp, atom_array), comp.coord),
        _matched_finite_coords(range(len(atom_array)), atom_array.coord),
    )


def _with_resolved_coordinates(atom_array, res_name: str):
    unresolved = ~np.isfinite(atom_array.coord).all(axis=-1)
    if not unresolved.any():
        return atom_array
    if unresolved.all():
        return None
    reg, raw_names = _ccd_reg(atom_array), {str(n) for n in atom_array.res_name}
    same_code = bool(raw_names) and {n.strip().upper() for n in raw_names} == {
        res_name.strip().upper()
    }
    if len(raw_names) > 1 and not same_code:
        _lookup_custom_ccd_templates(raw_names, reg)
    tpl = _lookup_custom_ccd_templates(raw_names if same_code else (res_name,), reg)
    from atomworks.io.utils import ccd

    code = res_name.strip() or res_name
    if tpl is not None:
        comp = tpl.copy()
        if not _elements_compatible(atom_array, comp):
            return None
        bundled, missing = None, ~np.isfinite(comp.coord).all(axis=-1)
        if missing.any() and (
            bundled := _compatible_bundled(code, comp, atom_array, ccd)
        ):
            _fill_template_from_bundled(comp, bundled, atom_array, missing)
        placed = (
            _fit_from_component(comp, atom_array, unresolved)
            if _topology_compatible(atom_array, comp, require_ref_bonds=False)
            else None
        )
        if placed is None:
            if not missing.any():
                bundled = _compatible_bundled(code, comp, atom_array, ccd)
            if bundled is not None:
                placed = _fit_from_component(bundled, atom_array, unresolved)
    else:
        try:
            comp = ccd.atom_array_from_ccd_code(code, ccd_mirror_path=None)
        except (ValueError, KeyError):
            return None
        placed = (
            _fit_from_component(comp, atom_array, unresolved)
            if _topology_compatible(atom_array, comp)
            else None
        )
    if placed is None:
        return None
    filled = atom_array.copy()
    for i in np.flatnonzero(unresolved):
        filled.coord[i] = placed[int(i)]
    _copy_registry(filled, reg)
    return filled


def _is_polymer_linking_component_type(component_type: Optional[str]) -> bool:
    return bool(component_type) and (
        "LINKING" in component_type or "SACCHARIDE" in component_type
    )


def _polymer_entity_residues(atom_array: struc.AtomArray) -> Optional[frozenset[str]]:
    cats = atom_array.get_annotation_categories()
    names = atom_array.res_name.astype(str)
    for ann in ("tmol_polymer_entity", "is_polymer"):
        if ann in cats:
            mask = atom_array.get_annotation(ann).astype(bool)
            return frozenset(str(n).strip() for n in names[mask])
    if "label_seq_id" not in cats:
        return None
    mask = np.char.strip(atom_array.get_annotation("label_seq_id").astype(str)) != "."
    return frozenset(str(n).strip() for n in names[mask]) or None


def _cross_residue_partners(
    atom_array: struc.AtomArray, *, by_name: bool = False
) -> dict:
    if not _has_bonds(atom_array):
        return {}
    cids = getattr(atom_array, "chain_id", None)
    rids, rnames, anames = atom_array.res_id, atom_array.res_name, atom_array.atom_name
    ai, bi, _ = atom_array.bonds.as_array().T
    spans = rids[ai] != rids[bi]
    for vals in (rnames, atom_array.ins_code, cids):
        if vals is not None:
            spans |= vals[ai] != vals[bi]
    partners = {}
    for a, b in zip(ai[spans].tolist(), bi[spans].tolist()):
        left = (rnames[a].strip(), str(anames[a]).strip())
        right = (rnames[b].strip(), str(anames[b]).strip())
        for idx, (res, atom), other in ((a, left, right), (b, right, left)):
            key = (
                res
                if by_name
                else (None if cids is None else cids[idx], rids[idx], res)
            )
            partners.setdefault(key, {}).setdefault(atom, set()).add(other)
    return partners


def _cross_residue_bond_atoms(
    atom_array: struc.AtomArray,
) -> tuple[dict[tuple, frozenset[str]], dict[tuple, dict[str, frozenset[tuple]]]]:
    p = _cross_residue_partners(atom_array)
    return (
        {k: frozenset(v) for k, v in p.items()},
        {k: {a: frozenset(s) for a, s in v.items()} for k, v in p.items()},
    )


def _residue_names_with_cross_residue_bonds(
    atom_array: struc.AtomArray,
) -> frozenset[str]:
    return frozenset(_cross_residue_partners(atom_array, by_name=True))
