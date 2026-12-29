"""Generate protein_ligand_test ligand CIF fixtures from reference .tmol data."""

from __future__ import annotations

import io
from pathlib import Path

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile
import numpy as np

from tmol.ligand import load_params_file
from tmol.tests.data import data_path, read_text
from tmol_core.ligand._mol2_names import _disambiguate_mol2_atom_name

PLI_DIR = data_path("protein_ligand_test")
CIF_OUT_DIR = PLI_DIR / "cif_inputs"

# A name no CCD entry can have, so nothing is read for the ligand but what it declares.
LIGAND_RES_NAME = "L_1"
_BOND_ORDER = {
    "SINGLE": struc.BondType.SINGLE,
    "DOUBLE": struc.BondType.DOUBLE,
    "TRIPLE": struc.BondType.TRIPLE,
}
_AROMATIC_LIKE = frozenset({"CR", "CRp", "Nim", "Nin", "Ofu", "SR"})
_C_PREFIXES = (("CR", "ar"), ("CD", "2"), ("CS", "3"), ("CT", "1"))
_SUBTYPE_MAP = {
    "O": {
        **dict.fromkeys(("Oad", "Oal", "Oat"), "2"),
        **dict.fromkeys(("Oet", "Ofu", "Ohx", "OG3", "OG31"), "3"),
    },
    "N": {
        **dict.fromkeys(("Ngu1", "Ngu2"), "pl3"),
        **dict.fromkeys(("Nad", "Nad3"), "am"),
        **dict.fromkeys(("Nin", "Nim"), "ar"),
    },
}


def _targets() -> list[str]:
    suffix = ".xtal-lig.mmff94.tmol"
    return sorted(p.name[: -len(suffix)] for p in PLI_DIR.glob(f"*{suffix}"))


def _find_complex_path(target: str) -> Path:
    matches = sorted(PLI_DIR.glob(f"{target}_complex*.pdb.zst"))
    if len(matches) != 1:
        raise ValueError(
            f"{target}: expected exactly one complex PDB, found {len(matches)}"
        )
    return matches[0]


def _load_ligand_coords_by_name(
    complex_pdb: Path, res_name: str
) -> dict[str, tuple[str, tuple[float, float, float]]]:
    bt = PDBFile.read(io.StringIO(read_text(complex_pdb))).get_structure(
        model=1, include_bonds=False
    )
    if isinstance(bt, struc.AtomArrayStack):
        bt = bt[0]
    mask = bt.res_name == res_name
    if hasattr(bt, "hetero"):
        mask &= bt.hetero
    lig = bt[mask]
    if len(lig) == 0:
        raise ValueError(
            f"{complex_pdb.name}: no hetero atoms found for residue {res_name}"
        )
    coords: dict[str, tuple[str, tuple[float, float, float]]] = {}
    for atom_name, element, xyz in zip(lig.atom_name, lig.element, lig.coord):
        name = str(atom_name).strip()
        if name in coords:
            raise ValueError(f"{complex_pdb.name}: duplicate ligand atom name {name}")
        coords[name] = (
            str(element).strip(),
            (float(xyz[0]), float(xyz[1]), float(xyz[2])),
        )
    return coords


def _element_from_tripos_type(tripos_type: str) -> str:
    s = tripos_type.strip()
    if not s:
        return "X"
    return s[:2] if len(s) >= 2 and s[1].islower() else s[0]


def _load_ligand_coords_from_mol2(
    mol2_path: Path,
) -> dict[str, tuple[str, tuple[float, float, float]]]:
    coords: dict[str, tuple[str, tuple[float, float, float]]] = {}
    seen: dict[str, int] = {}
    in_atoms = False
    for line in mol2_path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            in_atoms = line.startswith("@<TRIPOS>ATOM")
            continue
        parts = line.split() if in_atoms else []
        if len(parts) < 6:
            continue
        raw = parts[1]
        seen[raw] = seen.get(raw, 0) + 1
        name = _disambiguate_mol2_atom_name(raw, seen[raw])
        if name in coords:
            raise ValueError(f"{mol2_path.name}: duplicate mol2 atom name {name}")
        coords[name] = (
            _element_from_tripos_type(parts[5]),
            tuple(float(x) for x in parts[2:5]),
        )
    if not coords:
        raise ValueError(f"{mol2_path.name}: no atoms found in @<TRIPOS>ATOM block")
    return coords


def _load_ligand_coords_for_target(
    target: str, restype, complex_path: Path
) -> dict[str, tuple[str, tuple[float, float, float]]]:
    atom_names = {str(a.name) for a in restype.atoms}
    pdb_coords = _load_ligand_coords_by_name(complex_path, str(restype.name))
    if atom_names <= set(pdb_coords):
        return {n: pdb_coords[n] for n in atom_names}
    mol2_path = PLI_DIR / f"{target}.lig.mol2"
    if not mol2_path.is_file():
        missing = sorted(atom_names - set(pdb_coords))
        raise ValueError(
            f"{target}: atoms {missing} missing from {complex_path.name} and no {mol2_path.name} fallback"
        )
    mol2_coords = _load_ligand_coords_from_mol2(mol2_path)
    missing = sorted(atom_names - set(mol2_coords))
    if missing:
        examples = sorted(set(pdb_coords) - atom_names)[:5]
        raise ValueError(
            f"{target}: atoms {missing} missing from {mol2_path.name} "
            f"(PDB names also differ: examples pdb-only={examples})"
        )
    return {n: mol2_coords[n] for n in atom_names}


def _aromatic_atom_set(restype) -> set[str]:
    ring_aro = {
        str(at)
        for a, b, btype, *rest in restype.bonds
        if str(btype) == "AROMATIC" and bool(rest[0] if rest else False)
        for at in (a, b)
    }
    return ring_aro | {
        str(a.name) for a in restype.atoms if str(a.atom_type) in _AROMATIC_LIKE
    }


def _source_subtype_from_atom_type(element: str, atom_type: str) -> str:
    e = element.upper()
    if e == "C":
        if atom_type == "CSp":
            return "cat"
        return next((st for pfx, st in _C_PREFIXES if atom_type.startswith(pfx)), "?")
    return _SUBTYPE_MAP.get(e, {}).get(atom_type, "?")


def _with_lewis_structure(ligand: struc.AtomArray) -> None:
    """Give ``ligand`` formal charges and bond orders readable from its bond table."""
    from rdkit import Chem
    from tmol.ligand import ligand_smiles_from_atom_array

    try:
        smiles = ligand_smiles_from_atom_array(ligand, with_atom_map=True)
    except ValueError:
        return
    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol)
    src = {a.GetIdx(): a.GetAtomMapNum() - 1 for a in mol.GetAtoms()}
    charge = np.zeros(len(ligand), dtype=int)
    for atom in mol.GetAtoms():
        charge[src[atom.GetIdx()]] = atom.GetFormalCharge()
    ligand.set_annotation("charge", charge)
    order = {
        frozenset((src[b.GetBeginAtomIdx()], src[b.GetEndAtomIdx()])): (
            struc.BondType[f"AROMATIC_{b.GetBondType()}"]
            if b.GetIsAromatic()
            else _BOND_ORDER[str(b.GetBondType())]
        )
        for b in mol.GetBonds()
    }
    bonds = ligand.bonds.as_array()
    for row, (i, j, _) in enumerate(bonds):
        bonds[row, 2] = order.get(frozenset((int(i), int(j))), bonds[row, 2])
    ligand.bonds = struc.BondList(len(ligand), bonds)


def _write_ligand_cif(
    prep, coords_by_name: dict[str, tuple[str, tuple[float, float, float]]], path
) -> None:
    """Write a self-declaring ligand-only CIF named ``LIGAND_RES_NAME``."""
    from atomworks.io.files import CIFWriteConfig, atom_array_to_file

    rt = prep.residue_type
    aro = _aromatic_atom_set(rt)
    names = [str(a.name) for a in rt.atoms]
    for name in names:
        if name not in coords_by_name:
            raise ValueError(f"{rt.name}: atom {name} missing from coordinates")
        if name not in prep.partial_charges:
            raise ValueError(f"{rt.name}: atom {name} missing reference charge")

    lig = struc.AtomArray(len(names))
    lig.coord = np.array([coords_by_name[n][1] for n in names])
    lig.atom_name = np.array(names)
    lig.element = np.array([coords_by_name[n][0].upper() for n in names])
    lig.res_name[:] = LIGAND_RES_NAME
    lig.chain_id[:] = "A"
    lig.res_id[:] = 1
    lig.hetero[:] = True
    subtypes = [
        _source_subtype_from_atom_type(coords_by_name[n][0], a.atom_type)
        for n, a in zip(names, rt.atoms)
    ]
    for field, vals in (
        ("chem_comp_type", np.full(len(names), "NON-POLYMER")),
        ("partial_charge", [prep.partial_charges[n] for n in names]),
        ("tmol_aromatic", [n in aro for n in names]),
        ("tmol_source_subtype", subtypes),
    ):
        lig.set_annotation(field, np.asarray(vals))

    index = {n: i for i, n in enumerate(names)}
    bonds = []
    for a, b, btype, *rest in rt.bonds:
        bt = str(btype)
        if bt == "AROMATIC":
            order = (
                struc.BondType.AROMATIC if rest and rest[0] else struc.BondType.SINGLE
            )
        elif bt in _BOND_ORDER:
            order = _BOND_ORDER[bt]
        else:
            raise ValueError(f"{rt.name}: unsupported bond type {bt}")
        bonds.append((index[str(a)], index[str(b)], order))
    lig.bonds = struc.BondList(len(names), np.array(bonds))
    _with_lewis_structure(lig)
    cfg = CIFWriteConfig(
        id="structure",
        author="tmol",
        date="2026-09-30",
        time="00:00:00",
        extra_fields=["partial_charge", "tmol_aromatic", "tmol_source_subtype"],
        ccd_entries={LIGAND_RES_NAME: lig},
    )
    atom_array_to_file(lig, path, config=cfg)


def ensure_pli_ligand_cifs(output_dir: Path = CIF_OUT_DIR) -> list[Path]:
    """Build a ligand CIF for every PLI target and return the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target in _targets():
        tmol_path = PLI_DIR / f"{target}.xtal-lig.mmff94.tmol"
        preps = load_params_file(tmol_path)
        if len(preps) != 1:
            raise ValueError(
                f"{tmol_path.name}: expected one residue, got {len(preps)}"
            )
        prep = preps[0]
        coords = _load_ligand_coords_for_target(
            target, prep.residue_type, _find_complex_path(target)
        )
        out = output_dir / f"{target}.ligand.cif"
        _write_ligand_cif(prep, coords, out)
        written.append(out)
    return written


def main() -> None:
    """Build the ligand CIF fixtures and print a summary of what was written."""
    written = ensure_pli_ligand_cifs()
    print(f"Wrote {len(written)} ligand CIF fixtures to {CIF_OUT_DIR}")


if __name__ == "__main__":
    main()
