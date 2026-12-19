"""Small synthetic AtomWorks inputs shared by reader and pose tests."""

from pathlib import Path

import biotite.structure as struc


def write_halogen_cif(
    tmp_path,
    source_charge: str,
    component_charge: str | None = "-1",
    *,
    res_name: str = "QHX",
    atom_name: str = "X1",
    element: str = "Cl",
) -> Path:
    """Write an isolated atom with independently authored charge fields."""
    charge_column = "_chem_comp_atom.charge\n" if component_charge is not None else ""
    charge_value = f"{component_charge} " if component_charge is not None else ""
    path = tmp_path / f"{res_name}_{source_charge}_{component_charge}.cif"
    path.write_text(f"""data_halogen
_entry.id halogen
_entity.id 1
_entity.type non-polymer
loop_
_chem_comp.id
_chem_comp.name
_chem_comp.type
_chem_comp.formula
{res_name} 'synthetic atom' NON-POLYMER '{element}'
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
{charge_column}_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
{res_name} {atom_name} {element} {charge_value}N N 0.0 0.0 0.0
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.id
_atom_site.B_iso_or_equiv
_atom_site.occupancy
_atom_site.pdbx_formal_charge
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
HETATM {element} {atom_name} . {res_name} A 1 . ? 1 {res_name} A {atom_name} 1 10.0 1.0 {source_charge} 1.0 2.0 3.0 1
""")
    return path


def assert_metal_bonds_are_coordination(array, metal):
    """A metal is declared bonded only by coordination, never covalently."""
    bonds = array.bonds.as_array()
    touches = metal[bonds[:, :2]].any(axis=1)
    assert (bonds[touches, 2] == struc.BondType.COORDINATION).all()


def hydrogens_on(residue_type, atom):
    return sorted(
        other
        for a, b, *_ in residue_type.bonds
        for bonded, other in ((a, b), (b, a))
        if bonded == atom and other.startswith("H")
    )
