"""Validate chemical patches and the exact diagnostics for invalid definitions."""

import cattr
import pytest
from attrs import evolve

from tmol_core.chemical import ChemicalDatabase, VariantType, _normalize_bond_tuples
from tmol_core.chemical.patching import PatchedChemicalDatabase


def _variant(name, display_name="bad", **fields):
    """Fill in unchanged fields and normalize the legacy two-atom bonds."""
    raw = dict(
        name=name,
        display_name=display_name,
        pattern="CC[SH]",
        remove_atoms=[],
        add_atoms=[],
        add_atom_aliases=[],
        modify_atoms=[],
        add_connections=[],
        add_bonds=[],
        icoors=[],
    )
    raw.update(fields)
    return cattr.structure(_normalize_bond_tuples([raw])[0], VariantType)


def _assert_invalid(*lines, **changes):
    database = evolve(ChemicalDatabase.get_default(), **changes)
    with pytest.raises(RuntimeError) as error:
        PatchedChemicalDatabase.from_chem_db(database)
    assert str(error.value) == "\n".join(lines)


def test_uncommon_patching_options():
    patch = _variant(
        "TestAddConnection",
        "addconn",
        remove_atoms=["<H1>"],
        add_connections=[{"name": "thiol", "atom": "<S1>"}],
        icoors=[
            {
                "name": "thiol",
                "phi": "-180.0 deg",
                "theta": "84.011803 deg",
                "d": 1.329369,
                "parent": "<S1>",
                "grand_parent": "<C2>",
                "great_grand_parent": "<C1>",
            }
        ],
    )
    database = evolve(ChemicalDatabase.get_default(), variants=(patch,))
    patched = PatchedChemicalDatabase.from_chem_db(database)
    assert "CYS:addconn" in {r.name for r in patched.residues}

    patch = _variant(
        "TestOddConnection",
        "oddconn",
        remove_atoms=["<H1>"],
        add_atoms=[{"name": "CDX", "atom_type": "CH3"}],
        add_atom_aliases=[
            {"name": "CDX", "alt_name": "CB"},
            {"name": "CDX", "alt_name": "CX"},
        ],
        add_bonds=[["CDX", "<S1>"]],
        icoors=[{"name": "CDX", "source": "<H1>"}],
    )
    database = evolve(ChemicalDatabase.get_default(), variants=(patch,))
    patched = PatchedChemicalDatabase.from_chem_db(database)
    cys = next(r for r in patched.residues if r.name == "CYS:oddconn")
    assert [a.alt_name for a in cys.atom_aliases if a.name == "CDX"] == ["CX"]


def test_patch_error_checks():
    patch = _variant(
        "TestDuplicateName",
        "dupl",
        add_atoms=[{"name": "HG", "atom_type": "Hpol"}],
        add_bonds=[["HG", "<S1>"]],
        icoors=[{"name": "HG", "source": "<H1>"}],
    )
    _assert_invalid(
        "Bad raw residue: CYS:dupl",
        "Error: duplicated_atom_name; atoms may appear only once",
        "Offending atoms:",
        '    "HG" appears 2 times',
        variants=(patch,),
    )

    patch = _variant(
        "TestIllegalBond",
        "illegal",
        remove_atoms=["<H1>"],
        add_atoms=[{"name": "HG2", "atom_type": "Hpol"}],
        add_bonds=[["<H1>", "HG2"]],
        icoors=[{"name": "HG2", "source": "<H1>"}],
    )
    _assert_invalid(
        "Bad raw residue: CYS:illegal",
        "Error: illegal_bond; must be between declared atoms",
        "Offending atoms:",
        '    Undeclared atom "HG" in bond ("HG", "HG2")',
        variants=(patch,),
    )


def test_patch_validation_missing_fields():
    patch = _variant("TestGonnaDropField", "drop")
    patch = evolve(patch, modify_atoms=None)
    _assert_invalid(
        "Bad patch: TestGonnaDropField",
        "Error: Undefined field: modify_atoms",
        variants=(patch,),
    )

    patch = evolve(patch, remove_atoms=None)
    _assert_invalid(
        "Bad patch: TestGonnaDropField",
        "Error: Undefined fields: remove_atoms, modify_atoms",
        variants=(patch,),
    )


def test_patch_validation_remove_atoms_reference():
    patch = _variant("BadPatchRemoveAtoms", remove_atoms=["HG"])
    _assert_invalid(
        "Bad patch: BadPatchRemoveAtoms",
        'Error: remove_nonreference_atom; atoms listed with "remove_atoms" must begin with "<" and end with ">".',
        "Offending atoms: HG",
        variants=(patch,),
    )


def test_patch_validation_modify_atoms_reference():
    patch = _variant(
        "BadPatchModifyAtoms", modify_atoms=[{"name": "CB", "atom_type": "CAbb"}]
    )
    _assert_invalid(
        "Bad patch: BadPatchModifyAtoms",
        'Error: modify_nonreference_atom; atoms listed with "modify_atoms" must begin with "<" and end with ">".',
        "Offending atoms: CB",
        variants=(patch,),
    )


def test_patch_validation_illegal_add_alias():
    patch = _variant(
        "BadPatchAddAlias",
        add_atoms=[{"name": "XX", "atom_type": "CH3"}],
        add_atom_aliases=[{"name": "YY", "alt_name": "ZZ"}],
    )
    _assert_invalid(
        "Bad patch BadPatchAddAlias",
        'Error: illegal_add_alias. Added atom alias must refer to newly added atoms. Bad add_atom_aliases from: "YY" --> "ZZ"',
        variants=(patch,),
    )


def test_patch_validation_illegal_bond():
    patch = _variant(
        "BadPatchBond",
        add_atoms=[{"name": "XX", "atom_type": "CH3"}],
        add_bonds=[["SG", "XX"]],
    )
    _assert_invalid(
        "Bad patch BadPatchBond",
        'Error: illegal bond; first atom in each bond must be either atom reference (start with "<" and end with ">") or an added atom.',
        'Offending bonds: ("SG" "XX")',
        variants=(patch,),
    )


def test_patch_validation_illegal_icoor():
    patch = _variant(
        "BadPatchICoor",
        add_atoms=[
            {"name": "XX", "atom_type": "CH3"},
            {"name": "YY", "atom_type": "CH3"},
        ],
        icoors=[
            {
                "name": "XX",
                "source": "<H1>",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "parent": "<S1>",
                "grand_parent": "<C1>",
                "great_grand_parent": "CB",
            },
            {
                "name": "YY",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "parent": "<S1>",
                "grand_parent": "<C1>",
            },
            {
                "name": "SG",
                "source": "<H1>",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "grand_parent": "<C1>",
                "great_grand_parent": "<C2>",
            },
        ],
    )
    _assert_invalid(
        "Bad patch BadPatchICoor",
        'Error: illegal_icoor; icoor atoms must be for either atom reference (start with "<" and end with ">") or an added atom / connection,',
        'and ancestor atoms may only be omitted (i.e. "None") if the "source" atom is provided',
        "Offending icoors:",
        '    Icoor for XX with atom reference "great_grand_parent" of "CB"',
        '    Icoor for YY with atom reference "great_grand_parent" of "None"',
        '    Icoor for SG with atom reference "name" of "SG"',
        'Where the added atom / connection list is: "XX", "YY"',
        variants=(patch,),
    )


def _legacy_residue(name):
    """Match the original single-bond fixtures before introducing one error."""
    residue = next(r for r in ChemicalDatabase.get_default().residues if r.name == name)
    props = residue.properties
    return evolve(
        residue,
        bonds=tuple((a, b, "SINGLE", False) for a, b, *_ in residue.bonds),
        connections=tuple(evolve(c, type="SINGLE") for c in residue.connections),
        properties=evolve(props, polymer=evolve(props.polymer, backbone_type="alpha")),
        rama_reference=None,
        one_letter_code=None,
    )


def test_res_error_checks():
    # Keep only the backbone and the down connection. Psi still refers to up.
    gly = _legacy_residue("GLY")
    backbone = {"N", "CA", "C"}
    residue = evolve(
        gly,
        name="IllegalTorsion",
        base_name="IllegalTorsion",
        name3="ILL",
        io_equiv_class="ILL",
        atoms=tuple(a for a in gly.atoms if a.name in backbone),
        atom_aliases=(),
        bonds=tuple(b for b in gly.bonds if set(b[:2]) <= backbone),
        connections=tuple(c for c in gly.connections if c.name == "down"),
        torsions=tuple(t for t in gly.torsions if t.name in {"phi", "psi"}),
        icoors=tuple(i for i in gly.icoors if i.name in backbone | {"down"}),
    )
    _assert_invalid(
        "Bad raw residue: IllegalTorsion",
        "Error: illegal_torsion; Torsion atoms must be either previously-declared connections or previously-declared atoms",
        "Offending atom:",
        '    atom "up" of (N, CA, C, up) is not a declared connection',
        residues=(residue,),
    )


def test_validate_restype_bad_conns():
    ala = _legacy_residue("ALA")
    connections = tuple(
        evolve(c, atom="CX") if c.name == "up" else c for c in ala.connections
    )
    residue = evolve(ala, connections=connections)
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_connection; connection atom must be previously declared",
        "Offending connection:",
        '    connection "up" with undeclared atom "CX"',
        residues=(residue,),
    )


def test_validate_restype_bad_icoor():
    ala = _legacy_residue("ALA")
    errors = {"CB": {"name": "CX"}, "HB2": {"grand_parent": "CY"}}
    residue = evolve(
        ala, icoors=tuple(evolve(i, **errors.get(i.name, {})) for i in ala.icoors)
    )
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_icoor; must reference previoulsy-declared atoms or connections only.",
        "Offending icoors",
        '    icoor for CX: name atom "CX" undeclared',
        '    icoor for HB2: grand_parent atom "CY" undeclared',
        residues=(residue,),
    )
