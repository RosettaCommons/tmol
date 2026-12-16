from __future__ import annotations
import pytest
from tmol_core.ligand._detect import (
    _chem_comp_types_from_cif,
    _is_polymer_linking_component_type,
)

# A component id no dictionary defines
UNDEFINED_CODE = "X_"


# --------------------------------------------------------------------------- #
# component-type classification
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "component_type,expected",
    [
        ("L-PEPTIDE LINKING", True),
        ("D-PEPTIDE LINKING", True),
        ("DNA LINKING", True),
        ("RNA LINKING", True),
        ("D-SACCHARIDE", True),
        ("NON-POLYMER", False),
        ("UNKNOWN", False),
        (None, False),
    ],
)
def test_is_polymer_linking_component_type(component_type, expected) -> None:
    assert _is_polymer_linking_component_type(component_type) is expected


def test_chem_comp_types_from_cif(tmp_path) -> None:
    """A type declared by the input file classifies a residue by itself."""
    cif_path = tmp_path / "declared.cif"
    cif_path.write_text(
        "data_test\n"
        "#\n"
        "loop_\n"
        "_chem_comp.id\n"
        "_chem_comp.type\n"
        "ALA 'L-peptide linking'\n"
        f"{UNDEFINED_CODE} 'L-peptide linking'\n"
        "LIG non-polymer\n"
        "#\n"
    )
    types = _chem_comp_types_from_cif(cif_path)
    assert types[UNDEFINED_CODE] == "L-PEPTIDE LINKING"
    assert types["LIG"] == "NON-POLYMER"
    assert _is_polymer_linking_component_type(types[UNDEFINED_CODE])
    assert not _is_polymer_linking_component_type(types["LIG"])
