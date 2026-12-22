"""Verify AtomWorks parsing and source provenance without a tensor backend."""

import numpy as np
import pytest

from tests.core.io.atomworks import write_halogen_cif
from tests.data import DATA
from tmol_core.io import atom_array_from_file

pytest.importorskip("atomworks")


@pytest.mark.parametrize("source_charge", ["?", "0"])
def test_author_renumbering_preserves_component_chemistry(tmp_path, source_charge):
    from atomworks.io.utils.io_utils import read_any

    file = read_any(DATA / "sweep_regressions" / "renumbered_chloride_4eu8.cif.zst")
    site = file.block["atom_site"]
    chloride = site["label_comp_id"].as_array(str) == "CL"
    charges = site["pdbx_formal_charge"].as_array(str)
    charges[chloride] = source_charge
    site["pdbx_formal_charge"] = charges
    path = tmp_path / "renumbered.cif"
    file.write(path)

    with pytest.warns(UserWarning, match="Renumbering chain"):
        source = atom_array_from_file(path)
    ions = source[source.res_name == "CL"]
    assert len(ions) == 4
    assert ions.charge.tolist() == ([0] * 4 if source_charge == "0" else [-1] * 4)
    assert ions.tmol_source_formal_charge.tolist() == [source_charge] * 4
    assert ions.tmol_formal_charge_specified.tolist() == [True] * 4
    assert source._custom_ccd_registry["CL"].charge.tolist() == [-1]


@pytest.mark.parametrize(
    "res_name,atom_name,element,expected_charge",
    [("XE", "XE", "Xe", 0), ("CL", "CL", "Cl", -1)],
)
def test_ccd_isolated_atom_charge_provenance(
    tmp_path,
    res_name: str,
    atom_name: str,
    element: str,
    expected_charge: int,
) -> None:
    """Treat neutral and charged CCD formal-charge fields as authoritative."""
    source = atom_array_from_file(
        write_halogen_cif(
            tmp_path,
            "?",
            None,
            res_name=res_name,
            atom_name=atom_name,
            element=element,
        )
    )

    assert source.charge.tolist() == [expected_charge]
    assert source.tmol_source_formal_charge.tolist() == ["?"]
    assert source.tmol_formal_charge_specified.tolist() == [True]


@pytest.mark.parametrize("state", ["HD1", "HE2", "both", "none"])
def test_reader_preserves_observed_histidine_tautomer_evidence(tmp_path, state):
    from biotite.structure import info
    from biotite.structure.io import pdbx

    source = info.residue("HIS")
    source.chain_id[:] = "A"
    source.res_id[:] = 1
    removed = {"HD1": ["HE2"], "HE2": ["HD1"], "both": [], "none": ["HD1", "HE2"]}[
        state
    ]
    source = source[~np.isin(source.atom_name, removed)]
    file = pdbx.CIFFile()
    pdbx.set_structure(file, source)
    path = tmp_path / "histidine.cif"
    file.write(path)
    parsed = atom_array_from_file(path)
    for name in ("HD1", "HE2"):
        observed = source.atom_name == name
        retained = parsed.atom_name == name
        assert bool(retained.any()) == bool(observed.any())
        if observed.any():
            np.testing.assert_allclose(
                parsed.coord[retained], source.coord[observed], atol=0.001
            )


def test_pdb_without_element_columns_preserves_atom_identities(ubq_pdb):
    import io

    lines = ubq_pdb.splitlines()
    without_elements = "\n".join(
        line[:76] if line.startswith(("ATOM  ", "HETATM")) else line for line in lines
    )
    expected = atom_array_from_file(io.StringIO(ubq_pdb), file_format="pdb")
    actual = atom_array_from_file(io.StringIO(without_elements), file_format="pdb")
    for annotation in (
        "atom_name",
        "res_name",
        "res_id",
        "chain_id",
        "ins_code",
        "element",
    ):
        np.testing.assert_array_equal(
            actual.get_annotation(annotation), expected.get_annotation(annotation)
        )
    np.testing.assert_array_equal(actual.coord, expected.coord)
    np.testing.assert_array_equal(actual.bonds.as_array(), expected.bonds.as_array())
