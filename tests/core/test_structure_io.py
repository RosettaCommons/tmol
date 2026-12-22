from collections import Counter
import hashlib
import io
import json

import numpy
import pytest
import zstandard

from tests.data import DATA
from tmol_core.io.structure_io import (
    _infer_format,
    atom_array_from_file,
    file_from_atom_array,
)

MOL2 = DATA / "protein_ligand_test/ace.lig.mol2"


def _sdf_text():
    fixture = DATA / "pdbbind_regressions/cyclic_acylguanidinium_3ge7.sdf.zst"
    return zstandard.decompress(fixture.read_bytes()).decode()


def test_format_is_inferred_from_the_extension(tmp_path):
    for name, fmt in [
        ("x.pdb", "pdb"),
        ("x.ent", "pdb"),
        ("x.cif", "cif"),
        ("x.cif.zst", "cif"),
        ("x.bcif", "cif"),
        ("x.mol2", "mol2"),
        ("x.sdf", "sdf"),
        ("x.mol", "sdf"),
    ]:
        assert _infer_format(tmp_path / name) == fmt


def test_format_is_inferred_from_the_contents(ubq_pdb):
    cif = file_from_atom_array(atom_array_from_file(ubq_pdb), file_format="cif")
    assert _infer_format(ubq_pdb) == "pdb"
    assert _infer_format(io.StringIO(ubq_pdb)) == "pdb"
    assert _infer_format(cif) == "cif"
    assert _infer_format(MOL2.read_text()) == "mol2"
    assert _infer_format(_sdf_text()) == "sdf"
    with pytest.raises(ValueError, match="Cannot infer"):
        _infer_format("not\na structure\n")


def test_contents_read_like_the_file(ubq_pdb, tmp_path):
    from_text = atom_array_from_file(ubq_pdb)
    path = tmp_path / "ubq.txt"
    path.write_text(ubq_pdb)
    from_unknown_extension = atom_array_from_file(path)
    from_stated_format = atom_array_from_file(path, "pdb")
    for array in (from_unknown_extension, from_stated_format):
        numpy.testing.assert_array_equal(array.atom_name, from_text.atom_name)
        numpy.testing.assert_allclose(array.coord, from_text.coord)

    ligand = atom_array_from_file(MOL2, res_name="LG1")
    from_mol2_text = atom_array_from_file(MOL2.read_text(), res_name="LG1")
    numpy.testing.assert_array_equal(from_mol2_text.atom_name, ligand.atom_name)
    assert len(atom_array_from_file(_sdf_text())) > 0


def test_only_pdb_and_cif_are_written(ubq_pdb, tmp_path):
    array = atom_array_from_file(ubq_pdb)
    for fmt in ("mol2", "sdf"):
        with pytest.raises(ValueError, match="file_format must be one of"):
            file_from_atom_array(array, file_format=fmt)
    with pytest.raises(ValueError, match="file_format must be one of"):
        file_from_atom_array(array, tmp_path / "x.sdf")
    with pytest.raises(ValueError, match="Pass file_format="):
        file_from_atom_array(array)


def test_cif_writer_preserves_unrounded_coordinates_and_bonds(ubq_pdb):
    from biotite.structure.io.pdbx import CIFFile

    atoms = atom_array_from_file(ubq_pdb)
    atoms.coord += numpy.array([0.000123, -0.000234, 0.000345])
    before = atoms.copy()
    text = file_from_atom_array(atoms, file_format="cif")
    site = CIFFile.read(io.StringIO(text)).block["atom_site"]
    written = numpy.column_stack(
        [site[name].as_array(float) for name in ("Cartn_x", "Cartn_y", "Cartn_z")]
    ).astype(atoms.coord.dtype)
    numpy.testing.assert_array_equal(written, before.coord)
    numpy.testing.assert_array_equal(atoms.coord, before.coord)
    reread = atom_array_from_file(text, "cif")
    numpy.testing.assert_array_equal(reread.atom_name, atoms.atom_name)
    numpy.testing.assert_array_equal(reread.coord, before.coord)
    assert {tuple(row) for row in reread.bonds.as_array()} == {
        tuple(row) for row in before.bonds.as_array()
    }


NCAA_FIXTURE_CLASS = {
    "6dmz_mod_d.cif": "mirror_image_control",
    "6dmz_mod_l.cif": "mirror_image_control",
    "beta_peptide_3c3g.cif": "nonstandard_backbone",
    "capped_peptide_ace_nh2.cif": "terminal_caps",
    "capped_peptide_ace_nme.cif": "terminal_caps",
    "chromophore_nrq_3svu.cif": "covalent_chromophore",
    "collagen_hyp_1bkv.cif": "alpha_amino_acid_modification",
    "gamma_peptide_1gac.cif": "nonstandard_backbone",
    "na_dna_5mc_1d17.cif": "modified_nucleic_acid",
    "na_dna_8og_183d.cif": "modified_nucleic_acid",
    "na_dna_ttd_1ttd.cif": "modified_nucleic_acid",
    "na_rna_2ome_310d.cif": "modified_nucleic_acid",
    "na_rna_psu_1bzt.cif": "modified_nucleic_acid",
    "nmethyl_peptide_6mvz.cif": "nonstandard_backbone",
    "phosphopeptide_5ema.cif": "alpha_amino_acid_modification",
    "uic1_aib_9bzt.cif": "alpha_amino_acid_modification",
}


def test_atomworks_regression_manifest_matches_fixture_bytes() -> None:
    """Require one valid provenance row for every bundled structure."""
    fixture_dir = DATA / "atomworks_regressions"
    provenance = json.loads((fixture_dir / "provenance.json").read_text())
    manifest_names = [row["fixture"] for row in provenance]
    directory_names = {path.name for path in fixture_dir.glob("*.cif*")}

    assert len(manifest_names) == len(set(manifest_names))
    assert set(manifest_names) == directory_names

    for row in provenance:
        contents = (fixture_dir / row["fixture"]).read_bytes()
        if "compressed_sha256" in row:
            assert hashlib.sha256(contents).hexdigest() == row["compressed_sha256"]
            contents = zstandard.decompress(contents)
        assert hashlib.sha256(contents).hexdigest() == row["sha256"]
        assert len(contents) == row["bytes"]


def test_ncaa_fixture_inventory_has_documented_classification() -> None:
    """Keep all 16 README fixture roles explicit without claiming parity."""
    fixture_dir = DATA / "ncaa_fixtures"
    assert {path.name for path in fixture_dir.glob("*.cif")} == set(NCAA_FIXTURE_CLASS)
    assert Counter(NCAA_FIXTURE_CLASS.values()) == {
        "alpha_amino_acid_modification": 3,
        "covalent_chromophore": 1,
        "mirror_image_control": 2,
        "modified_nucleic_acid": 5,
        "nonstandard_backbone": 3,
        "terminal_caps": 2,
    }
