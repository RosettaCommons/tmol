import biotite.structure as struc
import numpy
import pytest
from tmol_core.io import atom_array_from_file
from tests.data import data_path


@pytest.mark.parametrize(
    "path, metal, read, not_read",
    [
        ("metal_fixtures/cu_zn_sod_3f7l", (201, "CU"), {44, 46, 118}, set()),
        ("metal_fixtures/clf_nitrogenase_7adr", (501, "FE6"), {115}, set()),
        ("sweep_regressions/metalc_alternate_3p1o", (237, "MG"), {89}, {86}),
    ],
)
def test_metalc_rows_bind_the_conformer_they_name(path, metal, read, not_read):
    """A metalc row naming a conformer is read where the reader kept it (or the
    atom has none), not where it kept another (3P1O GLU A:86 names B, keeps A)."""
    structure = atom_array_from_file(data_path(f"{path}.cif.zst"))
    bonds = structure.bonds.as_array()
    bonds = bonds[bonds[:, 2] == struc.BondType.COORDINATION, :2]
    at = numpy.flatnonzero(
        (structure.res_id == metal[0]) & (structure.atom_name == metal[1])
    )
    partners = bonds[numpy.isin(bonds, at).any(axis=1)].ravel()
    donors = {int(structure.res_id[p]) for p in partners[~numpy.isin(partners, at)]}
    assert read <= donors and not not_read & donors
