"""Small, reusable single-ligand preparation for parameter file tests."""

from tests.data import COMT_MOL2
from tmol_core.backend import get_backend


def single_prep():
    ligand = get_backend().ligand
    info = ligand.nonstandard_residue_info_from_mol2(COMT_MOL2, res_name="LG1")
    return ligand.prepare_single_ligand(info)
