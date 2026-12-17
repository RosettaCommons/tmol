from ._util import LazyContentsMapping, LazyFileMapping  # noqa: F401

import pytest
import os
import torch
from tests.data import data_path, read_text, load_cif_structure  # noqa: F401

from . import pdb  # noqa: E402


@pytest.fixture(scope="session")
def min_pdb():
    return pdb.data["bysize_015_res_1lu6"]


@pytest.fixture(scope="session")
def big_pdb():
    return pdb.data["bysize_600_res_5m4a"]


@pytest.fixture(scope="session")
def pdb_10VB():
    return pdb.data["10VB"]


@pytest.fixture(scope="session")
def disulfide_pdb():
    return pdb.data["3plc"]


@pytest.fixture(scope="session")
def pdb_6DMZ():
    return pdb.data["6DMZ_A"]


@pytest.fixture()
def water_box_pdb():
    return pdb.data["water_box"]


@pytest.fixture()
def erbb2_and_pertuzumab_pdb():
    return pdb.data["1s78.pdb"]


@pytest.fixture()
def openfold_ubq_and_sumo_pred(torch_device):
    fname = os.path.join(
        __file__.rpartition("/")[0], "openfold", "openfold_ubq_and_sumo.pt"
    )
    return torch.load(fname, map_location=torch_device)


@pytest.fixture()
def rosettafold2_ubq_pred(torch_device):
    fname = os.path.join(__file__.rpartition("/")[0], "rosettafold2", "ubiquitin.pt")
    return torch.load(fname, map_location=torch_device)


@pytest.fixture()
def rosettafold2_sumo_pred(torch_device):
    fname = os.path.join(__file__.rpartition("/")[0], "rosettafold2", "sumo.pt")
    return torch.load(fname, map_location=torch_device)


def no_termini_pose_stack_from_pdb(pdb, torch_device, residue_start, residue_end):
    from tmol import pose_stack_from_file

    n_res = residue_end - residue_start
    res_not_connected = torch.zeros(
        (1, n_res, 2), dtype=torch.bool, device=torch_device
    )
    res_not_connected[0, 0, 0] = True
    res_not_connected[0, n_res - 1, 1] = True
    return pose_stack_from_file(
        pdb,
        device=torch_device,
        residue_start=residue_start,
        residue_end=residue_end,
        res_not_connected=res_not_connected,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
