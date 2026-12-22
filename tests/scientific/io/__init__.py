"""Common checks on structures built from files or atom arrays."""

import numpy as np

from tmol_core.runtime import to_numpy


def assert_finite_score(backend, pose, database=None):
    sfxn = backend.api().beta2016_score_function(device=pose.device, param_db=database)
    energy, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(energy).all()
    assert np.isfinite(grad).all()


def assert_same_connections(actual, expected):
    np.testing.assert_array_equal(
        to_numpy(actual.inter_residue_connections),
        to_numpy(expected.inter_residue_connections),
        strict=True,
    )


def assert_same_pose(actual, expected):
    """Compare pose identity, ordered connections and single-precision coordinates."""
    np.testing.assert_array_equal(
        to_numpy(actual.block_type_ind), to_numpy(expected.block_type_ind), strict=True
    )
    assert_same_connections(actual, expected)
    np.testing.assert_allclose(
        to_numpy(actual.coords),
        to_numpy(expected.coords),
        rtol=1.3e-6,
        atol=1e-5,
        equal_nan=False,
        strict=True,
    )


def assert_same_energy(actual, expected):
    """Compare initial energies after reordering or reloading a structure."""
    np.testing.assert_allclose(
        to_numpy(actual),
        to_numpy(expected),
        atol=0.002,
        rtol=1e-5,
        equal_nan=False,
        strict=True,
    )


def pose_with_renamed_ligand_carbon(api, device):
    """Prepare LG1 with an atom name that does not identify its element."""
    import biotite.structure as struc
    from biotite.structure.io.pdbx import get_structure
    from tests.data import data_path
    from atomworks.io.utils.io_utils import read_any

    cif_path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    bt_struct = get_structure(
        read_any(cif_path), model=1, include_bonds=True, extra_fields=["partial_charge"]
    )
    if isinstance(bt_struct, struc.AtomArrayStack):
        bt_struct = bt_struct[0]

    carbon = np.flatnonzero((bt_struct.res_name == "LG1") & (bt_struct.element == "C"))[
        0
    ]
    assert "QZ" not in bt_struct.atom_name
    bt_struct.atom_name[carbon] = "QZ"

    return api.pose_stack_from_atom_array(
        bt_struct,
        device=device,
        prepare_ligands=True,
        param_db=api.ParameterDatabase.get_default(),
        return_context=True,
        optimize_hydrogens=False,
    )
