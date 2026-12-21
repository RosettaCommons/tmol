import attr
import numpy
import torch

from tmol.pack.rotamer._samplers import _construct_single_residue_kinforest
from tmol_core.pack.kinematics import prepare_rotamer_kinematics
from tmol_core.runtime import get_runtime


def test_residue_kintree_ignores_default_device(fresh_default_restype_set):
    residue_type = next(
        rt for rt in fresh_default_restype_set.residue_types if rt.name == "LEU"
    )
    _construct_single_residue_kinforest(residue_type)
    expected = residue_type.rotamer_kinforest

    # Recompute directly to bypass cached residue annotations. These tables are
    # NumPy metadata even when the caller's default device is an accelerator.
    with torch.device("meta"):
        actual = prepare_rotamer_kinematics(
            residue_type.residue_kinforest_data,
            residue_type.n_atoms,
            [atom.name for atom in residue_type.atoms],
            residue_type.properties.polymer.mainchain_atoms,
            residue_type.ideal_coords[residue_type.at_to_icoor_ind],
            get_runtime("torch").inverse_kinematics_cpu,
        )

    for field in attr.fields(type(expected)):
        numpy.testing.assert_array_equal(
            getattr(actual, field.name), getattr(expected, field.name)
        )
