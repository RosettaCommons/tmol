import attr
import numpy
import torch

from tmol.chemical import ResidueTypeSet
from tmol.pack.rotamer._single_residue_kinforest import (
    _construct_single_residue_kinforest,
    _rotamer_kinforest_from_data,
)


def test_annotate_restypes(default_database):
    rts = ResidueTypeSet.from_database(default_database.chemical)

    for rt in rts.residue_types:
        _construct_single_residue_kinforest(rt)
        assert hasattr(rt, "rotamer_kinforest")

        assert isinstance(rt.rotamer_kinforest.kinforest_idx, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.id, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.doftype, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.parent, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.frame_x, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.frame_y, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.frame_z, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.nodes, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.scans, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.gens, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.n_scans_per_gen, numpy.ndarray)
        assert isinstance(rt.rotamer_kinforest.dofs_ideal, numpy.ndarray)

        assert rt.rotamer_kinforest.kinforest_idx.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.id.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.doftype.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.parent.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.frame_x.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.frame_y.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.frame_z.shape == (rt.n_atoms,)
        assert rt.rotamer_kinforest.dofs_ideal.shape == (rt.n_atoms, 9)

        # print(rt.name)
        # print(rt.rotamer_kinforest.id)
        # # print("id to kinforest idx")
        # # print(rt.id_to_kinforest_idx)
        # print("dofs ideal")
        # print(rt.rotamer_kinforest.dofs_ideal[:, :4])


def test_residue_kintree_ignores_default_device(fresh_default_restype_set):
    residue_type = next(
        rt for rt in fresh_default_restype_set.residue_types if rt.name == "LEU"
    )
    _construct_single_residue_kinforest(residue_type)
    expected = residue_type.rotamer_kinforest

    # Recompute directly to bypass cached residue annotations. These tables are
    # NumPy metadata even when the caller's default device is an accelerator.
    with torch.device("meta"):
        actual = _rotamer_kinforest_from_data(
            residue_type.residue_kinforest_data,
            residue_type.n_atoms,
            [atom.name for atom in residue_type.atoms],
            residue_type.properties.polymer.mainchain_atoms,
            residue_type.ideal_coords[residue_type.at_to_icoor_ind],
        )

    for field in attr.fields(type(expected)):
        numpy.testing.assert_array_equal(
            getattr(actual, field.name), getattr(expected, field.name)
        )
