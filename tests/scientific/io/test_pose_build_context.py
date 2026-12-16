"""Context reuse and argument validation for AtomArray inputs."""

import numpy as np
import pytest

from tests.data import data_path, load_cif_structure
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import LigandPreparationError
from tmol_core.runtime import to_numpy


def test_build_context_from_biotite_smoke(api, biotite_1ubq, device):
    context = api.io.build_context_from_atom_array(biotite_1ubq, device=device)
    assert context.packed_block_types.device == device


def test_complete_protein_skips_na_sampler_setup(
    api, biotite_1ubq, build_pose, monkeypatch
):
    def unexpected_na_sampler(*_args, **_kwargs):
        raise AssertionError("NA sampler is unnecessary for a complete protein")

    monkeypatch.setattr(
        api.pack.NaChiRotamerSampler, "from_database", unexpected_na_sampler
    )
    build_pose(biotite_1ubq)


def test_default_pose_builds_reuse_packing_setup(build_pose, biotite_1ubq):
    def build():
        return build_pose(biotite_1ubq, return_context=True, packer_seed=0)

    first, context = build()
    score_function = context._packing_score_function
    dunbrack_sampler = context._dunbrack_sampler
    second, second_context = build()

    assert second_context is context
    assert context._packing_score_function is score_function
    assert context._dunbrack_sampler is dunbrack_sampler
    np.testing.assert_array_equal(
        to_numpy(first.coords), to_numpy(second.coords), strict=True
    )


def test_standard_only_ligand_preparation_reuses_default_context(
    api, biotite_1ubq, device
):
    build = api.io.build_context_from_atom_array
    default = build(biotite_1ubq, device=device)
    assert build(biotite_1ubq, device=device, prepare_ligands=True) is default


@pytest.fixture
def complex_atoms():
    return load_cif_structure(
        data_path("protein_ligand_test", "ace.tmol.nomin.cif.zst"), include_bonds=True
    )


@pytest.fixture
def preparation(default_database, device):
    params = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    return dict(
        device=device,
        prepare_ligands=True,
        param_db=default_database,
        ligand_params_files=[str(params)],
    )


@pytest.fixture
def context(api, complex_atoms, preparation):
    return api.io.build_context_from_atom_array(complex_atoms, **preparation)


def _assert_same_pose(a, b):
    assert a.coords.shape == b.coords.shape
    np.testing.assert_array_equal(
        to_numpy(a.block_type_ind), to_numpy(b.block_type_ind)
    )
    real = to_numpy(a.real_atoms)
    np.testing.assert_array_equal(real, to_numpy(b.real_atoms))
    np.testing.assert_allclose(
        to_numpy(a.coords)[real],
        to_numpy(b.coords)[real],
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )


def test_reused_context_matches_prepare_ligands(
    api, build_pose, complex_atoms, preparation
):
    reference, _ = build_pose(complex_atoms, **preparation, return_context=True)
    context = api.io.build_context_from_atom_array(complex_atoms, **preparation)
    _assert_same_pose(reference, build_pose(complex_atoms, context=context))


def test_repeated_calls_with_same_context_stable(build_pose, complex_atoms, context):
    first = build_pose(complex_atoms, context=context)
    for _ in range(3):
        _assert_same_pose(first, build_pose(complex_atoms, context=context))


def test_context_and_param_db_mutually_exclusive(
    build_pose, complex_atoms, context, default_database
):
    with pytest.raises(ValueError):
        build_pose(complex_atoms, context=context, param_db=default_database)


def test_context_and_prepare_ligands_mutually_exclusive(
    build_pose, complex_atoms, context
):
    with pytest.raises(ValueError):
        build_pose(complex_atoms, context=context, prepare_ligands=True)


def test_a_database_that_defines_a_name_refuses_a_copy_with_more_atoms(api, device):
    """2yor's linked NAGs lack the leaving O1; its free NAG 511 keeps it."""
    structure = atom_array_from_file(
        data_path("sweep_regressions", "glycan_o1_2yor.cif.zst")
    )
    free = (structure.res_name == "NAG") & (structure.res_id == 511)
    linked = api.io.build_context_from_atom_array(
        structure[~free], device=device, prepare_ligands=True, ligand_seed=0
    )
    with pytest.raises(LigandPreparationError, match=r"\(NAG: \['O1'\]\)"):
        api.io.build_context_from_atom_array(
            structure[free],
            device=device,
            param_db=linked.parameter_database,
            prepare_ligands=True,
            ligand_seed=0,
        )
