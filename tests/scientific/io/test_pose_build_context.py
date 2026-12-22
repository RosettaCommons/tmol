"""Context reuse and argument validation for AtomArray inputs."""

import numpy as np
import pytest

from tests.data import data_path, load_cif_structure
from tests.scientific.score import pdb_pose
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import LigandPreparationError
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.runtime import get_runtime, to_numpy


def test_build_context_from_biotite_smoke(api, biotite_1ubq, device):
    context = api.io.build_context_from_atom_array(biotite_1ubq, device=device)
    assert context.packed_block_types.device == device


def test_complete_protein_skips_na_sampler_setup(
    api, biotite_1ubq, build_pose, monkeypatch
):
    def unexpected_na_sampler(*_args, **_kwargs):
        raise AssertionError(
            "NA sampler is unnecessary for a complete_sidechains protein"
        )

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


def test_create_canonical_ordering_smoke(api, default_database):
    chemdb = default_database.chemical
    co = api.CanonicalOrdering.from_chemdb(chemdb)

    n_name3s = len({x.name3 for x in chemdb.residues})
    assert co.n_restype_io_equiv_classes == n_name3s
    for name3 in co.restype_io_equiv_classes:
        assert name3 in co.restypes_ordered_atom_names
        assert name3 in co.restypes_atom_index_mapping

    assert "nterm" in co.down_termini_patches
    assert "cterm" in co.up_termini_patches
    for x in ["H1", "H2", "H3"]:
        assert x in co.termini_patch_added_atoms["ALA", "nterm"]
    assert "OXT" in co.termini_patch_added_atoms["ALA", "cterm"]
    assert co.max_n_canonical_atoms >= 28


def test_default_canonical_ordering(canonical_defaults):
    ordering, _ = canonical_defaults
    assert ordering() is ordering()


def test_default_packed_block_types(canonical_defaults, device):
    _, packed = canonical_defaults
    pbt = packed(device)
    assert pbt.device == device
    assert pbt.n_types >= 86


def test_default_packed_block_types_memoization(canonical_defaults, device):
    _, packed = canonical_defaults
    assert packed(device) is packed(device)


def test_pdb_input_reuses_default_packed_block_types(
    canonical_defaults, backend, ubq_pdb, device
):
    _, packed = canonical_defaults
    original = packed(device)
    _, context = backend.canonical_pdb_input(ubq_pdb)
    assert context.packed_block_types is original
    assert packed(device) is original


def test_default_canonical_form_from_pdb(pertuzumab_pdb, backend):
    fields, context = backend.canonical_pdb_input(pertuzumab_pdb)
    types = fields["res_types"]
    coords = fields["coords"]
    chains = fields["chain_id"]
    assert chains.shape == types.shape == coords.shape[:2]
    assert coords.shape[2:] == (context.canonical_ordering.max_n_canonical_atoms, 3)
    if backend.framework == "torch":
        assert chains.device == types.device == coords.device == backend.device
    label = "res_labels" if backend.framework == "torch" else "res_num"
    for field in (label, "res_ins_codes", "chain_labels"):
        assert fields[field].shape == types.shape
    for field in ("atom_occupancy", "atom_b_factor"):
        assert fields[field].shape == coords.shape[:3]
        assert fields[field].dtype == np.float32
    expected = np.zeros(types.shape, dtype=np.int32)
    expected[0, 214:] = 1
    np.testing.assert_equal(expected, to_numpy(chains))


def test_create_src_2_tmol_mapping(api, default_database, backend, device):
    aa_subset = ["ALA", "ARG"]
    var_subset = ["nterm", "cterm"]
    subset_paramdb = default_database.create_stable_subset(aa_subset, var_subset)
    co = api.CanonicalOrdering.from_chemdb(subset_paramdb.chemical)

    bad_atom_names = {
        "ALA": ["N", "CA", "C", "O", "ZB", "", "", "", "", "", ""],
        "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    }

    options = dict(device=device) if backend.framework == "torch" else {}
    with pytest.raises(ValueError) as error:
        co.create_src_2_tmol_mappings(aa_subset, bad_atom_names, **options)
    assert str(error.value) == "error: ALA atom ZB not in tmol atom set"


def test_context_opth_score_function_omits_invariant_terms(
    api, backend, biotite_1ubq, build_context, build_pose, complete_sidechains
):
    """Removing invariant score terms must preserve the rotamer assignment."""
    context = build_context(biotite_1ubq)
    score = context._opth_score_function
    for name in ("disulfide", "omega", "rama", "ref", "na_torsion", "na_torsion_well"):
        assert score.get_weight(api.ScoreType[name]) == 0
    assert score.get_weight(api.ScoreType.hbond) != 0

    pose = build_pose(biotite_1ubq, context=context)
    missing = backend.xp.zeros_like(pose.block_type_ind, dtype=backend.xp.bool)
    expected = complete_sidechains(
        pose, context._packing_score_function, context._dunbrack_sampler, missing
    )
    actual = complete_sidechains(pose, score, context._dunbrack_sampler, missing)
    backend.assert_close(actual.block_type_ind, expected.block_type_ind)
    backend.assert_close(actual.coords, expected.coords, rtol=1.3e-6, atol=1e-5)


@pytest.fixture
def jagged_input(api, backend, device, ubq_pdb):
    poses = [
        pdb_pose(backend, ubq_pdb, *ranges) for ranges in ((), ((0, 50),), ((20, 50),))
    ]
    stack = api.PoseStackBuilder.from_poses(poses, device=device)
    missing = np.zeros(stack.block_type_ind.shape, dtype=bool)
    missing[0, 40:60] = True
    missing[2, 10:20] = True
    return stack, backend.array(missing)


def test_build_missing_sidechains_jagged_pose_stack(
    jagged_input, complete_sidechains, completion_inputs
):
    pose, missing = jagged_input
    result = complete_sidechains(pose, *completion_inputs, missing)
    assert np.isfinite(to_numpy(result.coords)[to_numpy(result.real_atoms)]).all()


def test_build_missing_sidechains_without_optimize_hydrogens(
    jagged_input, complete_sidechains, completion_inputs
):
    pose, missing = jagged_input
    # A fully frozen middle pose must remain safe across repeated anneals.
    for _ in range(2):
        result = complete_sidechains(pose, *completion_inputs, missing, optimize=False)
        assert np.isfinite(to_numpy(result.coords)[to_numpy(result.real_atoms)]).all()


def test_build_missing_sidechains_skips_na_sampler_for_complete_pose(
    backend, ubq_pdb, complete_sidechains, completion_inputs
):
    class UnexpectedNASampler:
        def defines_rotamers_for_block_types(self, *_args, **_kwargs):
            raise AssertionError(
                "NA sampler should not run for a complete protein pose"
            )

    pose = pdb_pose(backend, ubq_pdb)
    result = complete_sidechains(
        pose,
        *completion_inputs,
        backend.xp.zeros_like(pose.block_type_ind, dtype=backend.xp.bool),
        optimize=False,
        na=UnexpectedNASampler(),
        pack=lambda pose, *args, **kwargs: pose,
    )
    assert result is pose


def test_build_missing_sidechains_freezes_complete_non_opth_blocks(
    api, backend, ubq_pdb, complete_sidechains, completion_inputs
):
    """Do not send chemically immutable blocks through one-rotamer packing."""
    pose = pdb_pose(backend, ubq_pdb)
    captured = []

    def capture(pose, score, task, **options):
        captured.append(task)
        return pose

    score, dunbrack = completion_inputs
    complete_sidechains(
        pose,
        score,
        dunbrack,
        backend.xp.zeros_like(pose.block_type_ind, dtype=backend.xp.bool),
        pack=capture,
    )
    (task,) = captured
    assert dunbrack not in task.conformer_samplers
    assert not any(isinstance(s, FixedAAChiSampler) for s in task.conformer_samplers)
    real = pose.block_type_ind >= 0
    indices = get_runtime().clip_min(pose.block_type_ind, 0)
    supported = api.pack.OptHSampler(flip_NHQ=False).defines_rotamers_for_block_types(
        pose.packed_block_types, indices
    )
    packable = task.per_block_is_block_type_allowed.any(axis=2)
    backend.assert_close(packable & real, supported & real)
