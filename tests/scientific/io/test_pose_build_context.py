"""Context reuse and argument validation for AtomArray inputs."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import data_path, load_cif_structure
from tests.scientific.score import pdb_pose
from tmol_core.io import atom_array_from_file
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.ligand import LigandPreparationError
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.runtime import get_runtime, to_numpy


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
def jagged_input(api, backend, device, ubq_pdb):
    poses = [
        pdb_pose(backend, ubq_pdb, *ranges) for ranges in ((), ((0, 50),), ((20, 50),))
    ]
    stack = api.PoseStackBuilder.from_poses(poses, device=device)
    missing = np.zeros(stack.block_type_ind.shape, dtype=bool)
    missing[0, 40:60] = True
    missing[2, 10:20] = True
    return stack, backend.array(missing)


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


@pytest.fixture
def context(api, complex_atoms, preparation):
    return api.io.build_context_from_atom_array(complex_atoms, **preparation)


def test_build_context_from_biotite_smoke(api, biotite_1ubq, device):
    ctx = api.io.build_context_from_atom_array(biotite_1ubq, device=device)
    assert ctx.packed_block_types.device == device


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

    first, ctx = build()
    score_function = ctx._packing_score_function
    dunbrack_sampler = ctx._dunbrack_sampler
    second, second_ctx = build()

    assert second_ctx is ctx
    assert ctx._packing_score_function is score_function
    assert ctx._dunbrack_sampler is dunbrack_sampler
    np.testing.assert_array_equal(
        to_numpy(first.coords), to_numpy(second.coords), strict=True
    )


def test_standard_only_ligand_preparation_reuses_default_context(
    api, biotite_1ubq, device
):
    build = api.io.build_context_from_atom_array
    default = build(biotite_1ubq, device=device)
    assert build(biotite_1ubq, device=device, prepare_ligands=True) is default


def test_reused_context_matches_prepare_ligands(
    api, build_pose, complex_atoms, preparation
):
    reference, _ = build_pose(complex_atoms, **preparation, return_context=True)
    ctx = api.io.build_context_from_atom_array(complex_atoms, **preparation)
    _assert_same_pose(reference, build_pose(complex_atoms, context=ctx))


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
    assert co.n_restype_io_equiv_classes == len({x.name3 for x in chemdb.residues})
    for name3 in co.restype_io_equiv_classes:
        assert name3 in co.restypes_ordered_atom_names
        assert name3 in co.restypes_atom_index_mapping
    assert "nterm" in co.down_termini_patches and "cterm" in co.up_termini_patches
    assert {"H1", "H2", "H3"} <= set(co.termini_patch_added_atoms["ALA", "nterm"])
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
    _, ubq_ctx = backend.canonical_pdb_input(ubq_pdb)
    assert ubq_ctx.packed_block_types is original
    assert packed(device) is original


def test_default_canonical_form_from_pdb(pertuzumab_pdb, backend):
    fields, pert_ctx = backend.canonical_pdb_input(pertuzumab_pdb)
    types, coords, chains = fields["res_types"], fields["coords"], fields["chain_id"]
    assert chains.shape == types.shape == coords.shape[:2]
    assert coords.shape[2:] == (pert_ctx.canonical_ordering.max_n_canonical_atoms, 3)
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
    subset_co = api.CanonicalOrdering.from_chemdb(
        default_database.create_stable_subset(aa_subset, ["nterm", "cterm"]).chemical
    )
    bad_names = {
        "ALA": ["N", "CA", "C", "O", "ZB", "", "", "", "", "", ""],
        "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    }
    options = dict(device=device) if backend.framework == "torch" else {}
    with pytest.raises(ValueError) as error:
        subset_co.create_src_2_tmol_mappings(aa_subset, bad_names, **options)
    assert str(error.value) == "error: ALA atom ZB not in tmol atom set"


def test_context_opth_score_function_omits_invariant_terms(
    api, backend, biotite_1ubq, build_context, build_pose, complete_sidechains
):
    """Removing invariant score terms must preserve the rotamer assignment."""
    ctx = build_context(biotite_1ubq)
    score = ctx._opth_score_function
    for name in ("disulfide", "omega", "rama", "ref", "na_torsion", "na_torsion_well"):
        assert score.get_weight(api.ScoreType[name]) == 0
    assert score.get_weight(api.ScoreType.hbond) != 0

    pose = build_pose(biotite_1ubq, context=ctx)
    missing = backend.xp.zeros_like(pose.block_type_ind, dtype=backend.xp.bool)
    expected = complete_sidechains(
        pose, ctx._packing_score_function, ctx._dunbrack_sampler, missing
    )
    actual = complete_sidechains(pose, score, ctx._dunbrack_sampler, missing)
    backend.assert_close(actual.block_type_ind, expected.block_type_ind)
    backend.assert_close(actual.coords, expected.coords, rtol=1.3e-6, atol=1e-5)


@pytest.mark.parametrize("optimize,repeats", [(True, 1), (False, 2)])
def test_build_missing_sidechains_jagged_pose_stack(
    jagged_input, complete_sidechains, completion_inputs, optimize, repeats
):
    pose, missing = jagged_input
    for _ in range(repeats):
        result = complete_sidechains(
            pose, *completion_inputs, missing, optimize=optimize
        )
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
        pack=lambda p, *args, **kwargs: p,
    )
    assert result is pose


def test_build_missing_sidechains_freezes_complete_non_opth_blocks(
    api, backend, ubq_pdb, complete_sidechains, completion_inputs
):
    """Do not send chemically immutable blocks through one-rotamer packing."""
    pose = pdb_pose(backend, ubq_pdb)
    captured = []
    score, dunbrack = completion_inputs
    complete_sidechains(
        pose,
        score,
        dunbrack,
        backend.xp.zeros_like(pose.block_type_ind, dtype=backend.xp.bool),
        pack=lambda p, s, task, **opts: (captured.append(task), p)[1],
    )
    (task,) = captured
    assert dunbrack not in task.conformer_samplers
    assert not any(isinstance(s, FixedAAChiSampler) for s in task.conformer_samplers)
    real = pose.block_type_ind >= 0
    supported = api.pack.OptHSampler(flip_NHQ=False).defines_rotamers_for_block_types(
        pose.packed_block_types, get_runtime().clip_min(pose.block_type_ind, 0)
    )
    backend.assert_close(
        task.per_block_is_block_type_allowed.any(axis=2) & real, supported & real
    )


@pytest.mark.parametrize(
    "make_empty",
    [lambda: struc.AtomArray(0), lambda: struc.AtomArrayStack(1, 0)],
    ids=["array", "stack"],
)
def test_empty_structure_without_element_builds_context(build_context, make_empty):
    empty = make_empty()
    empty.bonds = struc.BondList(0)
    empty.del_annotation("element")
    ctx = build_context(empty)
    assert isinstance(ctx, PoseBuildContext)


@pytest.mark.parametrize(
    "res_label,bad_field",
    [("MSE", "res_name"), ("HOH", "element")],
    ids=["mse_2d_res_name", "hoh_2d_element"],
)
@pytest.mark.parametrize("prepare_ligands", [False, True])
def test_build_context_rejects_2d_annotations(
    build_context, res_label, bad_field, prepare_ligands
):
    n = 256
    arr = struc.AtomArray(n)
    arr.chain_id = np.full(n, "A")
    arr.res_id = np.arange(1, n + 1)
    arr.ins_code = np.full(n, "")
    arr.res_name = np.full((n, 1) if bad_field == "res_name" else n, res_label)
    arr.atom_name = np.full(n, "O")
    arr.element = np.full((n, 1) if bad_field == "element" else n, "O")
    arr.coord = np.zeros((n, 3), dtype=np.float32)
    arr.bonds = struc.BondList(n)
    with pytest.raises(ValueError, match=f"1D {bad_field} required"):
        build_context(arr, prepare_ligands=prepare_ligands)


@pytest.mark.parametrize(
    "first_falsy", [False, True], ids=["none_then_falsy", "falsy_then_none"]
)
def test_derived_types_for_param_db_preserves_falsy_canonical_ordering(
    backend, first_falsy
):
    if backend.framework != "torch":
        pytest.skip("Torch-only _derived_types_for_param_db helper")
    import copy
    import torch
    from tmol.database import ParameterDatabase
    from tmol.io import _pose_stack_from_biotite as psb
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    class _FalsyOrdering:
        def __bool__(self):
            return False

    falsy = _FalsyOrdering()
    db = copy.copy(ParameterDatabase.get_default())
    dev = torch.device("cpu")
    args = (falsy, None) if first_falsy else (None, falsy)
    co0, rts0, pbt0 = psb._derived_types_for_param_db(
        db, dev, canonical_ordering=args[0]
    )
    co1, rts1, pbt1 = psb._derived_types_for_param_db(
        db, dev, canonical_ordering=args[1]
    )
    co_falsy, co_none = (co0, co1) if first_falsy else (co1, co0)
    assert co_falsy is falsy
    assert isinstance(co_none, CanonicalOrdering)
    assert rts0 is rts1
    assert pbt0 is not pbt1


def test_metal_origins_arity_and_zero_pose_export_field_titles():
    from types import SimpleNamespace
    from tmol_core.io.structure_context import METAL_ORIGIN, _metal_origins
    from tmol_core.io.structure_export import _biotite_from_canonical_form_impl

    for bad in ("1\tA", "1\tA\t2\tZN\textra"):
        arr = struc.AtomArray(1)
        (
            arr.chain_id[:],
            arr.res_id[:],
            arr.res_name[:],
            arr.atom_name[:],
            arr.element[:],
        ) = ("A", 1, "ZN", "ZN", "ZN")
        arr.coord = np.zeros((1, 3), np.float32)
        arr.set_annotation(METAL_ORIGIN, np.array([bad], dtype=object))
        with pytest.raises(ValueError):
            _metal_origins(arr)

    ra = np.empty((0, 0), dtype=[(("polymer flag", "is_polymer"), "?")])
    cf = SimpleNamespace(
        coords=np.empty((0, 0, 0, 3), np.float32),
        atom_b_factor=None,
        atom_occupancy=None,
        residue_annotations=ra,
    )
    out, _ = _biotite_from_canonical_form_impl(cf, None, False)
    assert "is_polymer" in out.get_annotation_categories()
    assert "polymer flag" not in out.get_annotation_categories()
    cf_bad = SimpleNamespace(
        coords=np.empty((0, 0, 0, 3), np.float32),
        atom_b_factor=None,
        atom_occupancy=None,
        residue_annotations=np.empty((0, 0), bool),
    )
    with pytest.raises(TypeError):
        _biotite_from_canonical_form_impl(cf_bad, None, False)
    cf_empty_dt = SimpleNamespace(
        coords=np.zeros((1, 1, 1, 3), np.float32),
        res_types=np.zeros((1, 1), np.int32),
        chain_id=np.zeros((1, 1), np.int32),
        chain_labels=None,
        res_labels=None,
        residue_insertion_codes=None,
        atom_b_factor=None,
        atom_occupancy=None,
        residue_annotations=np.empty((1, 0), dtype=[]),
    )
    co_1 = SimpleNamespace(
        max_n_canonical_atoms=1,
        restype_io_equiv_classes=["ALA"],
        restypes_virtual_atoms={},
        restypes_ordered_atom_names={"ALA": ["CA"]},
        restypes_atom_elements={"ALA": {"CA": "C"}},
    )
    with pytest.raises(IndexError):
        _biotite_from_canonical_form_impl(cf_empty_dt, co_1, False)


def test_names_by_parent_dtype():
    from tmol_core.io import protonation_input as pi

    a = struc.AtomArray(1)
    a.atom_name[:], a.element[:] = "CB", "C"
    out = pi._names_by_parent(a, np.array([0]), np.array(["H"]), np.array([0]))
    assert out.dtype.kind == "U" and out.tolist() == ["HCB"]
