"""Construction and replay must use the same live methyl-label permutation."""

import numpy as np
import pytest

from tests.scientific.io.atom37 import atomized_atom37
from tests.scientific.io.hydrogens import methyl_input
from tmol_core.io.methyl_branches import build_methyl_branch_plan, methyl_type_tables_np
from tmol_core.runtime import get_runtime, to_numpy


@pytest.fixture(params=["VAL", "LEU"])
def methyl_array(biotite_1ubq, request):
    source = biotite_1ubq
    first = np.flatnonzero(source.res_name == request.param)[0]
    return source[
        (source.res_id == source.res_id[first])
        & (source.chain_id == source.chain_id[first])
        & (source.element != "H")
    ].copy()


def _swap(array):
    branch = "G" if array.res_name[0] == "VAL" else "D"
    indices = {name: i for i, name in enumerate(array.atom_name)}
    permutation = np.arange(len(array))
    for element, suffix in (("C", ""), ("H", "1"), ("H", "2"), ("H", "3")):
        a, b = (indices.get(f"{element}{branch}{n}{suffix}") for n in (1, 2))
        if a is not None and b is not None:
            permutation[a], permutation[b] = b, a
    return permutation


def _label_atoms(array):
    ids = np.arange(len(array), dtype=np.float32)
    array.set_annotation("occupancy", ids)
    array.set_annotation("b_factor", ids + 10)


def _assert_metadata(first, second):
    for key in ("atom_occupancy", "atom_b_factor"):
        np.testing.assert_array_equal(
            getattr(first.pdb_info, key), getattr(second.pdb_info, key)
        )


def _tensor_input(backend, atoms, context, n_poses):
    """Use a deliberately nonstandard slot order in the tensor-only adapter."""
    co = context.canonical_ordering
    name = atoms.res_name[0]
    types = co.restype_io_equiv_classes
    rt = types.index(name)
    slots = np.full((len(types), 37), -1, np.int64)
    slots[rt, : len(atoms)] = [
        co.restypes_atom_index_mapping[name][n] for n in atoms.atom_name
    ]
    padding = backend.array(
        np.full((n_poses, 1, 37 - len(atoms), 3), np.nan, np.float32)
    )

    def pack(x):
        return backend.xp.concatenate((x[:, None, :, 1], padding), axis=2)

    return pack, dict(
        res_types=backend.array(np.full((n_poses, 1), rt, np.int32)),
        chain_id=backend.array(np.zeros((n_poses, 1), np.int32)),
        slot_map=backend.array(slots),
        context=context,
    )


@pytest.mark.parametrize("adapter", ["direct", "prepared", "tensor"])
@pytest.mark.parametrize(
    "optimize, backprop", [(False, True), (True, True), (True, False)]
)
def test_methyl_construction_and_replay(
    methyl_array, api, backend, device, adapter, optimize, backprop
):
    atoms, reference = atomized_atom37(methyl_array, n_poses=2)
    permutation = _swap(atoms)
    context = api.io.build_context_from_atom_array(atoms, device=device)
    options = dict(optimize=optimize, backprop=backprop)
    if adapter == "prepared":
        options["builder"] = api.io.prepare_atom37_pose_builder(atoms, context)
    elif adapter == "tensor":
        options["tensor"] = _tensor_input(backend, atoms, context, len(reference))
    outputs, gradients = [], []
    for swapped in (True, False, True):
        original = reference[:, permutation] if swapped else reference
        coords = backend.array(original.copy())
        pose, pullback = backend.atom37_pose(coords, atoms, context, **options)
        shape = pose.coords.shape
        weights = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        gradient = pullback(weights)
        np.testing.assert_array_equal(to_numpy(coords), original)
        outputs.append(to_numpy(pose.coords))
        gradients.append(gradient[:, permutation] if swapped else gradient)
    for result in outputs[1:]:
        np.testing.assert_allclose(
            result, outputs[0], rtol=0, atol=1e-5, equal_nan=False
        )
    for result in gradients[1:]:
        np.testing.assert_allclose(result, gradients[0], rtol=1e-5, atol=1e-5)


def test_supplied_hydrogens_metadata_and_atom_mapping(
    methyl_array, api, backend, device, build_pose
):
    array = api.atom_array_from_pose_stack(build_pose(methyl_array))
    _label_atoms(array)
    context = api.io.build_context_from_atom_array(array, device=device)
    permutation = _swap(array)
    results = []
    for swap in (False, True):
        candidate = array.copy()
        if swap:
            candidate.coord = candidate.coord[permutation]
            candidate.occupancy = candidate.occupancy[permutation]
            candidate.b_factor = candidate.b_factor[permutation]
        fields = backend.canonical_form(
            candidate, canonical_ordering=context.canonical_ordering
        )
        original = to_numpy(fields["coords"]).copy()
        built, details = backend.canonical_pose(
            fields, context, return_atom_mapping=True
        )
        src = to_numpy(details["can_atom_mapping"])
        dst = to_numpy(details["ps_atom_mapping"])
        source = original[tuple(src.T)]
        finite = np.isfinite(source).all(-1)
        np.testing.assert_allclose(
            to_numpy(built.coords)[tuple(dst[finite].T)],
            source[finite],
            rtol=1.3e-6,
            atol=1e-5,
        )
        np.testing.assert_array_equal(to_numpy(fields["coords"]), original)
        results.append(built)
    first, second = results
    np.testing.assert_allclose(
        to_numpy(first.coords),
        to_numpy(second.coords),
        rtol=0,
        atol=1e-6,
        equal_nan=False,
    )
    _assert_metadata(first, second)


@pytest.mark.parametrize(
    "annotation", ["isotope", "isotope_number", "mass_number", "formal_charge"]
)
def test_source_distinctions_exclude_automatic_naming(
    methyl_array, api, backend, device, annotation
):
    array = methyl_array.copy()
    left = "CG1" if array.res_name[0] == "VAL" else "CD1"
    values = np.zeros(len(array), dtype=int)
    values[np.flatnonzero(array.atom_name == left)[0]] = 1
    array.set_annotation(annotation, values)
    context = api.io.build_context_from_atom_array(array, device=device)
    array, x = atomized_atom37(array)
    # Both orientations preserve authored labels for distinguished branches.
    for permutation in (np.arange(len(array)), _swap(array)):
        coords = x[:, permutation]
        pose = api.io.pose_stack_from_atom37_and_topology(
            backend.array(coords), array, context, optimize_hydrogens=False
        )
        native = api.atom_array_from_pose_stack(pose)
        indices = {name: i for i, name in enumerate(native.atom_name)}
        observed = native.coord[[indices[name] for name in array.atom_name]]
        np.testing.assert_allclose(observed, coords[0, :, 1], atol=1e-6)


@pytest.mark.parametrize("volume", [0.0, 1e-10, -1e-10])
def test_construction_orientation_uses_roundoff_not_quality_cutoff(
    methyl_array, api, backend, device, volume
):
    array, x = atomized_atom37(methyl_array)
    context = api.io.build_context_from_atom_array(array, device=device)
    names = (
        ("CB", "CA", "CG1", "CG2")
        if array.res_name[0] == "VAL"
        else ("CG", "CB", "CD1", "CD2")
    )
    rows = [list(array.atom_name).index(n) for n in names]
    x[0, rows, 1] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, volume]]
    builder = api.io.prepare_atom37_pose_builder(array, context)
    if volume == 0:
        with pytest.raises(ValueError, match="planar or numerically unresolved"):
            backend.atom37_pose(backend.array(x), array, context, builder=builder)
    else:
        pose, pullback = backend.atom37_pose(
            backend.array(x), array, context, builder=builder
        )
        assert np.isfinite(to_numpy(pose.coords)).all()
        assert np.isfinite(pullback()).all()


def test_prepared_metadata_tracks_each_frames_source_atoms(
    methyl_array, api, backend, device
):
    _label_atoms(methyl_array)
    array, reference = atomized_atom37(methyl_array)
    context = api.io.build_context_from_atom_array(array, device=device)
    builder = api.io.prepare_atom37_pose_builder(array, context)
    for permutation in (_swap(array), np.arange(len(array)), _swap(array)):
        coords = backend.array(reference[:, permutation].copy())
        cached, _ = backend.atom37_pose(coords, array, context, builder=builder)
        direct, _ = backend.atom37_pose(coords, array, context)
        _assert_metadata(cached, direct)


def test_methyl_exchange_preserves_native_score_and_gradient(
    methyl_array, api, backend, device
):
    array, reference = atomized_atom37(methyl_array)
    context = api.io.build_context_from_atom_array(array, device=device)
    builder = api.io.prepare_atom37_pose_builder(array, context)
    permutation = _swap(array)
    scores, gradients = [], []
    scorer = None
    for swap in (False, True):
        coords = backend.array(reference[:, permutation] if swap else reference)
        pose, pullback = backend.atom37_pose(coords, array, context, builder=builder)
        if scorer is None:
            scorer = api.beta2016_score_function(
                device=device
            ).render_whole_pose_scoring_module(pose)
        score, weights = backend.scorer_value_and_grad(scorer, pose.coords)
        assert np.isfinite(score).all()
        gradient = pullback(weights)
        scores.append(score)
        gradients.append(gradient[:, permutation] if swap else gradient)
    np.testing.assert_allclose(*scores, rtol=0, atol=1e-5)
    np.testing.assert_allclose(*gradients, rtol=1e-5, atol=1e-5)


@pytest.fixture
def branch(backend):
    native, pose, _ = methyl_input(backend.array)
    return native, pose


def test_chemistry_guards(branch):
    native, pose = branch
    assert len(build_methyl_branch_plan(native, pose)) == 1
    for field, index, value in (
        ("isotope", 5, 2),
        ("formal_charge", 2, 1),
        ("formal_charge", 5, 1),
        ("element", 5, "D"),
        ("res_name", 2, "MOD"),
    ):
        changed = native.copy()
        changed.get_annotation(field)[index] = value
        assert build_methyl_branch_plan(changed, pose) == (), (field, index)
    for a, b, order in ((0, 1, 2), (5, 6, 1)):
        changed = native.copy()
        changed.bonds.add_bond(a, b, order)
        assert build_methyl_branch_plan(changed, pose) == (), (a, b)


def test_source_guards(branch):
    native, pose = branch
    for field, value in (("isotope", 2), ("formal_charge", 1), ("element", "D")):
        source = native.copy()
        source.get_annotation(field)[5] = value
        assert build_methyl_branch_plan(native, pose, source=source) == (), field


def test_heavy_only_source_and_single_pose(branch, backend):
    native, pose = branch
    diagnostics = {}
    plan = build_methyl_branch_plan(
        native, pose, source=native[:4], diagnostics=diagnostics
    )
    assert (
        len(plan)
        == diagnostics["qualified_residues"]
        == diagnostics["candidate_residues"]
        == 1
    )
    assert diagnostics["skipped_residues"] == 0
    pose.block_type_ind64 = backend.array([[0], [0]])
    with pytest.raises(ValueError, match="single"):
        build_methyl_branch_plan(native, pose)


def test_invalid_template_and_source_identity(branch):
    native, pose = branch
    source = native.copy()
    source.res_name[2] = "MOD"
    assert build_methyl_branch_plan(native, pose, source=source) == ()
    pose.packed_block_types.active_block_types[0].ideal_coords[2, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        build_methyl_branch_plan(native, pose)


def test_icoor_order_differs_from_atom_order(branch):
    native, pose = branch
    bt = pose.packed_block_types.active_block_types[0]
    original = build_methyl_branch_plan(native, pose)
    order = np.array([4, 2, 7, 0, 8, 1, 9, 3, 10, 5, 6])
    bt.ideal_coords = bt.ideal_coords[order]
    bt.icoors_index = {name: i for i, name in enumerate(native.atom_name[order])}
    assert build_methyl_branch_plan(native, pose) == original


def test_explicit_and_implicit_h_contract(branch):
    native, pose = branch
    source = native.copy()
    source.set_annotation("nhyd", np.zeros(len(source), int))
    assert len(build_methyl_branch_plan(native, pose, source=source)) == 1
    # Explicit bonds take precedence over a stale hydrogen count.
    source.nhyd[:] = 3
    source.nhyd[0] = 1
    assert len(build_methyl_branch_plan(native, pose, source=source)) == 1
    heavy = source[:4]
    assert len(build_methyl_branch_plan(native, pose, source=heavy)) == 1
    for index in (2, 0):
        missing = heavy.copy()
        missing.nhyd[index] = 0
        assert build_methyl_branch_plan(native, pose, source=missing) == ()


def test_native_formal_charge_neutrality(branch):
    native, pose = branch
    native.formal_charge[2:4] = 1
    assert build_methyl_branch_plan(native, pose) == ()


def test_source_hidden_substituents(branch):
    native, pose = branch
    source = native.copy()
    source.atom_name[5] = "D11"
    source.element[5] = "D"
    assert build_methyl_branch_plan(native, pose, source=source) == ()
    for a, b, order in ((2, 1, 1), (0, 2, 2), (0, 2, None), (2, 5, None)):
        source = native.copy()
        if order is None:
            source.bonds.remove_bond(a, b)
        else:
            source.bonds.add_bond(a, b, order)
        assert build_methyl_branch_plan(native, pose, source=source) == (), (
            a,
            b,
            order,
        )


def test_modified_native_atom_types_are_not_equivalent(api, backend, pbt):
    import attr

    def signs(packed):
        if backend.framework == "torch":
            from tmol.io.details._canonical_details import _methyl_type_tables

            return to_numpy(_methyl_type_tables(packed)[1])
        return methyl_type_tables_np(
            packed.active_block_types, packed.chem_db, packed.max_n_atoms
        )[1]

    types = list(pbt.active_block_types)
    changed = np.flatnonzero(signs(pbt))
    assert {types[i].base_name for i in changed} == {"VAL", "LEU"}
    for i in changed:
        bt = types[i]
        name = "CG1" if bt.base_name == "VAL" else "CD1"
        atoms = tuple(
            attr.evolve(a, atom_type="CH2") if a.name == name else a for a in bt.atoms
        )
        types[i] = attr.evolve(bt, atoms=atoms)
    modified = api.PackedBlockTypes.from_restypes(pbt.chem_db, types, device=pbt.device)
    assert not signs(modified)[changed].any()


_SWAP = np.array([0, 1, 3, 2])


@pytest.fixture
def naming(api, backend):
    with backend.double_precision():
        native, pose, xyz = methyl_input(backend.array)
        yield backend.array(xyz), backend.array(
            np.arange(4)
        ), api.io.build_methyl_branch_plan(native, pose)


def test_val_leu_identity_and_relabel(api, backend):
    with backend.double_precision():
        for residue in ("VAL", "LEU"):
            native, pose, xyz = methyl_input(backend.array, residue)
            x, mapping = backend.array(xyz), backend.array(np.arange(4))
            plan = api.io.build_methyl_branch_plan(native, pose, source=native)
            assert len(plan) == 1
            normalize = api.io.normalize_methyl_branches
            out, p = normalize(x, mapping, plan)
            backend.assert_close(out, x)
            assert p.tolist() == [0, 1, 2, 3]
            swapped = x[_SWAP]
            out, p = normalize(swapped, mapping, plan)
            backend.assert_close(out, x)
            backend.assert_close(out, swapped[p])
            backend.assert_close(normalize(out, mapping, plan)[0], out)


def _rotation(backend, matrix):
    q, _ = np.linalg.qr(matrix)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return backend.array(q)


def test_distortion_rotation_translation(api, backend, naming):
    x, mapping, plan = naming
    x = x + backend.array(
        [[0, 0, 0], [0.1, 0.2, -0.1], [0.03, -0.05, 0.1], [0.12, 0, 0.03]]
    )
    q = _rotation(backend, np.random.default_rng(42).normal(size=(3, 3)))
    transformed = x @ q + backend.array([3.0, 7.0, -2.0])
    out, _ = api.io.normalize_methyl_branches(transformed[_SWAP], mapping, plan)
    backend.assert_close(out, transformed)


def _gradient(backend, normalize, x):
    weights = backend.xp.arange(12, dtype=x.dtype, device=x.device).reshape(4, 3)
    return backend.scorer_value_and_grad(lambda y: normalize(y)[0], x, weights=weights)[
        1
    ]


def _check_gradients(backend, normalize, x):
    grad = _gradient(backend, normalize, x)
    swapped = _gradient(backend, normalize, x[_SWAP])
    np.testing.assert_array_equal(grad, swapped[_SWAP], strict=True)


def test_gradient_is_permutation_equivariant(api, backend, naming):
    x, mapping, plan = naming
    _check_gradients(
        backend, lambda y: api.io.normalize_methyl_branches(y, mapping, plan), x
    )


def test_nontrivial_packed_mapping(api, backend, naming):
    x, _, plan = naming
    order = backend.array([3, 0, 2, 1])
    out, _ = api.io.normalize_methyl_branches(
        x[order][np.array([2, 1, 0, 3])], order, plan
    )
    backend.assert_close(out, x[order])


def test_bad_geometry(api, backend, naming):
    x, mapping, plan = naming
    for row, value, message in (
        (2, to_numpy(x[0]), "coincident"),
        ((2, 0), np.nan, "nonfinite"),
        (3, to_numpy(x[2]), "planar or numerically unresolved"),
    ):
        bad = to_numpy(x).copy()
        bad[row] = value
        with pytest.raises(ValueError, match=message):
            api.io.normalize_methyl_branches(backend.array(bad), mapping, plan)


def _geometry(backend, v, dtype=np.float64):
    return backend.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [np.sqrt(1 - v * v), 0, v]], dtype
    )


def test_distorted_nonplanar_geometry_remains_scoreable(api, backend, naming):
    _, mapping, plan = naming

    def normalize(x):
        return api.io.normalize_methyl_branches(x, mapping, plan)

    for dtype in (np.float32, np.float64):
        for v in (0.050001, 0.05, 0.04999, 1e-4, 1e-10):
            for signed in (-v, v):
                x = _geometry(backend, signed, dtype)
                out, permutation = normalize(x)
                assert to_numpy(out).dtype == dtype
                backend.assert_close(out, x[permutation])
                backend.assert_close(out, normalize(x[_SWAP])[0])
                backend.assert_close(normalize(out)[0], out)
                _check_gradients(backend, normalize, x)


def test_planar_or_unresolved_orientation_still_fails(api, backend, naming):
    _, mapping, plan = naming
    for v in (-1e-15, 0.0, 1e-15):
        with pytest.raises(ValueError, match="planar or numerically unresolved"):
            api.io.normalize_methyl_branches(_geometry(backend, v), mapping, plan)


def test_near_planar_orientation_under_rigid_transform(api, backend, naming):
    _, mapping, plan = naming
    q = _rotation(backend, [[1, 2, 3], [4, 2, 1], [1, 5, 2]])
    translation = backend.array([0.25, -0.125, 0.0625])
    for v in (-1e-9, 1e-9):
        x = _geometry(backend, v)
        original, _ = api.io.normalize_methyl_branches(x, mapping, plan)
        actual, _ = api.io.normalize_methyl_branches(x @ q + translation, mapping, plan)
        backend.assert_close(actual, original @ q + translation)


def test_bad_mapping_and_overlap(api, backend, naming):
    x, mapping, plan = naming
    for bad in ([0, 1, 2, 2], [0, 1, 2, -1], [0, 1, 2], range(5), [0, 1, 2, 3.5]):
        with pytest.raises(ValueError):
            api.io.normalize_methyl_branches(x, backend.array(bad), plan)
    with pytest.raises(ValueError, match="Overlapping"):
        api.io.normalize_methyl_branches(x, mapping, plan + plan)


def test_no_reference_access(api, backend, branch):
    native, pose = branch
    pose.coords = "unrelated reference must not be accessed"
    plan = build_methyl_branch_plan(native, pose)
    pose.coords = None
    assert plan == build_methyl_branch_plan(native, pose)
    with backend.double_precision():
        x = backend.array(
            pose.packed_block_types.active_block_types[0].ideal_coords[:4]
        )
        out, _ = api.io.normalize_methyl_branches(x, backend.array(np.arange(4)), plan)
        backend.assert_close(out, x)


@pytest.fixture
def positive_branch(api):
    return (api.io.MethylBranch("VAL", (0, 1, 2, 3), 1),)


@pytest.mark.parametrize("swapped", [False, True])
def test_reused_indices_keep_coordinate_decisions_and_gradients(
    api, backend, positive_branch, swapped
):
    mapping = backend.array(np.arange(4))
    prepared = api.io.prepare_methyl_branch_indices(mapping, positive_branch)
    xyz = _geometry(backend, 1.0, np.float32)
    if swapped:
        xyz = xyz[_SWAP]

    def normalize(x, indices=None):
        return api.io.normalize_methyl_branches(
            x, mapping, positive_branch, prepared=indices
        )

    expected = normalize(xyz)
    for a, b in zip(expected, normalize(xyz, prepared), strict=True):
        backend.assert_close(a, b)
    np.testing.assert_array_equal(
        _gradient(backend, normalize, xyz),
        _gradient(backend, lambda x: normalize(x, prepared), xyz),
        strict=True,
    )
    # The same indices must make a fresh decision on the opposite geometry.
    backend.assert_close(normalize(xyz[_SWAP], prepared)[0], expected[0])


def test_preparation_preserves_mapping_and_geometry_failures(
    api, backend, positive_branch
):
    prepare = api.io.prepare_methyl_branch_indices
    plan = positive_branch
    mapping = backend.array(np.arange(4))
    for bad in ([0, 1, 2, 2], [0, 1, 2, -1]):
        with pytest.raises(ValueError):
            prepare(backend.array(bad), plan)
    with pytest.raises(ValueError, match="Overlapping"):
        prepare(mapping, plan + plan)
    prepared = prepare(mapping, plan)
    for n, error in ((4, "coincident"), (3, "mapping")):
        with pytest.raises(ValueError, match=error):
            api.io.normalize_methyl_branches(
                backend.array(np.zeros((n, 3), np.float32)),
                backend.array(np.arange(4)),
                plan,
                prepared=prepared,
            )


def test_stale_prepared_indices_are_rejected(api, backend, positive_branch):
    plan = positive_branch
    mapping = backend.array(np.arange(4))
    prepared = api.io.prepare_methyl_branch_indices(mapping, plan)
    xyz = _geometry(backend, 1.0, np.float32)
    normalize = api.io.normalize_methyl_branches
    out, _ = normalize(xyz, get_runtime().clone(mapping), plan, prepared=prepared)
    backend.assert_close(out, xyz)
    opposite = (api.io.MethylBranch("VAL", (0, 1, 2, 3), -1),)
    for other in (opposite, (api.io.MethylBranch("VAL", (0, 1, 3, 2), 1),), ()):
        with pytest.raises(ValueError, match="plan"):
            normalize(xyz, mapping, other, prepared=prepared)
    manual = api.io.PreparedMethylBranchIndices(
        backend.array([[0, 1, 2, 3]]), backend.array([1]), 4
    )
    for indices in (prepared, manual):
        with pytest.raises(ValueError, match="mapping"):
            normalize(xyz, backend.array(_SWAP), plan, prepared=indices)
    with pytest.raises(ValueError, match="plan"):
        normalize(xyz, mapping, opposite, prepared=manual)
    if get_runtime().is_mutable:
        mapping[2], mapping[3] = 3, 2
        with pytest.raises(ValueError, match="mapping"):
            normalize(xyz, mapping, plan, prepared=prepared)


def test_prepared_indices_recheck_numpy_mapping(api, backend, positive_branch):
    mapping = np.arange(4)
    xyz = _geometry(backend, 1.0, np.float32)
    prepared = api.io.prepare_methyl_branch_indices(
        mapping, positive_branch, device=xyz.device
    )
    normalize = api.io.normalize_methyl_branches
    out, _ = normalize(xyz, mapping, positive_branch, prepared=prepared)
    backend.assert_close(out, xyz)
    mapping[2], mapping[3] = 3, 2
    with pytest.raises(ValueError, match="mapping"):
        normalize(xyz, mapping, positive_branch, prepared=prepared)


def test_uncached_naming_accepts_host_mapping_for_cuda_coordinates(
    api, backend, positive_branch
):
    be = get_runtime()
    mapping = be.from_numpy(np.arange(4), device="cpu", dtype=be.idx_dtype)
    xyz = backend.array(np.eye(4, 3, dtype=np.float32))
    expected = api.io.normalize_methyl_branches(
        be.to_device(xyz, "cpu"), mapping, positive_branch
    )
    actual = api.io.normalize_methyl_branches(xyz, mapping, positive_branch)
    for a, b in zip(actual, expected, strict=True):
        assert a.device == xyz.device
        backend.assert_close(be.to_device(a, "cpu"), b)


def test_methyl_branch_validates_indices_and_sign(api):
    for bad in (
        ("VAL", (0, 1, 2), 1),
        ("VAL", (0, 1, 2, 3, 4), 1),
        ("VAL", (0, 0, 1, 2), 1),
        ("VAL", (-1, 1, 2, 3), 1),
        ("VAL", [0, 1, 2, 3], 1),
        ("VAL", (True, 1, 2, 3), 1),
        ("VAL", (0, 1, 2, 3), 0),
        ("VAL", (0, 1, 2, 3), 2),
        ("VAL", (0, 1, 2, 3), True),
        ("VAL", (0, 1, 2, 3), 1.0),
    ):
        with pytest.raises(ValueError):
            api.io.MethylBranch(*bad)


def test_build_methyl_branch_plan_requires_native_bonds(branch):
    native, pose = branch
    bondless = native.copy()
    bondless.bonds = None
    with pytest.raises(ValueError, match="Native topology must include bonds"):
        build_methyl_branch_plan(bondless, pose)
