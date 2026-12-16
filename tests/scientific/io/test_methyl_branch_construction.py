"""Construction and replay must use the same live methyl-label permutation."""

import numpy as np
import pytest

from tests.scientific.io.atom37 import atomized_atom37
from tmol_core.runtime import to_numpy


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
