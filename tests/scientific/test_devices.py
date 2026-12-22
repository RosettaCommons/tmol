"""Device defaults, input inference and early rejection of mixed devices."""

import attr
import numpy as np
import pytest

from tmol_core.runtime import get_runtime


@pytest.fixture
def other_device(backend, device):
    # Meta catches even a short-lived copy. JAX can use a second logical CPU.
    if backend.framework == "torch":
        return backend.module.device("meta")
    for cpu in backend.module.devices("cpu"):
        if cpu != device:
            return cpu
    pytest.skip("Device mismatch checks require two JAX devices")


@pytest.fixture
def sequence(api, device):
    return api.extended_pose_stack_from_sequences(
        "AGA", device=device, return_context=True
    )


def test_slot_map_respects_explicit_device_under_different_default(
    api, backend, device, other_device, biotite_1ubq
):
    ordering = api.io.build_context_from_atom_array(
        biotite_1ubq, device=device
    ).canonical_ordering
    layout = ordering.restypes_ordered_atom_names
    slot_map = api.io.atom37_slot_map_for_ordering
    expected = slot_map(ordering, layout, device=device)
    with backend.device_ctx(other_device):
        actual = slot_map(ordering, layout, device=device)
    backend.assert_close(actual, expected)


def test_pose_stack_from_file_without_device_uses_default_device(api, device, ubq_pdb):
    pose = api.pose_stack_from_file(ubq_pdb, residue_end=4, optimize_hydrogens=False)
    assert pose.device == device
    assert pose.coords.device == device


@pytest.fixture
def pose(api, device, ubq_pdb):
    return api.pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False, device=device
    )


def test_from_poses_without_device_follows_input(api, pose):
    combined = api.PoseStackBuilder.from_poses([pose, pose])
    assert combined.device == pose.device
    assert combined.coords.device == pose.coords.device


def test_from_poses_follows_input_under_different_default(
    api, backend, pose, other_device
):
    expected = api.PoseStackBuilder.from_poses([pose, pose])
    with backend.device_ctx(other_device):
        combined = api.PoseStackBuilder.from_poses([pose, pose])
    assert combined.device == pose.device
    for name in (
        "coords",
        "block_coord_offset",
        "block_type_ind",
        "chain_id",
        "inter_residue_connections",
    ):
        backend.assert_close(getattr(combined, name), getattr(expected, name))
    np.testing.assert_array_equal(
        combined.pdb_info.residue_labels, expected.pdb_info.residue_labels
    )


def test_generated_constructors_infer_and_validate_device(
    api, backend, pose, device, default_database, other_device
):
    objects = [
        pose,
        pose.packed_block_types,
        api.ConstraintSet.create_empty(1, device=device),
    ]
    if backend.framework == "torch":
        # JAX keeps the nucleic acid sampler tables on the host.
        objects.append(
            api.pack.NaChiRotamerSampler.from_database(default_database, device=device)
        )
    for original in objects:
        values = {
            field.alias: getattr(original, field.name)
            for field in attr.fields(type(original))
            if field.init and field.name != "device"
        }
        with backend.device_ctx(other_device):
            reconstructed = type(original)(**values)
        assert reconstructed.device == original.device == device
        with pytest.raises(ValueError, match="device"):
            type(original)(**values, device=other_device)


def test_sequence_builder_defaults_to_the_context_device(
    api, backend, sequence, other_device
):
    _, context = sequence
    with backend.device_ctx(other_device):
        pose = api.extended_pose_stack_from_sequences("AGA", context=context)
    assert pose.device == context.packed_block_types.device


def test_sequence_builder_rejects_context_on_other_device(
    api, backend, device, sequence, other_device
):
    _, context = sequence
    message = (
        f"context is on device '{device}' but device is on device 'meta'"
        if backend.framework == "torch"
        else "device .*context .*same device"
    )
    with pytest.raises(ValueError, match=message):
        api.extended_pose_stack_from_sequences(
            "AGA", device=other_device, context=context
        )


def test_atom37_builder_rejects_coordinates_on_other_device(
    api, backend, device, sequence, other_device
):
    _, context = sequence
    xp = backend.xp
    coords = xp.zeros((1, 3, 37, 3), dtype=xp.float32, device=other_device)
    res_types = xp.zeros((1, 3), dtype=xp.int32, device=device)
    chain_id = xp.zeros_like(res_types)
    message = (
        f"res_types is on device '{device}'.*atom37_coords"
        if backend.framework == "torch"
        else "atom37_coords .*context .*same device"
    )
    with pytest.raises(ValueError, match=message):
        api.io.pose_stack_from_atom37(coords, res_types, chain_id, context)


def test_atom_array_builder_rejects_context_on_other_device(
    api, backend, device, sequence, other_device
):
    atoms = api.atom_array_from_pose_stack(sequence[0])
    context = api.io.build_context_from_atom_array(atoms, device=device)
    message = (
        f"context is on device '{device}' but device"
        if backend.framework == "torch"
        else "device .*context .*same device"
    )
    with pytest.raises(ValueError, match=message):
        api.pose_stack_from_atom_array(atoms, device=other_device, context=context)


def _mismatch(backend, name):
    if backend.framework == "torch":
        return pytest.raises(ValueError, match=f"{name} is on device 'meta'")
    return pytest.raises(ValueError, match=f"{name} .*same device")


def test_packer_task_rejects_mask_on_other_device(api, backend, sequence, other_device):
    pose, _ = sequence
    task = api.PackerTask(pose, api.PackerPalette())
    mask = backend.xp.zeros(
        (pose.n_poses, pose.max_n_blocks), dtype=backend.xp.bool, device=other_device
    )
    with _mismatch(backend, "block_mask"):
        task.restrict_to_repacking(mask)
    with _mismatch(backend, "block_type_mask"):
        task.disable_packing_by_block_mask(mask)


def test_constraint_set_rejects_indices_on_other_device(
    api, backend, device, other_device
):
    constraints = api.ConstraintSet.create_empty(n_poses=1, device=device)
    atoms = backend.xp.zeros((1, 2, 3), dtype=backend.xp.int32, device=other_device)
    with _mismatch(backend, "atom_indices"):
        constraints.add_constraints(lambda *args: None, atoms)


@pytest.fixture
def counts(other_device):
    return get_runtime().from_numpy(np.array([2, 3], np.int32), device=other_device)


def test_tensor_input_device_wins_over_default_device(api, counts, other_device):
    real = api.PackedBlockTypes.determine_real_atoms(4, counts)
    assert real.device == other_device


@pytest.mark.jax_only
def test_native_score_and_gradient_follow_pose_device(api, other_device):
    pose = api.extended_pose_stack_from_sequences("LSVL", device=other_device)
    score = api.beta2016_score_function(device=other_device)
    energy, grad = score.jitted_value_and_grad(pose)(pose.coords)
    assert energy.device == grad.device == other_device
    assert np.isfinite(energy).all() and np.isfinite(grad).all()


@pytest.mark.jax_only
@pytest.mark.parametrize("channel", [None, "disulfide", "constraint"])
def test_empty_scores_follow_pose_device(
    backend, api, default_database, other_device, channel
):
    pose = api.extended_pose_stack_from_sequences("AGA", device=other_device)
    score = api.ScoreFunction(default_database, device=other_device)
    if channel:
        score.set_weight(api.ScoreType[channel], 1.0)
    whole = score.render_whole_pose_scoring_module(pose)
    pairs = score.render_block_pair_scoring_module(pose)
    values, indices = pairs.pair_values(pose.coords)
    assert values.device == other_device
    assert all(idx.device == other_device for idx in indices)
    for scorer in (whole, pairs):
        total = backend.module.jit(scorer)(pose.coords)
        assert total.device == other_device
        np.testing.assert_array_equal(total, 0)


@pytest.mark.jax_only
@pytest.mark.parametrize("channel", [None, "na_torsion", "ref"])
def test_constant_tensor_score_follows_bound_device(
    backend, api, default_database, other_device, channel
):
    pose = api.extended_pose_stack_from_sequences("AGA", device=other_device)
    score = api.ScoreFunction(default_database, device=other_device)
    if channel:
        score.set_weight(api.ScoreType[channel], 1.0)
    plan = api.score.EnergyTensorPlan.from_pose(
        pose, scorer=score, optimize_hydrogens=False
    )
    with backend.double_precision():
        bound = plan.bind(dtype=backend.xp.float64)
        heavy = bound.heavy_coords(pose).astype(backend.xp.float64)
        terms = bound(heavy, sum_terms=False, apply_weights=False)
        assert terms.device == other_device
        energy, grad = backend.module.value_and_grad(
            lambda x: bound(x, apply_weights=False).sum()
        )(heavy)
        assert energy.device == grad.device == other_device
        np.testing.assert_array_equal(grad, 0)


def test_packed_block_types_infers_device_from_atom_counts(
    api, backend, counts, device, other_device
):
    real_atoms = api.PackedBlockTypes.determine_real_atoms
    assert real_atoms(3, counts).device == other_device
    with _mismatch(backend, "n_atoms"):
        real_atoms(3, counts, device=device)


def test_hydrogen_atom_mask_rejects_device_mismatch_before_database_access(
    api, backend, device, other_device
):
    counts = get_runtime().from_numpy(np.array([2], np.int32), device=other_device)
    with _mismatch(backend, "n_atoms"):
        api.PackedBlockTypes.determine_h_atoms(
            None,
            2,
            counts,
            [],
            device="cpu" if backend.framework == "torch" else device,
        )
