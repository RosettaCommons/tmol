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


@pytest.fixture
def pose(api, device, ubq_pdb):
    return api.pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False, device=device
    )


def _mismatch(backend, name):
    if backend.framework == "torch":
        return pytest.raises(ValueError, match=f"{name} is on device 'meta'")
    return pytest.raises(ValueError, match=f"{name} .*same device")


def test_atom37_slot_map_respects_explicit_device(
    api, backend, device, other_device, biotite_1ubq
):
    ordering = api.io.build_context_from_atom_array(
        biotite_1ubq, device=device
    ).canonical_ordering
    layout = ordering.restypes_ordered_atom_names
    slot_map = api.io.atom37_slot_map_for_ordering
    expected_map = slot_map(ordering, layout, device=device)
    with backend.device_ctx(other_device):
        actual_map = slot_map(ordering, layout, device=device)
    backend.assert_close(actual_map, expected_map)


def test_pose_stack_from_file_uses_default_device(api, device, ubq_pdb):
    from_file = api.pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False
    )
    assert from_file.device == from_file.coords.device == device


def test_from_poses_infers_input_device(api, backend, other_device, pose):
    expected = api.PoseStackBuilder.from_poses([pose, pose])
    assert expected.device == pose.device
    assert expected.coords.device == pose.coords.device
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


def test_extended_pose_stack_from_sequences_infers_context_device(
    api, backend, other_device, sequence
):
    _, context = sequence
    with backend.device_ctx(other_device):
        seq_pose = api.extended_pose_stack_from_sequences("AGA", context=context)
    assert seq_pose.device == context.packed_block_types.device


def _device_bearing_objects(api, backend, device, pose, default_database):
    objects = [
        pose,
        pose.packed_block_types,
        api.ConstraintSet.create_empty(1, device=device),
    ]
    if backend.framework == "torch":
        objects.append(
            api.pack.NaChiRotamerSampler.from_database(default_database, device=device)
        )
    return objects


def _init_values_without_device(obj):
    return {
        field.alias: getattr(obj, field.name)
        for field in attr.fields(type(obj))
        if field.init and field.name != "device"
    }


def test_constructor_infers_device_from_tensors(
    api, backend, device, other_device, pose, default_database
):
    for original in _device_bearing_objects(
        api, backend, device, pose, default_database
    ):
        values = _init_values_without_device(original)
        with backend.device_ctx(other_device):
            reconstructed = type(original)(**values)
        assert reconstructed.device == original.device == device


def test_constructor_rejects_mismatched_explicit_device(
    api, backend, device, other_device, pose, default_database
):
    for original in _device_bearing_objects(
        api, backend, device, pose, default_database
    ):
        values = _init_values_without_device(original)
        with pytest.raises(ValueError, match="device"):
            type(original)(**values, device=other_device)


def test_extended_pose_stack_from_sequences_rejects_mismatched_device_and_context(
    api, backend, device, sequence, other_device
):
    _, context = sequence
    torch = backend.framework == "torch"
    with pytest.raises(
        ValueError,
        match=(
            f"context is on device '{device}' but device is on device 'meta'"
            if torch
            else "device .*context .*same device"
        ),
    ):
        api.extended_pose_stack_from_sequences(
            "AGA", device=other_device, context=context
        )


def test_pose_stack_from_atom37_rejects_mismatched_device(
    api, backend, device, sequence, other_device
):
    _, context = sequence
    xp = backend.xp
    torch = backend.framework == "torch"
    coords = xp.zeros((1, 3, 37, 3), dtype=xp.float32, device=other_device)
    res_types = xp.zeros((1, 3), dtype=xp.int32, device=device)
    with pytest.raises(
        ValueError,
        match=(
            f"res_types is on device '{device}'.*atom37_coords"
            if torch
            else "atom37_coords .*context .*same device"
        ),
    ):
        api.io.pose_stack_from_atom37(
            coords, res_types, xp.zeros_like(res_types), context
        )


def test_pose_stack_from_atom_array_rejects_mismatched_device_and_context(
    api, backend, device, sequence, other_device
):
    seq_pose, _ = sequence
    torch = backend.framework == "torch"
    atoms = api.atom_array_from_pose_stack(seq_pose)
    aa_ctx = api.io.build_context_from_atom_array(atoms, device=device)
    with pytest.raises(
        ValueError,
        match=(
            f"context is on device '{device}' but device"
            if torch
            else "device .*context .*same device"
        ),
    ):
        api.pose_stack_from_atom_array(atoms, device=other_device, context=aa_ctx)


def test_packer_task_restrict_to_repacking_rejects_mismatched_device(
    api, backend, sequence, other_device
):
    seq_pose, _ = sequence
    xp = backend.xp
    task = api.PackerTask(seq_pose, api.PackerPalette())
    mask = xp.zeros(
        (seq_pose.n_poses, seq_pose.max_n_blocks), dtype=xp.bool, device=other_device
    )
    with _mismatch(backend, "block_mask"):
        task.restrict_to_repacking(mask)


def test_packer_task_disable_packing_by_block_mask_rejects_mismatched_device(
    api, backend, sequence, other_device
):
    seq_pose, _ = sequence
    xp = backend.xp
    task = api.PackerTask(seq_pose, api.PackerPalette())
    mask = xp.zeros(
        (seq_pose.n_poses, seq_pose.max_n_blocks), dtype=xp.bool, device=other_device
    )
    with _mismatch(backend, "block_type_mask"):
        task.disable_packing_by_block_mask(mask)


def test_constraint_set_add_constraints_rejects_mismatched_device(
    api, backend, device, other_device
):
    xp = backend.xp
    constraints = api.ConstraintSet.create_empty(n_poses=1, device=device)
    atom_idx = xp.zeros((1, 2, 3), dtype=xp.int32, device=other_device)
    with _mismatch(backend, "atom_indices"):
        constraints.add_constraints(lambda *args: None, atom_idx)


def test_determine_real_atoms_infers_and_checks_device(
    api, backend, device, other_device
):
    counts = get_runtime().from_numpy(np.array([2, 3], np.int32), device=other_device)
    real_atoms = api.PackedBlockTypes.determine_real_atoms
    assert real_atoms(4, counts).device == other_device
    assert real_atoms(3, counts).device == other_device
    with _mismatch(backend, "n_atoms"):
        real_atoms(3, counts, device=device)


def test_determine_h_atoms_rejects_mismatched_device(
    api, backend, device, other_device
):
    torch = backend.framework == "torch"
    single = get_runtime().from_numpy(np.array([2], np.int32), device=other_device)
    with _mismatch(backend, "n_atoms"):
        api.PackedBlockTypes.determine_h_atoms(
            None, 2, single, [], device="cpu" if torch else device
        )


@pytest.mark.jax_only
def test_native_score_and_gradient_follow_pose_device(api, other_device):
    pose = api.extended_pose_stack_from_sequences("LSVL", device=other_device)
    score = api.beta2016_score_function(device=other_device)
    energy, grad = score.jitted_value_and_grad(pose)(pose.coords)
    assert energy.device == grad.device == other_device
    assert np.isfinite(energy).all() and np.isfinite(grad).all()


@pytest.mark.jax_only
@pytest.mark.parametrize(
    "mode, channel",
    [
        ("empty", None),
        ("empty", "disulfide"),
        ("empty", "constraint"),
        ("plan", None),
        ("plan", "na_torsion"),
        ("plan", "ref"),
    ],
)
def test_zero_and_constant_scores_follow_pose_device(
    backend, api, default_database, other_device, mode, channel
):
    pose = api.extended_pose_stack_from_sequences("AGA", device=other_device)
    score = api.ScoreFunction(default_database, device=other_device)
    if channel:
        score.set_weight(api.ScoreType[channel], 1.0)
    if mode == "empty":
        whole = score.render_whole_pose_scoring_module(pose)
        pairs = score.render_block_pair_scoring_module(pose)
        values, indices = pairs.pair_values(pose.coords)
        assert values.device == other_device
        assert all(idx.device == other_device for idx in indices)
        for scorer in (whole, pairs):
            total = backend.module.jit(scorer)(pose.coords)
            assert total.device == other_device
            np.testing.assert_array_equal(total, 0)
        return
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
