"""AtomWorks protein encoding, canonical ordering and coordinate derivatives."""

import numpy as np
import pytest

from tmol_core.io.atomworks_encoding import ATOMWORKS_ATOM37_NAMES, ATOMWORKS_NAME3S
from tmol_core.io.methyl_branches import (
    methyl_type_tables_np,
    normalized_methyl_volume_np,
)
from tmol_core.runtime import to_numpy
from .atom37 import protein_atom37_slots, ubiquitin_atomworks
from .hydrogens import hydrogen_mask


@pytest.fixture
def ubq_atomworks(backend):
    return tuple(map(backend.array, ubiquitin_atomworks()))


def test_pose_stack_from_canonical_aa_atom37_basic(api, ubq_atomworks, device):
    pose = api.io.pose_stack_from_canonical_aa_atom37(*ubq_atomworks)
    assert len(pose) == 1
    assert pose.max_n_blocks == 76
    assert pose.coords.device == device


def test_canonical_aa_atom37_optimizes_hydrogens_by_default(
    api, backend, ubq_atomworks
):
    build = api.io.pose_stack_from_canonical_aa_atom37
    ideal = build(*ubq_atomworks, optimize_hydrogens=False)
    optimized = build(*ubq_atomworks, packer_seed=0)
    types = to_numpy(optimized.block_type_ind)
    np.testing.assert_array_equal(types, to_numpy(ideal.block_type_ind))
    real = to_numpy(optimized.real_atoms)
    hydrogen = hydrogen_mask(optimized)
    before, after = (to_numpy(ps.coords)[real] for ps in (ideal, optimized))
    np.testing.assert_array_equal(after[~hydrogen], before[~hydrogen])
    moved = hydrogen & (np.linalg.norm(after - before, axis=-1) > 0.1)
    assert moved.any()

    weights = np.zeros(optimized.coords.shape, np.float32)
    weights[real] = moved[:, None]
    replay = backend.atomworks_coordinates(*ubq_atomworks)
    actual, grad = backend.scorer_value_and_grad(
        replay, ubq_atomworks[0], weights=backend.array(weights)
    )
    np.testing.assert_allclose(
        actual[real], after, atol=1e-5, rtol=1.3e-6, equal_nan=False
    )
    assert np.isfinite(grad).all() and np.count_nonzero(grad) > 0


def test_canonical_form_from_atomworks(backend, ubq_atomworks):
    types, coords = backend.atomworks_canonical(*ubq_atomworks)
    assert types.shape == coords.shape[:2] == (1, 76)
    _, ordering, _ = backend.atomworks_metadata()
    mapping = ordering.restypes_atom_index_mapping
    coords = to_numpy(coords)
    for r, token in enumerate(to_numpy(ubq_atomworks[1])[0]):
        slots = mapping[ATOMWORKS_NAME3S[token]]
        assert np.isfinite(coords[0, r, [slots[a] for a in ("N", "CA", "C")]]).all()


def test_round_trip_atomworks_posestack(api, ubq_atomworks):
    pose = api.io.pose_stack_from_canonical_aa_atom37(*ubq_atomworks)
    xyz, types, chains = map(to_numpy, ubq_atomworks)
    coords, tokens, ids = map(to_numpy, api.io.atomworks_from_pose_stack(pose))
    np.testing.assert_array_equal(types, tokens)
    np.testing.assert_array_equal(chains, ids)
    used = protein_atom37_slots(types)
    # The fixture contains one terminal oxygen. It belongs to the last glycine.
    np.testing.assert_array_equal(np.flatnonzero(xyz[0, :, 36].any(-1)), [75])
    np.testing.assert_array_equal(np.flatnonzero(coords[0, :, 36].any(-1)), [75])
    np.testing.assert_allclose(
        xyz[0, used], coords[0, used], atol=1e-4, rtol=1e-4, equal_nan=False
    )


def test_atomworks_export_missing_atom(api, backend, ubiquitin):
    """Only the atom at the origin should receive a gradient through its zero slot."""
    pose = ubiquitin(4)
    atoms = pose.block_type(0, 0).atom_to_idx
    coords = to_numpy(pose.coords).copy()
    coords[0, atoms["N"]] = 0
    coords[0, atoms["CA"]] = np.nan

    def export(x):
        xyz, _, _ = api.io.atomworks_from_pose_stack(pose.replace(coords=x))
        return xyz[0, 0, :2]  # N and CA

    values, grad = backend.scorer_value_and_grad(export, backend.array(coords))
    np.testing.assert_array_equal(values, 0)
    expected = np.zeros_like(coords)
    expected[0, atoms["N"]] = 1
    np.testing.assert_array_equal(grad, expected)


def test_multichain(api, backend):
    xyz, types, chains = ubiquitin_atomworks()
    chains[0, 38:] = 1
    pose = api.io.pose_stack_from_canonical_aa_atom37(
        *map(backend.array, (xyz, types, chains))
    )
    assert len(pose) == 1
    _, tokens, ids = api.io.atomworks_from_pose_stack(pose)
    np.testing.assert_array_equal(chains, to_numpy(ids))
    np.testing.assert_array_equal(types, to_numpy(tokens))


def test_protein_only_validation(backend):
    xyz = backend.array(np.zeros((1, 3, 37, 3), np.float32))
    chains = backend.array(np.zeros((1, 3), np.int64))
    for tokens in ([-1, 1, 2], [1, 22, 3]):
        with pytest.raises(ValueError, match="protein (only|tokens)"):
            backend.atomworks_canonical(xyz, backend.array([tokens]), chains)


def test_padded_batch_round_trip(api, backend):
    """Token zero pads the shorter pose."""
    xyz, types, chains = (x.repeat(2, axis=0) for x in ubiquitin_atomworks())
    xyz[1, 40:] = types[1, 40:] = 0
    pose = api.io.pose_stack_from_canonical_aa_atom37(
        *map(backend.array, (xyz, types, chains))
    )
    assert (to_numpy(pose.block_type_ind64) >= 0).sum(axis=1).tolist() == [76, 40]
    _, tokens, _ = api.io.atomworks_from_pose_stack(pose)
    np.testing.assert_array_equal(to_numpy(tokens), types)


def test_all_20_amino_acids(api, backend):
    """Equivalent VAL/LEU branches are canonically ordered during construction."""
    types = np.arange(1, 21, dtype=np.int64)[None]
    used = protein_atom37_slots(types)
    xyz = np.zeros((1, 20, 37, 3), np.float32)
    xyz[0, used] = np.random.default_rng(42).normal(0, 10, (used.sum(), 3))
    topology = backend.array(types), backend.array(np.zeros_like(types))
    build = api.io.pose_stack_from_canonical_aa_atom37
    pose = build(backend.array(xyz), *topology)
    coords, tokens, _ = api.io.atomworks_from_pose_stack(pose)
    np.testing.assert_array_equal(types, to_numpy(tokens))
    pbt = pose.packed_block_types
    _, signs, _ = methyl_type_tables_np(
        pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms
    )
    expected = xyz.copy()
    for name, atoms in (
        ("VAL", ("CB", "CA", "CG1", "CG2")),
        ("LEU", ("CG", "CB", "CD1", "CD2")),
    ):
        r = ATOMWORKS_NAME3S.index(name) - 1
        slots = [ATOMWORKS_ATOM37_NAMES[name].index(a) for a in atoms]
        desired = signs[int(pose.block_type_ind64[0, r])]
        if normalized_methyl_volume_np(xyz[0, r, slots]) * desired < 0:
            expected[0, r, slots[2:]] = xyz[0, r, slots[2:][::-1]]
    np.testing.assert_allclose(
        expected[0, used],
        to_numpy(coords)[0, used],
        atol=1e-4,
        rtol=1e-4,
        equal_nan=False,
    )
    second, _, _ = api.io.atomworks_from_pose_stack(build(coords, *topology))
    np.testing.assert_allclose(
        to_numpy(coords), to_numpy(second), atol=1e-4, rtol=1e-4, equal_nan=False
    )


def test_memoization_of_paramdb(backend):
    assert backend.atomworks_metadata()[0] is backend.atomworks_metadata()[0]


def test_memoization_of_canonical_ordering(backend):
    assert backend.atomworks_metadata()[1] is backend.atomworks_metadata()[1]


def test_memoization_of_packed_block_types(backend):
    assert backend.atomworks_metadata()[2] is backend.atomworks_metadata()[2]


def test_device_of_packed_block_types(backend, device):
    assert backend.atomworks_metadata()[2].device == device


def test_damaged_sidechain_rebuilds_when_backprop_disabled(api, backend, ubq_atomworks):
    """Non-backprop atom37 loading rebuilds missing distal sidechain atoms."""
    atom37, res_type, chain_iid = ubq_atomworks
    damaged = to_numpy(atom37).copy()
    damaged[0, 1, 5:, :] = np.nan
    rebuilt = api.io.pose_stack_from_canonical_aa_atom37(
        backend.array(damaged),
        res_type,
        chain_iid,
        backprop_compatible_rebuild=False,
        optimize_hydrogens=False,
        packer_seed=3,
    )
    assert np.isfinite(to_numpy(rebuilt.coords)[to_numpy(rebuilt.real_atoms)]).all()
