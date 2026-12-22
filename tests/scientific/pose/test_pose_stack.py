"""Pose layout, coordinate expansion, slicing and packed residue metadata."""

from inspect import Parameter, signature

import numpy as np
import pytest

from tmol_core.chemical.constants import MAX_SIG_BOND_SEPARATION
from tmol_core.pose import packed_block_types
from tmol_core.runtime import get_runtime, to_numpy
from . import ragged_ubiquitin


@pytest.fixture
def ragged(api, ubq_pdb, device):
    return ragged_ubiquitin(api, ubq_pdb, device)


def test_n_poses(ragged):
    assert ragged.n_poses == 2


def test_dense_host_distances_refresh_after_edit(ragged, backend):
    dense = to_numpy(ragged.inter_block_bondsep.to_dense()).copy()
    pose = ragged.replace(inter_block_bondsep=dense)
    assert np.any(to_numpy(pose.near_blocks)[..., 0] >= 0)
    snapshot = pose._snapshot_host_topology()
    dense.fill(MAX_SIG_BOND_SEPARATION)
    assert np.all(to_numpy(pose.near_blocks)[..., 0] == -1)
    backend.assert_close(
        snapshot.inter_block_bondsep.to_dense(), ragged.inter_block_bondsep.to_dense()
    )


def test_derived_indices_follow_in_place_edits(api, device, backend):
    pose = api.extended_pose_stack_from_sequences("AALA", device=device)
    smaller = api.extended_pose_stack_from_sequences("AAAA", device=device)

    def mutable(array):
        return array.clone() if backend.framework == "torch" else np.array(array)

    pose = pose.replace(
        block_type_ind=mutable(pose.block_type_ind),
        block_coord_offset=mutable(pose.block_coord_offset),
        inter_residue_connections=mutable(pose.inter_residue_connections),
        inter_block_bondsep=mutable(pose.inter_block_bondsep.to_dense()),
        chain_id=None,
    )
    fields = (
        "block_type_ind64",
        "block_coord_offset64",
        "inter_residue_connections64",
        "chain_id64",
        "real_atoms",
        "rot_coord_offset",
        "near_blocks",
        "bondsep",
    )
    with backend.double_precision():
        for field in fields:
            getattr(pose, field)
        pose.block_type_ind[...] = smaller.block_type_ind
        pose.block_coord_offset[...] = smaller.block_coord_offset
        pose.inter_residue_connections[...] = -1
        pose.inter_block_bondsep[...] = MAX_SIG_BOND_SEPARATION
        fresh = pose.replace()
        for field in fields:
            np.testing.assert_array_equal(
                to_numpy(getattr(pose, field)),
                to_numpy(getattr(fresh, field)),
                err_msg=field,
            )


def test_max_n_blocks(ragged):
    assert ragged.max_n_blocks == 60


def test_max_n_atoms(ragged):
    assert ragged.max_n_atoms == ragged.packed_block_types.max_n_atoms


def test_max_n_block_atoms(ragged):
    assert ragged.max_n_block_atoms == ragged.packed_block_types.max_n_atoms


def test_max_n_pose_atoms(ragged):
    blocks = ragged.packed_block_types.active_block_types
    types = to_numpy(ragged.block_type_ind)[1]
    assert ragged.max_n_pose_atoms == sum(blocks[i].n_atoms for i in types)


def test_n_ats_per_pose_block(ragged):
    blocks = ragged.packed_block_types.active_block_types
    types = to_numpy(ragged.block_type_ind)
    expected = [[blocks[i].n_atoms if i >= 0 else 0 for i in row] for row in types]
    np.testing.assert_array_equal(to_numpy(ragged.n_ats_per_block), expected)


def test_real_atoms(ragged):
    counts = to_numpy(ragged.n_ats_per_block).sum(axis=1)
    expected = np.arange(ragged.max_n_pose_atoms) < counts[:, None]
    np.testing.assert_array_equal(to_numpy(ragged.real_atoms), expected, strict=True)


def test_real_atoms_tracks_palette_counts(ragged, monkeypatch, backend):
    pbt = ragged.packed_block_types
    before = ragged.real_atoms
    monkeypatch.setattr(pbt, "n_atoms", pbt.n_atoms - 1)
    assert not np.array_equal(to_numpy(before), to_numpy(ragged.real_atoms))
    backend.assert_close(ragged.real_atoms, ragged.replace().real_atoms)


@pytest.mark.parametrize("dtype", [np.dtype("float32"), np.dtype("float64")])
def test_expand_coords(ragged, backend, dtype):
    coords = to_numpy(ragged.coords).astype(dtype)
    shape = (ragged.n_poses, ragged.max_n_blocks, ragged.max_n_block_atoms)
    expanded = np.zeros((*shape, 3), dtype=dtype)
    real = np.zeros(shape, dtype=bool)
    counts, offsets = map(to_numpy, (ragged.n_ats_per_block, ragged.block_coord_offset))
    for pose, block in zip(*np.nonzero(counts)):
        n, start = counts[pose, block], offsets[pose, block]
        expanded[pose, block, :n] = coords[pose, start : start + n]
        real[pose, block, :n] = True

    ids = np.arange(ragged.n_poses, dtype=np.int32)[:, None]
    np.testing.assert_array_equal(
        to_numpy(ragged.pose_ind_for_atom).reshape(coords.shape[:2]),
        np.broadcast_to(ids, coords.shape[:2]),
        strict=True,
    )

    def expand(x):
        return ragged.replace(coords=x).expand_coords()[0]

    with backend.double_precision():
        x = backend.array(coords)
        _, mask = ragged.replace(coords=x).expand_coords()
        values, grad = backend.scorer_value_and_grad(expand, x)
    np.testing.assert_array_equal(values, expanded, strict=True)
    np.testing.assert_array_equal(to_numpy(mask), real, strict=True)
    expected = np.broadcast_to(to_numpy(ragged.real_atoms)[..., None], coords.shape)
    np.testing.assert_array_equal(grad, expected.astype(dtype), strict=True)


@pytest.fixture
def irregular_poses(api, device, ubiquitin):
    poses = [ubiquitin(end) for end in range(20, 24)]
    return poses, api.PoseStackBuilder.from_poses(poses, device=device)


def test_pdb_info_split(irregular_poses):
    poses, batch = irregular_poses
    for i, original in enumerate(poses):
        split = batch.pdb_info.split(i)
        for name, length in (
            ("residue_labels", "max_n_blocks"),
            ("residue_insertion_codes", "max_n_blocks"),
            ("chain_labels", "max_n_blocks"),
            ("atom_occupancy", "max_n_pose_atoms"),
            ("atom_b_factor", "max_n_pose_atoms"),
        ):
            field = getattr(split, name)
            assert field.shape == (1, getattr(batch, length))
            np.testing.assert_equal(
                getattr(original.pdb_info, name), field[:, : getattr(original, length)]
            )


def test_round_trip_irregular_pose_stack_and_split(irregular_poses, backend):
    poses, batch = irregular_poses
    for i, original in enumerate(poses):
        split = batch.split(i)
        assert split.n_poses == 1
        for name in (
            "max_n_blocks",
            "max_n_atoms",
            "max_n_block_atoms",
            "max_n_pose_atoms",
        ):
            assert getattr(split, name) == getattr(batch, name)
        with backend.double_precision():
            for name in (
                "coords",
                "block_coord_offset",
                "block_coord_offset64",
                "inter_residue_connections",
                "inter_residue_connections64",
                "block_type_ind",
                "block_type_ind64",
                "chain_id",
                "chain_id64",
            ):
                want = getattr(original, name)
                got = getattr(split, name)[:, : want.shape[1]]
                assert got.device == want.device
                np.testing.assert_array_equal(
                    to_numpy(got), to_numpy(want), strict=True, err_msg=name
                )
        n = original.max_n_blocks
        np.testing.assert_array_equal(
            to_numpy(split.inter_block_bondsep.to_dense())[:, :n, :n],
            to_numpy(original.inter_block_bondsep.to_dense()),
            strict=True,
        )


def test_pose_constructor_preserves_supplied_index_views(api, backend, ragged):
    with backend.double_precision():
        pose = api.PoseStack(
            ragged.packed_block_types,
            ragged.coords,
            ragged.block_coord_offset,
            ragged.block_coord_offset64,
            ragged.inter_residue_connections,
            ragged.inter_residue_connections64,
            ragged.inter_block_bondsep,
            ragged.block_type_ind,
            ragged.block_type_ind64,
            ragged.chain_id,
            ragged.chain_id64,
            ragged.pdb_info,
            ragged.constraint_set,
        )
        for field in (
            "block_coord_offset",
            "inter_residue_connections",
            "block_type_ind",
            "chain_id",
        ):
            assert getattr(pose, field) is getattr(ragged, field)
            assert getattr(pose, field + "64") is getattr(ragged, field + "64")
        new_ids = pose.replace(chain_id=pose.chain_id + 1)
        np.testing.assert_array_equal(
            to_numpy(new_ids.chain_id64), to_numpy(ragged.chain_id64) + 1
        )


@pytest.mark.jax_only
def test_wide_index_views_preserve_precision_across_contexts(backend, ragged):
    pose = ragged.replace()
    with backend.module.enable_x64(False):
        views = {
            name: getattr(pose, name)
            for name in (
                "block_type_ind64",
                "block_coord_offset64",
                "inter_residue_connections64",
                "chain_id64",
            )
        }
        assert not backend.module.config.x64_enabled
    with backend.double_precision():
        fresh = pose.replace()
        for name, view in views.items():
            assert view.dtype == np.int64
            backend.assert_close(view, getattr(fresh, name))
            assert view is getattr(pose, name)


def test_packed_types_preserve_explicit_residue_metadata(api, backend, pbt):
    fields = [
        p.name
        for p in signature(api.PackedBlockTypes).parameters.values()
        if p.kind is Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert fields[:4] == [
        "chem_db",
        "restype_set",
        "active_block_types",
        "restype_index",
    ]
    source = list(pbt.active_block_types)
    copied = api.PackedBlockTypes(
        pbt.chem_db,
        pbt.restype_set,
        source,
        *(getattr(pbt, name) for name in fields[3:]),
    )
    source.clear()
    if backend.framework == "jax":
        copied = backend.module.tree.map(lambda x: x, copied)
    assert copied.n_types == pbt.n_types
    assert copied.restype_set is pbt.restype_set
    assert copied.restype_index is pbt.restype_index
    assert copied.n_atoms is pbt.n_atoms
    on_cpu = copied.to("cpu")
    assert on_cpu.restype_index is pbt.restype_index
    assert on_cpu.restype_set is pbt.restype_set
    assert on_cpu.to("cpu") is on_cpu


def test_packed_types_keep_the_original_order(api, default_restype_set, device):
    types = default_restype_set
    first, second, other = types.residue_types[:3]
    source = [first, second]
    packed = api.PackedBlockTypes.from_restype_list(
        types.chem_db, types, source, device=device
    )
    source[:] = [second, first, other]
    assert packed.n_types == packed.n_atoms.shape[0] == 2
    assert packed.active_block_types[0] is first
    assert packed.restype_index.tolist() == [first.name, second.name]
    np.testing.assert_array_equal(packed.inds_for_restypes(source), [1, 0, -1])


def test_packed_types_reject_ambiguous_lookup(api, default_restype_set, device):
    from pandas.errors import InvalidIndexError

    types = default_restype_set
    first = types.residue_types[0]
    packed = api.PackedBlockTypes.from_restype_list(
        types.chem_db, types, [first, first], device=device
    )
    with pytest.raises(InvalidIndexError):
        packed.inds_for_restypes([first])


def test_determine_real_atoms(pbt):
    counts = np.array([bt.n_atoms for bt in pbt.active_block_types])
    expected = np.arange(pbt.max_n_atoms) < counts[:, None]
    np.testing.assert_array_equal(to_numpy(pbt.atom_is_real), expected, strict=True)


def test_packed_residue_type_atoms_downstream_of_conn(pbt, device):
    types = pbt.active_block_types
    assert pbt.atom_downstream_of_conn.device == device
    actual = to_numpy(pbt.atom_downstream_of_conn)
    assert actual.shape == (
        pbt.n_types,
        max(len(bt.connections) for bt in types),
        pbt.max_n_atoms,
    )
    for row, bt in zip(actual, types, strict=True):
        np.testing.assert_array_equal(
            row[: len(bt.connections), : bt.n_atoms], bt.atom_downstream_of_conn
        )


def test_packed_block_types_ordered_torsions(pbt, device):
    assert pbt.n_torsions.device == device
    assert pbt.torsion_uaids.device == device
    torsions = to_numpy(pbt.torsion_uaids)
    real = to_numpy(pbt.torsion_is_real)
    for i, bt in enumerate(pbt.active_block_types):
        n = len(bt.ordered_torsions)
        np.testing.assert_array_equal(torsions[i, :n], bt.ordered_torsions)
        np.testing.assert_array_equal(torsions[i, n:], -1)
        np.testing.assert_array_equal(real[i], np.arange(torsions.shape[1]) < n)


def test_packed_block_types_device(
    api, fresh_default_restype_set, default_database, device
):
    types = fresh_default_restype_set
    pbt = api.PackedBlockTypes.from_restype_list(
        default_database.chemical,
        types,
        types.residue_types,
        device=get_runtime().device_kind(device),
    )
    for name in (
        "atom_is_real",
        "atom_is_hydrogen",
        "atom_downstream_of_conn",
        "atom_paths_from_conn",
        "n_torsions",
        "torsion_is_real",
        "torsion_uaids",
        "n_bonds",
        "bond_is_real",
        "bond_indices",
        "n_conn",
        "conn_is_real",
        "conn_atom",
        "down_conn_inds",
        "up_conn_inds",
    ):
        assert getattr(pbt, name).device == device, name
    assert pbt.device == device


def test_residue_types_beyond_the_kernel_connection_capacity_are_refused(
    api, default_database, fresh_default_restype_set, device, monkeypatch
):
    types = fresh_default_restype_set
    monkeypatch.setattr(packed_block_types, "MAX_N_CONN", 1)
    with pytest.raises(ValueError, match="exceed the 1 connections"):
        api.PackedBlockTypes.from_restype_list(
            default_database.chemical, types, types.residue_types, device=device
        )


def test_repeat_pose_stack_matches_builder(ragged, api, backend):
    single = ragged.split(0)
    repeated = api.pose.repeat_pose_stack(single, 3)
    expected = api.PoseStackBuilder.from_poses([single] * 3, device=single.device)
    assert repeated.n_poses == 3
    for name in (
        "coords",
        "block_type_ind64",
        "block_coord_offset64",
        "inter_residue_connections64",
        "chain_id64",
    ):
        backend.assert_close(getattr(repeated, name), getattr(expected, name))
    backend.assert_close(
        repeated.inter_block_bondsep.to_dense(), expected.inter_block_bondsep.to_dense()
    )
    np.testing.assert_array_equal(
        repeated.pdb_info.residue_labels, expected.pdb_info.residue_labels
    )


def test_select_blocks_keeps_selected_atoms_and_clears_dropped_links(
    ragged,
    api,
    backend,
):
    single = ragged.split(0)
    blocks = [3, 4, 9]
    selected = api.pose.select_blocks(single, blocks)
    assert selected.max_n_blocks == 3

    for new, old in enumerate(blocks):
        n_atoms = single.block_type(0, old).n_atoms
        old_start = int(single.block_coord_offset64[0, old])
        new_start = int(selected.block_coord_offset64[0, new])
        backend.assert_close(
            selected.coords[0, new_start : new_start + n_atoms],
            single.coords[0, old_start : old_start + n_atoms],
        )

    partners = to_numpy(selected.inter_residue_connections64)[0, :, :, 0]
    # blocks 3 and 4 stay bonded to each other; the link 4-5 and 9's links go away
    assert set(partners.flatten().tolist()) <= {-1, 0, 1}
    assert (partners[0] == 1).any() and (partners[1] == 0).any()
    assert (partners[2] == -1).all()

    np.testing.assert_array_equal(
        selected.pdb_info.residue_labels[0], single.pdb_info.residue_labels[0, blocks]
    )
    backend.assert_close(
        selected.inter_block_bondsep.to_dense(),
        single.inter_block_bondsep.to_dense()[:, blocks][:, :, blocks],
    )


def test_select_then_replace_poses_round_trips(ragged, api, backend):
    stack = api.pose.repeat_pose_stack(ragged.split(0), 4)
    offsets = backend.array(np.arange(4, dtype=np.float32))
    stack = stack.replace(coords=stack.coords + offsets[:, None, None])
    poses = backend.array([3, 1], np.int32)
    subset = api.pose.select_poses(stack, poses)
    assert subset.n_poses == 2
    backend.assert_close(subset.coords, stack.coords[poses])

    edited = subset.coords + 10.0
    merged = api.pose.replace_poses(stack, poses, subset.replace(coords=edited))
    backend.assert_close(merged.coords[poses], edited)
    unchanged = backend.array([0, 2], np.int32)
    backend.assert_close(merged.coords[unchanged], stack.coords[unchanged])
    for name in ("block_type_ind64", "inter_residue_connections64", "chain_id64"):
        backend.assert_close(getattr(merged, name), getattr(stack, name))
    backend.assert_close(
        merged.inter_block_bondsep.to_dense(), stack.inter_block_bondsep.to_dense()
    )
    np.testing.assert_array_equal(
        merged.pdb_info.atom_b_factor, stack.pdb_info.atom_b_factor
    )
