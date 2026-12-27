"""Regression tests for ConstraintSet and InterBlockBondsep invariants."""

from __future__ import annotations

import attr
import numpy as np
import pytest

from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.pose.constraints import ConstraintSet, ConstraintTopology
from tmol_core.scoring.constraints import harmonic


def test_constraint_topology_take_poses_empty_and_selection():
    """ConstraintTopology.take_poses renumbers poses and returns matching row indices."""
    topo = ConstraintTopology.empty(3)
    atoms = np.array([[[0, 0, 1], [0, 1, 1]], [[2, 0, 1], [2, 1, 1]]], dtype=np.int32)
    topo, repeats = topo.add(atoms, 0, replace_empty=True)
    assert repeats == 1

    empty_sel, empty_rows = topo.take_poses(np.array([1, 1], dtype=np.int64))
    assert empty_sel.n_poses == 2
    assert empty_rows.size == 0

    reordered, rows = topo.take_poses(np.array([2, 0], dtype=np.int64))
    assert reordered.n_poses == 2
    np.testing.assert_array_equal(rows, np.array([1, 0], dtype=np.int64))
    np.testing.assert_array_equal(reordered.constraint_atoms[:, 0, 0], np.array([0, 1]))

    # Sparse topology with huge n_poses must not allocate O(n_poses) arrays.
    import tracemalloc

    huge = ConstraintTopology(
        n_poses=100_000_000,
        constraint_function_inds=np.array([0], dtype=np.int32),
        constraint_atoms=np.array(
            [[[42, 0, 0], [42, 0, 1], [-1, -1, -1], [-1, -1, -1]]], dtype=np.int32
        ),
        constraint_unique_blocks=np.array([[42, 0, 0]], dtype=np.int32),
        constraint_num_unique_blocks=np.array([1], dtype=np.int32),
    )
    tracemalloc.start()
    sub, sub_rows = huge.take_poses([42, 99_999_999])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert sub.n_poses == 2
    np.testing.assert_array_equal(sub_rows, np.array([0], dtype=np.int64))
    assert peak < 1_000_000


def test_constraint_set_torch_clones_autograd_and_device_checks():
    """Torch ConstraintSet isolates caller params, keeps empty-split autograd, and checks child devices."""
    torch = pytest.importorskip("torch")
    dev = torch.device("cpu")
    atoms = torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=dev)

    caller_params = torch.tensor([[3.5, 1.0]], dtype=torch.float32, device=dev)
    cs = ConstraintSet.create_empty(2, device=dev).add_constraints(
        harmonic, atoms, caller_params
    )
    caller_params[0, 0] = 999.0
    assert float(cs.constraint_params[0, 0]) == 3.5

    grad_params = torch.tensor(
        [[3.5, 1.0]], dtype=torch.float32, device=dev, requires_grad=True
    )
    cs_grad = ConstraintSet.create_empty(2, device=dev).add_constraints(
        harmonic, atoms, grad_params
    )
    empty_pose = cs_grad.split(1)
    assert empty_pose.constraint_params.shape == (0, 2)
    assert empty_pose.constraint_params.requires_grad
    empty_pose.constraint_params.sum().backward()
    assert grad_params.grad is not None

    empty_two = ConstraintSet.create_empty(2, device=dev)
    sliced = empty_two._take_poses(np.array([0, 1], dtype=np.int64))
    assert sliced.constraint_params.shape == (0, 0)
    assert sliced.constraint_params.dtype == torch.float32
    assert not sliced.constraint_params.requires_grad

    # Unconstrained slice from trainable / float64 params still yields detached float32 (0, 0).
    unconstrained = cs_grad._take_poses(np.array([1, 1], dtype=np.int64))
    assert unconstrained.constraint_params.shape == (0, 0)
    assert unconstrained.constraint_params.dtype == torch.float32
    assert not unconstrained.constraint_params.requires_grad

    cs_f64 = attr.evolve(
        cs_grad, constraint_params=cs_grad.constraint_params.to(torch.float64)
    )
    unconstrained_f64 = cs_f64._take_poses(np.array([1, 1], dtype=np.int64))
    assert unconstrained_f64.constraint_params.shape == (0, 0)
    assert unconstrained_f64.constraint_params.dtype == torch.float32
    assert not unconstrained_f64.constraint_params.requires_grad

    mixed_cs = attr.evolve(
        empty_two,
        constraint_params=torch.empty((0, 1), dtype=torch.float32, device="meta"),
    )
    with pytest.raises(NotImplementedError):
        mixed_cs.to(dev)


def test_constraint_set_jax_empty_slice_is_float32():
    """JAX unconstrained multi-pose slice yields (0, 0) float32 even from float64 params."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    dev = jax.devices("cpu")[0]
    atoms = jnp.asarray([[[0, 0, 1], [0, 1, 1]]], dtype=jnp.int32)
    params = jnp.asarray([[3.5, 1.0]], dtype=jnp.float32)
    cs = ConstraintSet.create_empty(2, device=dev).add_constraints(
        harmonic, atoms, params
    )
    if jax.config.jax_enable_x64:
        cs = attr.evolve(cs, constraint_params=cs.constraint_params.astype(jnp.float64))
    unconstrained = cs._take_poses(np.array([1, 1], dtype=np.int64))
    assert unconstrained.constraint_params.shape == (0, 0)
    assert unconstrained.constraint_params.dtype == jnp.float32


def test_inter_block_bondsep_negative_indices_and_device_checks():
    """InterBlockBondsep.take_poses handles negative/cross-device indices and .to checks child devices."""
    torch = pytest.importorskip("torch")
    ibb = InterBlockBondsep(
        near_blocks=torch.arange(12, dtype=torch.int32).reshape(3, 2, 1, 2),
        bondsep=torch.arange(6, dtype=torch.int8).reshape(3, 2, 1, 1, 1),
    )
    taken = ibb.take_poses(torch.tensor([-1, 0], dtype=torch.int64))
    assert torch.equal(taken.near_blocks[0], ibb.near_blocks[2])
    assert torch.equal(taken.near_blocks[1], ibb.near_blocks[0])
    assert torch.equal(taken.bondsep[0], ibb.bondsep[2])

    with pytest.raises(IndexError):
        ibb.take_poses(torch.tensor([-4], dtype=torch.int64))

    # Cross-device indexing: CPU tensor indices on a non-CPU (meta / CUDA) InterBlockBondsep.
    meta_ibb = InterBlockBondsep(
        near_blocks=torch.empty((3, 2, 1, 2), dtype=torch.int32, device="meta"),
        bondsep=torch.empty((3, 2, 1, 1, 1), dtype=torch.int8, device="meta"),
    )
    meta_taken = meta_ibb.take_poses(torch.tensor([-1, 0], dtype=torch.int64))
    assert meta_taken.near_blocks.device.type == "meta"
    assert meta_taken.near_blocks.shape == (2, 2, 1, 2)
    assert meta_taken.bondsep.shape == (2, 2, 1, 1, 1)

    # Non-CPU indices targeting CPU data must not be transferred to CPU.
    class _NonCpuIndex:
        ndim = 1
        dtype = torch.int64
        device = torch.device("cuda", 0)

        def to(self, *args, **kwargs):
            raise AssertionError("non-CPU indices must not be moved to CPU")

        def __ge__(self, other):
            return self

        def __add__(self, other):
            return self

        def where(self, cond, other):
            return self

    with pytest.raises(TypeError):
        ibb.take_poses(_NonCpuIndex())

    if torch.cuda.is_available():
        cuda_ibb = ibb.to(torch.device("cuda"))
        cuda_taken = cuda_ibb.take_poses(torch.tensor([-1, 0], dtype=torch.int64))
        assert cuda_taken.near_blocks.is_cuda
        assert torch.equal(cuda_taken.near_blocks.cpu(), taken.near_blocks)
        assert torch.equal(cuda_taken.bondsep.cpu(), taken.bondsep)
        with pytest.raises(RuntimeError):
            ibb.take_poses(torch.tensor([0], dtype=torch.int64, device="cuda"))

    mixed_ibb = InterBlockBondsep(
        near_blocks=torch.zeros((2, 1, 1, 2), dtype=torch.int32, device="meta"),
        bondsep=torch.zeros((2, 1, 1, 1, 1), dtype=torch.int8, device="cpu"),
    )
    with pytest.raises(NotImplementedError):
        mixed_ibb.to(torch.device("cpu"))


def test_concatenate_pdb_info_handles_none_fields_and_atom37_b32():
    """concatenate_pdb_info preserves all-None fields, handles mixed None, and supports B=32 atom37 OptH."""
    from types import SimpleNamespace

    from tmol_core.pose.concatenation import concatenate_pdb_info

    def _make_pose(n_poses, n_blocks, n_atoms, **pdb_fields):
        defaults = {
            "residue_labels": None,
            "residue_insertion_codes": None,
            "chain_labels": None,
            "atom_occupancy": None,
            "atom_b_factor": None,
            "metal_origins": None,
            "residue_annotations": None,
        }
        defaults.update(pdb_fields)
        return SimpleNamespace(
            n_poses=n_poses,
            coords=np.zeros((n_poses, n_atoms, 3), dtype=np.float32),
            pdb_info=SimpleNamespace(**defaults),
        )

    all_none = concatenate_pdb_info(
        [_make_pose(2, 3, 6), _make_pose(1, 4, 8)],
        n_poses=3,
        ps_offsets=[0, 2],
        max_n_blocks=4,
    )
    assert all(v is None for v in all_none.values())

    mixed = concatenate_pdb_info(
        [
            _make_pose(1, 2, 4),
            _make_pose(
                1,
                3,
                5,
                chain_labels=np.array([["A", "A", "B"]], dtype=object),
                atom_b_factor=np.full((1, 5), 12.5, dtype=np.float32),
            ),
        ],
        n_poses=2,
        ps_offsets=[0, 1],
        max_n_blocks=3,
    )
    assert mixed["residue_labels"] is None
    assert mixed["chain_labels"].tolist() == [["", "", ""], ["A", "A", "B"]]
    np.testing.assert_array_equal(
        mixed["atom_b_factor"],
        np.array([[0.0] * 5, [12.5] * 5], dtype=np.float32),
    )

    torch = pytest.importorskip("torch")
    from tmol.io import pose_stack_from_canonical_aa_atom37

    b_size, length = 32, 4
    res_types = torch.ones((b_size, length), dtype=torch.int64)
    chain_iid = torch.zeros((b_size, length), dtype=torch.int64)
    coords = torch.full((b_size, length, 37, 3), float("nan"), dtype=torch.float32)
    for i in range(length):
        x = i * 3.8
        coords[:, i, 0] = torch.tensor([x, 0.0, 0.0])
        coords[:, i, 1] = torch.tensor([x + 1.46, 0.0, 0.0])
        coords[:, i, 2] = torch.tensor([x + 2.0, 1.4, 0.0])
        coords[:, i, 4] = torch.tensor([x + 2.0, 2.4, 0.0])
        coords[:, i, 3] = torch.tensor([x + 1.9, -0.7, 1.2])
    pose_stack = pose_stack_from_canonical_aa_atom37(
        coords, res_types, chain_iid, optimize_hydrogens=True
    )
    assert pose_stack.n_poses == b_size
    assert pose_stack.pdb_info.residue_labels is None


def test_prepare_geometric_constraint_groups_rotamer_validation():
    """Rotamer constraint validation accepts matching atom names and rejects mismatched names."""
    from types import SimpleNamespace

    from tmol_core.pose.constraints import prepare_geometric_constraint_groups

    def _bt(name, names):
        return SimpleNamespace(
            name=name,
            n_atoms=len(names),
            atoms=tuple(SimpleNamespace(name=n) for n in names),
        )

    blocks = (
        _bt("A", ("N", "CA", "C")),
        _bt("B", ("N", "CA", "C", "CB")),
        _bt("BAD", ("N", "X", "C")),
    )
    pose = SimpleNamespace(
        coords=np.zeros((1, 6, 3), dtype=np.float32),
        max_n_blocks=2,
        block_type_ind=np.array([[0, 0]], dtype=np.int32),
        block_coord_offset=np.array([[0, 3]], dtype=np.int32),
        packed_block_types=SimpleNamespace(
            n_atoms=np.array([3, 4, 3], dtype=np.int32),
            active_block_types=blocks,
        ),
    )
    # Use a native backend array for constraint_params (Torch or JAX).
    try:
        import torch

        params_arr = torch.tensor([[3.8, 1.0]], dtype=torch.float32)
    except ImportError:
        import jax.numpy as jnp

        params_arr = jnp.asarray([[3.8, 1.0]], dtype=jnp.float32)

    constraints = SimpleNamespace(
        n_poses=1,
        constraint_atoms=np.array(
            [[[0, 0, 1], [0, 1, 1], [-1, -1, -1], [-1, -1, -1]]], dtype=np.int32
        ),
        constraint_function_inds=np.array([0], dtype=np.int32),
        constraint_functions=(harmonic,),
        constraint_params=params_arr,
        constraint_num_unique_blocks=np.array([2], dtype=np.int32),
    )
    valid_rots = SimpleNamespace(
        block_type_ind_for_rot=np.array([0, 0, 1, 1, 0, 1], dtype=np.int32),
        rot_offset_for_block=np.array([[0, 4]], dtype=np.int32),
        n_rots_for_block=np.array([[4, 2]], dtype=np.int32),
    )
    groups, flat_atoms, pose_ind = prepare_geometric_constraint_groups(
        pose, constraints, rotamers=valid_rots
    )
    assert len(groups) == 1
    np.testing.assert_array_equal(
        flat_atoms, np.array([[1, 4, -1, -1]], dtype=np.int32)
    )
    np.testing.assert_array_equal(pose_ind, np.array([0], dtype=np.int32))

    bad_rots = SimpleNamespace(
        block_type_ind_for_rot=np.array([0, 2, 0], dtype=np.int32),
        rot_offset_for_block=np.array([[0, 2]], dtype=np.int32),
        n_rots_for_block=np.array([[2, 1]], dtype=np.int32),
    )
    with pytest.raises(NotImplementedError, match="A -> BAD"):
        prepare_geometric_constraint_groups(pose, constraints, rotamers=bad_rots)
