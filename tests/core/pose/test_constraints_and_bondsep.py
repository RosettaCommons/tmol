"""Regression tests for ConstraintSet and InterBlockBondsep invariants."""

from __future__ import annotations

import tracemalloc
from types import SimpleNamespace

import attr
import numpy as np
import pytest

from tmol_core.chemical.constants import MAX_SIG_BOND_SEPARATION as CAP
from tmol_core.io.pdb_writing import structured_atom_records
import tmol_core.pose.bond_separation as bs_mod
from tmol_core.pose.bond_separation import (
    InterBlockBondsep,
    _linear_chain_bondsep,
    bondseparation_from_graph,
)
from tmol_core.pose.concatenation import concatenate_pdb_info
from tmol_core.pose.constraints import (
    ConstraintSet,
    ConstraintTopology,
    prepare_geometric_constraint_groups,
)
from tmol_core.scoring.constraints import harmonic


def _reference_bondseparation_from_graph(counts, intra_separation, connections):
    """Force the general _shortest_shells path by bypassing _linear_chain_bondsep."""
    orig = bs_mod._linear_chain_bondsep
    bs_mod._linear_chain_bondsep = lambda *a, **kw: None
    try:
        return bs_mod.bondseparation_from_graph(counts, intra_separation, connections)
    finally:
        bs_mod._linear_chain_bondsep = orig


def _assert_matches_reference(counts, intra, conns):
    got = bondseparation_from_graph(counts, intra, conns)
    ref = _reference_bondseparation_from_graph(counts, intra, conns)
    np.testing.assert_array_equal(got.near_blocks, ref.near_blocks, strict=True)
    np.testing.assert_array_equal(got.bondsep, ref.bondsep, strict=True)
    return got


def test_constraint_topology_take_poses_empty_and_selection():
    """ConstraintTopology.take_poses renumbers poses and returns matching row indices."""
    topo = ConstraintTopology.empty(3)
    atoms = np.array([[[0, 0, 1], [0, 1, 1]], [[2, 0, 1], [2, 1, 1]]], dtype=np.int32)
    topo, repeats = topo.add(atoms, 0, replace_empty=True)
    assert repeats == 1

    empty_sel, empty_rows = topo.take_poses(np.array([1, 1], dtype=np.int64))
    assert empty_sel.n_poses == 2 and empty_rows.size == 0

    reordered, rows = topo.take_poses(np.array([2, 0], dtype=np.int64))
    assert reordered.n_poses == 2
    np.testing.assert_array_equal(rows, np.array([1, 0], dtype=np.int64))
    np.testing.assert_array_equal(reordered.constraint_atoms[:, 0, 0], np.array([0, 1]))

    # Sparse topology with huge n_poses must not allocate O(n_poses) arrays.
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
    assert sub.n_poses == 2 and peak < 1_000_000
    np.testing.assert_array_equal(sub_rows, np.array([0], dtype=np.int64))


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
    assert (
        empty_pose.constraint_params.shape == (0, 2)
        and empty_pose.constraint_params.requires_grad
    )
    empty_pose.constraint_params.sum().backward()
    assert grad_params.grad is not None

    empty_two = ConstraintSet.create_empty(2, device=dev)
    cs_f64 = attr.evolve(
        cs_grad, constraint_params=cs_grad.constraint_params.to(torch.float64)
    )
    # Empty or unconstrained slices (including trainable / float64) yield detached float32 (0, 0).
    for src, idx in (
        (empty_two, [0, 1]),
        (cs_grad, [1, 1]),
        (cs_f64, [1, 1]),
    ):
        sliced = src._take_poses(np.array(idx, dtype=np.int64))
        assert sliced.constraint_params.shape == (0, 0)
        assert sliced.constraint_params.dtype == torch.float32
        assert not sliced.constraint_params.requires_grad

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
    cs = ConstraintSet.create_empty(2, device=dev).add_constraints(
        harmonic,
        jnp.asarray([[[0, 0, 1], [0, 1, 1]]], dtype=jnp.int32),
        jnp.asarray([[3.5, 1.0]], dtype=jnp.float32),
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

        __ge__ = __add__ = where = lambda self, *_: self  # noqa: E731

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
    """concatenate_pdb_info preserves all-None block fields, fills mixed defaults, validates widths, and exports PDB."""
    _NONE_FIELDS = (
        "residue_labels",
        "residue_insertion_codes",
        "chain_labels",
        "atom_occupancy",
        "atom_b_factor",
        "metal_origins",
        "residue_annotations",
    )

    def _make_pose(
        n_poses,
        n_blocks,
        n_atoms,
        *,
        pdb_info_none=False,
        bti=None,
        chain_id=None,
        **pdb_fields,
    ):
        pdb_info = (
            None
            if pdb_info_none
            else SimpleNamespace(**({k: None for k in _NONE_FIELDS} | pdb_fields))
        )
        return SimpleNamespace(
            n_poses=n_poses,
            max_n_blocks=n_blocks,
            block_type_ind=bti,
            chain_id=chain_id,
            coords=np.zeros((n_poses, n_atoms, 3), dtype=np.float32),
            pdb_info=pdb_info,
        )

    all_none = concatenate_pdb_info(
        [_make_pose(2, 3, 6, pdb_info_none=True), _make_pose(1, 4, 8)],
        n_poses=3,
        ps_offsets=[0, 2],
        max_n_blocks=4,
    )
    for k in (
        "residue_labels",
        "chain_labels",
        "residue_insertion_codes",
        "metal_origins",
        "residue_annotations",
    ):
        assert all_none[k] is None
    np.testing.assert_array_equal(
        all_none["atom_occupancy"], np.ones((3, 8), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        all_none["atom_b_factor"], np.zeros((3, 8), dtype=np.float32)
    )

    mixed = concatenate_pdb_info(
        [
            _make_pose(
                1,
                3,
                3,
                bti=np.array([[0, 0, -1]], dtype=np.int32),
                chain_id=np.array([[0, 1, -1]], dtype=np.int32),
                atom_occupancy=np.array([[0.5, 0.75]], dtype=np.float32),
            ),
            _make_pose(
                1,
                3,
                5,
                bti=np.array([[0, 0, 0]], dtype=np.int32),
                chain_id=np.array([[0, 0, 1]], dtype=np.int32),
                residue_labels=np.array([[10, 11, 20]], dtype=int),
                chain_labels=np.array([["X", "X", "Y"]], dtype=object),
                atom_b_factor=np.full((1, 5), 12.5, dtype=np.float32),
            ),
        ],
        n_poses=2,
        ps_offsets=[0, 1],
        max_n_blocks=3,
    )
    assert mixed["residue_labels"].tolist() == [[1, 1, 0], [10, 11, 20]]
    assert mixed["chain_labels"].tolist() == [["A", "B", ""], ["X", "X", "Y"]]
    np.testing.assert_array_equal(
        mixed["atom_occupancy"],
        np.array([[0.5, 0.75, 1.0, 1.0, 1.0], [1.0] * 5], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        mixed["atom_b_factor"],
        np.array([[0.0] * 5, [12.5] * 5], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="width"):
        concatenate_pdb_info(
            [_make_pose(1, 2, 3, atom_occupancy=np.ones((1, 4), dtype=np.float32))],
            n_poses=1,
            ps_offsets=[0],
            max_n_blocks=2,
        )

    torch = pytest.importorskip("torch")
    from tmol import PoseStackBuilder
    from tmol.io import pose_stack_from_canonical_aa_atom37

    b_size, length = 32, 4
    res_types = torch.ones((b_size, length), dtype=torch.int64)
    chain_iid = torch.zeros((b_size, length), dtype=torch.int64)
    coords = torch.full((b_size, length, 37, 3), float("nan"), dtype=torch.float32)
    bb_offsets = (
        (0, (0.0, 0.0, 0.0)),
        (1, (1.46, 0.0, 0.0)),
        (2, (2.0, 1.4, 0.0)),
        (4, (2.0, 2.4, 0.0)),
        (3, (1.9, -0.7, 1.2)),
    )
    for i in range(length):
        x = i * 3.8
        for slot, (dx, dy, dz) in bb_offsets:
            coords[:, i, slot] = torch.tensor([x + dx, dy, dz])
    pose_stack = pose_stack_from_canonical_aa_atom37(
        coords, res_types, chain_iid, optimize_hydrogens=True
    )
    assert pose_stack.n_poses == b_size and pose_stack.pdb_info.residue_labels is None

    ps_labeled = pose_stack_from_canonical_aa_atom37(
        coords[:1], res_types[:1], chain_iid[:1], optimize_hydrogens=False
    )
    ps_labeled.pdb_info.chain_labels = np.full((1, length), "Z", dtype=object)
    ps_labeled.pdb_info.residue_labels = np.arange(10, 10 + length, dtype=int)[None, :]
    ps_mixed = PoseStackBuilder.from_poses([pose_stack.select_poses([0]), ps_labeled])
    assert ps_mixed.pdb_info.chain_labels[0].tolist() == ["A"] * length
    assert ps_mixed.pdb_info.residue_labels[0].tolist() == list(range(1, length + 1))
    records = structured_atom_records(
        ps_mixed.packed_block_types.active_block_types,
        ps_mixed.packed_block_types.n_atoms.cpu().numpy(),
        ps_mixed.packed_block_types.max_n_atoms,
        ps_mixed.chain_id.cpu().numpy(),
        ps_mixed.block_type_ind.cpu().numpy(),
        ps_mixed.coords.cpu().numpy(),
        ps_mixed.block_coord_offset.cpu().numpy(),
        ps_mixed.pdb_info.residue_labels,
        ps_mixed.pdb_info.residue_insertion_codes,
        ps_mixed.pdb_info.chain_labels,
        ps_mixed.pdb_info.atom_occupancy,
        ps_mixed.pdb_info.atom_b_factor,
    )
    assert records.size > 0
    assert set(records[records["modeli"] == 0]["chain"]) == {"A"}
    assert set(records[records["modeli"] == 1]["chain"]) == {"Z"}
    assert set(records[records["modeli"] == 0]["resi"]) == set(range(1, length + 1))
    assert set(records[records["modeli"] == 1]["resi"]) == set(range(10, 10 + length))


def test_prepare_geometric_constraint_groups_rotamer_validation():
    """Rotamer constraint validation accepts matching atom names, rejects mismatches, and bounds-checks candidates."""

    def _bt(name, names):
        return SimpleNamespace(
            name=name,
            n_atoms=len(names),
            atoms=tuple(SimpleNamespace(name=n) for n in names),
        )

    def _pose(bts):
        return SimpleNamespace(
            coords=np.zeros((1, 6, 3), dtype=np.float32),
            max_n_blocks=2,
            block_type_ind=np.array([[0, 0]], dtype=np.int32),
            block_coord_offset=np.array([[0, 3]], dtype=np.int32),
            packed_block_types=SimpleNamespace(
                n_atoms=np.array([b.n_atoms for b in bts], dtype=np.int32),
                active_block_types=bts,
            ),
        )

    def _rots(bti, offsets, counts):
        return SimpleNamespace(
            block_type_ind_for_rot=np.array(bti, dtype=np.int32),
            rot_offset_for_block=np.array([offsets], dtype=np.int32),
            n_rots_for_block=np.array([counts], dtype=np.int32),
        )

    blocks = (
        _bt("A", ("N", "CA", "C")),
        _bt("B", ("N", "CA", "C", "CB")),
        _bt("BAD", ("N", "X", "C")),
    )
    pose = _pose(blocks)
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
    groups, flat_atoms, pose_ind = prepare_geometric_constraint_groups(
        pose, constraints, rotamers=_rots([0, 0, 1, 1, 0, 1], [0, 4], [4, 2])
    )
    assert len(groups) == 1
    np.testing.assert_array_equal(
        flat_atoms, np.array([[1, 4, -1, -1]], dtype=np.int32)
    )
    np.testing.assert_array_equal(pose_ind, np.array([0], dtype=np.int32))

    with pytest.raises(NotImplementedError, match="A -> BAD"):
        prepare_geometric_constraint_groups(
            pose, constraints, rotamers=_rots([0, 2, 0], [0, 2], [2, 1])
        )

    two_bt_pose = _pose(blocks[:2])
    for bad_cand in (2, -1):
        with pytest.raises(IndexError):
            prepare_geometric_constraint_groups(
                two_bt_pose,
                constraints,
                rotamers=_rots([0, bad_cand, 0], [0, 2], [2, 1]),
            )


def _make_bondsep_topology(case):
    P, B, C = 3, 12, 3
    counts = np.full((P, B), 2, dtype=np.int32)
    counts[:, [0, -1]] = 1
    intra = np.full((P, B, C, C), CAP, dtype=np.int32)
    for p in range(P):
        for b in range(B):
            n_c = counts[p, b]
            intra[p, b, :n_c, :n_c] = 2 + (p % 2)
            intra[p, b, np.arange(n_c), np.arange(n_c)] = 0
    conns = np.full((P, B, C, 2), -1, dtype=np.int32)

    def link(b1, c1, b2, c2):
        conns[:, b1, c1] = (b2, c2)
        conns[:, b2, c2] = (b1, c1)

    def link_linear(blocks):
        for b in blocks:
            link(b, 0 if b == blocks[0] else 1, b + 1, 0)

    if case == "linear_protein":
        link_linear(range(B - 1))
        return counts, intra, conns, True
    if case == "multichain_padded_and_ligands":
        counts[:, [4, 5, 8, 9]] = 1
        counts[:, 10:] = 0
        intra[:] = CAP
        for b in range(B):
            n_c = counts[0, b]
            intra[:, b, :n_c, :n_c] = 2
            intra[:, b, np.arange(n_c), np.arange(n_c)] = 0
        link_linear((0, 1, 2, 3))
        link_linear((5, 6, 7))
        return counts, intra, conns, True
    if case == "zero_intra_max_hop5":
        counts[:, :] = 3
        intra[:, :, :3, :3] = [[0, 0, 2], [0, 0, 1], [2, 1, 0]]
        for b in range(B - 1):
            link(b, 1, b + 1, 0)
        return counts, intra, conns, True
    if case == "disulfide_nonlocal":
        counts[:, [2, 8]] = 3
        intra[:, [2, 8], :3, :3] = [[0, 2, 4], [2, 0, 4], [4, 4, 0]]
        link_linear(range(B - 1))
        link(2, 2, 8, 2)
        return counts, intra, conns, False
    if case == "adjacent_double_bond":
        counts[:, 3:5] = 3
        intra[:, 3:5, :3, :3] = [[0, 2, 1], [2, 0, 1], [1, 1, 0]]
        link_linear(range(B - 1))
        link(3, 2, 4, 2)
        return counts, intra, conns, False
    if case == "cyclic_peptide":
        counts[:, :] = 2
        intra[:, :, :2, :2] = [[0, 2], [2, 0]]
        for b in range(B):
            link(b, 1, (b + 1) % B, 0)
        return counts, intra, conns, False
    counts[:, [1, 5, 9, 11]] = 3
    intra[:, [1, 5, 9, 11], :3, :3] = [[0, 2, 3], [2, 0, 3], [3, 3, 0]]
    link_linear(range(B - 2))
    for blk, slot in ((1, 0), (5, 1), (9, 2)):
        link(blk, 2, 11, slot)
    return counts, intra, conns, False


@pytest.mark.parametrize(
    "case",
    [
        "linear_protein",
        "multichain_padded_and_ligands",
        "zero_intra_max_hop5",
        "disulfide_nonlocal",
        "adjacent_double_bond",
        "cyclic_peptide",
        "metal_conjugate",
    ],
)
def test_bondseparation_linear_fast_path_matches_shortest_shells(case):
    """Linear fast path and fallback match _shortest_shells across topologies."""
    counts, intra, conns, expect_fast = _make_bondsep_topology(case)
    assert (_linear_chain_bondsep(counts, intra, conns) is not None) == expect_fast
    _assert_matches_reference(counts, intra, conns)


@pytest.mark.parametrize(
    "dtype, val, check_cap",
    [
        (np.float64, np.nan, True),
        (np.float64, np.inf, True),
        (np.float64, -np.inf, True),
        (np.int64, 2**32, False),
        (np.int64, 2**31, False),
        (np.uint64, 2**32, False),
        (np.float64, float(2**31), False),
        (np.float64, 1e12, False),
        (np.float32, np.float32(2**31), False),
    ],
)
def test_bondseparation_nonfinite_and_oob_intrablock_fall_back(dtype, val, check_cap):
    """Non-finite and out-of-int32-range intra_separation bypass fast path cleanly."""
    counts = np.array([[2, 2]], dtype=np.int32)
    intra = np.array([[[[0, val], [val, 0]], [[0, val], [val, 0]]]], dtype=dtype)
    conns = np.array([[[[-1, -1], [1, 0]], [[0, 1], [-1, -1]]]], dtype=np.int32)
    assert _linear_chain_bondsep(counts, intra, conns) is None
    got = _assert_matches_reference(counts, intra, conns)
    if check_cap:
        self_slot = int(np.flatnonzero(got.near_blocks[0, 0, :, 0] == 0)[0])
        assert int(got.bondsep[0, 0, self_slot, 0, 1]) == CAP
        assert int(got.bondsep[0, 0, self_slot, 1, 0]) == CAP


def test_bondseparation_malformed_intra_shape_raises_value_error():
    bad_intra = np.zeros((1, 1, 1, 1), dtype=np.int32)
    bad_conns = np.full((1, 1, 2, 2), -1, dtype=np.int32)
    assert (
        _linear_chain_bondsep(np.array([[2]], dtype=np.int32), bad_intra, bad_conns)
        is None
    )
    with pytest.raises(ValueError):
        bondseparation_from_graph(np.array([[2]], dtype=np.int32), bad_intra, bad_conns)


def test_bondseparation_uint64_connections_and_empty_fast_path_guards():
    u64_conns = np.array([[[[1, 0]], [[0, 0]]]], dtype=np.uint64)
    c1 = np.array([[1, 1]], dtype=np.int32)
    i1 = np.zeros((1, 2, 1, 1), dtype=np.int32)
    assert _linear_chain_bondsep(c1, i1, u64_conns) is None
    with pytest.raises(IndexError):
        bondseparation_from_graph(c1, i1, u64_conns)

    for shape in ((0, 2), (2, 0)):
        assert (
            _linear_chain_bondsep(
                np.zeros(shape, dtype=np.int32),
                np.zeros((*shape, 2, 2), dtype=np.int32),
                np.full((*shape, 2, 2), -1, dtype=np.int32),
            )
            is None
        )


def test_bondseparation_timedelta_and_ndarray_subclass_guards():
    counts = np.array([[2, 2]], dtype=np.int32)
    intra = np.array([[[[0, 2], [2, 0]], [[0, 2], [2, 0]]]], dtype=np.int32)
    conns = np.array([[[[-1, -1], [1, 0]], [[0, 1], [-1, -1]]]], dtype=np.int32)
    for c_in, i_in in (
        (counts, intra.astype("timedelta64[D]")),
        (counts.astype("timedelta64[D]"), intra),
        (counts, np.ma.array(intra, mask=False)),
    ):
        assert _linear_chain_bondsep(c_in, i_in, conns) is None
        _assert_matches_reference(c_in, i_in, conns)
