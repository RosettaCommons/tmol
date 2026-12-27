"""Regression tests for PoseStackBuilder.from_poses fast paths and backend parity."""

from __future__ import annotations

import attr
import numpy as np
import pytest

from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.pose.packed_block_types import PackedBlockTypes
from tmol_core.runtime import backend_for_array


def _make_pose_stack(device, pbt: PackedBlockTypes, names: list[str], seed: int):
    pose = PoseStackBuilder.from_block_type_names(pbt, [names], [[len(names)]])
    rng = np.random.default_rng(seed)
    coords = rng.standard_normal(pose.coords.shape).astype(np.float32)
    b = backend_for_array(pbt.n_atoms)
    return attr.evolve(pose, coords=b.from_numpy(coords, device=device))


def _reference_from_poses(poses, pbt: PackedBlockTypes):
    b = backend_for_array(poses[0].coords)
    n_poses = sum(p.n_poses for p in poses)
    max_b = max(p.max_n_blocks for p in poses)
    max_a = max(p.coords.shape[1] for p in poses)
    max_c = pbt.max_n_conn

    coords = np.zeros((n_poses, max_a, 3), dtype=np.float32)
    offsets = np.zeros((n_poses, max_b), dtype=np.int32)
    bti = np.full((n_poses, max_b), -1, dtype=np.int32)
    chains = np.full((n_poses, max_b), -1, dtype=np.int32)
    conns = np.full((n_poses, max_b, max_c, 2), -1, dtype=np.int32)

    bt_name_to_idx = {bt.name: i for i, bt in enumerate(pbt.active_block_types)}
    row = 0
    for p in poses:
        n = p.n_poses
        c_np = b.to_numpy(p.coords)
        coords[row : row + n, : c_np.shape[1], :] = c_np
        o_np = b.to_numpy(p.block_coord_offset)
        offsets[row : row + n, : o_np.shape[1]] = o_np
        ch_np = b.to_numpy(p.chain_id)
        chains[row : row + n, : ch_np.shape[1]] = ch_np
        cn_np = b.to_numpy(p.inter_residue_connections)
        conns[row : row + n, : cn_np.shape[1], : cn_np.shape[2], :] = cn_np
        t_np = b.to_numpy(p.block_type_ind)
        remap = np.array(
            [bt_name_to_idx[bt.name] for bt in p.packed_block_types.active_block_types],
            dtype=np.int32,
        )
        bti[row : row + n, : t_np.shape[1]] = np.where(
            t_np >= 0, remap[np.maximum(t_np, 0)], -1
        )
        row += n
    return coords, offsets, bti, chains, conns


def _backend_cases():
    cases = []
    try:
        import torch

        cases.append(("torch", torch.device("cpu")))
        if torch.cuda.is_available():
            cases.append(("torch", torch.device("cuda")))
    except ImportError:
        pass
    try:
        import jax

        cases.append(("jax", jax.devices()[0]))
    except ImportError:
        pass
    return cases


@pytest.mark.parametrize("backend_name,device", _backend_cases())
@pytest.mark.parametrize(
    "pattern",
    ["single", "homogeneous", "het_alternating", "het_irregular", "mixed_pbt"],
)
def test_from_poses_fast_paths_match_reference(backend_name, device, pattern):
    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    by_name = {rt.name: rt for rt in rts.residue_types}
    all_names = ["ALA:nterm", "GLY", "SER", "VAL:cterm"]
    all_types = [by_name[n] for n in all_names]
    pbt_full = PackedBlockTypes.from_restype_list(
        chem_db, rts, all_types, device=device
    )
    pbt_small = PackedBlockTypes.from_restype_list(
        chem_db,
        rts,
        [by_name[n] for n in ["ALA:nterm", "VAL:cterm"]],
        device=device,
    )

    short_pose = _make_pose_stack(device, pbt_full, ["ALA:nterm", "VAL:cterm"], seed=1)
    long_pose = _make_pose_stack(
        device, pbt_full, ["ALA:nterm", "GLY", "SER", "VAL:cterm"], seed=2
    )
    small_pbt_pose = _make_pose_stack(
        device, pbt_small, ["ALA:nterm", "VAL:cterm"], seed=3
    )

    if pattern == "single":
        poses = [short_pose]
    elif pattern == "homogeneous":
        poses = [short_pose, short_pose, short_pose, short_pose]
    elif pattern == "het_alternating":
        poses = [short_pose, long_pose, short_pose, long_pose, short_pose, long_pose]
    elif pattern == "het_irregular":
        poses = [short_pose, short_pose, long_pose, short_pose, long_pose, long_pose]
    else:
        poses = [small_pbt_pose, long_pose, small_pbt_pose]

    batched = PoseStackBuilder.from_poses(poses)
    b = backend_for_array(batched.coords)
    ref_coords, ref_offsets, ref_bti, ref_chains, ref_conns = _reference_from_poses(
        poses, batched.packed_block_types
    )

    np.testing.assert_array_equal(b.to_numpy(batched.coords), ref_coords)
    np.testing.assert_array_equal(b.to_numpy(batched.block_coord_offset), ref_offsets)
    np.testing.assert_array_equal(b.to_numpy(batched.block_type_ind), ref_bti)
    np.testing.assert_array_equal(b.to_numpy(batched.chain_id), ref_chains)
    np.testing.assert_array_equal(
        b.to_numpy(batched.inter_residue_connections), ref_conns
    )
    if pattern == "single":
        assert batched.coords is not short_pose.coords


def test_from_poses_heterogeneous_torch_autograd():
    torch = pytest.importorskip("torch")
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    by_name = {rt.name: rt for rt in rts.residue_types}
    all_types = [by_name[n] for n in ["ALA:nterm", "GLY", "SER", "VAL:cterm"]]

    for dev in devices:
        pbt = PackedBlockTypes.from_restype_list(chem_db, rts, all_types, device=dev)
        p1 = _make_pose_stack(dev, pbt, ["ALA:nterm", "VAL:cterm"], seed=11)
        p2 = _make_pose_stack(
            dev, pbt, ["ALA:nterm", "GLY", "SER", "VAL:cterm"], seed=12
        )
        c1 = p1.coords.detach().clone().requires_grad_(True)
        c2 = p2.coords.detach().clone().requires_grad_(True)
        p1g = attr.evolve(p1, coords=c1)
        p2g = attr.evolve(p2, coords=c2)

        # Exercises both strided-slice (alternating) and run-coalesced (irregular) paths.
        for batch in ([p1g, p2g, p1g, p2g], [p1g, p1g, p2g, p1g, p2g]):
            c1.grad = None
            c2.grad = None
            out = PoseStackBuilder.from_poses(batch)
            loss = (out.coords**2).sum()
            loss.backward()
            n1 = sum(1 for p in batch if p is p1g)
            n2 = sum(1 for p in batch if p is p2g)
            torch.testing.assert_close(c1.grad, 2.0 * n1 * c1.detach())
            torch.testing.assert_close(c2.grad, 2.0 * n2 * c2.detach())


def test_live_connectivity_cache_honors_inplace_edits_and_replacement():
    """Live in-place edits and field replacements invalidate host connectivity caches."""
    torch = pytest.importorskip("torch")
    from tmol_core.pose.builder import _find_conjugated_groups
    from tmol_core.pose.packed_block_types import (
        _annotate_packed_block_types_w_conjugation_conns,
        _annotate_packed_block_types_w_kinematic_conns,
    )
    from tmol_core.pose.pose_stack import PoseStack

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    cyd = next(rt for rt in rts.residue_types if rt.name == "CYD")
    dslf_slot = cyd.connection_to_cidx["dslf"]

    for dev in devices:
        # 1. In-place mutation of kinematic_conn before conjugation annotation.
        pbt_inplace = PackedBlockTypes.from_restype_list(
            chem_db, rts, [cyd], device=dev
        )
        _annotate_packed_block_types_w_kinematic_conns(pbt_inplace)
        assert not bool(pbt_inplace.kinematic_conn[0, dslf_slot])
        pbt_inplace.kinematic_conn[0, dslf_slot] = True
        _annotate_packed_block_types_w_conjugation_conns(pbt_inplace)
        assert bool(pbt_inplace.conjugation_conn[0, dslf_slot])

        # 2. Field replacement of kinematic_conn before conjugation annotation.
        pbt_replace = PackedBlockTypes.from_restype_list(
            chem_db, rts, [cyd], device=dev
        )
        _annotate_packed_block_types_w_kinematic_conns(pbt_replace)
        new_kin = pbt_replace.kinematic_conn.clone()
        new_kin[0, dslf_slot] = True
        pbt_replace.kinematic_conn = new_kin
        _annotate_packed_block_types_w_conjugation_conns(pbt_replace)
        assert bool(pbt_replace.conjugation_conn[0, dslf_slot])

        # 3. Live in-place edit and replacement of conjugation_conn in _find_conjugated_groups.
        pbt_groups = PackedBlockTypes.from_restype_list(chem_db, rts, [cyd], device=dev)
        irc = torch.full(
            (1, 2, pbt_groups.max_n_conn, 2), -1, dtype=torch.int32, device=dev
        )
        irc[0, 0, dslf_slot] = torch.tensor(
            [1, dslf_slot], dtype=torch.int32, device=dev
        )
        irc[0, 1, dslf_slot] = torch.tensor(
            [0, dslf_slot], dtype=torch.int32, device=dev
        )
        pose = PoseStack._from_layout(
            packed_block_types=pbt_groups,
            coords=torch.zeros(
                (1, 2 * cyd.n_atoms, 3), dtype=torch.float32, device=dev
            ),
            block_coord_offset=torch.tensor(
                [[0, cyd.n_atoms]], dtype=torch.int32, device=dev
            ),
            inter_residue_connections=irc,
            inter_block_bondsep=torch.zeros(
                (1, 2, 2, pbt_groups.max_n_conn, pbt_groups.max_n_conn),
                dtype=torch.int32,
                device=dev,
            ),
            block_type_ind=torch.tensor([[0, 0]], dtype=torch.int32, device=dev),
            chain_id=torch.tensor([[0, 1]], dtype=torch.int32, device=dev),
            pdb_info=None,
            constraint_set=None,
            device=dev,
        )

        # Default CYD disulfide port is not kinematic/conjugated -> no conjugated groups.
        assert _find_conjugated_groups(pose) == []

        # Enable conjugation_conn in-place -> immediately reflected.
        pbt_groups.conjugation_conn[0, dslf_slot] = True
        groups_enabled = _find_conjugated_groups(pose)
        assert len(groups_enabled) == 1

        # Disable conjugation_conn via field replacement -> immediately reflected.
        pbt_groups.conjugation_conn = torch.zeros_like(pbt_groups.conjugation_conn)
        assert _find_conjugated_groups(pose) == []

        # Re-enable via field replacement -> immediately reflected.
        enabled_tensor = torch.zeros_like(pbt_groups.conjugation_conn)
        enabled_tensor[0, dslf_slot] = True
        pbt_groups.conjugation_conn = enabled_tensor
        assert len(_find_conjugated_groups(pose)) == 1


def test_jax_pbt_construction_does_not_query_cpu_platform(monkeypatch):
    """Building a JAX PBT must not call jax.devices('cpu') when a device is provided."""
    jax = pytest.importorskip("jax")
    from tmol_core.pose.packed_block_types import _upload_packed_arrays
    from tmol_jax._backend import JaxBackend

    dev = jax.devices()[0]
    orig_devices = jax.devices

    def _forbid_cpu_lookup(backend=None):
        if backend == "cpu":
            raise RuntimeError("CPU platform unavailable under JAX_PLATFORMS=cuda")
        return orig_devices(backend)

    monkeypatch.setattr(jax, "devices", _forbid_cpu_lookup)

    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    by_name = {rt.name: rt for rt in rts.residue_types}
    pbt = PackedBlockTypes.from_restype_list(
        chem_db, rts, [by_name["ALA:nterm"], by_name["VAL:cterm"]], device=dev
    )
    assert pbt.n_types == 2

    # Also exercise the non-CPU packed upload branch directly without touching cpu platform.
    b = JaxBackend()
    monkeypatch.setattr(b, "device_kind", lambda _d: "cuda")
    uploaded = _upload_packed_arrays(
        b,
        {
            "a": np.array([1, 2], dtype=np.int32),
            "b": np.array([3, 4, 5], dtype=np.int32),
        },
        dev,
    )
    np.testing.assert_array_equal(b.to_numpy(uploaded["a"]), [1, 2])
    np.testing.assert_array_equal(b.to_numpy(uploaded["b"]), [3, 4, 5])
