"""Regression tests for host-plan CUDA pose construction, storage isolation, and device UAID resolution."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tmol import pose_stack_from_atom_array
from tmol.io import (
    build_context_from_atom_array,
    pose_stack_from_atom37_and_topology,
)
from tmol.io.details._canonical_details import (
    _resolve_his_tautomerization,
    _resolve_his_tautomerization_host,
)
from tmol.io.details._missing_atoms import _block_atoms, _resolve_uaids
from tmol_core.chemical.atom_resolution import resolve_selected_uaids
from tmol_core.io.canonical_ordering import histidine_atom_indices
from tests.scientific.io.atom37 import atomized_atom37, first_residues

_ZERO_KEYS = ("dtoh_calls", "htod_calls", "item_calls", "tolist_calls")


def _count_cuda_transfers(fn):
    T = torch.Tensor
    c = dict.fromkeys((*_ZERO_KEYS, "dtoh_bytes"), 0)
    targets = ((T, "cpu"), (T, "to"), (T, "item"), (T, "tolist"), (torch, "as_tensor"))
    orig = tuple(getattr(o, n) for o, n in targets)

    def dtoh(t):
        c["dtoh_calls"] += 1
        c["dtoh_bytes"] += t.numel() * t.element_size()

    def wrap_cpu(self, *args, **kwargs):
        if self.device.type == "cuda":
            dtoh(self)
        return orig[0](self, *args, **kwargs)

    def wrap_to(self, *args, **kwargs):
        res = orig[1](self, *args, **kwargs)
        if self.device.type == "cuda" and res.device.type == "cpu":
            dtoh(self)
        elif self.device.type == "cpu" and res.device.type == "cuda":
            c["htod_calls"] += 1
        return res

    def wrap_sync(key, prev):
        def wrapped(self):
            if self.device.type == "cuda":
                c[key] += 1
            return prev(self)

        return wrapped

    def wrap_as_tensor(data, *args, **kwargs):
        res = orig[4](data, *args, **kwargs)
        if res.device.type == "cuda" and not (
            isinstance(data, T) and data.device.type == "cuda"
        ):
            c["htod_calls"] += 1
        return res

    wrapped = (
        wrap_cpu,
        wrap_to,
        wrap_sync("item_calls", orig[2]),
        wrap_sync("tolist_calls", orig[3]),
        wrap_as_tensor,
    )
    for (o, n), w in zip(targets, wrapped):
        setattr(o, n, w)
    try:
        return fn(), c
    finally:
        for (o, n), prev in zip(targets, orig):
            setattr(o, n, prev)


def _zero_transfer(dev, fn):
    if dev.type != "cuda":
        return fn()
    out, counts = _count_cuda_transfers(fn)
    assert all(counts[k] == 0 for k in _ZERO_KEYS)
    return out


def _resolve_ref(pose, p, b, uaids):
    pbt = pose.packed_block_types
    tensors = (
        uaids,
        p,
        b,
        pose.block_type_ind,
        pose.block_coord_offset,
        pose.inter_residue_connections,
        pbt.atom_downstream_of_conn,
    )
    _, flat, ok = resolve_selected_uaids(*(x.cpu().numpy() for x in tensors))
    return torch.as_tensor(np.where(ok, flat, -1), dtype=torch.int64)


def test_cuda_host_plan_pose_construction_minimal_dtoh(biotite_1ubq):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    ctx_cu = build_context_from_atom_array(biotite_1ubq, device=cuda)
    ctx_cpu = build_context_from_atom_array(biotite_1ubq, device=cpu)

    def build(ctx, dev):
        return pose_stack_from_atom_array(
            biotite_1ubq, context=ctx, optimize_hydrogens=False, device=dev
        )

    # Warm up lazy PackedBlockTypes annotations before measuring transfer counts.
    build(ctx_cu, cuda)
    torch.cuda.synchronize()
    p_cu, cnt = _count_cuda_transfers(lambda: build(ctx_cu, cuda))
    p_cpu = build(ctx_cpu, cpu)
    assert cnt["dtoh_calls"] <= 1 and cnt["dtoh_bytes"] <= 2 and cnt["htod_calls"] <= 5
    assert cnt["item_calls"] == 0 and cnt["tolist_calls"] == 0
    for f in (
        "block_type_ind",
        "block_coord_offset",
        "inter_residue_connections",
        "chain_id",
    ):
        assert torch.equal(getattr(p_cu, f).cpu(), getattr(p_cpu, f))
    torch.testing.assert_close(p_cu.coords.cpu(), p_cpu.coords, atol=1e-5, rtol=1e-5)


def test_block_atoms_and_resolve_uaids_device_parity_and_python_transfers(
    biotite_1ubq, torch_device
):
    """Verify device-side _block_atoms/_resolve_uaids parity and Python transfer counts."""
    dev = torch_device
    pose = pose_stack_from_atom_array(
        biotite_1ubq, optimize_hydrogens=False, device=dev
    )
    pbt = pose.packed_block_types
    p, b, a = _zero_transfer(dev, lambda: _block_atoms(pose))
    assert p.device == b.device == a.device == dev
    anc = pbt.build_missing_leaf_atom_icoor_ann.anc_uaids[
        pose.block_type_ind64[p, b], a
    ]
    # Also probe invalid / out-of-range connection slots and unresolved sentinels.
    eu = torch.tensor(
        [[-1, -1, -1], [-1, 99, 0], [-1, 0, 99], [0, -1, -1]],
        dtype=torch.int32,
        device=dev,
    )
    ep = torch.zeros(4, dtype=torch.int64, device=dev)
    eb = torch.tensor([0, 1, 1, 0], dtype=torch.int64, device=dev)
    cases = ((p[:, None], b[:, None], anc), (ep, eb, eu))
    results = _zero_transfer(
        dev, lambda: tuple(_resolve_uaids(pose, *c) for c in cases)
    )
    for res, case in zip(results, cases):
        assert torch.equal(res.cpu(), _resolve_ref(pose, *case))


def test_packed_htod_slices_have_independent_storage_for_autograd(biotite_1ubq):
    """Mutating pose.chain_id on CUDA must not bump inter_residue_connections version."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cuda = torch.device("cuda")
    s, atom37 = atomized_atom37(first_residues(biotite_1ubq, 8), cuda)
    ctx = build_context_from_atom_array(s, device=cuda)

    def make():
        c = atom37.detach().clone().requires_grad_(True)
        return c, pose_stack_from_atom37_and_topology(
            c, s, ctx, optimize_hydrogens=False
        )

    c_ref, p_ref = make()
    p_ref.coords[p_ref.real_atoms].square().sum().backward()
    ref_grad = c_ref.grad.detach().clone()

    c_mut, p_mut = make()
    # Packed HtoD fields must own independent storages on CUDA.
    ptrs = {
        getattr(p_mut, f).untyped_storage().data_ptr()
        for f in ("chain_id", "block_type_ind", "inter_residue_connections")
    }
    pbt = p_mut.packed_block_types
    assert len(ptrs) == 3
    assert (
        pbt.n_atoms.untyped_storage().data_ptr()
        != pbt.n_conn.untyped_storage().data_ptr()
    )
    # Mutate chain_id between forward and backward; backward must still succeed identically.
    loss = p_mut.coords[p_mut.real_atoms].square().sum()
    p_mut.chain_id.add_(5)
    loss.backward()
    torch.testing.assert_close(c_mut.grad, ref_grad)


@pytest.mark.parametrize("delta", [0.0, 1e-7, -1e-7, 1e-6, -1e-6, 1e-4, -1e-4])
def test_histidine_near_equidistant_hn_matches_native_kernel(
    biotite_1ubq, torch_device, delta
):
    """Near-equidistant HN coordinates match native CUDA/CPU histidine selection exactly."""
    dev, rid = torch_device, biotite_1ubq.res_id
    hid = int(rid[biotite_1ubq.res_name == "HIS"][0])
    tri = biotite_1ubq[(rid >= hid - 1) & (rid <= hid + 1)].copy()
    tri = tri[~((tri.res_id == hid) & (tri.atom_name == "HD1"))].copy()
    is_his = tri.res_id == hid
    tri.atom_name[is_his & (tri.atom_name == "HE2")] = "HN"
    idx = [
        int(np.flatnonzero(is_his & (tri.atom_name == a))[0])
        for a in ("ND1", "NE2", "HN")
    ]
    p1, p2 = tri.coord[idx[0]].astype(np.float32), tri.coord[idx[1]].astype(np.float32)
    axis = (p2 - p1) / np.linalg.norm(p2 - p1)
    tri.coord[idx[2]] = (0.5 * (p1 + p2) + np.float32(delta) * axis).astype(np.float32)

    ctx = build_context_from_atom_array(tri, device=dev)
    co = ctx.canonical_ordering
    his_idx = co.his_inds.his_co_aa_inds[0]
    tbl = histidine_atom_indices(co.his_inds)
    nd1, ne2, _, _, hn, _, _, _ = (
        int(x) for x in tbl[0 if tbl.shape[0] == 1 else his_idx]
    )

    n_at = co.max_n_canonical_atoms
    coords = np.full((1, 1, n_at, 3), np.nan, dtype=np.float32)
    present = np.zeros((1, 1, n_at), dtype=bool)
    coords[0, 0, [nd1, ne2, hn]], present[0, 0, [nd1, ne2, hn]] = tri.coord[idx], True
    np_args = (
        np.array([[his_idx]], dtype=np.int32),
        np.zeros((1, 1), dtype=np.int32),
        coords,
        present,
    )
    rows = (np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))
    h_var, h_xyz, h_pres = _resolve_his_tautomerization_host(
        co, *np_args, rows, device=dev
    )
    dts = (torch.int32, torch.int32, torch.float32, torch.bool)
    t_args = [torch.as_tensor(a, dtype=dt, device=dev) for a, dt in zip(np_args, dts)]
    _, n_var, n_xyz, n_pres = _resolve_his_tautomerization(co, *t_args)
    for h, n in ((h_var, n_var), (h_pres, n_pres), (h_xyz, n_xyz)):
        np.testing.assert_array_equal(h, n.cpu().numpy())

    pose = pose_stack_from_atom_array(
        tri, context=ctx, optimize_hydrogens=False, device=dev
    )
    bt = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 1].item())
    ]
    assert ("HIS_D" in bt.name) == (int(n_var[0, 0].item()) == 1)
