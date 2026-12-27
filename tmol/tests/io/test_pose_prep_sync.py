"""Regression tests for host-plan CUDA pose construction sync elimination and device UAID resolution."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tmol import pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array
from tmol.io.details._missing_atoms import _block_atoms, _resolve_uaids
from tmol_core.chemical.atom_resolution import resolve_selected_uaids


def _count_cuda_transfers(fn):
    counts = {
        "dtoh_calls": 0,
        "dtoh_bytes": 0,
        "htod_calls": 0,
        "item_calls": 0,
        "tolist_calls": 0,
    }
    orig_cpu = torch.Tensor.cpu
    orig_to = torch.Tensor.to
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_as_tensor = torch.as_tensor

    def wrap_cpu(self, *args, **kwargs):
        if self.device.type == "cuda":
            counts["dtoh_calls"] += 1
            counts["dtoh_bytes"] += self.numel() * self.element_size()
        return orig_cpu(self, *args, **kwargs)

    def wrap_to(self, *args, **kwargs):
        res = orig_to(self, *args, **kwargs)
        if self.device.type == "cuda" and res.device.type == "cpu":
            counts["dtoh_calls"] += 1
            counts["dtoh_bytes"] += self.numel() * self.element_size()
        elif self.device.type == "cpu" and res.device.type == "cuda":
            counts["htod_calls"] += 1
        return res

    def wrap_item(self):
        if self.device.type == "cuda":
            counts["item_calls"] += 1
        return orig_item(self)

    def wrap_tolist(self):
        if self.device.type == "cuda":
            counts["tolist_calls"] += 1
        return orig_tolist(self)

    def wrap_as_tensor(data, *args, **kwargs):
        res = orig_as_tensor(data, *args, **kwargs)
        if res.device.type == "cuda" and not (
            isinstance(data, torch.Tensor) and data.device.type == "cuda"
        ):
            counts["htod_calls"] += 1
        return res

    torch.Tensor.cpu = wrap_cpu
    torch.Tensor.to = wrap_to
    torch.Tensor.item = wrap_item
    torch.Tensor.tolist = wrap_tolist
    torch.as_tensor = wrap_as_tensor
    try:
        out = fn()
    finally:
        torch.Tensor.cpu = orig_cpu
        torch.Tensor.to = orig_to
        torch.Tensor.item = orig_item
        torch.Tensor.tolist = orig_tolist
        torch.as_tensor = orig_as_tensor
    return out, counts


def test_cuda_host_plan_pose_construction_minimal_dtoh(biotite_1ubq):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    ctx_cuda = build_context_from_atom_array(biotite_1ubq, device=cuda)
    ctx_cpu = build_context_from_atom_array(biotite_1ubq, device=cpu)

    # Warm up lazy PackedBlockTypes annotations before measuring transfer counts.
    pose_stack_from_atom_array(
        biotite_1ubq, context=ctx_cuda, optimize_hydrogens=False, device=cuda
    )
    torch.cuda.synchronize()

    pose_cuda, counts = _count_cuda_transfers(
        lambda: pose_stack_from_atom_array(
            biotite_1ubq, context=ctx_cuda, optimize_hydrogens=False, device=cuda
        )
    )
    pose_cpu = pose_stack_from_atom_array(
        biotite_1ubq, context=ctx_cpu, optimize_hydrogens=False, device=cpu
    )

    assert counts["dtoh_calls"] <= 1
    assert counts["dtoh_bytes"] <= 2
    assert counts["item_calls"] == 0
    assert counts["tolist_calls"] == 0
    assert counts["htod_calls"] <= 5

    assert torch.equal(pose_cuda.block_type_ind.cpu(), pose_cpu.block_type_ind)
    assert torch.equal(pose_cuda.block_coord_offset.cpu(), pose_cpu.block_coord_offset)
    assert torch.equal(
        pose_cuda.inter_residue_connections.cpu(), pose_cpu.inter_residue_connections
    )
    assert torch.equal(pose_cuda.chain_id.cpu(), pose_cpu.chain_id)
    torch.testing.assert_close(
        pose_cuda.coords.cpu(), pose_cpu.coords, atol=1e-5, rtol=1e-5
    )


def test_block_atoms_and_resolve_uaids_device_parity_and_zero_dtoh(
    biotite_1ubq, torch_device
):
    pose = pose_stack_from_atom_array(
        biotite_1ubq, optimize_hydrogens=False, device=torch_device
    )
    pbt = pose.packed_block_types
    p, b, a = _block_atoms(pose)
    assert p.device == torch_device
    assert b.device == torch_device
    assert a.device == torch_device

    bt = pose.block_type_ind64[p, b]
    anc_uaids = pbt.build_missing_leaf_atom_icoor_ann.anc_uaids[bt, a]  # [N, 3, 3]
    # Also probe invalid / out-of-range connection slots and unresolved sentinels.
    extra_uaids = torch.tensor(
        [[-1, -1, -1], [-1, 99, 0], [-1, 0, 99], [0, -1, -1]],
        dtype=torch.int32,
        device=torch_device,
    )
    extra_p = torch.zeros(4, dtype=torch.int64, device=torch_device)
    extra_b = torch.tensor([0, 1, 1, 0], dtype=torch.int64, device=torch_device)

    def _run_resolve():
        r_main = _resolve_uaids(pose, p[:, None], b[:, None], anc_uaids)
        r_extra = _resolve_uaids(pose, extra_p, extra_b, extra_uaids)
        return r_main, r_extra

    if torch_device.type == "cuda":
        (resolved, resolved_extra), counts = _count_cuda_transfers(_run_resolve)
        assert counts["dtoh_calls"] == 0
        assert counts["htod_calls"] == 0
        assert counts["item_calls"] == 0
        assert counts["tolist_calls"] == 0
    else:
        resolved, resolved_extra = _run_resolve()

    _, flat_ref, ok_ref = resolve_selected_uaids(
        anc_uaids.cpu().numpy(),
        p[:, None].cpu().numpy(),
        b[:, None].cpu().numpy(),
        pose.block_type_ind.cpu().numpy(),
        pose.block_coord_offset.cpu().numpy(),
        pose.inter_residue_connections.cpu().numpy(),
        pbt.atom_downstream_of_conn.cpu().numpy(),
    )
    expected = torch.as_tensor(np.where(ok_ref, flat_ref, -1), dtype=torch.int64)
    assert torch.equal(resolved.cpu(), expected)

    _, extra_flat, extra_ok = resolve_selected_uaids(
        extra_uaids.cpu().numpy(),
        extra_p.cpu().numpy(),
        extra_b.cpu().numpy(),
        pose.block_type_ind.cpu().numpy(),
        pose.block_coord_offset.cpu().numpy(),
        pose.inter_residue_connections.cpu().numpy(),
        pbt.atom_downstream_of_conn.cpu().numpy(),
    )
    expected_extra = torch.as_tensor(
        np.where(extra_ok, extra_flat, -1), dtype=torch.int64
    )
    assert torch.equal(resolved_extra.cpu(), expected_extra)
