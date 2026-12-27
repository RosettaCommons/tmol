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


def test_block_atoms_and_resolve_uaids_device_parity_and_python_transfers(
    biotite_1ubq, torch_device
):
    """Verify device-side _block_atoms/_resolve_uaids parity and Python-level transfer counts.

    Measures Python-level Tensor transfer calls (`.cpu()`, `.to()`, `.item()`, `.tolist()`,
    `torch.as_tensor`). `_block_atoms` uses `torch.nonzero` which performs a single C++-level
    size sync on CUDA; `_resolve_uaids` performs zero Python-level HtoD/DtoH transfers.
    """
    pose = pose_stack_from_atom_array(
        biotite_1ubq, optimize_hydrogens=False, device=torch_device
    )
    pbt = pose.packed_block_types
    if torch_device.type == "cuda":
        (p, b, a), ba_counts = _count_cuda_transfers(lambda: _block_atoms(pose))
        assert ba_counts["dtoh_calls"] == 0
        assert ba_counts["htod_calls"] == 0
        assert ba_counts["item_calls"] == 0
        assert ba_counts["tolist_calls"] == 0
    else:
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


def test_packed_htod_slices_have_independent_storage_for_autograd(biotite_1ubq):
    """Mutating pose.chain_id on CUDA must not bump inter_residue_connections version."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    cuda = torch.device("cuda")
    structure, atom37 = atomized_atom37(first_residues(biotite_1ubq, 8), cuda)
    context = build_context_from_atom_array(structure, device=cuda)

    coords_ref = atom37.detach().clone().requires_grad_(True)
    pose_ref = pose_stack_from_atom37_and_topology(
        coords_ref, structure, context, optimize_hydrogens=False
    )
    pose_ref.coords[pose_ref.real_atoms].square().sum().backward()
    ref_grad = coords_ref.grad.detach().clone()

    coords_mut = atom37.detach().clone().requires_grad_(True)
    pose_mut = pose_stack_from_atom37_and_topology(
        coords_mut, structure, context, optimize_hydrogens=False
    )
    # Packed HtoD fields must own independent storages on CUDA.
    ptrs = {
        pose_mut.chain_id.untyped_storage().data_ptr(),
        pose_mut.block_type_ind.untyped_storage().data_ptr(),
        pose_mut.inter_residue_connections.untyped_storage().data_ptr(),
    }
    assert len(ptrs) == 3
    pbt = pose_mut.packed_block_types
    assert (
        pbt.n_atoms.untyped_storage().data_ptr()
        != pbt.n_conn.untyped_storage().data_ptr()
    )

    # Mutate chain_id between forward and backward; backward must still succeed identically.
    loss = pose_mut.coords[pose_mut.real_atoms].square().sum()
    pose_mut.chain_id.add_(5)
    loss.backward()
    torch.testing.assert_close(coords_mut.grad, ref_grad)


@pytest.mark.parametrize("delta", [0.0, 1e-7, -1e-7, 1e-6, -1e-6, 1e-4, -1e-4])
def test_histidine_near_equidistant_hn_matches_native_kernel(
    biotite_1ubq, torch_device, delta
):
    """Near-equidistant HN coordinates match native CUDA/CPU histidine selection exactly."""
    his_res_id = int(biotite_1ubq.res_id[biotite_1ubq.res_name == "HIS"][0])
    tri = biotite_1ubq[
        (biotite_1ubq.res_id >= his_res_id - 1)
        & (biotite_1ubq.res_id <= his_res_id + 1)
    ].copy()
    is_his = tri.res_id == his_res_id
    tri = tri[~(is_his & (tri.atom_name == "HD1"))].copy()
    is_his = tri.res_id == his_res_id
    tri.atom_name[is_his & (tri.atom_name == "HE2")] = "HN"
    nd1_idx = int(np.flatnonzero(is_his & (tri.atom_name == "ND1"))[0])
    ne2_idx = int(np.flatnonzero(is_his & (tri.atom_name == "NE2"))[0])
    hn_idx = int(np.flatnonzero(is_his & (tri.atom_name == "HN"))[0])

    nd1_pos = tri.coord[nd1_idx].astype(np.float32)
    ne2_pos = tri.coord[ne2_idx].astype(np.float32)
    axis = ne2_pos - nd1_pos
    axis = axis / np.linalg.norm(axis)
    tri.coord[hn_idx] = (0.5 * (nd1_pos + ne2_pos) + np.float32(delta) * axis).astype(
        np.float32
    )

    ctx = build_context_from_atom_array(tri, device=torch_device)
    co = ctx.canonical_ordering
    his_res_idx = co.his_inds.his_co_aa_inds[0]
    table = histidine_atom_indices(co.his_inds)
    row_idx = 0 if table.shape[0] == 1 else his_res_idx
    nd1_co, ne2_co, hd1_co, he2_co, hn_co, _, _, _ = (int(x) for x in table[row_idx])

    n_atoms = co.max_n_canonical_atoms
    coords_np = np.full((1, 1, n_atoms, 3), np.nan, dtype=np.float32)
    present_np = np.zeros((1, 1, n_atoms), dtype=bool)
    coords_np[0, 0, nd1_co] = tri.coord[nd1_idx]
    coords_np[0, 0, ne2_co] = tri.coord[ne2_idx]
    coords_np[0, 0, hn_co] = tri.coord[hn_idx]
    present_np[0, 0, [nd1_co, ne2_co, hn_co]] = True

    res_types_np = np.array([[his_res_idx]], dtype=np.int32)
    variants_np = np.zeros((1, 1), dtype=np.int32)
    his_rows = (np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))

    host_variants, host_coords, host_present = _resolve_his_tautomerization_host(
        co,
        res_types_np,
        variants_np,
        coords_np,
        present_np,
        his_rows,
        device=torch_device,
    )
    _, native_variants, native_coords, native_present = _resolve_his_tautomerization(
        co,
        torch.as_tensor(res_types_np, dtype=torch.int32, device=torch_device),
        torch.as_tensor(variants_np, dtype=torch.int32, device=torch_device),
        torch.as_tensor(coords_np, dtype=torch.float32, device=torch_device),
        torch.as_tensor(present_np, dtype=torch.bool, device=torch_device),
    )

    np.testing.assert_array_equal(host_variants, native_variants.cpu().numpy())
    np.testing.assert_array_equal(host_present, native_present.cpu().numpy())
    np.testing.assert_array_equal(host_coords, native_coords.cpu().numpy())

    # Also verify full pose construction selects the matching histidine block type.
    pose = pose_stack_from_atom_array(
        tri, context=ctx, optimize_hydrogens=False, device=torch_device
    )
    bt_name = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 1].item())
    ].name
    expected_his_d = int(native_variants[0, 0].item()) == 1
    assert ("HIS_D" in bt_name) == expected_his_d
