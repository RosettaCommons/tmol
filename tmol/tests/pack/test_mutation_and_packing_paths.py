"""High-signal CPU tests for mutation APIs, tensor OptH, packing paths, and differentiable rotamer building."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tmol
from tmol import beta2016_score_function
from tmol.pack import (
    OptHSampler,
    SetPackerTask,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol_core.pack.task import PackerPalette, PackerTask
from tmol.pack._pack_rotamers import (
    _build_device_interaction_graph,
    _build_missing_sidechains,
    _impose_top_rotamer_assignments_cuda_same_types,
    pack_rotamers,
)
from tmol.pack._tensor_opth import _BoundTensorOptH, _export_opth, _phase_seed_tensor
from tmol.score._energy_tensor_plan import ScoringTensorParameters
from tmol_core.pack.correlation import interaction_graph_inputs
from tmol_core.pack.mutation import mutate_residue, mutate_to_sequence
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.pack.tensor_opth import (
    BaseTensorOptH,
    opth_atom_layout,
    pack_rotamer_layouts,
    run_batch_opth,
    validate_seed,
)
from tmol_core.pose.builder import PoseStackBuilder


def _small_pose(ubq_pdb, end: int = 3):
    return tmol.pose_stack_from_file(
        ubq_pdb,
        device=torch.device("cpu"),
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def _pose_name3s(pose, pose_index: int = 0) -> list[str]:
    types = pose.packed_block_types.active_block_types
    return [
        types[int(i)].name3
        for i in pose.block_type_ind[pose_index].tolist()
        if int(i) >= 0
    ]


def test_mutate_residue_and_mutate_to_sequence_contracts(ubq_pdb):
    pose = _small_pose(ubq_pdb, end=3)
    sfxn = beta2016_score_function(device=torch.device("cpu"))
    orig_name3s = _pose_name3s(pose)
    orig_seq = "MQI"
    assert orig_name3s == ["MET", "GLN", "ILE"]

    # Matching sequence is a no-op returning the exact input pose stack.
    same = mutate_to_sequence(pose, 0, orig_seq, score_function=sfxn)
    assert same is pose

    # Single-residue mutation with explicit seed is deterministic and preserves neighbors.
    mut1 = mutate_residue(pose, 0, 1, "ALA", score_function=sfxn, seed=17)
    mut2 = mutate_residue(pose, 0, 1, "ALA", score_function=sfxn, seed=17)
    assert _pose_name3s(mut1)[1] == "ALA"
    assert _pose_name3s(mut1)[0] == _pose_name3s(pose)[0]
    assert _pose_name3s(mut1)[2] == _pose_name3s(pose)[2]
    torch.testing.assert_close(mut1.coords, mut2.coords)

    # Multi-position sequence mutation using default score function.
    target_seq = "A" + orig_seq[1] + "V"
    mut_seq = mutate_to_sequence(pose, 0, target_seq, seed=23)
    assert _pose_name3s(mut_seq) == ["ALA", _pose_name3s(pose)[1], "VAL"]

    # Validation errors on sequence length and invalid amino-acid code.
    with pytest.raises(ValueError, match="sequence has 2 residues"):
        mutate_to_sequence(pose, 0, "AA", score_function=sfxn)
    with pytest.raises(ValueError, match="not a valid one-letter amino acid"):
        mutate_to_sequence(pose, 0, "A?V", score_function=sfxn)


def test_tensor_opth_layout_packing_seed_and_cpu_execution(ubq_pdb):
    # validate_seed boundaries and type rejection.
    assert validate_seed(0) == 0
    assert validate_seed(np.int64(-1)) == -1
    assert validate_seed((1 << 64) - 1) == (1 << 64) - 1
    for bad in (True, False, 1.5, "7", -(1 << 63) - 1, 1 << 64):
        with pytest.raises(ValueError, match="seed must be an integer"):
            validate_seed(bad)

    # opth_atom_layout valid mapping and error guards.
    rot = {
        "n_rots_for_block": np.array([[1, 2]], dtype=np.int64),
        "rot_offset_for_block": np.array([[0, 1]], dtype=np.int64),
    }
    coord_offsets = np.array([0, 2, 5], dtype=np.int64)
    topology = {
        "block_for_atom": np.array([0, 0, 1, 1, 1], dtype=np.int64),
        "destination": np.array([4, 3, 2, 1, 0], dtype=np.int64),
        "atom_in_block": np.array([0, 1, 0, 1, 2], dtype=np.int64),
    }
    layout = opth_atom_layout(rot, coord_offsets, topology)
    assert layout.shape == (3, 5)
    # Fixed block 0 has stride 0; molten block 1 has stride 3 and molten index 0.
    np.testing.assert_array_equal(layout[1, [4, 3]], [0, 0])
    np.testing.assert_array_equal(layout[1, [2, 1, 0]], [3, 3, 3])
    np.testing.assert_array_equal(layout[2, [2, 1, 0]], [0, 0, 0])

    with pytest.raises(ValueError, match="one unpadded pose"):
        opth_atom_layout(
            {
                "n_rots_for_block": np.array([[1], [1]]),
                "rot_offset_for_block": np.array([[0], [0]]),
            },
            np.array([0, 1]),
            topology,
        )
    with pytest.raises(ValueError, match="Invalid OptH block offsets or counts"):
        opth_atom_layout(
            {
                "n_rots_for_block": np.array([[1, 2]]),
                "rot_offset_for_block": np.array([[0, 9]]),
            },
            coord_offsets,
            topology,
        )
    with pytest.raises(ValueError, match="differ from the block layout"):
        opth_atom_layout(rot, np.array([0, 2, 99], dtype=np.int64), topology)

    # pack_rotamer_layouts merges ragged per-pose layouts with shifted offsets.
    row0 = {
        "n_rots_for_pose": np.array([3], dtype=np.int64),
        "n_rots_for_block": np.array([[1, 2]], dtype=np.int64),
        "rot_offset_for_block": np.array([[0, 1]], dtype=np.int64),
        "block_ind_for_rot": np.array([0, 1, 1], dtype=np.int32),
    }
    row1 = {
        "n_rots_for_pose": np.array([2], dtype=np.int64),
        "n_rots_for_block": np.array([[2]], dtype=np.int64),
        "rot_offset_for_block": np.array([[0]], dtype=np.int64),
        "block_ind_for_rot": np.array([0, 0], dtype=np.int32),
    }
    packed_rot, shifts = pack_rotamer_layouts([row0, row1])
    np.testing.assert_array_equal(packed_rot["rot_offset_for_pose"], [0, 3])
    np.testing.assert_array_equal(packed_rot["rot_offset_for_block"][1], [3, 0])
    np.testing.assert_array_equal(packed_rot["pose_for_rot"], [0, 0, 0, 1, 1])
    assert shifts.shape == (2, 3, 1)

    # run_batch_opth empty and CPU non-batched fallback.
    run_batch_opth([], [], [], lambda *a: None)
    calls = []
    stub_bound = SimpleNamespace(
        _hydrogen_mask=torch.tensor([True]),
        _opth=SimpleNamespace(plat="cpu", _stream=BaseTensorOptH._stream),
        _apply_opth=lambda c, s, st: (calls.append((s, st)), c + 1.0)[1],
    )
    coords_list = [torch.zeros((1, 3))]
    run_batch_opth([stub_bound], coords_list, [42], lambda *a: None)
    assert calls == [(42, None)]
    torch.testing.assert_close(coords_list[0], torch.ones((1, 3)))

    # _phase_seed_tensor determinism on CPU + _export_opth / _BoundTensorOptH end-to-end.
    s1 = _phase_seed_tensor(torch.device("cpu"), [123])
    s2 = _phase_seed_tensor(torch.device("cpu"), [123])
    assert s1.dtype == torch.int64 and int(s1) == int(s2)

    # Residues 1..5 of ubiquitin (M-Q-I-F-V) have no rotatable proton chis -> None.
    pose_no_opth = _small_pose(ubq_pdb, end=5)
    sfxn = beta2016_score_function(device=torch.device("cpu"))
    params = ScoringTensorParameters()
    assert _export_opth(pose_no_opth, sfxn, params, share_block_types=True) is None

    # Residues 1..8 include LYS6 and THR7 -> rotatable proton chis exported.
    pose = _small_pose(ubq_pdb, end=8)
    exported = _export_opth(pose, sfxn, params, share_block_types=True)
    assert exported is not None
    bound = _BoundTensorOptH(exported, params.to(torch.device("cpu")))
    assert bound._owned_static_gpu_bytes == 0
    out_a = bound(pose.coords, seed=99)
    out_b = bound(pose.coords, seed=99)
    assert out_a.shape == pose.coords.shape
    torch.testing.assert_close(out_a, out_b)

    # Non-molten short-circuit returns input coordinates unchanged.
    bound._has_molten_blocks = False
    assert bound(pose.coords, seed=99) is pose.coords


def test_pack_rotamers_chunking_verbose_dtype_device_ig_and_missing_sidechains_grad(
    ubq_pdb, default_database, monkeypatch, capsys
):
    device = torch.device("cpu")
    dun_sampler = create_dunbrack_sampler_from_database(default_database, device=device)
    p1 = _small_pose(ubq_pdb, end=3)
    p2 = _small_pose(ubq_pdb, end=4)
    stacked = PoseStackBuilder.from_poses([p1, p2], device=device)
    sfxn = beta2016_score_function(device=device)

    # Pack with seed + verbose + float64 input to exercise _in_caller_dtype, fork_rng,
    # anneal_device="cpu", and verbose timing print.
    stacked_f64 = stacked.replace(coords=stacked.coords.double())
    task = PackerTask(stacked_f64, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(IncludeCurrentSampler())

    rng_before = torch.get_rng_state()
    packed_a = pack_rotamers(
        stacked_f64, sfxn, task, seed=11, anneal_device="cpu", verbose=True
    )
    rng_after = torch.get_rng_state()
    torch.testing.assert_close(rng_before, rng_after)
    assert packed_a.coords.dtype == torch.float64
    assert "pack_rotamers" in capsys.readouterr().out

    # Force pose chunking (chunk size = 1 for a 2-pose stack) and verify match.
    monkeypatch.setattr(
        "tmol.pack._pack_rotamers.packing_pose_chunk_size", lambda _ps: 1
    )
    packed_chunked = pack_rotamers(stacked_f64, sfxn, task, seed=11)
    assert packed_chunked.coords.dtype == torch.float64
    assert packed_chunked.n_poses == 2

    # _impose_top_rotamer_assignments_cuda_same_types rejects CPU poses with None.
    concrete = SetPackerTask.from_packer_task(task)
    _, rot_set = build_rotamers(stacked, concrete, stacked.packed_block_types.chem_db)
    assert (
        _impose_top_rotamer_assignments_cuda_same_types(
            stacked,
            rot_set,
            torch.zeros((2, 4), dtype=torch.int64),
            torch.zeros((2,), dtype=torch.int64),
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((2, 1, 0), dtype=torch.int32),
        )
        is None
    )

    # _build_device_interaction_graph executes _DeviceSplitGraphExecution on CPU.
    rsm = sfxn.render_rotamer_scoring_module(stacked, rot_set)
    idx, val = rsm.forward_sparse_entries(rot_set.coords)
    dev_ig = _build_device_interaction_graph(
        [(idx, val)], 16, interaction_graph_inputs(rot_set, None)
    )
    assert len(dev_ig) == 16

    # _build_missing_sidechains with requires_grad=True preserves gradients on frozen blocks.
    grad_pose = p1.replace(coords=p1.coords.detach().clone().requires_grad_(True))
    missing_mask = torch.tensor([[False, True, False]], dtype=torch.bool)
    completed = _build_missing_sidechains(
        grad_pose,
        sfxn,
        dun_sampler,
        missing_mask,
        optimize_hydrogens=False,
        seed=5,
    )
    loss = completed.coords.square().sum()
    loss.backward()
    assert grad_pose.coords.grad is not None
    # Frozen block 0 receives nonzero gradients, while rebuilt block 1 was detached.
    b0_start = int(p1.block_coord_offset[0, 0])
    b0_end = b0_start + int(p1.packed_block_types.n_atoms[int(p1.block_type_ind[0, 0])])
    assert grad_pose.coords.grad[0, b0_start:b0_end].abs().sum().item() > 0.0


def test_build_rotamers_differentiable_autograd_matches_finite_differences(
    ubq_pdb, default_database, monkeypatch
):
    device = torch.device("cpu")
    dun_sampler = create_dunbrack_sampler_from_database(default_database, device=device)
    base_pose = _small_pose(ubq_pdb, end=3)

    # 1. Assigning both DunbrackChiSampler and OptHSampler to the same block fails loudly.
    conflict_task = PackerTask(base_pose, PackerPalette())
    conflict_task.restrict_to_repacking()
    conflict_task.add_conformer_sampler(dun_sampler)
    conflict_task.add_conformer_sampler(OptHSampler(flip_NHQ=False))
    with pytest.raises(RuntimeError, match="cannot both be assigned"):
        build_rotamers(
            base_pose,
            SetPackerTask.from_packer_task(conflict_task),
            base_pose.packed_block_types.chem_db,
        )

    # 2. Chi samplers + coords.requires_grad=True raises NotImplementedError.
    grad_pose = base_pose.replace(
        coords=base_pose.coords.detach().clone().requires_grad_(True)
    )
    chi_task = PackerTask(grad_pose, PackerPalette())
    chi_task.restrict_to_repacking()
    chi_task.add_conformer_sampler(dun_sampler)
    with pytest.raises(NotImplementedError, match="inverse-kinematics"):
        build_rotamers(
            grad_pose,
            SetPackerTask.from_packer_task(chi_task),
            grad_pose.packed_block_types.chem_db,
        )

    # 3. Current-only conformers support coordinate derivatives directly.
    cur_task = PackerTask(grad_pose, PackerPalette())
    cur_task.restrict_to_repacking()
    cur_task.add_conformer_sampler(IncludeCurrentSampler())
    _, cur_rots = build_rotamers(
        grad_pose,
        SetPackerTask.from_packer_task(cur_task),
        grad_pose.packed_block_types.chem_db,
    )
    assert cur_rots.coords.requires_grad
    cur_rots.coords.square().sum().backward()
    assert grad_pose.coords.grad is not None
    assert grad_pose.coords.grad.abs().sum().item() > 0.0

    # 4. Fixed input coordinates + differentiable chi angles exercise _AssignChiDofs,
    #    _CorrectChiDofs, _ChiCorrectionCoordinateGradient, backward scan ordering,
    #    and multi-sampler conformer merging.
    orig_create = dun_sampler.create_samples_for_poses
    state = {"chi_tensor": None, "override_chi": None}

    def _diff_create(pose_stack, task):
        counts, gbt, extra = orig_create(pose_stack, task)
        chi = (
            state["override_chi"]
            if state["override_chi"] is not None
            else extra["chi_for_rotamers"].detach().clone().requires_grad_(True)
        )
        state["chi_tensor"] = chi
        return counts, gbt, {**extra, "chi_for_rotamers": chi}

    monkeypatch.setattr(dun_sampler, "create_samples_for_poses", _diff_create)
    diff_task = PackerTask(base_pose, PackerPalette())
    diff_task.restrict_to_repacking()
    diff_task.add_conformer_sampler(dun_sampler)
    diff_task.add_conformer_sampler(FixedAAChiSampler())
    diff_task.add_conformer_sampler(IncludeCurrentSampler())
    concrete = SetPackerTask.from_packer_task(diff_task)

    _, rot_set = build_rotamers(
        base_pose, concrete, base_pose.packed_block_types.chem_db
    )
    assert rot_set.coords.requires_grad
    chi0 = state["chi_tensor"]
    assert chi0 is not None and chi0.requires_grad

    gen = torch.Generator().manual_seed(7)
    weights = torch.randn(
        rot_set.coords.shape, dtype=rot_set.coords.dtype, generator=gen
    )
    loss = (rot_set.coords * weights).sum()
    (grad_chi,) = torch.autograd.grad(loss, chi0)
    assert torch.isfinite(grad_chi).all()
    assert grad_chi.abs().sum().item() > 0.0

    # Verify full chi gradient against an independent random directional central finite difference.
    eps = 1e-3
    direction = torch.randn(chi0.shape, dtype=chi0.dtype, generator=gen)
    direction = direction / direction.norm()
    analytic_directional = torch.dot(grad_chi.flatten(), direction.flatten()).item()
    assert abs(analytic_directional) > 1e-2

    with torch.no_grad():
        state["override_chi"] = chi0.detach() + eps * direction
        _, r_plus = build_rotamers(
            base_pose, concrete, base_pose.packed_block_types.chem_db
        )
        state["override_chi"] = chi0.detach() - eps * direction
        _, r_minus = build_rotamers(
            base_pose, concrete, base_pose.packed_block_types.chem_db
        )
        fd_directional = ((r_plus.coords - r_minus.coords) * weights).sum().item() / (
            2 * eps
        )
    assert analytic_directional == pytest.approx(fd_directional, rel=2e-2, abs=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_rotamers_seed_forks_cuda_anneal_device_and_impose_guards(
    ubq_pdb, default_database
):
    from tmol.score import EnergyTensorPlan

    cpu = torch.device("cpu")
    cuda = torch.device("cuda")
    pose_cpu = _small_pose(ubq_pdb, end=6)
    sfxn_cpu = beta2016_score_function(device=cpu)
    dun_cpu = create_dunbrack_sampler_from_database(default_database, device=cpu)
    task_cpu = PackerTask(pose_cpu, PackerPalette())
    task_cpu.restrict_to_repacking()
    task_cpu.add_conformer_sampler(dun_cpu)

    cuda_rng_before = torch.cuda.get_rng_state(cuda)
    packed_a = pack_rotamers(
        pose_cpu, sfxn_cpu, task_cpu, seed=17, anneal_device="cuda"
    )
    torch.testing.assert_close(cuda_rng_before, torch.cuda.get_rng_state(cuda))
    torch.cuda.manual_seed(99999)
    packed_b = pack_rotamers(
        pose_cpu, sfxn_cpu, task_cpu, seed=17, anneal_device="cuda"
    )
    torch.testing.assert_close(packed_a.coords, packed_b.coords, atol=0.0, rtol=0.0)

    # Guard against malformed bc_assignment shapes on CUDA fast path.
    pose_cuda = pose_cpu.to(cuda)
    dun_cuda = create_dunbrack_sampler_from_database(default_database, device=cuda)
    task_cuda = PackerTask(pose_cuda, PackerPalette())
    task_cuda.restrict_to_repacking()
    task_cuda.add_conformer_sampler(dun_cuda)
    _, rot_cuda = build_rotamers(
        pose_cuda,
        SetPackerTask.from_packer_task(task_cuda),
        pose_cuda.packed_block_types.chem_db,
    )
    n_blocks = pose_cuda.block_type_ind.shape[1]
    for bad_assign in (
        torch.zeros((1, 0), dtype=torch.int32, device=cuda),
        torch.zeros((1, 0, 0), dtype=torch.int32, device=cuda),
    ):
        assert (
            _impose_top_rotamer_assignments_cuda_same_types(
                pose_cuda,
                rot_cuda,
                torch.zeros((1, n_blocks), dtype=torch.int64, device=cuda),
                torch.zeros((1,), dtype=torch.int64, device=cuda),
                torch.zeros((1, 0), dtype=torch.int64, device=cuda),
                torch.zeros((0,), dtype=torch.int64, device=cuda),
                bad_assign,
            )
            is None
        )

    # _BoundTensorOptH handles mixed CUDA/CPU topology fields without dtype promotion.
    opth_pose = _small_pose(ubq_pdb, end=10)
    plan = EnergyTensorPlan.from_pose(opth_pose, optimize_hydrogens=True)
    bound_ref = plan.bind(device=cuda, dtype=torch.float32)
    opth_state = plan._state["packing"]
    assert opth_state is not None
    mixed_state = {
        **opth_state,
        "conformers": {
            **opth_state["conformers"],
            "rotamer_indices": {
                **opth_state["conformers"]["rotamer_indices"],
                "block_ind_for_rot": torch.as_tensor(
                    opth_state["conformers"]["rotamer_indices"]["block_ind_for_rot"],
                    device=cuda,
                ),
                "coord_offset_for_rot": torch.as_tensor(
                    opth_state["conformers"]["rotamer_indices"]["coord_offset_for_rot"],
                    device=cuda,
                ),
            },
        },
        "topology": {
            **opth_state["topology"],
            "destination": torch.as_tensor(
                opth_state["topology"]["destination"], device=cuda
            ),
        },
    }
    mixed_plan = EnergyTensorPlan({**plan._state, "packing": mixed_state})
    mixed_bound = mixed_plan.bind(device=cuda, dtype=torch.float32)
    coords = opth_pose.coords.to(cuda)
    torch.testing.assert_close(
        mixed_bound._opth(coords, seed=13),
        bound_ref._opth(coords, seed=13),
        atol=0.0,
        rtol=0.0,
    )
