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
from tmol_core.pack.task import PackerPalette, PackerTask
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


def _repack_task(pose, *samplers):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    for sampler in samplers:
        task.add_conformer_sampler(sampler)
    return task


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
    assert _pose_name3s(pose) == ["MET", "GLN", "ILE"]
    assert mutate_to_sequence(pose, 0, "MQI", score_function=sfxn) is pose

    mut1 = mutate_residue(pose, 0, 1, "ALA", score_function=sfxn, seed=17)
    mut2 = mutate_residue(pose, 0, 1, "ALA", score_function=sfxn, seed=17)
    assert _pose_name3s(mut1) == ["MET", "ALA", "ILE"]
    torch.testing.assert_close(mut1.coords, mut2.coords)

    mut_seq = mutate_to_sequence(pose, 0, "AQV", seed=23)
    assert _pose_name3s(mut_seq) == ["ALA", "GLN", "VAL"]

    for seq, match in (
        ("AA", "sequence has 2 residues"),
        ("A?V", "not a valid one-letter amino acid"),
    ):
        with pytest.raises(ValueError, match=match):
            mutate_to_sequence(pose, 0, seq, score_function=sfxn)


def test_tensor_opth_layout_packing_seed_and_cpu_execution(ubq_pdb):
    for good in (0, np.int64(-1), (1 << 64) - 1):
        assert validate_seed(good) == int(good)
    for bad in (True, False, 1.5, "7", -(1 << 63) - 1, 1 << 64):
        with pytest.raises(ValueError, match="seed must be an integer"):
            validate_seed(bad)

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
    np.testing.assert_array_equal(layout[1, [4, 3]], [0, 0])
    np.testing.assert_array_equal(layout[1, [2, 1, 0]], [3, 3, 3])
    np.testing.assert_array_equal(layout[2, [2, 1, 0]], [0, 0, 0])

    for bad_rot, bad_off, match in (
        (
            {
                "n_rots_for_block": np.array([[1], [1]]),
                "rot_offset_for_block": np.array([[0], [0]]),
            },
            np.array([0, 1]),
            "one unpadded pose",
        ),
        (
            {
                "n_rots_for_block": np.array([[1, 2]]),
                "rot_offset_for_block": np.array([[0, 9]]),
            },
            coord_offsets,
            "Invalid OptH block offsets or counts",
        ),
        (rot, np.array([0, 2, 99], dtype=np.int64), "differ from the block layout"),
    ):
        with pytest.raises(ValueError, match=match):
            opth_atom_layout(bad_rot, bad_off, topology)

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

    s1 = _phase_seed_tensor(torch.device("cpu"), [123])
    s2 = _phase_seed_tensor(torch.device("cpu"), [123])
    assert s1.dtype == torch.int64 and int(s1) == int(s2)

    sfxn = beta2016_score_function(device=torch.device("cpu"))
    params = ScoringTensorParameters()
    assert (
        _export_opth(_small_pose(ubq_pdb, end=5), sfxn, params, share_block_types=True)
        is None
    )

    pose = _small_pose(ubq_pdb, end=8)
    exported = _export_opth(pose, sfxn, params, share_block_types=True)
    assert exported is not None
    bound = _BoundTensorOptH(exported, params.to(torch.device("cpu")))
    assert bound._owned_static_gpu_bytes == 0
    out_a, out_b = bound(pose.coords, seed=99), bound(pose.coords, seed=99)
    assert out_a.shape == pose.coords.shape
    torch.testing.assert_close(out_a, out_b)
    bound._has_molten_blocks = False
    assert bound(pose.coords, seed=99) is pose.coords


def test_pack_rotamers_chunking_verbose_dtype_device_ig_and_missing_sidechains_grad(
    ubq_pdb, default_database, monkeypatch, capsys
):
    device = torch.device("cpu")
    dun_sampler = create_dunbrack_sampler_from_database(default_database, device=device)
    p1, p2 = _small_pose(ubq_pdb, end=3), _small_pose(ubq_pdb, end=4)
    stacked = PoseStackBuilder.from_poses([p1, p2], device=device)
    sfxn = beta2016_score_function(device=device)

    stacked_f64 = stacked.replace(coords=stacked.coords.double())
    task = _repack_task(stacked_f64, dun_sampler, IncludeCurrentSampler())
    rng_before = torch.get_rng_state()
    packed_a = pack_rotamers(
        stacked_f64, sfxn, task, seed=11, anneal_device="cpu", verbose=True
    )
    torch.testing.assert_close(rng_before, torch.get_rng_state())
    assert packed_a.coords.dtype == torch.float64
    assert "pack_rotamers" in capsys.readouterr().out

    monkeypatch.setattr(
        "tmol.pack._pack_rotamers.packing_pose_chunk_size", lambda _ps: 1
    )
    packed_chunked = pack_rotamers(stacked_f64, sfxn, task, seed=11)
    assert packed_chunked.coords.dtype == torch.float64 and packed_chunked.n_poses == 2

    _, rot_set = build_rotamers(
        stacked,
        SetPackerTask.from_packer_task(task),
        stacked.packed_block_types.chem_db,
    )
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

    rsm = sfxn.render_rotamer_scoring_module(stacked, rot_set)
    idx, val = rsm.forward_sparse_entries(rot_set.coords)
    assert (
        len(
            _build_device_interaction_graph(
                [(idx, val)], 16, interaction_graph_inputs(rot_set, None)
            )
        )
        == 16
    )

    grad_pose = p1.replace(coords=p1.coords.detach().clone().requires_grad_(True))
    completed = _build_missing_sidechains(
        grad_pose,
        sfxn,
        dun_sampler,
        torch.tensor([[False, True, False]], dtype=torch.bool),
        optimize_hydrogens=False,
        seed=5,
    )
    completed.coords.square().sum().backward()
    assert grad_pose.coords.grad is not None
    b0_start = int(p1.block_coord_offset[0, 0])
    b0_end = b0_start + int(p1.packed_block_types.n_atoms[int(p1.block_type_ind[0, 0])])
    assert grad_pose.coords.grad[0, b0_start:b0_end].abs().sum().item() > 0.0


def test_build_rotamers_differentiable_autograd_matches_finite_differences(
    ubq_pdb, default_database, monkeypatch
):
    dun_sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch.device("cpu")
    )
    base_pose = _small_pose(ubq_pdb, end=3)
    grad_pose = base_pose.replace(
        coords=base_pose.coords.detach().clone().requires_grad_(True)
    )

    def _build(pose, *samplers):
        return build_rotamers(
            pose,
            SetPackerTask.from_packer_task(_repack_task(pose, *samplers)),
            pose.packed_block_types.chem_db,
        )

    with pytest.raises(RuntimeError, match="cannot both be assigned"):
        _build(base_pose, dun_sampler, OptHSampler(flip_NHQ=False))
    with pytest.raises(NotImplementedError, match="inverse-kinematics"):
        _build(grad_pose, dun_sampler)

    _, cur_rots = _build(grad_pose, IncludeCurrentSampler())
    assert cur_rots.coords.requires_grad
    cur_rots.coords.square().sum().backward()
    assert (
        grad_pose.coords.grad is not None
        and grad_pose.coords.grad.abs().sum().item() > 0.0
    )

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
    concrete = SetPackerTask.from_packer_task(
        _repack_task(
            base_pose, dun_sampler, FixedAAChiSampler(), IncludeCurrentSampler()
        )
    )
    _, rot_set = build_rotamers(
        base_pose, concrete, base_pose.packed_block_types.chem_db
    )
    chi0 = state["chi_tensor"]
    assert rot_set.coords.requires_grad and chi0 is not None and chi0.requires_grad

    gen = torch.Generator().manual_seed(7)
    weights = torch.randn(
        rot_set.coords.shape, dtype=rot_set.coords.dtype, generator=gen
    )
    (grad_chi,) = torch.autograd.grad((rot_set.coords * weights).sum(), chi0)
    assert torch.isfinite(grad_chi).all() and grad_chi.abs().sum().item() > 0.0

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

    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    pose_cpu = _small_pose(ubq_pdb, end=6)
    sfxn_cpu = beta2016_score_function(device=cpu)
    task_cpu = _repack_task(
        pose_cpu, create_dunbrack_sampler_from_database(default_database, device=cpu)
    )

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

    pose_cuda = pose_cpu.to(cuda)
    task_cuda = _repack_task(
        pose_cuda, create_dunbrack_sampler_from_database(default_database, device=cuda)
    )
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

    opth_pose = _small_pose(ubq_pdb, end=10)
    plan = EnergyTensorPlan.from_pose(opth_pose, optimize_hydrogens=True)
    bound_ref = plan.bind(device=cuda, dtype=torch.float32)
    opth_state = plan._state["packing"]
    assert opth_state is not None
    rot_idx = opth_state["conformers"]["rotamer_indices"]
    mixed_state = {
        **opth_state,
        "conformers": {
            **opth_state["conformers"],
            "rotamer_indices": {
                **rot_idx,
                "block_ind_for_rot": torch.as_tensor(
                    rot_idx["block_ind_for_rot"], device=cuda
                ),
                "coord_offset_for_rot": torch.as_tensor(
                    rot_idx["coord_offset_for_rot"], device=cuda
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
    mixed_bound = EnergyTensorPlan({**plan._state, "packing": mixed_state}).bind(
        device=cuda, dtype=torch.float32
    )
    coords = opth_pose.coords.to(cuda)
    torch.testing.assert_close(
        mixed_bound._opth(coords, seed=13),
        bound_ref._opth(coords, seed=13),
        atol=0.0,
        rtol=0.0,
    )
