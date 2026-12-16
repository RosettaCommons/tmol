import time
import weakref

import numpy
import pytest
import torch

from tmol import fast_relax
import tmol.relax._fast_relax as fast_relax_module
import tmol_core.relax as shared_relax
from tmol.relax._fast_relax import _graph_mode
from tmol.optimization._minimizers import CartesianMinimizer

from tmol import (
    CartesianRelaxMinimizer,
    KinematicRelaxMinimizer,
    PoseStack,
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    PackerPalette,
    CartesianMoveMap,
    MoveMap,
    EdgeType,
    FoldForest,
    pose_stack_from_file,
)
from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler


@pytest.mark.parametrize("grow", [False, True])
def test_accept_best_with_different_atom_counts(
    default_database, torch_device, monkeypatch, grow
):
    """Packing can change atom counts without changing every pose's winner."""
    from tmol import extended_pose_stack_from_sequences

    small = extended_pose_stack_from_sequences(["AGA", "AGA"], device=torch_device)
    large = extended_pose_stack_from_sequences(["AKA", "AKA"], device=torch_device)
    small_width = small.coords.shape[1]
    # Both alternatives must use one catalog, as they do after packing.
    combined = PoseStackBuilder.from_poses([small, large], device=torch_device)
    small, large = (
        PoseStackBuilder.from_poses(
            [combined.split(i), combined.split(i + 1)], device=torch_device
        )
        for i in (0, 2)
    )
    import attrs

    small = attrs.evolve(
        small,
        coords=small.coords[:, :small_width],
        pdb_info=attrs.evolve(
            small.pdb_info,
            atom_occupancy=small.pdb_info.atom_occupancy[:, :small_width],
            atom_b_factor=small.pdb_info.atom_b_factor[:, :small_width],
        ),
    )
    assert small.coords.shape[1] < large.coords.shape[1]
    assert small.packed_block_types is large.packed_block_types
    best, candidate = (small, large) if grow else (large, small)
    # distinct b-factors show which pose each row's pdb_info came from
    best, candidate = (
        attrs.evolve(
            pose,
            pdb_info=attrs.evolve(
                pose.pdb_info,
                atom_b_factor=numpy.full_like(pose.pdb_info.atom_b_factor, b_factor),
            ),
        )
        for pose, b_factor in ((best, 1.0), (candidate, 2.0))
    )
    original_best = best.coords.clone()
    original_candidate = candidate.coords.clone()
    sfxn = ScoreFunction(param_db=default_database, device=torch_device)
    monkeypatch.setattr(
        sfxn,
        "render_whole_pose_scoring_module",
        lambda pose: lambda coords: coords.new_tensor([1.0, 3.0]),
    )
    result, scores = shared_relax.accept_best(
        sfxn, best, best.coords.new_tensor([2.0, 2.0]), candidate
    )
    torch.testing.assert_close(scores, best.coords.new_tensor([1.0, 2.0]))
    for row, expected in ((0, candidate), (1, best)):
        for name in (
            "block_type_ind",
            "block_type_ind64",
            "block_coord_offset",
            "block_coord_offset64",
        ):
            torch.testing.assert_close(
                getattr(result, name)[row], getattr(expected, name)[row]
            )
        torch.testing.assert_close(
            result.coords[row, : expected.coords.shape[1]], expected.coords[row]
        )
        assert not bool(result.coords[row, expected.coords.shape[1] :].any())
        for name in ("atom_occupancy", "atom_b_factor"):
            merged = getattr(result.pdb_info, name)
            expected_info = getattr(expected.pdb_info, name)[row]
            assert merged.shape[1] == result.coords.shape[1]
            numpy.testing.assert_equal(merged[row, : len(expected_info)], expected_info)
            assert not merged[row, len(expected_info) :].any()
    torch.testing.assert_close(best.coords, original_best)
    torch.testing.assert_close(candidate.coords, original_candidate)


def get_relax_sfxn(default_database, torch_device):
    sfxn = ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 1.0)
    sfxn.set_weight(ScoreType.fa_elec, 1.0)
    sfxn.set_weight(ScoreType.hbond, 1.0)
    sfxn.set_weight(ScoreType.hbond, 1.0)
    sfxn.set_weight(ScoreType.lk_ball_iso, -0.38)
    sfxn.set_weight(ScoreType.lk_ball, 0.92)
    sfxn.set_weight(ScoreType.lk_bridge, -0.33)
    sfxn.set_weight(ScoreType.lk_bridge_uncpl, -0.33)
    sfxn.set_weight(ScoreType.dunbrack_rot, 0.76)
    sfxn.set_weight(ScoreType.dunbrack_rotdev, 0.69)
    sfxn.set_weight(ScoreType.dunbrack_semirot, 0.78)
    sfxn.set_weight(ScoreType.cart_lengths, 0.5)
    sfxn.set_weight(ScoreType.cart_angles, 0.5)
    sfxn.set_weight(ScoreType.cart_torsions, 0.5)
    sfxn.set_weight(ScoreType.cart_impropers, 0.5)
    sfxn.set_weight(ScoreType.cart_hxltorsions, 0.5)
    sfxn.set_weight(ScoreType.omega, 0.48)
    sfxn.set_weight(ScoreType.rama, 1.0)
    sfxn.set_weight(ScoreType.ref, 1.0)
    sfxn.set_weight(ScoreType.disulfide, 1.0)

    return sfxn


class _MinimizerChosen(Exception):
    pass


def test_fast_relax_defaults_to_cartesian(
    default_database, ubq_pdb, torch_device, monkeypatch
):
    """Without a minimizer, fast_relax minimizes every atom coordinate."""
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    chosen = []

    def make(*args, **kwargs):
        chosen.append((args, kwargs))
        raise _MinimizerChosen

    monkeypatch.setattr(shared_relax, "CartesianRelaxMinimizer", make)
    with pytest.raises(_MinimizerChosen):
        fast_relax(pose_stack, get_relax_sfxn(default_database, torch_device))
    assert chosen == [((), {})]


def test_relax_minimizers_reject_the_other_move_map(ubq_pdb, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    with pytest.raises(TypeError, match="needs a CartesianMoveMap"):
        CartesianRelaxMinimizer(MoveMap.from_pose_stack(pose_stack))
    with pytest.raises(TypeError, match="needs a MoveMap"):
        KinematicRelaxMinimizer(move_map=CartesianMoveMap())


def test_kinematic_relax_default_move_map(ubq_pdb, torch_device):
    """Without a move map, every mainchain/sidechain torsion and jump moves."""
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    settings = {"rtol": 0.02, "patience": 3}
    minimizer = KinematicRelaxMinimizer(max_iter=7, optimizer_kwargs=settings)
    seen = []

    def record(pose, sfxn, fold_forest, move_map, **kwargs):
        seen.append((move_map, kwargs["optimizer_kwargs"]))
        return pose

    minimizer.minimizer = record
    minimizer(pose_stack, None, rtol=0.005)
    ((move_map, options),) = seen
    assert options["max_iter"] == 7
    assert options["patience"] == 3
    assert options["rtol"] == 0.005
    assert settings == {"rtol": 0.02, "patience": 3}
    assert move_map.move_all_mc and move_map.move_all_sc and move_map.move_all_jumps


def test_relax_minimizer_graph_mode(ubq_pdb, torch_device):
    """None replays CUDA graphs on CUDA poses and runs CPU poses eagerly."""
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    assert _graph_mode(None, pose_stack) == (torch_device.type == "cuda")
    assert _graph_mode(True, pose_stack)
    assert not _graph_mode(False, pose_stack)


@pytest.mark.parametrize("n_poses", [1])
def test_fast_relax_ubq(default_database, ubq_pdb, dun_sampler, torch_device, n_poses):
    # if torch_device == torch.device("cpu"):
    #     return

    p = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    pose_stack = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    sfxn = get_relax_sfxn(default_database, torch_device)

    def task_op(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)

        fixed_sampler = FixedAAChiSampler()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(fixed_sampler)
        task.add_conformer_sampler(IncludeCurrentSampler())

    start_time = time.perf_counter()

    # Now let's run fast_relax with the default (Cartesian) minimizer
    verbose = True
    new_pose_stack = fast_relax(
        pose_stack,
        sfxn,
        task_operations=[task_op],
        num_repeats=1,
        verbose=verbose,
    )

    if torch_device == torch.device("cuda"):
        torch.cuda.synchronize()
    stop_time = time.perf_counter()
    assert new_pose_stack
    assert isinstance(new_pose_stack, PoseStack)

    elapsed_time = stop_time - start_time

    print(f"1ubq {n_poses} FastRelax Execution time: {elapsed_time:.6f} seconds")


@pytest.mark.parametrize("n_poses", [1])
def test_kin_fast_relax_ubq(
    default_database, ubq_pdb, dun_sampler, torch_device, n_poses
):
    # if torch_device == torch.device("cpu"):
    #     return

    p = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        ligand_hydrogens="input",
    )

    pose_stack = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    sfxn = get_relax_sfxn(default_database, torch_device)

    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True

    palette = PackerPalette()
    fold_forest = FoldForest.reasonable_fold_forest(pose_stack)

    def task_op(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)

        fixed_sampler = FixedAAChiSampler()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(fixed_sampler)
        task.add_conformer_sampler(IncludeCurrentSampler())

    start_time = time.perf_counter()

    # Now let's run fast_relax
    verbose = True
    new_pose_stack = fast_relax(
        pose_stack,
        sfxn,
        minimizer=KinematicRelaxMinimizer(fold_forest=fold_forest, move_map=mm),
        packer_palette=palette,
        task_operations=[task_op],
        num_repeats=1,
        verbose=verbose,
    )

    if torch_device == torch.device("cuda"):
        torch.cuda.synchronize()
    stop_time = time.perf_counter()
    assert new_pose_stack
    assert isinstance(new_pose_stack, PoseStack)

    elapsed_time = stop_time - start_time

    print(f"1ubq {n_poses} FastRelax Execution time: {elapsed_time:.6f} seconds")


@pytest.mark.parametrize("n_poses", [1])
def test_cart_relax_ubq(default_database, ubq_pdb, dun_sampler, torch_device, n_poses):
    """Cartesian fast-relax on ubiquitin using CartesianSfxnNetwork.

    Exercise the default Cartesian minimizer with CUDA graph capture.
    """
    if torch_device == torch.device("cpu"):
        pytest.skip("CUDA only test")

    p = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    pose_stack = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    sfxn = get_relax_sfxn(default_database, torch_device)

    # CartesianMoveMap with coord_mask=None moves all atoms.
    cart_mm = CartesianMoveMap()
    palette = PackerPalette()

    def task_op(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)

        fixed_sampler = FixedAAChiSampler()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(fixed_sampler)
        task.add_conformer_sampler(IncludeCurrentSampler())

    start_time = time.perf_counter()

    verbose = True
    new_pose_stack = fast_relax(
        pose_stack,
        sfxn,
        minimizer=CartesianRelaxMinimizer(cart_mm, cuda_graph=True),
        packer_palette=palette,
        task_operations=[task_op],
        num_repeats=1,
        verbose=verbose,
    )

    torch.cuda.synchronize()
    stop_time = time.perf_counter()

    assert new_pose_stack
    assert isinstance(new_pose_stack, PoseStack)

    elapsed_time = stop_time - start_time

    print(f"1ubq {n_poses} CartRelax Execution time: {elapsed_time:.6f} seconds")


def test_fast_relax_releases_minimizer_state_between_packing_stages(
    default_database, ubq_pdb, dun_sampler, torch_device, monkeypatch
):
    """Preserve pack/min results while releasing prior minimization storage."""
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=8,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    palette = PackerPalette()
    schedule = [0.2, 1.0]
    optimizer_kwargs = {
        "max_iter": 1,
        "fixed_iterations": True,
        "gradtol": 0.0,
        "atol": 0.0,
        "rtol": 0.0,
    }

    def task_op(task):
        task.restrict_to_repacking()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(FixedAAChiSampler())
        task.add_conformer_sampler(IncludeCurrentSampler())

    reference_coordinates = []

    class RecordingMinimizer:
        def __init__(self, release_between_stages):
            self.minimizer = CartesianMinimizer(cuda_graph=torch_device.type == "cuda")
            self.release_between_stages = release_between_stages
            self.energies = []
            self.gradients = []
            self.released_allocations = []
            self.network_refs = []
            self.optimizer_refs = []

        def __call__(self, current, score_function, *, verbose):
            result = self.minimizer(
                current,
                score_function,
                optimizer_kwargs=optimizer_kwargs,
            )
            network = self.minimizer.network
            self.network_refs.append(weakref.ref(network))
            self.optimizer_refs.append(weakref.ref(self.minimizer.optimizer))
            # Compare scorer values and derivatives at identical coordinates: CUDA
            # minimization roundoff changes gradients even for equivalent scorers.
            minimized_coords = network.masked_coords.detach().clone()
            stage = len(self.energies)
            if stage == len(reference_coordinates):
                reference_coordinates.append(minimized_coords.clone())
            with torch.no_grad():
                network.masked_coords.copy_(reference_coordinates[stage])
            network.zero_grad()
            energy = network()
            energy.sum().backward()
            self.energies.append(energy.detach().clone())
            self.gradients.append(network.masked_coords.grad.detach().clone())
            with torch.no_grad():
                network.masked_coords.copy_(minimized_coords)
            return result

        def release_retained_state(self):
            if not self.release_between_stages:
                return
            self.minimizer.release_retained_state()
            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
                self.released_allocations.append(
                    torch.cuda.memory_allocated(torch_device)
                )

    original_pack_rotamers = fast_relax_module.pack_rotamers

    def run(release_between_stages):
        assignments = []
        pack_entry_allocations = []

        def record_pack(current, score_function, task, verbose=False):
            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
                pack_entry_allocations.append(torch.cuda.memory_allocated(torch_device))
            packed = original_pack_rotamers(
                current, score_function, task, verbose=verbose
            )
            assignments.append(
                (packed.block_type_ind.detach().clone(), packed.coords.detach().clone())
            )
            return packed

        monkeypatch.setattr(fast_relax_module, "pack_rotamers", record_pack)
        score_function = get_relax_sfxn(default_database, torch_device)
        minimizer = RecordingMinimizer(release_between_stages)
        torch.manual_seed(742)
        result = fast_relax(
            pose,
            score_function,
            minimizer=minimizer,
            packer_palette=palette,
            task_operations=[task_op],
            num_repeats=1,
            schedule=schedule,
        )
        return result, assignments, minimizer, pack_entry_allocations

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        retained_result, retained_assignments, retained, _ = run(False)
        retained.minimizer.release_retained_state()
        released_result, released_assignments, released, pack_allocations = run(True)
    finally:
        torch.set_num_threads(original_threads)

    # CUDA atomic reductions vary even between identical retained-state runs.
    # Allow float32 coordinate rounding; discrete assignments remain exact.
    coord_atol = 1e-6 if torch_device.type == "cuda" else 0
    torch.testing.assert_close(
        released_result.coords, retained_result.coords, rtol=0, atol=coord_atol
    )
    assert len(released_assignments) == len(retained_assignments) == len(schedule)
    for released_assignment, retained_assignment in zip(
        released_assignments, retained_assignments
    ):
        torch.testing.assert_close(
            released_assignment[0], retained_assignment[0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            released_assignment[1], retained_assignment[1], rtol=0, atol=coord_atol
        )
    for released_energy, retained_energy in zip(released.energies, retained.energies):
        torch.testing.assert_close(
            released_energy, retained_energy, rtol=1e-6, atol=1e-6
        )
    for released_gradient, retained_gradient in zip(
        released.gradients, retained.gradients
    ):
        torch.testing.assert_close(
            released_gradient, retained_gradient, rtol=1e-5, atol=1e-5
        )

    assert released.minimizer.network is None
    assert released.minimizer.optimizer is None
    assert all(reference() is None for reference in released.network_refs)
    assert all(reference() is None for reference in released.optimizer_refs)
    if torch_device.type == "cuda":
        assert len(pack_allocations) == len(schedule)
        assert len(released.released_allocations) == len(schedule)
        assert (
            max(pack_allocations) - min(pack_allocations) < 2 * 1024**2
        ), pack_allocations
        assert (
            max(released.released_allocations) - min(released.released_allocations)
            < 2 * 1024**2
        ), released.released_allocations


@pytest.mark.parametrize("n_poses", [1])
def test_fast_relax_pertuz(
    default_database, erbb2_and_pertuzumab_pdb, dun_sampler, torch_device, n_poses
):
    if torch_device == torch.device("cpu"):
        pytest.skip("CUDA only test")

    res_not_connected = torch.zeros(
        (1, 564 - 9 + 214 + 216 + 6, 2), dtype=torch.bool, device=torch_device
    )
    res_not_connected[0, 100, 1] = True
    res_not_connected[0, 101, 0] = True

    p = pose_stack_from_file(
        erbb2_and_pertuzumab_pdb,
        device=torch_device,
        res_not_connected=res_not_connected,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    pose_stack = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    sfxn = get_relax_sfxn(default_database, torch_device)

    edges = numpy.array(
        [
            [EdgeType.root_jump, -1, 0, 0],
            [EdgeType.polymer, 0, 100, 0],
            [EdgeType.jump, 0, 101, 0],
            [EdgeType.polymer, 101, 563 - 9, 0],
            [EdgeType.jump, 0, 563 - 9 + 1, 1],
            [EdgeType.jump, 0, 563 - 9 + 214 + 1, 2],
            [EdgeType.polymer, 563 - 9 + 1, 563 - 9 + 214, 0],
            [EdgeType.polymer, 563 - 9 + 214 + 1, 563 - 9 + 214 + 216 + 6, 0],
        ],
        dtype=numpy.int32,
    )
    edges = numpy.tile(edges, (n_poses, 1, 1)).reshape(n_poses, -1, 4)

    fold_forest = FoldForest.from_edges(edges)
    mm = MoveMap.from_pose_stack(pose_stack)
    # keep Jump 0 fixed, as this is the jump connecting the ends of the missing loop and we don't want that moving
    mm.set_move_all_jump_dofs_for_jump(
        torch.arange(n_poses, dtype=torch.int64, device=torch_device), 1
    )
    mm.set_move_all_jump_dofs_for_jump(
        torch.arange(n_poses, dtype=torch.int64, device=torch_device), 2
    )
    mm.move_all_named_torsions = True

    palette = PackerPalette()

    def task_op(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)

        fixed_sampler = FixedAAChiSampler()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(fixed_sampler)
        task.add_conformer_sampler(IncludeCurrentSampler())

    start_time = time.perf_counter()

    verbose = True
    new_pose_stack = fast_relax(
        pose_stack,
        sfxn,
        minimizer=KinematicRelaxMinimizer(fold_forest=fold_forest, move_map=mm),
        packer_palette=palette,
        task_operations=[task_op],
        num_repeats=1,
        verbose=verbose,
    )

    if torch_device == torch.device("cuda"):
        torch.cuda.synchronize()
    stop_time = time.perf_counter()

    assert new_pose_stack
    assert isinstance(new_pose_stack, PoseStack)

    elapsed_time = stop_time - start_time

    print(f"1s78 {n_poses} FastRelax Execution time: {elapsed_time:.6f} seconds")


def test_fast_relax_for_different_shapes(
    ubq_pdb, erbb2_and_pertuzumab_pdb, default_database, dun_sampler, torch_device
):
    if torch_device == torch.device("cpu"):
        pytest.skip("CUDA only test")

    res_not_connected = torch.zeros((1, 40, 2), dtype=torch.bool, device=torch_device)
    res_not_connected[0, 0, 0] = True
    res_not_connected[0, 39, 1] = True

    p1 = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=10,
        residue_end=50,
        res_not_connected=res_not_connected,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    p2 = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    res_not_connected3 = torch.zeros(
        (1, 564 - 9 + 214 + 216 + 6, 2), dtype=torch.bool, device=torch_device
    )
    res_not_connected3[0, 100, 1] = True
    res_not_connected3[0, 101, 0] = True

    p3 = pose_stack_from_file(
        erbb2_and_pertuzumab_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )  # lets pretend residues 100 and 101 are connected.

    pose_stack = PoseStackBuilder.from_poses([p1, p2, p3], device=torch_device)
    sfxn = get_relax_sfxn(default_database, torch_device)

    fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True

    palette = PackerPalette()

    def task_op(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)

        fixed_sampler = FixedAAChiSampler()
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(fixed_sampler)
        task.add_conformer_sampler(IncludeCurrentSampler())

    start_time = time.perf_counter()

    verbose = True
    new_pose_stack = fast_relax(
        pose_stack,
        sfxn,
        minimizer=KinematicRelaxMinimizer(fold_forest=fold_forest, move_map=mm),
        packer_palette=palette,
        task_operations=[task_op],
        num_repeats=1,
        verbose=verbose,
    )

    if torch_device == torch.device("cuda"):
        torch.cuda.synchronize()
    assert new_pose_stack
    assert isinstance(new_pose_stack, PoseStack)

    stop_time = time.perf_counter()

    elapsed_time = stop_time - start_time

    print(
        f"Three differently-shaped PDBs relaxed; Execution time: {elapsed_time:.6f} seconds"
    )


def test_constraint_ramp_uses_original_weight(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=5, optimize_hydrogens=False
    )
    sfxn = get_relax_sfxn(default_database, torch_device)
    sfxn.set_weight(ScoreType.constraint, 2.0)
    rep_start = float(sfxn.get_weight(ScoreType.fa_ljrep))
    seen = []

    def step(pose_stack, sfxn, cst_weight, fa_rep_min_weight, **kwargs):
        seen.append(cst_weight)
        sfxn.set_weight(ScoreType.constraint, cst_weight)
        sfxn.set_weight(ScoreType.fa_ljrep, fa_rep_min_weight)
        return pose_stack

    def accept(sfxn, best_pose, best_score, candidate, verbose):
        assert float(sfxn.get_weight(ScoreType.constraint)) == 2.0
        assert float(sfxn.get_weight(ScoreType.fa_ljrep)) == rep_start
        return best_pose, best_score

    monkeypatch.setattr(shared_relax, "accept_best", accept)
    monkeypatch.setattr(shared_relax, "relax_pack_min_step", step)
    schedule = [
        {"fa_rep_pack_frac": 0.5, "fa_rep_min_frac": 0.5, "cst_frac": frac}
        for frac in (0.5, 0.25, 0.0)
    ]
    with pytest.warns(UserWarning, match="Final schedule step"):
        fast_relax(pose, sfxn, schedule=schedule, num_repeats=1)
    assert seen == [1.0, 0.5, 0.0]
    assert float(sfxn.get_weight(ScoreType.constraint)) == 2.0

    def fail(pose_stack, sfxn, **kwargs):
        sfxn.set_weight(ScoreType.fa_ljrep, 0.25)
        sfxn.set_weight(ScoreType.constraint, 0.25)
        raise RuntimeError("interrupted minimization")

    monkeypatch.setattr(shared_relax, "relax_pack_min_step", fail)
    with pytest.raises(RuntimeError, match="interrupted minimization"):
        fast_relax(pose, sfxn, schedule=[1.0], num_repeats=1)
    assert float(sfxn.get_weight(ScoreType.fa_ljrep)) == rep_start
    assert float(sfxn.get_weight(ScoreType.constraint)) == 2.0
