import gc
import weakref

import numpy
import pytest
import torch

from tmol import fast_relax
import tmol.relax._fast_relax as fast_relax_module
import tmol
from tests.scientific.score import relax_protein, relax_score
from tmol.optimization._minimizers import CartesianMinimizer

from tmol import (
    CartesianRelaxMinimizer,
    KinematicRelaxMinimizer,
    PoseStackBuilder,
    PackerPalette,
    CartesianMoveMap,
    MoveMap,
    EdgeType,
    FoldForest,
    pose_stack_from_file,
)
from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler


@pytest.mark.parametrize("n_poses", [1])
def test_cart_relax_ubq(default_database, ubq_pdb, torch_device, n_poses):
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
    sfxn = relax_score(tmol, default_database, torch_device)

    # CartesianMoveMap with coord_mask=None moves all atoms.
    cart_mm = CartesianMoveMap()
    relax_protein(
        tmol,
        pose_stack,
        sfxn,
        minimizer=CartesianRelaxMinimizer(cart_mm, cuda_graph=True),
        packer_palette=PackerPalette(),
        verbose=True,
    )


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
        score_function = relax_score(tmol, default_database, torch_device)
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
    default_database, erbb2_and_pertuzumab_pdb, torch_device, n_poses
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
    sfxn = relax_score(tmol, default_database, torch_device)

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

    relax_protein(
        tmol,
        pose_stack,
        sfxn,
        minimizer=KinematicRelaxMinimizer(fold_forest=fold_forest, move_map=mm),
        packer_palette=PackerPalette(),
        verbose=True,
    )


def test_fast_relax_for_different_shapes(
    ubq_pdb, erbb2_and_pertuzumab_pdb, default_database, torch_device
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

    p3 = pose_stack_from_file(
        erbb2_and_pertuzumab_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )  # lets pretend residues 100 and 101 are connected.

    pose_stack = PoseStackBuilder.from_poses([p1, p2, p3], device=torch_device)
    sfxn = relax_score(tmol, default_database, torch_device)

    fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True

    relax_protein(
        tmol,
        pose_stack,
        sfxn,
        minimizer=KinematicRelaxMinimizer(fold_forest=fold_forest, move_map=mm),
        packer_palette=PackerPalette(),
        verbose=True,
    )


def test_fast_relax_retains_zero_weight_terms_and_cuda_imposition(
    ubq_pdb, default_database, torch_device
):
    from tmol.optimization._minimizers import CartesianSfxnNetwork
    from tmol.score.constraint._utility import constrain_all_ca

    # Slice without histidine so block_type_ind stays fixed across all stages.
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_start=0, residue_end=20
    )
    pose = constrain_all_ca(pose)
    sfxn = relax_score(tmol, default_database, torch_device)
    sfxn.set_weight(tmol.ScoreType.constraint, 1.0)
    assert not sfxn._retain_zero_weight_terms

    builds = 0
    orig_init = CartesianSfxnNetwork.__init__

    def count_init(self, *args, **kwargs):
        nonlocal builds
        builds += 1
        return orig_init(self, *args, **kwargs)

    CartesianSfxnNetwork.__init__ = count_init
    try:
        out = tmol.fast_relax(
            pose,
            sfxn,
            num_repeats=2,
            seed=0,
            schedule=(
                {
                    "fa_rep_pack_frac": 0.1,
                    "fa_rep_min_frac": 0.2,
                    "cst_frac": 1.0,
                    "min_rtol": 1e-2,
                },
                {
                    "fa_rep_pack_frac": 0.5,
                    "fa_rep_min_frac": 1.0,
                    "cst_frac": 0.0,
                    "min_rtol": 1e-2,
                },
            ),
            release_between_stages=False,
        )
    finally:
        CartesianSfxnNetwork.__init__ = orig_init

    assert builds == 1
    assert not sfxn._retain_zero_weight_terms
    assert torch.isfinite(out.coords).all()

    if torch_device.type == "cuda":
        # Verify CUDA same-types imposition matches the general host-planned path.
        import tmol.pack._pack_rotamers as pr
        from tmol_core.relax import default_relax_task_operation

        task = tmol.PackerTask(pose, PackerPalette())
        default_relax_task_operation(pose, sfxn)(task)
        fast_hits = 0
        orig_fast = pr._impose_top_rotamer_assignments_cuda_same_types

        def count_fast(*args, **kwargs):
            nonlocal fast_hits
            res = orig_fast(*args, **kwargs)
            if res is not None:
                fast_hits += 1
            return res

        pr._impose_top_rotamer_assignments_cuda_same_types = count_fast
        try:
            fast_pose = tmol.pack_rotamers(pose, sfxn, task, seed=0)
        finally:
            pr._impose_top_rotamer_assignments_cuda_same_types = orig_fast
        assert fast_hits == 1

        pr._impose_top_rotamer_assignments_cuda_same_types = lambda *a, **kw: None
        try:
            ref_pose = tmol.pack_rotamers(pose, sfxn, task, seed=0)
        finally:
            pr._impose_top_rotamer_assignments_cuda_same_types = orig_fast

        assert torch.equal(fast_pose.block_type_ind, ref_pose.block_type_ind)
        assert torch.equal(fast_pose.block_coord_offset, ref_pose.block_coord_offset)
        assert torch.allclose(fast_pose.coords, ref_pose.coords, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cold_relax_reuses_graph_across_weight_ramp(ubq_pdb):
    device = torch.device("cuda")
    pose = pose_stack_from_file(ubq_pdb, device=device, residue_end=20)
    score = tmol.beta2016_score_function(device=device)
    captures = []

    class RecordingMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            gc.collect()
            result = super().__call__(current, stage_score, **kwargs)
            module = self.minimizer.network.whole_pose_scoring_module
            graph = module._whole_pose_plan._last_vg[1][0]
            captures.append((graph, module.weights, module.weights.clone()))
            return result

    stream = torch.cuda.current_stream()
    result = fast_relax(
        pose,
        score,
        minimizer=RecordingMinimizer(max_iter=3),
        num_repeats=1,
        seed=0,
        release_between_stages=False,
    )
    gc.collect()
    assert torch.cuda.current_stream() == stream
    assert torch.isfinite(result.coords).all()
    assert len(captures) == 4
    graph, weights, initial = captures[0]
    for current_graph, current_weights, snapshot in captures[1:]:
        assert current_graph is graph and current_weights is weights
        assert torch.count_nonzero(snapshot != initial) == 1
