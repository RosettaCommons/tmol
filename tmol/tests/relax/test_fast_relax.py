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


def test_fast_relax_ramp_constraints_option(ubq_pdb, default_database, torch_device):
    from tmol.score.constraint._utility import constrain_all_ca
    from tmol_core.relax import DEFAULT_RELAX_SCHEDULE, _normalize_schedule

    ramped = _normalize_schedule(
        DEFAULT_RELAX_SCHEDULE, constrain=True, ramp_constraints=True
    )
    flat = _normalize_schedule(
        DEFAULT_RELAX_SCHEDULE, constrain=True, ramp_constraints=False
    )
    disabled = _normalize_schedule(
        DEFAULT_RELAX_SCHEDULE, constrain=False, ramp_constraints=False
    )
    assert [step[2] for step in ramped] == [1.0, 0.5, 0.0, 0.0]
    assert [step[2] for step in flat] == [1.0, 1.0, 1.0, 1.0]
    assert [step[2] for step in disabled] == [0.0, 0.0, 0.0, 0.0]

    pose = constrain_all_ca(
        pose_stack_from_file(ubq_pdb, device=torch_device, residue_end=15)
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    sfxn.set_weight(tmol.ScoreType.constraint, 2.0)

    for ramp, expected in (
        (False, [2.0, 2.0, 2.0, 2.0]),
        (True, [2.0, 1.0, 0.0, 0.0]),
    ):
        seen_cst_weights = []

        class RecordingMinimizer(CartesianRelaxMinimizer):
            def __call__(self, current, stage_score, **kwargs):
                seen_cst_weights.append(
                    float(stage_score.get_weight(tmol.ScoreType.constraint))
                )
                return super().__call__(current, stage_score, **kwargs)

        fast_relax(
            pose,
            sfxn,
            minimizer=RecordingMinimizer(max_iter=2),
            num_repeats=1,
            seed=0,
            ramp_constraints=ramp,
        )
        assert seen_cst_weights == expected


def test_relax_minimizer_forwards_options_and_rejects_unknown(
    ubq_pdb, default_database, torch_device
):
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    pose = pose_stack_from_file(ubq_pdb, device=torch_device, residue_end=15)
    sfxn = relax_score(tmol, default_database, torch_device)

    with pytest.raises(TypeError, match="unexpected option"):
        CartesianRelaxMinimizer(bogus_option=1)(pose, sfxn)
    with pytest.raises(TypeError, match="unexpected option"):
        KinematicRelaxMinimizer(bogus_option=1)(pose, sfxn)

    called_custom_opt = False

    class TrackingLBFGS(LBFGS_Armijo):
        def __init__(self, *args, **kwargs):
            nonlocal called_custom_opt
            called_custom_opt = True
            super().__init__(*args, **kwargs)

    movable_blocks = torch.ones(
        pose.block_type_ind.shape, dtype=torch.bool, device=torch_device
    )
    km = KinematicRelaxMinimizer(
        kin_dtype=torch.float64,
        movable_blocks=movable_blocks,
        optimizer_cls=TrackingLBFGS,
        max_iter=2,
    )
    out = km(pose, sfxn)
    assert called_custom_opt
    assert km.minimizer.kin_dtype == torch.float64
    assert km.minimizer.network.kin_dtype == torch.float64
    assert km.minimizer.movable_blocks is movable_blocks
    assert torch.isfinite(out.coords).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "minimizer_cls", [CartesianRelaxMinimizer, KinematicRelaxMinimizer]
)
def test_fast_relax_outer_graph_capture_count_and_release(ubq_pdb, minimizer_cls):
    device = torch.device("cuda")
    pose = pose_stack_from_file(ubq_pdb, device=device, residue_end=15)
    sfxn = tmol.beta2016_score_function(device=device)

    captures = 0
    orig_begin = torch.cuda.CUDAGraph.capture_begin

    def counted_begin(self, *args, **kwargs):
        nonlocal captures
        captures += 1
        return orig_begin(self, *args, **kwargs)

    torch.cuda.CUDAGraph.capture_begin = counted_begin
    try:
        cached_min = minimizer_cls(cuda_graph=True)
        captures = 0
        out_cached = fast_relax(
            pose,
            sfxn,
            minimizer=cached_min,
            num_repeats=1,
            seed=0,
            release_between_stages=False,
        )
        cached_captures = captures

        captures = 0
        out_released = fast_relax(
            pose,
            sfxn,
            minimizer=minimizer_cls(cuda_graph=True),
            num_repeats=1,
            seed=0,
            release_between_stages=True,
        )
        released_captures = captures
    finally:
        torch.cuda.CUDAGraph.capture_begin = orig_begin

    out_eager = fast_relax(
        pose,
        sfxn,
        minimizer=minimizer_cls(cuda_graph=False),
        num_repeats=1,
        seed=0,
        release_between_stages=True,
    )

    assert cached_captures == 1
    assert released_captures == 4
    torch.testing.assert_close(out_cached.coords, out_released.coords, atol=0, rtol=0)
    torch.testing.assert_close(out_cached.coords, out_eager.coords, atol=0, rtol=0)

    opt = cached_min.minimizer._lbfgs_factory.optimizer
    assert opt is not None and opt._outer_graph_cache is not None
    if minimizer_cls is KinematicRelaxMinimizer:
        topo_refs = cached_min._default_topo_refs
        default_mm = cached_min._default_move_map
        default_ff = cached_min._default_fold_forest
        assert (
            topo_refs is not None and default_mm is not None and default_ff is not None
        )
    cached_min.release_retained_state()
    assert opt._outer_graph_cache is None
    if minimizer_cls is KinematicRelaxMinimizer:
        assert cached_min._default_topo_refs is None
        assert cached_min._default_move_map is None
        assert cached_min._default_fold_forest is None


def test_kinematic_relax_minimizer_invalidates_default_fold_forest_on_chain_id_change(
    dna_pdb, default_database, torch_device
):
    import attrs
    from tests.scientific.execution import torch_pdb_pose

    pose = torch_pdb_pose(dna_pdb, torch_device)
    sfxn = relax_score(tmol, default_database, torch_device)
    km = KinematicRelaxMinimizer(max_iter=1, cuda_graph=False)

    km(pose, sfxn)
    ff_two_chains = km._default_fold_forest
    assert ff_two_chains is not None

    pose_one_chain = attrs.evolve(pose, chain_id=torch.zeros_like(pose.chain_id))
    km(pose_one_chain, sfxn)
    ff_one_chain = km._default_fold_forest
    assert ff_one_chain is not None
    assert ff_one_chain is not ff_two_chains
    expected_one_chain = FoldForest.reasonable_fold_forest(pose_one_chain)
    numpy.testing.assert_array_equal(ff_one_chain.edges, expected_one_chain.edges)
    assert not numpy.array_equal(ff_one_chain.edges, ff_two_chains.edges)

    km.release_retained_state()
    assert km._default_topo_refs is None
    assert km._default_move_map is None
    assert km._default_fold_forest is None


@pytest.mark.parametrize(
    "minimizer_cls", [CartesianRelaxMinimizer, KinematicRelaxMinimizer]
)
def test_relax_minimizers_work_with_torch_lbfgs(
    ubq_pdb, default_database, torch_device, minimizer_cls
):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, residue_end=15)
    sfxn = relax_score(tmol, default_database, torch_device)
    minimizer = minimizer_cls(optimizer_cls=torch.optim.LBFGS, max_iter=1)

    out = minimizer(pose, sfxn, rtol=0.01)
    assert torch.isfinite(out.coords).all()


def test_fast_relax_zero_repeats_returns_clone_and_validates(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, residue_end=12)
    sfxn = relax_score(tmol, default_database, torch_device)

    def fail(*args, **kwargs):
        raise AssertionError("num_repeats=0 must not score, pack, or minimize")

    monkeypatch.setattr(sfxn, "render_whole_pose_scoring_module", fail)
    monkeypatch.setattr(fast_relax_module, "pack_rotamers", fail)

    with pytest.raises(ValueError, match="at least one step"):
        fast_relax(pose, sfxn, num_repeats=0, schedule=[])

    with pytest.warns(UserWarning, match="not 1.0"):
        out = fast_relax(pose, sfxn, num_repeats=0, schedule=[0.5])

    assert out is not pose
    assert out.coords is not pose.coords
    torch.testing.assert_close(out.coords, pose.coords, atol=0, rtol=0)
    torch.testing.assert_close(out.block_type_ind, pose.block_type_ind, atol=0, rtol=0)


@pytest.mark.parametrize(
    "minimizer_cls", [CartesianRelaxMinimizer, KinematicRelaxMinimizer]
)
@pytest.mark.parametrize("release_between_stages", [True, False])
@pytest.mark.parametrize("with_constraints", [False, True])
def test_fast_relax_minimizer_score_reuse_matches_fresh_scoring(
    ubq_pdb,
    default_database,
    torch_device,
    monkeypatch,
    minimizer_cls,
    release_between_stages,
    with_constraints,
):
    from tmol.score.constraint._utility import constrain_all_ca

    # Slice includes His68 so packing can flip histidine tautomers.
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=60,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    if with_constraints:
        pose = constrain_all_ca(pose)
        sfxn.set_weight(tmol.ScoreType.constraint, 1.0)

    schedule = [
        {"fa_rep_pack_frac": 0.1, "fa_rep_min_frac": 0.2, "min_rtol": 1e-2},
        {"fa_rep_pack_frac": 0.5, "fa_rep_min_frac": 1.0, "min_rtol": 1e-2},
    ]

    hits = 0
    orig_reuse = fast_relax_module._TorchRelaxExecution.score_with_minimizer

    def counted_reuse(*args, **kwargs):
        nonlocal hits
        res = orig_reuse(*args, **kwargs)
        if res is not None:
            hits += 1
        return res

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        monkeypatch.setattr(
            fast_relax_module._TorchRelaxExecution,
            "score_with_minimizer",
            staticmethod(counted_reuse),
        )
        out_reused = fast_relax(
            pose,
            sfxn,
            minimizer=minimizer_cls(max_iter=3, cuda_graph=torch_device.type == "cuda"),
            num_repeats=1,
            seed=0,
            schedule=schedule,
            ramp_constraints=with_constraints,
            release_between_stages=release_between_stages,
        )

        monkeypatch.setattr(
            fast_relax_module._TorchRelaxExecution,
            "score_with_minimizer",
            staticmethod(lambda *a, **kw: None),
        )
        out_fresh = fast_relax(
            pose,
            sfxn,
            minimizer=minimizer_cls(max_iter=3, cuda_graph=torch_device.type == "cuda"),
            num_repeats=1,
            seed=0,
            schedule=schedule,
            ramp_constraints=with_constraints,
            release_between_stages=release_between_stages,
        )
    finally:
        torch.set_num_threads(original_threads)

    assert hits == 1
    torch.testing.assert_close(
        out_reused.block_type_ind, out_fresh.block_type_ind, atol=0, rtol=0
    )
    atol = 1e-5 if torch_device.type == "cuda" else 0
    torch.testing.assert_close(out_reused.coords, out_fresh.coords, atol=atol, rtol=0)
    scorer = sfxn.render_whole_pose_scoring_module(out_reused)
    with torch.no_grad():
        s_reused = scorer(out_reused.coords)
        s_fresh = sfxn.render_whole_pose_scoring_module(out_fresh)(out_fresh.coords)
    torch.testing.assert_close(s_reused, s_fresh, atol=atol, rtol=0)


def test_fast_relax_skips_minimizer_score_reuse_with_movable_blocks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=15,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    movable_blocks = torch.zeros(
        pose.block_type_ind.shape, dtype=torch.bool, device=torch_device
    )
    movable_blocks[0, :5] = True

    reuse_results = []
    orig_reuse = fast_relax_module._TorchRelaxExecution.score_with_minimizer

    def record_reuse(*args, **kwargs):
        res = orig_reuse(*args, **kwargs)
        reuse_results.append(res)
        return res

    monkeypatch.setattr(
        fast_relax_module._TorchRelaxExecution,
        "score_with_minimizer",
        staticmethod(record_reuse),
    )

    out = fast_relax(
        pose,
        sfxn,
        minimizer=KinematicRelaxMinimizer(
            movable_blocks=movable_blocks,
            max_iter=2,
            cuda_graph=False,
        ),
        num_repeats=1,
        seed=0,
        schedule=[{"fa_rep_pack_frac": 0.5, "fa_rep_min_frac": 1.0, "min_rtol": 1e-2}],
        release_between_stages=True,
    )
    assert reuse_results == [None]
    assert torch.isfinite(out.coords).all()


def test_fast_relax_rescores_when_release_retained_state_overridden(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=12,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    init_score = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)

    class CorruptingReleaseMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            result = super().__call__(current, stage_score, **kwargs)
            self._last_pose = result
            return result

        def release_retained_state(self):
            # Collapse all atoms to the origin after minimization so the
            # post-release pose is much worse than the input pose.
            self._last_pose.coords.zero_()
            super().release_retained_state()

    reuse_results = []
    orig_reuse = fast_relax_module._TorchRelaxExecution.score_with_minimizer

    def record_reuse(*args, **kwargs):
        res = orig_reuse(*args, **kwargs)
        reuse_results.append(res)
        return res

    monkeypatch.setattr(
        fast_relax_module._TorchRelaxExecution,
        "score_with_minimizer",
        staticmethod(record_reuse),
    )

    out = fast_relax(
        pose,
        sfxn,
        minimizer=CorruptingReleaseMinimizer(max_iter=2, cuda_graph=False),
        num_repeats=1,
        seed=0,
        schedule=[1.0],
        release_between_stages=True,
    )
    assert reuse_results == [None]
    out_score = sfxn.render_whole_pose_scoring_module(out)(out.coords)
    assert torch.all(out_score <= init_score)
    torch.testing.assert_close(out.coords, pose.coords, atol=0, rtol=0)


def test_accept_best_all_winners_preserves_grad_ownership_and_constraints(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    import copy
    import tmol_core.relax as shared_relax
    from tmol.score.constraint._utility import constrain_all_ca

    best = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    cand_coords = best.coords.detach().clone().requires_grad_(True)
    candidate = best.replace(
        coords=cand_coords,
        block_type_ind=best.block_type_ind.clone(),
        block_coord_offset=best.block_coord_offset.clone(),
        pdb_info=copy.deepcopy(best.pdb_info),
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    best_score = torch.tensor([10.0], dtype=torch.float32, device=torch_device)
    cand_score = torch.tensor([1.0], dtype=torch.float32, device=torch_device)

    winner, winner_score = shared_relax.accept_best(
        sfxn, best, best_score, candidate, candidate_score=cand_score
    )
    torch.testing.assert_close(winner_score, cand_score, atol=0, rtol=0)
    assert winner.coords.requires_grad
    winner.coords.sum().backward()
    assert cand_coords.grad is not None
    torch.testing.assert_close(
        cand_coords.grad, torch.ones_like(cand_coords), atol=0, rtol=0
    )

    assert winner.coords is not candidate.coords
    assert winner.block_type_ind is not candidate.block_type_ind
    assert winner.block_coord_offset is not candidate.block_coord_offset
    assert winner.pdb_info is not candidate.pdb_info

    orig_winner_coords = winner.coords.detach().clone()
    orig_winner_bt = winner.block_type_ind.clone()
    orig_winner_off = winner.block_coord_offset.clone()
    orig_winner_bfac = winner.pdb_info.atom_b_factor.copy()
    with torch.no_grad():
        candidate.coords.add_(5.0)
        candidate.block_type_ind.fill_(0)
        candidate.block_coord_offset.fill_(0)
    candidate.pdb_info.atom_b_factor.fill(99.0)
    torch.testing.assert_close(
        winner.coords.detach(), orig_winner_coords, atol=0, rtol=0
    )
    torch.testing.assert_close(winner.block_type_ind, orig_winner_bt, atol=0, rtol=0)
    torch.testing.assert_close(
        winner.block_coord_offset, orig_winner_off, atol=0, rtol=0
    )
    numpy.testing.assert_array_equal(winner.pdb_info.atom_b_factor, orig_winner_bfac)

    # Immutable backend (JAX) all-winners path preserves newly attached constraints.
    constrained_candidate = constrain_all_ca(best.clone_sharing_topology())
    assert best.constraint_set is None
    assert constrained_candidate.constraint_set is not None
    torch_backend = shared_relax.backend_for_pose(best)
    monkeypatch.setattr(type(torch_backend), "is_mutable", False)
    imm_winner, _ = shared_relax.accept_best(
        sfxn, best, best_score, constrained_candidate, candidate_score=cand_score
    )
    assert imm_winner.constraint_set is constrained_candidate.constraint_set


def test_fast_relax_reactivates_removed_fa_ljrep_term(
    ubq_pdb, default_database, torch_device
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    sfxn.remove_term_for_score_type(tmol.ScoreType.fa_ljrep)
    assert float(sfxn.get_weight(tmol.ScoreType.fa_ljrep)) != 0.0
    assert not sfxn.score_type_covered_by_contained_term(tmol.ScoreType.fa_ljrep)

    seen_active = []

    class InspectingMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            seen_active.append(
                stage_score.score_type_covered_by_contained_term(
                    tmol.ScoreType.fa_ljrep
                )
            )
            return super().__call__(current, stage_score, **kwargs)

    out = fast_relax(
        pose,
        sfxn,
        minimizer=InspectingMinimizer(max_iter=1, cuda_graph=False),
        num_repeats=1,
        seed=0,
        schedule=[1.0],
    )
    assert seen_active == [True]
    assert not sfxn.score_type_covered_by_contained_term(tmol.ScoreType.fa_ljrep)
    assert torch.isfinite(out.coords).all()


def test_fast_relax_handles_inference_tensors_and_tensor_options(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    sfxn.set_option("custom_vec", torch.tensor([1.0, 2.0], device=torch_device))
    sfxn.set_option("custom_np", numpy.array([3.0, 4.0]))

    hits = 0
    orig_reuse = fast_relax_module._TorchRelaxExecution.score_with_minimizer

    def counted_reuse(*args, **kwargs):
        nonlocal hits
        res = orig_reuse(*args, **kwargs)
        if res is not None:
            hits += 1
        return res

    monkeypatch.setattr(
        fast_relax_module._TorchRelaxExecution,
        "score_with_minimizer",
        staticmethod(counted_reuse),
    )

    out = fast_relax(
        pose,
        sfxn,
        minimizer=CartesianRelaxMinimizer(max_iter=2, cuda_graph=False),
        num_repeats=1,
        seed=0,
        schedule=[1.0],
        release_between_stages=True,
    )
    assert hits == 1
    assert torch.isfinite(out.coords).all()
    assert not fast_relax_module._options_equal(
        {"a": torch.tensor([1.0, 2.0], device=torch_device)},
        {"a": torch.tensor([1.0, 3.0], device=torch_device)},
    )

    # Under inference_mode, ScoreFunction.clone() keeps reusable non-inference
    # weight tensors while _tensor_version and fast_relax still handle inference
    # tensors cleanly.
    saw_inference_weights = []

    def noop_min(current, stage_score, **kw):
        saw_inference_weights.append(stage_score._weights.is_inference())
        return current

    with torch.inference_mode():
        assert (
            fast_relax_module._tensor_version(torch.zeros(1, device=torch_device))
            is None
        )
        inf_sfxn = relax_score(tmol, default_database, torch_device)
        inf_sfxn.set_option("inf_vec", torch.tensor([1.0, 2.0], device=torch_device))
        inf_out = fast_relax(
            pose,
            inf_sfxn,
            minimizer=noop_min,
            num_repeats=1,
            seed=0,
            schedule=[0.5, 1.0],
        )
        assert saw_inference_weights == [False, False]
        assert torch.isfinite(inf_out.coords).all()


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_fast_relax_score_with_minimizer_matches_caller_grad_mode(
    ubq_pdb, default_database, torch_device, monkeypatch, grad_enabled
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    seen_grad_modes = []

    def grad_sensitive_constraint(atoms, params):
        enabled = torch.is_grad_enabled()
        seen_grad_modes.append(enabled)
        dist = torch.linalg.norm(atoms[:, 0] - atoms[:, 1], dim=-1)
        bias = 100.0 if enabled else 0.0
        return (dist - params[:, 0]) ** 2 + bias

    cs = tmol.ConstraintSet.create_empty(n_poses=pose.n_poses, device=torch_device)
    atoms = torch.tensor(
        [[[0, 0, 0], [0, 1, 0]]], dtype=torch.int32, device=torch_device
    )
    params = torch.tensor([[3.8]], dtype=torch.float32, device=torch_device)
    pose = pose.replace(
        constraint_set=cs.add_constraints(grad_sensitive_constraint, atoms, params)
    )
    sfxn = relax_score(tmol, default_database, torch_device)
    sfxn.set_weight(tmol.ScoreType.constraint, 1.0)

    class GradScopedMinimizer(CartesianRelaxMinimizer):
        def __call__(self, current, stage_score, **kwargs):
            with torch.enable_grad():
                return super().__call__(current, stage_score, **kwargs)

    hits = 0
    orig_reuse = fast_relax_module._TorchRelaxExecution.score_with_minimizer

    def counted_reuse(*args, **kwargs):
        nonlocal hits
        res = orig_reuse(*args, **kwargs)
        if res is not None:
            hits += 1
        return res

    with torch.set_grad_enabled(grad_enabled):
        monkeypatch.setattr(
            fast_relax_module._TorchRelaxExecution,
            "score_with_minimizer",
            staticmethod(counted_reuse),
        )
        seen_grad_modes.clear()
        out_reused = fast_relax(
            pose,
            sfxn,
            minimizer=GradScopedMinimizer(max_iter=2, cuda_graph=False),
            num_repeats=1,
            seed=0,
            schedule=[1.0],
            ramp_constraints=False,
            release_between_stages=True,
        )
        reused_last_grad_mode = seen_grad_modes[-1]

        monkeypatch.setattr(
            fast_relax_module._TorchRelaxExecution,
            "score_with_minimizer",
            staticmethod(lambda *a, **kw: None),
        )
        seen_grad_modes.clear()
        out_fresh = fast_relax(
            pose,
            sfxn,
            minimizer=GradScopedMinimizer(max_iter=2, cuda_graph=False),
            num_repeats=1,
            seed=0,
            schedule=[1.0],
            ramp_constraints=False,
            release_between_stages=True,
        )
        fresh_last_grad_mode = seen_grad_modes[-1]

    assert hits == 1
    assert reused_last_grad_mode is grad_enabled
    assert fresh_last_grad_mode is grad_enabled
    atol = 1e-5 if torch_device.type == "cuda" else 0
    torch.testing.assert_close(out_reused.coords, out_fresh.coords, atol=atol, rtol=0)
