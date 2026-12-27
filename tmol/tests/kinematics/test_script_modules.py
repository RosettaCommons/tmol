import attr
import pytest
import typing
import numpy

import torch

from tmol import PoseStack, PoseStackBuilder, PackedBlockTypes
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.io._canonical import (
    _canonical_form_from_pdb,
    _default_canonical_ordering,
    _default_packed_block_types,
)
from tmol.types._torch import Tensor

from tmol import FoldForest, EdgeType, MoveMap
from tmol.kinematics import (
    BondDOFTypes,
    NodeType,
    PoseStackKinematicsModule,
    inverseKin,
    set_named_torsions,
    torsion_labels,
)
from tmol.kinematics._kinematics import (
    KinForest,
    KinForestScanOrdering,
    MinimizerMap,
)
from tmol_core.chemical import Torsion, UnresolvedAtom
from tmol_core.chemical.restypes import RefinedResidueType
from tmol_core.pose.query import get_named_torsions

from tmol.kinematics.compiled._compiled_ops import (
    _forward_with_ht_batched_op,
    _forward_with_ht_op,
    _kin_deriv_batched_op,
    _kin_deriv_op,
)
from tmol.tests import requires_cuda


def kop_gradcheck_report(kop, start_dofs, eps=2e-3, atol=1e-5, rtol=1e-3):
    # we only minimize the "rbdel" dofs
    minimizable_dofs = start_dofs[:, :6]

    def eval_kin(dofs_x):
        dofsfull = start_dofs.clone()
        dofsfull[:, :6] = dofs_x
        return kop(dofsfull)

    # fd allow a small nondeterminism tolerance
    torch.autograd.gradcheck(
        eval_kin, minimizable_dofs, atol=atol, rtol=rtol, nondet_tol=1e-6
    )


def kincoords_and_dofs_for_pose_stack_system(
    pose_stack: PoseStack, kinematics_module: PoseStackKinematicsModule, torch_device
):
    kinforest = kinematics_module.kmd.forest

    kincoords = torch.zeros(
        (kinematics_module.kmd.forest.id.shape[0], 3),
        dtype=torch.float64,
        device=torch_device,
    )
    kincoords[1:] = pose_stack.coords.view(-1, 3)[
        kinematics_module.kmd.forest.id[1:]
    ].to(torch.float64)

    dofs = inverseKin(kinforest, kincoords, requires_grad=True)
    return kincoords, dofs


def coord_weights_for_device(torch_device):
    return (torch.arange(3, dtype=torch.float32, device=torch_device) + 1).unsqueeze(0)


@pytest.fixture
def coord_weights(torch_device):
    # Look: the backward pass assumes the stride for the dVdx is not 0.
    # If we sum the coordinates and then run backwards, then the stride gets
    # set to 0 because x y and z all have the same dVdx and so torch colapses
    # that dimension.
    # This is a very reasonable assumption because no one is ever going to
    # want "minimize the xyz coordinates towards negative infinity" -- it is
    # biologically meaningless. So, in the absence of some real function of
    # energy from coordinates in this unit test, we have to come up with
    # something else that will do: thus, we will weight the coordinates
    # arbitrarily
    return coord_weights_for_device(torch_device)


@pytest.fixture
def pose_stack_system1(
    ubq_pdb: str, torch_device: torch.device
) -> typing.Tuple[PoseStack, FoldForest]:
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, ubq_pdb, torch_device, residue_start=0, residue_end=2
    )
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)
    # ff_roots = numpy.full((1,), 0, dtype=int)  # residue 0 is the root
    ff_n_edges = numpy.full(
        (1,), 1, dtype=int
    )  # one edge for the single Pose in the PoseStack
    ff_edges = numpy.zeros((1, 2, 4), dtype=int)
    ff_edges[0, 0, 0] = EdgeType.root_jump
    ff_edges[0, 0, 1] = -1
    ff_edges[0, 0, 2] = 0
    ff_edges[0, 1, 0] = EdgeType.polymer
    ff_edges[0, 1, 1] = 0
    ff_edges[0, 1, 2] = 1

    fold_forest = FoldForest(
        max_n_edges=1,
        n_edges=ff_n_edges,
        edges=ff_edges,
    )
    return pose_stack, fold_forest


@pytest.fixture
def pose_stack_gradcheck_test_system1(
    pose_stack_system1: typing.Tuple[PoseStack, FoldForest], torch_device: torch.device
) -> typing.Tuple[
    PoseStack,
    PoseStackKinematicsModule,
    Tensor[torch.float64][:, 3],
    Tensor[torch.float64],
]:
    pose_stack, fold_forest = pose_stack_system1

    kinematics_module = PoseStackKinematicsModule(
        pose_stack,
        fold_forest,
    )
    kincoords, dofs = kincoords_and_dofs_for_pose_stack_system(
        pose_stack, kinematics_module, torch_device
    )

    return (pose_stack, kinematics_module, kincoords, dofs)


@pytest.fixture
def pose_stack_system2(
    ubq_pdb: str, torch_device: torch.device
) -> typing.Tuple[PoseStack, FoldForest]:
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, ubq_pdb, torch_device, residue_start=0, residue_end=6
    )
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    # capital letter H fold forest
    # "*" designates the root-jump residue
    #
    # 0       3
    # ^       ^
    # |       |
    # 1* ---> 4
    # |       |
    # v       v
    # 2       5
    ff_edges = numpy.zeros((1, 6, 4), dtype=int)
    ff_edges[0, 0, 0] = EdgeType.polymer
    ff_edges[0, 0, 1] = 1
    ff_edges[0, 0, 2] = 0

    ff_edges[0, 1, 0] = EdgeType.polymer
    ff_edges[0, 1, 1] = 1
    ff_edges[0, 1, 2] = 2

    ff_edges[0, 2, 0] = EdgeType.jump
    ff_edges[0, 2, 1] = 1
    ff_edges[0, 2, 2] = 4

    ff_edges[0, 3, 0] = EdgeType.polymer
    ff_edges[0, 3, 1] = 4
    ff_edges[0, 3, 2] = 3

    ff_edges[0, 4, 0] = EdgeType.polymer
    ff_edges[0, 4, 1] = 4
    ff_edges[0, 4, 2] = 5

    ff_edges[0, 5, 0] = EdgeType.root_jump
    ff_edges[0, 5, 1] = -1
    ff_edges[0, 5, 2] = 1

    fold_forest = FoldForest.from_edges(ff_edges)
    return pose_stack, fold_forest


@pytest.fixture
def pose_stack_gradcheck_test_system2(
    pose_stack_system2: typing.Tuple[PoseStack, FoldForest], torch_device: torch.device
) -> typing.Tuple[
    PoseStack,
    PoseStackKinematicsModule,
    Tensor[torch.float64][:, 3],
    Tensor[torch.float64],
]:
    pose_stack, fold_forest = pose_stack_system2

    kinematics_module = PoseStackKinematicsModule(
        pose_stack,
        fold_forest,
    )
    kincoords, dofs = kincoords_and_dofs_for_pose_stack_system(
        pose_stack, kinematics_module, torch_device
    )

    return (pose_stack, kinematics_module, kincoords, dofs)


def test_pose_stack_kinematics_module_smoke(
    pose_stack_gradcheck_test_system1,
    torch_backward_coverage,
    coord_weights,
    torch_device,
):
    """Smoke test of kinematic operation with backward-pass code coverage."""
    _1, kinematics_module, _2, dofs = pose_stack_gradcheck_test_system1

    coords = kinematics_module(dofs.raw)
    coords.register_hook(torch_backward_coverage)

    total = torch.sum(coord_weights * coords[:, :])
    total.backward()

    assert dofs.raw.grad is not None


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed(
    pose_stack_gradcheck_test_system1, coord_weights, torch_device
):
    pose_stack, kinematics_module, kincoords, dofs = pose_stack_gradcheck_test_system1

    torch.random.manual_seed(1663)
    start_dofs = (
        (dofs.raw + ((torch.rand_like(dofs.raw) - 0.5) * 0.01))
        .clone()
        .detach()
        .requires_grad_(True)
    )

    def func(dofs):
        return torch.sum(coord_weights * kinematics_module(dofs)[:, :])

    kop_gradcheck_report(func, start_dofs)


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed2(
    pose_stack_gradcheck_test_system2, coord_weights, torch_device
):
    pose_stack, kinematics_module, kincoords, dofs = pose_stack_gradcheck_test_system2

    torch.random.manual_seed(1663)
    start_dofs = (
        (dofs.raw + ((torch.rand_like(dofs.raw) - 0.5) * 0.01))
        .clone()
        .detach()
        .requires_grad_(True)
    )

    def func(dofs):
        return torch.sum(coord_weights * kinematics_module(dofs)[:, :])

    kop_gradcheck_report(func, start_dofs)


def test_pose_stack_kinematic_torch_op_gradcheck(
    pose_stack_gradcheck_test_system1, torch_device
):
    pose_stack, kinematics_module, kincoords, dofs = pose_stack_gradcheck_test_system1
    kop_gradcheck_report(kinematics_module, dofs.raw)


@requires_cuda
def test_pose_stack_kinematics_op_device(pose_stack_system1, torch_device):
    if torch_device.type != "cpu":
        return
    cpu_device = torch_device
    cuda_device = torch.device("cuda")

    cpu_pose_stack, fold_forest = pose_stack_system1
    cpu_kinematics_module = PoseStackKinematicsModule(
        cpu_pose_stack,
        fold_forest,
    )

    cpu_pbt = cpu_pose_stack.packed_block_types
    cuda_packed_block_types = PackedBlockTypes.from_restype_list(
        cpu_pbt.chem_db,
        cpu_pbt.restype_set,
        cpu_pbt.active_block_types,
        device=cuda_device,
    )

    def _to_cuda(x):
        return x.to(cuda_device)

    # TO DO: make moving a PoseStack to the device more efficient!

    cuda_pose_stack = PoseStack(
        packed_block_types=cuda_packed_block_types,
        coords=_to_cuda(cpu_pose_stack.coords),
        block_coord_offset=_to_cuda(cpu_pose_stack.block_coord_offset),
        block_coord_offset64=_to_cuda(cpu_pose_stack.block_coord_offset64),
        inter_residue_connections=_to_cuda(cpu_pose_stack.inter_residue_connections),
        inter_residue_connections64=_to_cuda(
            cpu_pose_stack.inter_residue_connections64
        ),
        inter_block_bondsep=_to_cuda(cpu_pose_stack.inter_block_bondsep),
        block_type_ind=_to_cuda(cpu_pose_stack.block_type_ind),
        block_type_ind64=_to_cuda(cpu_pose_stack.block_type_ind64),
        chain_id=_to_cuda(cpu_pose_stack.chain_id),
        chain_id64=_to_cuda(cpu_pose_stack.chain_id64),
        pdb_info=cpu_pose_stack.pdb_info,
        constraint_set=cpu_pose_stack.constraint_set,
        device=cuda_device,
    )
    cuda_kinematics_module = PoseStackKinematicsModule(
        cuda_pose_stack,
        fold_forest,
    )

    cpu_kincoords, cpu_dofs = kincoords_and_dofs_for_pose_stack_system(
        cpu_pose_stack, cpu_kinematics_module, cpu_device
    )
    cuda_kincoords, cuda_dofs = kincoords_and_dofs_for_pose_stack_system(
        cuda_pose_stack, cuda_kinematics_module, cuda_device
    )

    assert cpu_kinematics_module.kmd.forest.id.device.type == "cpu"
    assert cuda_kinematics_module.kmd.forest.id.device.type == "cuda"

    # backwards scans/nodes/gens:
    torch.testing.assert_close(
        cpu_kinematics_module.nodes_b, cuda_kinematics_module.nodes_b.to(cpu_device)
    )
    torch.testing.assert_close(
        cpu_kinematics_module.scans_b, cuda_kinematics_module.scans_b.to(cpu_device)
    )
    torch.testing.assert_close(
        cpu_kinematics_module.gens_b, cuda_kinematics_module.gens_b
    )

    # Passing tensors of incorrect device for op errors
    with pytest.raises(RuntimeError):
        cpu_kinematics_module(cuda_dofs.raw)

    with pytest.raises(RuntimeError):
        cuda_kinematics_module(cpu_dofs.raw)

    # let's assert that the coordinates are the same for CPU and CUDA calculations:
    cpu_coords = cpu_kinematics_module(cpu_dofs.raw)
    cuda_coords = cuda_kinematics_module(cuda_dofs.raw)
    torch.testing.assert_close(cpu_coords, cuda_coords.to(cpu_device))

    # let's trigger a call to backwards on both the CPU and GPU and
    # make sure the calculated gradients are the same

    coord_weights = coord_weights_for_device(cpu_device)
    cpu_total = torch.sum(coord_weights * cpu_coords[:, :])
    cpu_total.backward()
    cpu_grads = cpu_dofs.raw.grad

    cuda_coord_weights = coord_weights_for_device(cuda_device)
    cuda_total = torch.sum(cuda_coord_weights * cuda_coords[:, :])
    cuda_total.backward()
    cuda_grads = cuda_dofs.raw.grad

    torch.testing.assert_close(cpu_grads, cuda_grads.to(cpu_device))


def test_forward_with_ht_and_kin_deriv_match_autograd(
    pose_stack_gradcheck_test_system1,
):
    from tmol.kinematics.compiled._compiled_ops import (
        _forward_with_ht_op,
        _kin_deriv_op,
    )

    _, module, _, kin_dofs = pose_stack_gradcheck_test_system1
    dofs = kin_dofs.raw
    coords, hts = _forward_with_ht_op(
        dofs, module.nodes_f, module.scans_f, module.gens_f, module.kinforest
    )
    torch.testing.assert_close(coords, module(dofs))

    weights = torch.randn(
        coords.shape, dtype=coords.dtype, generator=torch.Generator().manual_seed(0)
    ).to(coords.device)
    tracked = dofs.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad((module(tracked) * weights).sum(), tracked)
    actual = _kin_deriv_op(
        weights,
        hts,
        dofs,
        module.nodes_b,
        module.scans_b,
        module.gens_b,
        module.kinforest,
    )
    torch.testing.assert_close(actual, expected)


def test_kinematics_module_caches_forest_and_invalidates_on_change(
    pose_stack_system2,
):
    pose, ff = pose_stack_system2

    mod1 = PoseStackKinematicsModule(pose, ff)
    # Coordinate-only replacement hits the exact-identity cache.
    pose_moved = pose.replace(coords=pose.coords + 0.1)
    mod2 = PoseStackKinematicsModule(pose_moved, ff)
    assert mod2.kmd is mod1.kmd
    assert mod2.kinforest is mod1.kinforest

    # clone_sharing_topology clones block_type_ind/block_coord_offset with same values.
    pose_cloned = pose.clone_sharing_topology()
    mod3 = PoseStackKinematicsModule(pose_cloned, ff)
    assert mod3.kmd is mod1.kmd
    assert mod3.kinforest is mod1.kinforest

    # A freshly materialized docking population owns all three topology
    # tensors. Its scan tables depend on their values, never their addresses.
    clone = pose.clone()
    assert clone.inter_residue_connections is not pose.inter_residue_connections
    assert PoseStackKinematicsModule(clone, ff).kmd is mod1.kmd

    # Changing fold-forest edges misses the cache and builds a distinct forest.
    ff_alt = FoldForest.reasonable_fold_forest(pose)
    mod_alt = PoseStackKinematicsModule(pose, ff_alt)
    assert mod_alt.kmd is not mod1.kmd

    # In-place mutation of block_type_ind invalidates the cache via tensor version.
    pose_mut = pose.clone_sharing_topology()
    mod_mut_before = PoseStackKinematicsModule(pose_mut, ff)
    assert mod_mut_before.kmd is mod1.kmd
    pose_mut.block_type_ind.copy_(pose_mut.block_type_ind)
    mod_mut_after = PoseStackKinematicsModule(pose_mut, ff)
    assert mod_mut_after.kmd is mod1.kmd  # irc fallback still finds identical values

    # Distinct block_type_ind values miss both caches.
    if pose.packed_block_types.n_types > 1:
        pose_diff = pose.clone_sharing_topology()
        orig = int(pose_diff.block_type_ind[0, 0].item())
        for alt in range(pose.packed_block_types.n_types):
            if alt != orig and int(pose.packed_block_types.n_atoms[alt].item()) == int(
                pose.packed_block_types.n_atoms[orig].item()
            ):
                pose_diff.block_type_ind[0, 0] = alt
                break
        if int(pose_diff.block_type_ind[0, 0].item()) != orig:
            mod_diff = PoseStackKinematicsModule(pose_diff, ff)
            assert mod_diff.kmd is not mod1.kmd


@requires_cuda
def test_batched_root_only_and_invalid_generations():
    dofs = torch.zeros(3, 9, device="cuda")
    tree = torch.zeros(3, 6, dtype=torch.int32, device="cuda")
    empty = tree.new_empty(0)
    gens = torch.zeros(1, 2, dtype=torch.int32)
    args = (dofs, empty, empty, gens, tree, 2, 1)
    xyz, hts = _forward_with_ht_batched_op(*args)
    torch.testing.assert_close(xyz, torch.zeros_like(xyz))
    grad = torch.ones_like(xyz)
    torch.testing.assert_close(
        _kin_deriv_batched_op(grad, hts, *args), torch.zeros_like(dofs)
    )
    for table, forest, message in (
        (gens.long(), tree, "gens_0"),
        (gens, tree.long(), "kintree"),
        (gens, tree[:, :5], "kintree"),
        (gens.new_tensor([[0, 0], [1, 0]]), tree, "offsets"),
        (gens.new_tensor([[0, 0], [0, 1], [0, 0]]), tree, "monotonic"),
    ):
        bad = (dofs, empty, empty, table, forest, 2, 1)
        with pytest.raises((RuntimeError, ValueError), match=message):
            _forward_with_ht_batched_op(*bad)
        with pytest.raises((RuntimeError, ValueError), match=message):
            _kin_deriv_batched_op(grad, hts, *bad)


def test_movemap_named_torsions_for_blocks_and_atom_dof_phi_c(
    pose_stack_system2, torch_device
):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)

    mm_named = MoveMap.from_pose_stack(pose)
    mm_named.set_move_all_named_torsions_for_blocks(0, 2, True)
    mask_named = MinimizerMap(pose, km.kmd, mm_named).dof_mask
    assert int(mask_named.sum().item()) > 0

    mm_mc_sc = MoveMap.from_pose_stack(pose)
    mm_mc_sc.set_move_all_mc_tors_for_blocks(0, 2, True)
    mm_mc_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    assert torch.equal(mask_named, MinimizerMap(pose, km.kmd, mm_mc_sc).dof_mask)

    # More specific MC block override disables MC while preserving SC torsions.
    mm_override_mc = MoveMap.from_pose_stack(pose)
    mm_override_mc.set_move_all_named_torsions_for_blocks(0, 2, True)
    mm_override_mc.set_move_all_mc_tors_for_blocks(0, 2, False)
    mm_sc = MoveMap.from_pose_stack(pose)
    mm_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    assert torch.equal(
        MinimizerMap(pose, km.kmd, mm_override_mc).dof_mask,
        MinimizerMap(pose, km.kmd, mm_sc).dof_mask,
    )

    # Block-level False overrides global move_all_named_torsions=True.
    mm_global = MoveMap.from_pose_stack(pose)
    mm_global.move_all_named_torsions = True
    mask_global = MinimizerMap(pose, km.kmd, mm_global).dof_mask
    mm_global_minus_b2 = MoveMap.from_pose_stack(pose)
    mm_global_minus_b2.move_all_named_torsions = True
    mm_global_minus_b2.set_move_all_named_torsions_for_blocks(0, 2, False)
    mask_minus_b2 = MinimizerMap(pose, km.kmd, mm_global_minus_b2).dof_mask
    assert torch.equal(mask_minus_b2, mask_global & ~mask_named)

    # Explicit atom-level phi_c (DOF index 3) must be honored by MinimizerMap.
    mm_phi_c = MoveMap.from_pose_stack(pose)
    mm_phi_c.set_move_atom_dof_for_blocks(0, 2, 0, BondDOFTypes.phi_c, True)
    mask_phi_c = MinimizerMap(pose, km.kmd, mm_phi_c).dof_mask
    assert int(mask_phi_c[:, BondDOFTypes.phi_c].sum().item()) == 1

    # Slicing all padded block atoms must stop at block 2's actual atom count.
    mm_slice = MoveMap.from_pose_stack(pose)
    mm_slice.set_move_atom_dof_for_blocks(0, 2, slice(None), BondDOFTypes.phi_c, True)
    mask_slice = MinimizerMap(pose, km.kmd, mm_slice).dof_mask
    bt2 = int(pose.block_type_ind[0, 2].item())
    bt3 = int(pose.block_type_ind[0, 3].item())
    n2 = int(pose.packed_block_types.n_atoms[bt2].item())
    n3 = int(pose.packed_block_types.n_atoms[bt3].item())
    b2_start = int(pose.block_coord_offset[0, 2].item())
    b3_start = int(pose.block_coord_offset[0, 3].item())
    assert n2 == 19
    assert pose.max_n_block_atoms > n2
    enabled = torch.sort(km.kmd.forest.id[mask_slice[:, BondDOFTypes.phi_c]]).values
    expected = torch.arange(
        b2_start, b2_start + n2, dtype=enabled.dtype, device=enabled.device
    )
    assert torch.equal(enabled, expected)
    assert int(mask_slice.sum().item()) == n2
    b3_nodes = (km.kmd.forest.id >= b3_start) & (km.kmd.forest.id < b3_start + n3)
    assert int(b3_nodes.sum().item()) == n3
    assert not bool(mask_slice[b3_nodes].any().item())


def test_movemap_cutpoint_torsions_do_not_alias_or_race(
    ubq_pdb, pose_stack_system2, torch_device
):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)
    b2_start = int(pose.block_coord_offset[0, 2].item())
    b3_start = int(pose.block_coord_offset[0, 3].item())
    b3_n_node = int((km.kmd.forest.id == b3_start).nonzero()[0].item())

    mm_b2 = MoveMap.from_pose_stack(pose)
    mm_b2.set_move_all_named_torsions_for_blocks(0, 2, True)
    mm_b3 = MoveMap.from_pose_stack(pose)
    mm_b3.set_move_all_named_torsions_for_blocks(0, 3, True)
    mm_all_minus_b2 = MoveMap.from_pose_stack(pose)
    mm_all_minus_b2.move_all_named_torsions = True
    mm_all_minus_b2.set_move_all_named_torsions_for_blocks(0, 2, False)

    # Block 2's omega crosses the cutpoint into block 3's N atom; it is not a
    # DOF in this fold forest and must neither alias nor race with block 3's phi.
    ref_b2 = MinimizerMap(pose, km.kmd, mm_b2).dof_mask
    ref_b3 = MinimizerMap(pose, km.kmd, mm_b3).dof_mask
    ref_minus = MinimizerMap(pose, km.kmd, mm_all_minus_b2).dof_mask

    enabled_b2 = km.kmd.forest.id[ref_b2[:, BondDOFTypes.phi_c]]
    assert bool(((enabled_b2 >= b2_start) & (enabled_b2 < b3_start)).all().item())
    assert not bool(ref_b2[b3_n_node, BondDOFTypes.phi_c].item())
    assert bool(ref_b3[b3_n_node, BondDOFTypes.phi_c].item())
    assert bool(ref_minus[b3_n_node, BondDOFTypes.phi_c].item())

    for _ in range(20):
        assert torch.equal(MinimizerMap(pose, km.kmd, mm_b2).dof_mask, ref_b2)
        assert torch.equal(MinimizerMap(pose, km.kmd, mm_b3).dof_mask, ref_b3)
        assert torch.equal(
            MinimizerMap(pose, km.kmd, mm_all_minus_b2).dof_mask, ref_minus
        )

    # torsion_labels and set_named_torsions must agree on cutpoint ownership,
    # and every accepted set_named_torsions call must round-trip the measured
    # dihedral angle (including rejecting cutpoint-broken block 2 psi, block 2
    # omega, and block 3 phi).
    labels, label_nodes = torsion_labels(pose, km, 0)
    assert len(set(label_nodes.tolist())) == int(label_nodes.numel())
    cutpoint_rejected = {(2, "psi"), (2, "omega"), (3, "phi")}
    accepted_count = 0
    for block in range(pose.max_n_blocks):
        bt = pose.packed_block_types.active_block_types[
            int(pose.block_type_ind[0, block].item())
        ]
        for tor in bt.torsions:
            before = float(get_named_torsions(pose, 0, block, tor.name, degrees=True))
            target = ((before + 25.0 + 180.0) % 360.0) - 180.0
            if (block, tor.name) in cutpoint_rejected:
                with pytest.raises(ValueError, match="not a bonded degree of freedom"):
                    set_named_torsions(
                        pose, 0, block, tor.name, target, fold_forest=ff, degrees=True
                    )
            else:
                moved = set_named_torsions(
                    pose, 0, block, tor.name, target, fold_forest=ff, degrees=True
                )
                after = float(
                    get_named_torsions(moved, 0, block, tor.name, degrees=True)
                )
                err = abs(((after - target + 180.0) % 360.0) - 180.0)
                assert err < 1e-2, (block, tor.name, before, target, after)
                accepted_count += 1
    assert len(labels) == accepted_count

    # Stress multi-pose cutpoints across both reverse-polymer and jump-entered
    # boundaries, checking CPU/CUDA parity and non_ideal=True.
    co = _default_canonical_ordering()
    poses_by_dev = {}
    for dev in (
        (torch.device("cpu"),)
        if torch_device.type == "cpu"
        else (torch.device("cpu"), torch_device)
    ):
        pbt = _default_packed_block_types(dev)
        one = _pose_stack_from_canonical_form(
            co,
            pbt,
            *_canonical_form_from_pdb(
                co, ubq_pdb, dev, residue_start=0, residue_end=12
            ),
        )
        poses_by_dev[dev.type] = PoseStackBuilder.from_poses([one] * 4, device=dev)

    # Cutpoints at 2-/-3 (reverse polymer 4->3), 5-/-6 (jump at 6), 8-/-9 (reverse 10->9).
    edges = numpy.zeros((4, 11, 4), dtype=int)
    for p in range(4):
        edges[p, 0] = [EdgeType.root_jump, -1, 1, 0]
        edges[p, 1] = [EdgeType.polymer, 1, 0, 0]
        edges[p, 2] = [EdgeType.polymer, 1, 2, 0]
        edges[p, 3] = [EdgeType.jump, 1, 4, 0]
        edges[p, 4] = [EdgeType.polymer, 4, 3, 0]
        edges[p, 5] = [EdgeType.polymer, 4, 5, 0]
        edges[p, 6] = [EdgeType.jump, 4, 6, 1]
        edges[p, 7] = [EdgeType.polymer, 6, 8, 0]
        edges[p, 8] = [EdgeType.jump, 6, 10, 2]
        edges[p, 9] = [EdgeType.polymer, 10, 9, 0]
        edges[p, 10] = [EdgeType.polymer, 10, 11, 0]
    ff_multi = FoldForest(
        max_n_edges=11, n_edges=numpy.full((4,), 11, dtype=int), edges=edges
    )

    kms = {k: PoseStackKinematicsModule(p, ff_multi) for k, p in poses_by_dev.items()}
    for non_ideal in (False, True):
        for global_on, toggled_blocks in (
            (False, [2, 5, 8]),
            (True, [2, 5, 8]),
            (False, [3, 6, 9]),
        ):
            masks = {}
            for k, p in poses_by_dev.items():
                mm = MoveMap.from_pose_stack(p)
                mm.move_all_named_torsions = global_on
                mm.non_ideal = non_ideal
                for b in toggled_blocks:
                    mm.set_move_all_named_torsions_for_blocks(
                        slice(None), b, not global_on
                    )
                masks[k] = MinimizerMap(p, kms[k].kmd, mm).dof_mask
                for _ in range(5):
                    assert torch.equal(
                        MinimizerMap(p, kms[k].kmd, mm).dof_mask, masks[k]
                    )
            if "cuda" in masks:
                assert torch.equal(masks["cuda"].cpu(), masks["cpu"])


def _clone_restype(rt: RefinedResidueType, **overrides) -> RefinedResidueType:
    base_cls = RefinedResidueType.__bases__[0]
    init_fields = {
        f.name: getattr(rt, f.name) for f in base_cls.__attrs_attrs__ if f.init
    }
    init_fields.update(overrides)
    return RefinedResidueType(**init_fields)


def test_movemap_and_named_torsions_central_bond_counterexamples(
    pose_stack_system2, torch_device
):
    pose_orig, ff_cut = pose_stack_system2
    pbt_orig = pose_orig.packed_block_types
    orig_rts = [
        pbt_orig.active_block_types[int(i)]
        for i in pose_orig.block_type_ind[0].tolist()
    ]
    ile_rt, phe_rt = orig_rts[2], orig_rts[3]
    bt_seq = torch.arange(6, dtype=torch.int32, device=torch_device).unsqueeze(0)
    bt_seq64 = bt_seq.to(torch.int64)

    # Counterexample 1: custom torsion C2-N3-CA3-C3 defined on block 2 across
    # cutpoint 2-/-3 with block 3 rooted on amide H (H3 -> N3 -> CA3 -> C3).
    # Even though block 3 is entered via a jump rather than its down connection,
    # N3 -> CA3 is a real movable KinForest BOND edge with slope +1.
    remote_phi = Torsion(
        name="remote_phi",
        a=UnresolvedAtom(atom="C"),
        b=UnresolvedAtom(connection="up", bond_sep_from_conn=0),
        c=UnresolvedAtom(connection="up", bond_sep_from_conn=1),
        d=UnresolvedAtom(connection="up", bond_sep_from_conn=2),
    )
    ile_ce1 = _clone_restype(
        ile_rt, name="ILE_CE1", torsions=ile_rt.torsions + (remote_phi,)
    )
    phe_ce1 = _clone_restype(
        phe_rt,
        name="PHE_HROOT",
        default_jump_connection_atom="H",
        torsions=tuple(t for t in phe_rt.torsions if t.name != "phi"),
    )
    pbt_ce1 = PackedBlockTypes.from_restype_list(
        pbt_orig.chem_db,
        pbt_orig.restype_set,
        [orig_rts[0], orig_rts[1], ile_ce1, phe_ce1, orig_rts[4], orig_rts[5]],
        device=torch_device,
    )
    pose_ce1 = attr.evolve(
        pose_orig,
        packed_block_types=pbt_ce1,
        block_type_ind=bt_seq,
        block_type_ind64=bt_seq64,
    )
    edges_ce1 = numpy.zeros((1, 5, 4), dtype=int)
    edges_ce1[0, 0] = [EdgeType.root_jump, -1, 1, 0]
    edges_ce1[0, 1] = [EdgeType.polymer, 1, 0, 0]
    edges_ce1[0, 2] = [EdgeType.polymer, 1, 2, 0]
    edges_ce1[0, 3] = [EdgeType.jump, 1, 3, 0]
    edges_ce1[0, 4] = [EdgeType.polymer, 3, 5, 0]
    ff_ce1 = FoldForest.from_edges(edges_ce1)
    km_ce1 = PoseStackKinematicsModule(pose_ce1, ff_ce1)

    b3_off = int(pose_ce1.block_coord_offset[0, 3].item())
    n3_node = int(
        (km_ce1.kmd.forest.id == b3_off + phe_ce1.atom_to_idx["N"]).nonzero()[0].item()
    )
    ca3_node = int(
        (km_ce1.kmd.forest.id == b3_off + phe_ce1.atom_to_idx["CA"]).nonzero()[0].item()
    )
    assert int(km_ce1.kmd.forest.parent[ca3_node].item()) == n3_node
    assert int(km_ce1.kmd.forest.doftype[ca3_node].item()) == int(NodeType.bond)

    mm_ce1 = MoveMap.from_pose_stack(pose_ce1)
    remote_phi_idx = len(ile_ce1.torsions) - 1
    mm_ce1.set_move_named_torsion_for_blocks(0, 2, remote_phi_idx, True)
    mask_ce1 = MinimizerMap(pose_ce1, km_ce1.kmd, mm_ce1).dof_mask
    enabled_ce1 = mask_ce1[:, BondDOFTypes.phi_c].nonzero().flatten().tolist()
    assert enabled_ce1 == [ca3_node]

    labels_ce1, nodes_ce1 = torsion_labels(pose_ce1, km_ce1, 0)
    assert ca3_node in nodes_ce1.tolist()
    assert labels_ce1[nodes_ce1.tolist().index(ca3_node)].endswith(" remote_phi")

    before1 = float(get_named_torsions(pose_ce1, 0, 2, "remote_phi", degrees=True))
    target1 = ((before1 + 30.0 + 180.0) % 360.0) - 180.0
    moved_ce1 = set_named_torsions(
        pose_ce1, 0, 2, "remote_phi", target1, fold_forest=ff_ce1, degrees=True
    )
    after1 = float(get_named_torsions(moved_ce1, 0, 2, "remote_phi", degrees=True))
    assert abs(((after1 - target1 + 180.0) % 360.0) - 180.0) < 1e-2

    # Counterexample 2: reversed-atom-order block 2 omega (CA3-N3-C2-CA2)
    # across cutpoint 2-/-3 must not alias onto block 2 psi (C2) or race on CUDA.
    rev_omega = Torsion(
        name="omega",
        a=UnresolvedAtom(connection="up", bond_sep_from_conn=1),
        b=UnresolvedAtom(connection="up", bond_sep_from_conn=0),
        c=UnresolvedAtom(atom="C"),
        d=UnresolvedAtom(atom="CA"),
    )
    ile_ce2 = _clone_restype(
        ile_rt,
        name="ILE_REV_OMEGA",
        torsions=tuple(rev_omega if t.name == "omega" else t for t in ile_rt.torsions),
    )
    pbt_ce2 = PackedBlockTypes.from_restype_list(
        pbt_orig.chem_db,
        pbt_orig.restype_set,
        [orig_rts[0], orig_rts[1], ile_ce2, orig_rts[3], orig_rts[4], orig_rts[5]],
        device=torch_device,
    )
    pose_ce2 = attr.evolve(
        pose_orig,
        packed_block_types=pbt_ce2,
        block_type_ind=bt_seq,
        block_type_ind64=bt_seq64,
    )
    km_ce2 = PoseStackKinematicsModule(pose_ce2, ff_cut)
    b2_off = int(pose_ce2.block_coord_offset[0, 2].item())
    c2_node = int(
        (km_ce2.kmd.forest.id == b2_off + ile_ce2.atom_to_idx["C"]).nonzero()[0].item()
    )
    psi_idx = [t.name for t in ile_ce2.torsions].index("psi")
    omega_idx = [t.name for t in ile_ce2.torsions].index("omega")

    mm_omega_only = MoveMap.from_pose_stack(pose_ce2)
    mm_omega_only.set_move_named_torsion_for_blocks(0, 2, omega_idx, True)
    assert int(MinimizerMap(pose_ce2, km_ce2.kmd, mm_omega_only).dof_mask.sum()) == 0

    mm_psi_on_omega_off = MoveMap.from_pose_stack(pose_ce2)
    mm_psi_on_omega_off.set_move_named_torsion_for_blocks(0, 2, psi_idx, True)
    mm_psi_on_omega_off.set_move_named_torsion_for_blocks(0, 2, omega_idx, False)

    mm_psi_off_omega_on = MoveMap.from_pose_stack(pose_ce2)
    mm_psi_off_omega_on.set_move_named_torsion_for_blocks(0, 2, psi_idx, False)
    mm_psi_off_omega_on.set_move_named_torsion_for_blocks(0, 2, omega_idx, True)

    for _ in range(20):
        mask_on = MinimizerMap(pose_ce2, km_ce2.kmd, mm_psi_on_omega_off).dof_mask
        mask_off = MinimizerMap(pose_ce2, km_ce2.kmd, mm_psi_off_omega_on).dof_mask
        assert bool(mask_on[c2_node, BondDOFTypes.phi_c].item())
        assert not bool(mask_off[c2_node, BondDOFTypes.phi_c].item())

    with pytest.raises(ValueError, match="not a bonded degree of freedom"):
        set_named_torsions(pose_ce2, 0, 2, "omega", 170.0, fold_forest=ff_cut)

    # Without the cutpoint, reversed-atom-order omega is a valid forest bond on N3.
    ff_nocut = FoldForest.reasonable_fold_forest(pose_ce2)
    km_nocut = PoseStackKinematicsModule(pose_ce2, ff_nocut)
    b3_off_ce2 = int(pose_ce2.block_coord_offset[0, 3].item())
    n3_node_ce2 = int(
        (km_nocut.kmd.forest.id == b3_off_ce2 + orig_rts[3].atom_to_idx["N"])
        .nonzero()[0]
        .item()
    )
    mask_nocut = MinimizerMap(pose_ce2, km_nocut.kmd, mm_omega_only).dof_mask
    assert mask_nocut[:, BondDOFTypes.phi_c].nonzero().flatten().tolist() == [
        n3_node_ce2
    ]

    before2 = float(get_named_torsions(pose_ce2, 0, 2, "omega", degrees=True))
    target2 = ((before2 + 20.0 + 180.0) % 360.0) - 180.0
    moved_ce2 = set_named_torsions(
        pose_ce2, 0, 2, "omega", target2, fold_forest=ff_nocut, degrees=True
    )
    after2 = float(get_named_torsions(moved_ce2, 0, 2, "omega", degrees=True))
    assert abs(((after2 - target2 + 180.0) % 360.0) - 180.0) < 1e-2


def test_aliased_torsions_precedence_and_coupled_batched_updates(ubq_pdb, torch_device):
    from tmol_core.kinematics.torsion_updates import plan_torsion_updates

    co = _default_canonical_ordering()
    devs = [torch.device("cpu")]
    if torch_device.type == "cuda":
        devs.append(torch_device)

    remote_phi = Torsion(
        name="remote_phi",
        a=UnresolvedAtom(atom="C"),
        b=UnresolvedAtom(connection="up", bond_sep_from_conn=0),
        c=UnresolvedAtom(connection="up", bond_sep_from_conn=1),
        d=UnresolvedAtom(connection="up", bond_sep_from_conn=2),
    )
    edges = numpy.zeros((1, 5, 4), dtype=int)
    edges[0, 0] = [EdgeType.root_jump, -1, 1, 0]
    edges[0, 1] = [EdgeType.polymer, 1, 0, 0]
    edges[0, 2] = [EdgeType.polymer, 1, 2, 0]
    edges[0, 3] = [EdgeType.jump, 1, 3, 0]
    edges[0, 4] = [EdgeType.polymer, 3, 5, 0]
    ff = FoldForest.from_edges(edges)

    poses_by_dev = {}
    kms_by_dev = {}
    for dev in devs:
        pbt_orig = _default_packed_block_types(dev)
        pose_orig = _pose_stack_from_canonical_form(
            co,
            pbt_orig,
            *_canonical_form_from_pdb(co, ubq_pdb, dev, residue_start=0, residue_end=6),
        )
        orig_rts = [
            pbt_orig.active_block_types[int(i)]
            for i in pose_orig.block_type_ind[0].tolist()
        ]
        # Keep PHE's native phi AND add remote_phi on ILE so both resolve to CA3.
        ile_alias = _clone_restype(
            orig_rts[2],
            name="ILE_ALIAS",
            torsions=orig_rts[2].torsions + (remote_phi,),
        )
        phe_hroot = _clone_restype(
            orig_rts[3],
            name="PHE_HROOT_WITH_PHI",
            default_jump_connection_atom="H",
        )
        pbt_alias = PackedBlockTypes.from_restype_list(
            pbt_orig.chem_db,
            pbt_orig.restype_set,
            [orig_rts[0], orig_rts[1], ile_alias, phe_hroot, orig_rts[4], orig_rts[5]],
            device=dev,
        )
        bt_seq = torch.arange(6, dtype=torch.int32, device=dev).unsqueeze(0)
        pose_alias = attr.evolve(
            pose_orig,
            packed_block_types=pbt_alias,
            block_type_ind=bt_seq,
            block_type_ind64=bt_seq.to(torch.int64),
        )
        poses_by_dev[dev.type] = pose_alias
        kms_by_dev[dev.type] = PoseStackKinematicsModule(pose_alias, ff)

    pose = poses_by_dev[torch_device.type]
    km = kms_by_dev[torch_device.type]
    ile_bt = pose.packed_block_types.active_block_types[2]
    phe_bt = pose.packed_block_types.active_block_types[3]
    remote_phi_idx = len(ile_bt.torsions) - 1
    phe_phi_idx = [t.name for t in phe_bt.torsions].index("phi")
    b3_off = int(pose.block_coord_offset[0, 3].item())
    ca3_node = int(
        (km.kmd.forest.id == b3_off + phe_bt.atom_to_idx["CA"]).nonzero()[0].item()
    )

    # 1. Deterministic precedence merge in MinimizerMap (CPU == CUDA, ideal & non-ideal).
    scenarios = [
        ("enable_remote_only", False, [(2, remote_phi_idx, True)], True),
        ("disable_remote_over_global", True, [(2, remote_phi_idx, False)], False),
        (
            "equal_level_remote_on_phi_off",
            False,
            [(2, remote_phi_idx, True), (3, phe_phi_idx, False)],
            True,
        ),
        (
            "equal_level_remote_off_phi_on",
            False,
            [(2, remote_phi_idx, False), (3, phe_phi_idx, True)],
            True,
        ),
    ]
    for non_ideal in (False, True):
        candidate_dofs = (
            [0, 1, 2, BondDOFTypes.phi_c] if non_ideal else [BondDOFTypes.phi_c]
        )
        expected_dofs = [
            dof
            for dof in candidate_dofs
            if not bool(km.kmd.keep_atom_fixed[ca3_node, dof].item())
        ]
        for _, global_on, overrides, expected_val in scenarios:
            masks = {}
            for dev_key, p in poses_by_dev.items():
                mm = MoveMap.from_pose_stack(p)
                mm.move_all_named_torsions = global_on
                mm.non_ideal = non_ideal
                for block, tor_idx, flag in overrides:
                    mm.set_move_named_torsion_for_blocks(0, block, tor_idx, flag)
                mask = MinimizerMap(p, kms_by_dev[dev_key].kmd, mm).dof_mask
                for _ in range(10):
                    assert torch.equal(
                        MinimizerMap(p, kms_by_dev[dev_key].kmd, mm).dof_mask, mask
                    )
                for dof in expected_dofs:
                    assert bool(mask[ca3_node, dof].item()) is expected_val
                masks[dev_key] = mask
            if "cuda" in masks:
                assert torch.equal(masks["cuda"].cpu(), masks["cpu"])

    # 2. Batched set_named_torsions must reject duplicate controlling nodes.
    with pytest.raises(ValueError, match="shares the same kinematic bond"):
        set_named_torsions(
            pose,
            [0, 0],
            [2, 3],
            ["remote_phi", "phi"],
            [-95.0, -90.0],
            fold_forest=ff,
            degrees=True,
        )

    # 3. Coupled cross-cut batched updates (block 2 phi moves C2, an outer atom
    # of remote_phi C2-N3-CA3-C3) must hit BOTH targets in either request order.
    target_b2_phi = -101.099
    target_remote_phi = -95.991
    for names, targets in (
        (["phi", "remote_phi"], [target_b2_phi, target_remote_phi]),
        (["remote_phi", "phi"], [target_remote_phi, target_b2_phi]),
    ):
        moved = set_named_torsions(
            pose, 0, 2, names, targets, fold_forest=ff, degrees=True
        )
        got_b2_phi = float(get_named_torsions(moved, 0, 2, "phi", degrees=True))
        got_remote = float(get_named_torsions(moved, 0, 2, "remote_phi", degrees=True))
        assert abs(((got_b2_phi - target_b2_phi + 180.0) % 360.0) - 180.0) < 1e-2
        assert abs(((got_remote - target_remote_phi + 180.0) % 360.0) - 180.0) < 1e-2

    # 4. Cyclic cross-cut dependencies raise ValueError cleanly.
    # Two branches under root 0: 0->1->2->3 and 0->4->5->6.
    # Torsion A (node 2) has outer atom 6; Torsion B (node 5) has outer atom 3.
    cyc_parents = numpy.array([0, 0, 1, 2, 0, 4, 5], dtype=numpy.int32)
    cyc_doftypes = numpy.array([0, 1, 2, 2, 1, 2, 2], dtype=numpy.int32)
    cyc_requests = [(0, 0, 0, "tor_a"), (0, 1, 0, "tor_b")]
    cyc_map = {
        (0, 0, 0): (2, (6, 1, 2, 3)),
        (0, 1, 0): (5, (3, 4, 5, 6)),
    }
    with pytest.raises(ValueError, match="cyclic dependency"):
        plan_torsion_updates(
            cyc_requests,
            lambda p, b, t: cyc_map[(p, b, t)],
            cyc_parents,
            cyc_doftypes,
        )


def _build_unbalanced_branched_kinforest(
    trunk_len: int,
    short_branches: tuple[int, int],
    med_branches: tuple[int, int],
    long_branches: tuple[int, int],
    device: torch.device,
) -> KinForest:
    """Build a synthetic branched KinForest mixing short, medium, and long paths."""
    parents = [0, 0]
    doftypes = [int(NodeType.root), int(NodeType.jump)]

    def add_chain(anchor: int, length: int) -> list[int]:
        ids = []
        prev = anchor
        for _ in range(length):
            idx = len(parents)
            parents.append(prev)
            doftypes.append(int(NodeType.bond))
            ids.append(idx)
            prev = idx
        return ids

    trunk = add_chain(1, trunk_len)
    branch_anchor = trunk[min(10, trunk_len - 1)]
    for count, length in (short_branches, med_branches, long_branches):
        for _ in range(count):
            add_chain(branch_anchor, length)

    n = len(parents)
    id_t = torch.arange(n, dtype=torch.int32, device=device)
    id_t[0] = -1
    parent_t = torch.tensor(parents, dtype=torch.int32, device=device)
    doftype_t = torch.tensor(doftypes, dtype=torch.int32, device=device)
    zeros = torch.zeros(n, dtype=torch.int32, device=device)
    return KinForest(
        id=id_t,
        doftype=doftype_t,
        parent=parent_t,
        frame_x=zeros,
        frame_y=zeros,
        frame_z=zeros,
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "trunk_len,short_b,med_b,long_b",
    [
        # >2048 atoms: exercises k_*_scan_cta (gen 0) and k_*_scan_warp (gen 1,
        # avg_len ~15.6) with short, medium, and multi-tile long (>512) paths.
        (650, (140, 8), (6, 70), (1, 600)),
        # >2048 atoms: exercises k_*_scan_cta (gen 0) and k_*_scan_hybrid (gen 1,
        # avg_len ~11.9 <= 12) with short, medium, and multi-tile long (>512) paths.
        (650, (240, 7), (6, 70), (1, 600)),
        # Intermediate forest: dispatch across CTAs with mixed path lengths.
        (300, (90, 8), (4, 64), (1, 260)),
        # <=512 atoms: one fused CTA with thread, warp, and CTA paths.
        (150, (10, 5), (1, 64), (1, 144)),
    ],
)
def test_cuda_unbalanced_branched_kinforest_and_graph_capture(
    dtype, trunk_len, short_b, med_b, long_b
):
    device = torch.device("cuda")
    forest = _build_unbalanced_branched_kinforest(
        trunk_len, short_b, med_b, long_b, device
    )
    ordering = KinForestScanOrdering.calculate_from_kinforest(forest)
    kintree = torch.stack(
        [
            forest.id,
            forest.doftype,
            forest.parent,
            forest.frame_x,
            forest.frame_y,
            forest.frame_z,
        ],
        dim=1,
    )
    n_atoms = forest.id.shape[0]

    gen = torch.Generator(device="cpu").manual_seed(17)
    dofs = torch.zeros((n_atoms, 9), dtype=dtype, device="cpu")
    # Jump DOF on atom 1 (small translation + rotation).
    dofs[1, :3] = torch.randn(3, generator=gen, dtype=dtype) * 0.5
    dofs[1, 3:6] = torch.randn(3, generator=gen, dtype=dtype) * 0.2
    # Bond DOFs on atoms 2..n-1: (phi_p, theta, d, phi_c).
    dofs[2:, 0] = (torch.rand(n_atoms - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dofs[2:, 1] = 1.8 + 0.3 * torch.rand(n_atoms - 2, generator=gen, dtype=dtype)
    dofs[2:, 2] = 1.2 + 0.3 * torch.rand(n_atoms - 2, generator=gen, dtype=dtype)
    dofs[2:, 3] = (torch.rand(n_atoms - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dVdx = torch.randn((n_atoms, 3), generator=gen, dtype=dtype)

    dofs_g = dofs.to(device)
    dVdx_g = dVdx.to(device)
    fw = ordering.forward_scan_paths
    bw = ordering.backward_scan_paths

    xyz_g, hts_g = _forward_with_ht_op(dofs_g, fw.nodes, fw.scans, fw.gens, kintree)
    dd_g = _kin_deriv_op(dVdx_g, hts_g, dofs_g, bw.nodes, bw.scans, bw.gens, kintree)

    xyz_c, hts_c = _forward_with_ht_op(
        dofs, fw.nodes.cpu(), fw.scans.cpu(), fw.gens, kintree.cpu()
    )
    dd_c = _kin_deriv_op(
        dVdx, hts_c, dofs, bw.nodes.cpu(), bw.scans.cpu(), bw.gens, kintree.cpu()
    )

    if dtype == torch.float64:
        torch.testing.assert_close(xyz_g.cpu(), xyz_c, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(hts_g.cpu(), hts_c, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(dd_g.cpu(), dd_c, atol=1e-11, rtol=1e-12)
    else:
        rel_xyz = float((xyz_g.cpu() - xyz_c).abs().max() / (xyz_c.abs().max() + 1e-30))
        rel_dd = float((dd_g.cpu() - dd_c).abs().max() / (dd_c.abs().max() + 1e-30))
        assert rel_xyz < 1e-5
        assert rel_dd < 1e-5

    # Verify zero host-device syncs via CUDA graph capture and replay.
    dofs_buf = dofs_g.clone()
    dVdx_buf = dVdx_g.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _xyz, _hts = _forward_with_ht_op(
                dofs_buf, fw.nodes, fw.scans, fw.gens, kintree
            )
            _kin_deriv_op(
                dVdx_buf, _hts, dofs_buf, bw.nodes, bw.scans, bw.gens, kintree
            )
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        xyz_cap, hts_cap = _forward_with_ht_op(
            dofs_buf, fw.nodes, fw.scans, fw.gens, kintree
        )
        dd_cap = _kin_deriv_op(
            dVdx_buf, hts_cap, dofs_buf, bw.nodes, bw.scans, bw.gens, kintree
        )

    # Perturb inputs in-place, replay captured graph, compare with eager CUDA.
    dofs_new = dofs_g.clone()
    dofs_new[2:, 0] += 0.15
    dVdx_new = dVdx_g * 0.75 + 0.1
    dofs_buf.copy_(dofs_new)
    dVdx_buf.copy_(dVdx_new)
    graph.replay()

    xyz_ref, hts_ref = _forward_with_ht_op(
        dofs_new, fw.nodes, fw.scans, fw.gens, kintree
    )
    dd_ref = _kin_deriv_op(
        dVdx_new, hts_ref, dofs_new, bw.nodes, bw.scans, bw.gens, kintree
    )
    torch.testing.assert_close(xyz_cap, xyz_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(hts_cap, hts_ref, atol=0.0, rtol=0.0)
    # Backward scan uses atomicAdd at branch junctions, so FP64 summation order
    # can differ by ~1 ULP (~1e-15 relative) between runs.
    if dtype == torch.float64:
        torch.testing.assert_close(dd_cap, dd_ref, atol=1e-12, rtol=1e-12)
    else:
        torch.testing.assert_close(dd_cap, dd_ref, atol=0.0, rtol=0.0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_relative_frames_matches_cpu_after_translation(dtype):
    # General child/parent rotations, a ROOT, and both movable node types.
    # Changing the translation stresses the bottom row of the rigid inverse.
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    gen = torch.Generator().manual_seed(913)
    coords = torch.randn(37, 3, generator=gen, dtype=dtype)
    nodes = torch.arange(len(coords), dtype=torch.int32)
    parent = (nodes - 1).clamp(min=0)
    types = 1 + nodes % 2
    types[0] = 0
    args = [parent, nodes, (nodes + 1) % len(nodes), (nodes + 2) % len(nodes), types]
    args_gpu = [v.cuda() for v in args]
    for shift in (0.0, 7.25):
        x = coords + shift
        expected = _inverse_kin(x, *args)
        actual = _inverse_kin(x.cuda(), *args_gpu).cpu()
        # Overlapping frame stubs put some BOND phi_p at the atan2 cut.
        # +pi and -pi encode the same rotation. Check both sine and cosine
        # there and retain the raw-value comparison for every other entry.
        cut = (types == NodeType.bond) & torch.isclose(
            expected[:, 0].abs(),
            expected.new_tensor(torch.pi),
            rtol=0,
            atol=4 * torch.finfo(dtype).eps,
        )
        torch.testing.assert_close(actual[:, 1:], expected[:, 1:])
        torch.testing.assert_close(actual[~cut, 0], expected[~cut, 0])
        torch.testing.assert_close(actual[cut, 0].sin(), expected[cut, 0].sin())
        torch.testing.assert_close(actual[cut, 0].cos(), expected[cut, 0].cos())
