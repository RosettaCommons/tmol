import attr
import numpy
import pytest
import torch
from torch.testing import assert_close

from tmol import (
    EdgeType,
    FoldForest,
    MoveMap,
    PackedBlockTypes,
    PoseStack,
    PoseStackBuilder,
)
from tmol.io._canonical import (
    _canonical_form_from_pdb,
    _default_canonical_ordering,
    _default_packed_block_types,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.kinematics import (
    BondDOFTypes,
    NodeType,
    PoseStackKinematicsModule,
    inverseKin,
    set_named_torsions,
    torsion_labels,
)
from tmol.kinematics._kinematics import KinForest, KinForestScanOrdering, MinimizerMap
from tmol.kinematics.compiled import _compiled_ops as cops
from tmol.tests import requires_cuda
from tmol_core.chemical import Torsion, UnresolvedAtom
from tmol_core.chemical.restypes import RefinedResidueType
from tmol_core.kinematics.torsion_updates import plan_torsion_updates
from tmol_core.pose.query import get_named_torsions

_R, _P, _J = EdgeType.root_jump, EdgeType.polymer, EdgeType.jump
_PHI_C = BondDOFTypes.phi_c
_FOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
_POSE_TENSOR_FIELDS = (
    "coords",
    "block_coord_offset",
    "block_coord_offset64",
    "inter_residue_connections",
    "inter_residue_connections64",
    "inter_block_bondsep",
    "block_type_ind",
    "block_type_ind64",
    "chain_id",
    "chain_id64",
)


def _uatom(spec):
    if isinstance(spec, str):
        return UnresolvedAtom(atom=spec)
    return UnresolvedAtom(connection="up", bond_sep_from_conn=spec)


def _torsion(name, a, b, c, d):
    return Torsion(name=name, a=_uatom(a), b=_uatom(b), c=_uatom(c), d=_uatom(d))


_REMOTE_PHI = _torsion("remote_phi", "C", 0, 1, 2)


def _ff_edges(*rows):
    return numpy.asarray([list(rows)], dtype=int)


def _cut_jump3_fold_forest() -> FoldForest:
    return FoldForest.from_edges(
        _ff_edges(
            [_R, -1, 1, 0], [_P, 1, 0, 0], [_P, 1, 2, 0], [_J, 1, 3, 0], [_P, 3, 5, 0]
        )
    )


def _active_devs(torch_device: torch.device) -> list[torch.device]:
    return [torch.device("cpu")] + (
        [torch_device] if torch_device.type == "cuda" else []
    )


def _ubq_pose_stack(ubq_pdb: str, device: torch.device, residue_end: int) -> PoseStack:
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(device)
    cf = _canonical_form_from_pdb(
        co, ubq_pdb, device, residue_start=0, residue_end=residue_end
    )
    return _pose_stack_from_canonical_form(co, pbt, *cf)


def _wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _assert_torsion_close(pose: PoseStack, block: int, name: str, target: float):
    after = float(get_named_torsions(pose, 0, block, name, degrees=True))
    assert abs(_wrap_deg(after - target)) < 1e-2, (block, name, target, after)


def _assert_torsion_roundtrip(pose, block, name, delta_deg, fold_forest):
    before = float(get_named_torsions(pose, 0, block, name, degrees=True))
    target = _wrap_deg(before + delta_deg)
    moved = set_named_torsions(
        pose, 0, block, name, target, fold_forest=fold_forest, degrees=True
    )
    _assert_torsion_close(moved, block, name, target)


def _block_restype(pose: PoseStack, block: int) -> RefinedResidueType:
    return pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, block].item())
    ]


def _atom_node(
    pose: PoseStack, km: PoseStackKinematicsModule, block: int, atom_name: str
) -> int:
    bt = _block_restype(pose, block)
    atom_id = int(pose.block_coord_offset[0, block].item()) + bt.atom_to_idx[atom_name]
    return int((km.kmd.forest.id == atom_id).nonzero()[0].item())


def _dof_mask(pose: PoseStack, km: PoseStackKinematicsModule, mm: MoveMap):
    return MinimizerMap(pose, km.kmd, mm).dof_mask


def _phi_c_nodes(pose: PoseStack, km: PoseStackKinematicsModule, mm: MoveMap):
    return _dof_mask(pose, km, mm)[:, _PHI_C].nonzero().flatten().tolist()


def _assert_mask_stable(pose, km, mm, expected, repeats: int):
    for _ in range(repeats):
        assert torch.equal(_dof_mask(pose, km, mm), expected)


def _clone_restype(rt: RefinedResidueType, **overrides) -> RefinedResidueType:
    base_cls = RefinedResidueType.__bases__[0]
    fields = {f.name: getattr(rt, f.name) for f in base_cls.__attrs_attrs__ if f.init}
    fields.update(overrides)
    return RefinedResidueType(**fields)


def _pose_with_custom_restypes(
    pose_orig: PoseStack, replacements: dict[int, RefinedResidueType]
) -> PoseStack:
    pbt_orig = pose_orig.packed_block_types
    rts = [
        pbt_orig.active_block_types[int(i)]
        for i in pose_orig.block_type_ind[0].tolist()
    ]
    for idx, rt in replacements.items():
        rts[idx] = rt
    pbt = PackedBlockTypes.from_restype_list(
        pbt_orig.chem_db, pbt_orig.restype_set, rts, device=pose_orig.device
    )
    bt_seq = torch.arange(
        len(rts), dtype=torch.int32, device=pose_orig.device
    ).unsqueeze(0)
    return attr.evolve(
        pose_orig,
        packed_block_types=pbt,
        block_type_ind=bt_seq,
        block_type_ind64=bt_seq.to(torch.int64),
    )


def kop_gradcheck_report(kop, start_dofs, eps=2e-3, atol=1e-5, rtol=1e-3):
    def eval_kin(dofs_x):
        dofsfull = start_dofs.clone()
        dofsfull[:, :6] = dofs_x
        return kop(dofsfull)

    torch.autograd.gradcheck(
        eval_kin, start_dofs[:, :6], atol=atol, rtol=rtol, nondet_tol=1e-6
    )


def kincoords_and_dofs_for_pose_stack_system(
    pose_stack: PoseStack, kinematics_module: PoseStackKinematicsModule, torch_device
):
    kf = kinematics_module.kmd.forest
    kincoords = torch.zeros(
        (kf.id.shape[0], 3), dtype=torch.float64, device=torch_device
    )
    kincoords[1:] = pose_stack.coords.view(-1, 3)[kf.id[1:]].to(torch.float64)
    return kincoords, inverseKin(kf, kincoords, requires_grad=True)


def coord_weights_for_device(torch_device):
    return (torch.arange(3, dtype=torch.float32, device=torch_device) + 1).unsqueeze(0)


@pytest.fixture
def coord_weights(torch_device):
    # Non-uniform xyz weights avoid zero-stride dVdx collapse in torch backward.
    return coord_weights_for_device(torch_device)


@pytest.fixture
def pose_stack_system1(ubq_pdb: str, torch_device: torch.device):
    pose_stack = _ubq_pose_stack(ubq_pdb, torch_device, 2)
    edges = _ff_edges([EdgeType.root_jump, -1, 0, 0], [EdgeType.polymer, 0, 1, 0])
    return pose_stack, FoldForest(
        max_n_edges=1, n_edges=numpy.full((1,), 1, dtype=int), edges=edges
    )


@pytest.fixture
def pose_stack_system2(ubq_pdb: str, torch_device: torch.device):
    pose_stack = _ubq_pose_stack(ubq_pdb, torch_device, 6)
    # Capital letter H fold forest rooted at residue 1: 1->{0,2}, 1-jump->4, 4->{3,5}.
    edges = _ff_edges(
        [EdgeType.polymer, 1, 0, 0],
        [EdgeType.polymer, 1, 2, 0],
        [EdgeType.jump, 1, 4, 0],
        [EdgeType.polymer, 4, 3, 0],
        [EdgeType.polymer, 4, 5, 0],
        [EdgeType.root_jump, -1, 1, 0],
    )
    return pose_stack, FoldForest.from_edges(edges)


def _gradcheck_system(system, torch_device):
    pose_stack, fold_forest = system
    km = PoseStackKinematicsModule(pose_stack, fold_forest)
    kincoords, dofs = kincoords_and_dofs_for_pose_stack_system(
        pose_stack, km, torch_device
    )
    return pose_stack, km, kincoords, dofs


@pytest.fixture
def pose_stack_gradcheck_test_system1(pose_stack_system1, torch_device):
    return _gradcheck_system(pose_stack_system1, torch_device)


@pytest.fixture
def pose_stack_gradcheck_test_system2(pose_stack_system2, torch_device):
    return _gradcheck_system(pose_stack_system2, torch_device)


def test_pose_stack_kinematics_module_smoke(
    pose_stack_gradcheck_test_system1, torch_backward_coverage, coord_weights
):
    """Smoke test of kinematic operation with backward-pass code coverage."""
    _, kinematics_module, _, dofs = pose_stack_gradcheck_test_system1
    coords = kinematics_module(dofs.raw)
    coords.register_hook(torch_backward_coverage)
    torch.sum(coord_weights * coords[:, :]).backward()
    assert dofs.raw.grad is not None


def _run_perturbed_gradcheck(system, coord_weights):
    _, kinematics_module, _, dofs = system
    torch.random.manual_seed(1663)
    start_dofs = (
        (dofs.raw + ((torch.rand_like(dofs.raw) - 0.5) * 0.01))
        .clone()
        .detach()
        .requires_grad_(True)
    )
    kop_gradcheck_report(
        lambda d: torch.sum(coord_weights * kinematics_module(d)[:, :]), start_dofs
    )


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed(
    pose_stack_gradcheck_test_system1, coord_weights, torch_device
):
    _run_perturbed_gradcheck(pose_stack_gradcheck_test_system1, coord_weights)


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed2(
    pose_stack_gradcheck_test_system2, coord_weights, torch_device
):
    _run_perturbed_gradcheck(pose_stack_gradcheck_test_system2, coord_weights)


def test_pose_stack_kinematic_torch_op_gradcheck(pose_stack_gradcheck_test_system1):
    _, kinematics_module, _, dofs = pose_stack_gradcheck_test_system1
    kop_gradcheck_report(kinematics_module, dofs.raw)


@requires_cuda
def test_pose_stack_kinematics_op_device(pose_stack_system1, torch_device):
    if torch_device.type != "cpu":
        return
    cpu_dev, cuda_dev = torch_device, torch.device("cuda")
    cpu_pose, ff = pose_stack_system1
    cpu_km = PoseStackKinematicsModule(cpu_pose, ff)
    cpu_pbt = cpu_pose.packed_block_types
    cuda_pbt = PackedBlockTypes.from_restype_list(
        cpu_pbt.chem_db,
        cpu_pbt.restype_set,
        cpu_pbt.active_block_types,
        device=cuda_dev,
    )
    cuda_pose = PoseStack(
        packed_block_types=cuda_pbt,
        **{f: getattr(cpu_pose, f).to(cuda_dev) for f in _POSE_TENSOR_FIELDS},
        pdb_info=cpu_pose.pdb_info,
        constraint_set=cpu_pose.constraint_set,
        device=cuda_dev,
    )
    cuda_km = PoseStackKinematicsModule(cuda_pose, ff)
    _, cpu_dofs = kincoords_and_dofs_for_pose_stack_system(cpu_pose, cpu_km, cpu_dev)
    _, cuda_dofs = kincoords_and_dofs_for_pose_stack_system(
        cuda_pose, cuda_km, cuda_dev
    )

    assert (
        cpu_km.kmd.forest.id.device.type == "cpu"
        and cuda_km.kmd.forest.id.device.type == "cuda"
    )
    assert_close(cpu_km.nodes_b, cuda_km.nodes_b.to(cpu_dev))
    assert_close(cpu_km.scans_b, cuda_km.scans_b.to(cpu_dev))
    assert_close(cpu_km.gens_b, cuda_km.gens_b)

    for km, wrong in ((cpu_km, cuda_dofs.raw), (cuda_km, cpu_dofs.raw)):
        with pytest.raises(RuntimeError):
            km(wrong)

    cpu_coords, cuda_coords = cpu_km(cpu_dofs.raw), cuda_km(cuda_dofs.raw)
    assert_close(cpu_coords, cuda_coords.to(cpu_dev))
    torch.sum(coord_weights_for_device(cpu_dev) * cpu_coords[:, :]).backward()
    torch.sum(coord_weights_for_device(cuda_dev) * cuda_coords[:, :]).backward()
    assert_close(cpu_dofs.raw.grad, cuda_dofs.raw.grad.to(cpu_dev))


def test_forward_with_ht_and_kin_deriv_match_autograd(
    pose_stack_gradcheck_test_system1,
):
    _, mod, _, kin_dofs = pose_stack_gradcheck_test_system1
    dofs = kin_dofs.raw
    coords, hts = cops._forward_with_ht_op(
        dofs, mod.nodes_f, mod.scans_f, mod.gens_f, mod.kinforest
    )
    assert_close(coords, mod(dofs))

    weights = torch.randn(
        coords.shape, dtype=coords.dtype, generator=torch.Generator().manual_seed(0)
    ).to(coords.device)
    tracked = dofs.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad((mod(tracked) * weights).sum(), tracked)
    actual = cops._kin_deriv_op(
        weights, hts, dofs, mod.nodes_b, mod.scans_b, mod.gens_b, mod.kinforest
    )
    assert_close(actual, expected)


def test_kinematics_module_caches_forest_and_invalidates_on_change(pose_stack_system2):
    pose, ff = pose_stack_system2
    mod1 = PoseStackKinematicsModule(pose, ff)
    clone = pose.clone()
    assert clone.inter_residue_connections is not pose.inter_residue_connections
    for variant in (
        pose.replace(coords=pose.coords + 0.1),
        pose.clone_sharing_topology(),
        clone,
    ):
        mod = PoseStackKinematicsModule(variant, ff)
        assert mod.kmd is mod1.kmd and mod.kinforest is mod1.kinforest

    assert (
        PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose)).kmd
        is not mod1.kmd
    )

    pose_mut = pose.clone_sharing_topology()
    assert PoseStackKinematicsModule(pose_mut, ff).kmd is mod1.kmd
    pose_mut.block_type_ind.copy_(pose_mut.block_type_ind)
    assert (
        PoseStackKinematicsModule(pose_mut, ff).kmd is mod1.kmd
    )  # irc fallback finds identical values

    pbt = pose.packed_block_types
    if pbt.n_types > 1:
        pose_diff = pose.clone_sharing_topology()
        orig = int(pose_diff.block_type_ind[0, 0].item())
        for alt in range(pbt.n_types):
            if alt != orig and int(pbt.n_atoms[alt].item()) == int(
                pbt.n_atoms[orig].item()
            ):
                pose_diff.block_type_ind[0, 0] = alt
                break
        if int(pose_diff.block_type_ind[0, 0].item()) != orig:
            assert PoseStackKinematicsModule(pose_diff, ff).kmd is not mod1.kmd


@requires_cuda
def test_batched_root_only_and_invalid_generations():
    dofs = torch.zeros(3, 9, device="cuda")
    tree = torch.zeros(3, 6, dtype=torch.int32, device="cuda")
    empty, gens = tree.new_empty(0), torch.zeros(1, 2, dtype=torch.int32)
    args = (dofs, empty, empty, gens, tree, 2, 1)
    xyz, hts = cops._forward_with_ht_batched_op(*args)
    assert_close(xyz, torch.zeros_like(xyz))
    grad = torch.ones_like(xyz)
    assert_close(cops._kin_deriv_batched_op(grad, hts, *args), torch.zeros_like(dofs))
    for table, forest, msg in (
        (gens.long(), tree, "gens_0"),
        (gens, tree.long(), "kintree"),
        (gens, tree[:, :5], "kintree"),
        (gens.new_tensor([[0, 0], [1, 0]]), tree, "offsets"),
        (gens.new_tensor([[0, 0], [0, 1], [0, 0]]), tree, "monotonic"),
    ):
        bad = (dofs, empty, empty, table, forest, 2, 1)
        with pytest.raises((RuntimeError, ValueError), match=msg):
            cops._forward_with_ht_batched_op(*bad)
        with pytest.raises((RuntimeError, ValueError), match=msg):
            cops._kin_deriv_batched_op(grad, hts, *bad)


def test_movemap_named_torsions_for_blocks_and_atom_dof_phi_c(pose_stack_system2):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)

    def new_mm():
        return MoveMap.from_pose_stack(pose)

    def mask_of(mm):
        return _dof_mask(pose, km, mm)

    mm_named = new_mm()
    mm_named.set_move_all_named_torsions_for_blocks(0, 2, True)
    mask_named = mask_of(mm_named)
    assert int(mask_named.sum().item()) > 0

    mm_mc_sc = new_mm()
    mm_mc_sc.set_move_all_mc_tors_for_blocks(0, 2, True)
    mm_mc_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    assert torch.equal(mask_named, mask_of(mm_mc_sc))

    mm_override_mc = new_mm()
    mm_override_mc.set_move_all_named_torsions_for_blocks(0, 2, True)
    mm_override_mc.set_move_all_mc_tors_for_blocks(0, 2, False)
    mm_sc = new_mm()
    mm_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    assert torch.equal(mask_of(mm_override_mc), mask_of(mm_sc))

    mm_global = new_mm()
    mm_global.move_all_named_torsions = True
    mm_minus_b2 = new_mm()
    mm_minus_b2.move_all_named_torsions = True
    mm_minus_b2.set_move_all_named_torsions_for_blocks(0, 2, False)
    mask_global = mask_of(mm_global)
    mask_minus_b2 = mask_of(mm_minus_b2)
    assert torch.equal(mask_minus_b2, mask_global & ~mask_named)

    mm_phi_c = new_mm()
    mm_phi_c.set_move_atom_dof_for_blocks(0, 2, 0, _PHI_C, True)
    assert int(mask_of(mm_phi_c)[:, _PHI_C].sum().item()) == 1

    # Slicing all padded block atoms must stop at block 2's actual atom count.
    mm_slice = new_mm()
    mm_slice.set_move_atom_dof_for_blocks(0, 2, slice(None), _PHI_C, True)
    mask_slice = mask_of(mm_slice)
    n2, n3 = (
        int(pose.packed_block_types.n_atoms[int(pose.block_type_ind[0, b])].item())
        for b in (2, 3)
    )
    b2_start, b3_start = (int(pose.block_coord_offset[0, b].item()) for b in (2, 3))
    assert n2 == 19 and pose.max_n_block_atoms > n2
    enabled = torch.sort(km.kmd.forest.id[mask_slice[:, _PHI_C]]).values
    assert torch.equal(
        enabled,
        torch.arange(
            b2_start, b2_start + n2, dtype=enabled.dtype, device=enabled.device
        ),
    )
    assert int(mask_slice.sum().item()) == n2
    b3_nodes = (km.kmd.forest.id >= b3_start) & (km.kmd.forest.id < b3_start + n3)
    assert int(b3_nodes.sum().item()) == n3 and not bool(
        mask_slice[b3_nodes].any().item()
    )


def test_movemap_cutpoint_torsions_do_not_alias_or_race(
    ubq_pdb, pose_stack_system2, torch_device
):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)
    b2_start, b3_start = (int(pose.block_coord_offset[0, b].item()) for b in (2, 3))
    b3_n_node = int((km.kmd.forest.id == b3_start).nonzero()[0].item())

    mm_b2, mm_b3, mm_all_minus_b2 = (MoveMap.from_pose_stack(pose) for _ in range(3))
    mm_b2.set_move_all_named_torsions_for_blocks(0, 2, True)
    mm_b3.set_move_all_named_torsions_for_blocks(0, 3, True)
    mm_all_minus_b2.move_all_named_torsions = True
    mm_all_minus_b2.set_move_all_named_torsions_for_blocks(0, 2, False)

    mms = (mm_b2, mm_b3, mm_all_minus_b2)
    refs = [_dof_mask(pose, km, mm) for mm in mms]
    enabled_b2 = km.kmd.forest.id[refs[0][:, _PHI_C]]
    assert bool(((enabled_b2 >= b2_start) & (enabled_b2 < b3_start)).all().item())
    assert not bool(refs[0][b3_n_node, _PHI_C].item())
    assert bool(refs[1][b3_n_node, _PHI_C].item()) and bool(
        refs[2][b3_n_node, _PHI_C].item()
    )

    for _ in range(20):
        for mm, ref in zip(mms, refs):
            assert torch.equal(_dof_mask(pose, km, mm), ref)

    labels, label_nodes = torsion_labels(pose, km, 0)
    assert len(set(label_nodes.tolist())) == int(label_nodes.numel())
    cutpoint_rejected = {(2, "psi"), (2, "omega"), (3, "phi")}
    accepted = 0
    for block in range(pose.max_n_blocks):
        for tor in _block_restype(pose, block).torsions:
            if (block, tor.name) in cutpoint_rejected:
                before = float(
                    get_named_torsions(pose, 0, block, tor.name, degrees=True)
                )
                with pytest.raises(ValueError, match="not a bonded degree of freedom"):
                    set_named_torsions(
                        pose,
                        0,
                        block,
                        tor.name,
                        _wrap_deg(before + 25.0),
                        fold_forest=ff,
                        degrees=True,
                    )
            else:
                _assert_torsion_roundtrip(pose, block, tor.name, 25.0, ff)
                accepted += 1
    assert len(labels) == accepted

    # Stress multi-pose cutpoints across reverse-polymer and jump-entered boundaries.
    poses_by_dev = {
        dev.type: PoseStackBuilder.from_poses(
            [_ubq_pose_stack(ubq_pdb, dev, 12)] * 4, device=dev
        )
        for dev in _active_devs(torch_device)
    }
    row_edges = [
        [_R, -1, 1, 0],
        [_P, 1, 0, 0],
        [_P, 1, 2, 0],
        [_J, 1, 4, 0],
        [_P, 4, 3, 0],
        [_P, 4, 5, 0],
        [_J, 4, 6, 1],
        [_P, 6, 8, 0],
        [_J, 6, 10, 2],
        [_P, 10, 9, 0],
        [_P, 10, 11, 0],
    ]
    ff_multi = FoldForest(
        max_n_edges=11,
        n_edges=numpy.full((4,), 11, dtype=int),
        edges=numpy.asarray([row_edges] * 4, dtype=int),
    )
    kms = {k: PoseStackKinematicsModule(p, ff_multi) for k, p in poses_by_dev.items()}
    for non_ideal in (False, True):
        for global_on, toggled in (
            (False, [2, 5, 8]),
            (True, [2, 5, 8]),
            (False, [3, 6, 9]),
        ):
            masks = {}
            for k, p in poses_by_dev.items():
                mm = MoveMap.from_pose_stack(p)
                mm.move_all_named_torsions, mm.non_ideal = global_on, non_ideal
                for b in toggled:
                    mm.set_move_all_named_torsions_for_blocks(
                        slice(None), b, not global_on
                    )
                masks[k] = _dof_mask(p, kms[k], mm)
                _assert_mask_stable(p, kms[k], mm, masks[k], 5)
            if "cuda" in masks:
                assert torch.equal(masks["cuda"].cpu(), masks["cpu"])


def test_movemap_and_named_torsions_central_bond_counterexamples(pose_stack_system2):
    pose_orig, ff_cut = pose_stack_system2
    ile_rt, phe_rt = _block_restype(pose_orig, 2), _block_restype(pose_orig, 3)

    # Counterexample 1: custom torsion C2-N3-CA3-C3 across cutpoint 2-/-3 with block 3 rooted on H.
    ile_ce1 = _clone_restype(
        ile_rt, name="ILE_CE1", torsions=ile_rt.torsions + (_REMOTE_PHI,)
    )
    phe_ce1 = _clone_restype(
        phe_rt,
        name="PHE_HROOT",
        default_jump_connection_atom="H",
        torsions=tuple(t for t in phe_rt.torsions if t.name != "phi"),
    )
    pose_ce1, ff_ce1 = (
        _pose_with_custom_restypes(pose_orig, {2: ile_ce1, 3: phe_ce1}),
        _cut_jump3_fold_forest(),
    )
    km_ce1 = PoseStackKinematicsModule(pose_ce1, ff_ce1)
    n3_node, ca3_node = _atom_node(pose_ce1, km_ce1, 3, "N"), _atom_node(
        pose_ce1, km_ce1, 3, "CA"
    )
    assert int(km_ce1.kmd.forest.parent[ca3_node].item()) == n3_node
    assert int(km_ce1.kmd.forest.doftype[ca3_node].item()) == int(NodeType.bond)

    mm_ce1 = MoveMap.from_pose_stack(pose_ce1)
    mm_ce1.set_move_named_torsion_for_blocks(0, 2, len(ile_ce1.torsions) - 1, True)
    assert _phi_c_nodes(pose_ce1, km_ce1, mm_ce1) == [ca3_node]

    labels_ce1, nodes_ce1 = torsion_labels(pose_ce1, km_ce1, 0)
    assert ca3_node in nodes_ce1.tolist()
    assert labels_ce1[nodes_ce1.tolist().index(ca3_node)].endswith(" remote_phi")
    _assert_torsion_roundtrip(pose_ce1, 2, "remote_phi", 30.0, ff_ce1)

    # Counterexample 2: reversed-atom-order block 2 omega (CA3-N3-C2-CA2) across cutpoint 2-/-3.
    rev_omega = _torsion("omega", 1, 0, "C", "CA")
    ile_ce2 = _clone_restype(
        ile_rt,
        name="ILE_REV_OMEGA",
        torsions=tuple(rev_omega if t.name == "omega" else t for t in ile_rt.torsions),
    )
    pose_ce2 = _pose_with_custom_restypes(pose_orig, {2: ile_ce2})
    km_ce2 = PoseStackKinematicsModule(pose_ce2, ff_cut)
    c2_node = _atom_node(pose_ce2, km_ce2, 2, "C")
    names_ce2 = [t.name for t in ile_ce2.torsions]
    psi_idx, omega_idx = names_ce2.index("psi"), names_ce2.index("omega")

    mm_omega_only = MoveMap.from_pose_stack(pose_ce2)
    mm_omega_only.set_move_named_torsion_for_blocks(0, 2, omega_idx, True)
    assert int(_dof_mask(pose_ce2, km_ce2, mm_omega_only).sum()) == 0

    mm_psi_on = MoveMap.from_pose_stack(pose_ce2)
    mm_psi_on.set_move_named_torsion_for_blocks(0, 2, psi_idx, True)
    mm_psi_on.set_move_named_torsion_for_blocks(0, 2, omega_idx, False)
    mm_psi_off = MoveMap.from_pose_stack(pose_ce2)
    mm_psi_off.set_move_named_torsion_for_blocks(0, 2, psi_idx, False)
    mm_psi_off.set_move_named_torsion_for_blocks(0, 2, omega_idx, True)
    for _ in range(20):
        mask_on = _dof_mask(pose_ce2, km_ce2, mm_psi_on)
        mask_off = _dof_mask(pose_ce2, km_ce2, mm_psi_off)
        assert bool(mask_on[c2_node, _PHI_C].item())
        assert not bool(mask_off[c2_node, _PHI_C].item())

    with pytest.raises(ValueError, match="not a bonded degree of freedom"):
        set_named_torsions(pose_ce2, 0, 2, "omega", 170.0, fold_forest=ff_cut)

    # Without the cutpoint, reversed-atom-order omega is a valid forest bond on N3.
    ff_nocut = FoldForest.reasonable_fold_forest(pose_ce2)
    km_nocut = PoseStackKinematicsModule(pose_ce2, ff_nocut)
    n3_node_ce2 = _atom_node(pose_ce2, km_nocut, 3, "N")
    assert _phi_c_nodes(pose_ce2, km_nocut, mm_omega_only) == [n3_node_ce2]
    _assert_torsion_roundtrip(pose_ce2, 2, "omega", 20.0, ff_nocut)


def test_aliased_torsions_precedence_and_coupled_batched_updates(ubq_pdb, torch_device):
    ff = _cut_jump3_fold_forest()
    poses_by_dev, kms_by_dev = {}, {}
    for dev in _active_devs(torch_device):
        pose_orig = _ubq_pose_stack(ubq_pdb, dev, 6)
        ile_rt, phe_rt = _block_restype(pose_orig, 2), _block_restype(pose_orig, 3)
        # Keep PHE's native phi AND add remote_phi on ILE so both resolve to CA3.
        pose_alias = _pose_with_custom_restypes(
            pose_orig,
            {
                2: _clone_restype(
                    ile_rt, name="ILE_ALIAS", torsions=ile_rt.torsions + (_REMOTE_PHI,)
                ),
                3: _clone_restype(
                    phe_rt, name="PHE_HROOT_WITH_PHI", default_jump_connection_atom="H"
                ),
            },
        )
        poses_by_dev[dev.type] = pose_alias
        kms_by_dev[dev.type] = PoseStackKinematicsModule(pose_alias, ff)

    pose, km = poses_by_dev[torch_device.type], kms_by_dev[torch_device.type]
    ile_bt, phe_bt = pose.packed_block_types.active_block_types[2:4]
    remote_phi_idx = len(ile_bt.torsions) - 1
    phe_phi_idx = [t.name for t in phe_bt.torsions].index("phi")
    ca3_node = _atom_node(pose, km, 3, "CA")

    # 1. Deterministic precedence merge in MinimizerMap (CPU == CUDA, ideal & non-ideal).
    scenarios = [
        (False, [(2, remote_phi_idx, True)], True),
        (True, [(2, remote_phi_idx, False)], False),
        (False, [(2, remote_phi_idx, True), (3, phe_phi_idx, False)], True),
        (False, [(2, remote_phi_idx, False), (3, phe_phi_idx, True)], True),
    ]
    for non_ideal in (False, True):
        cand_dofs = [0, 1, 2, _PHI_C] if non_ideal else [_PHI_C]
        exp_dofs = [
            d for d in cand_dofs if not bool(km.kmd.keep_atom_fixed[ca3_node, d].item())
        ]
        for global_on, overrides, expected_val in scenarios:
            masks = {}
            for dev_key, p in poses_by_dev.items():
                mm = MoveMap.from_pose_stack(p)
                mm.move_all_named_torsions, mm.non_ideal = global_on, non_ideal
                for block, tor_idx, flag in overrides:
                    mm.set_move_named_torsion_for_blocks(0, block, tor_idx, flag)
                mask = _dof_mask(p, kms_by_dev[dev_key], mm)
                _assert_mask_stable(p, kms_by_dev[dev_key], mm, mask, 10)
                for dof in exp_dofs:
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

    # 3. Coupled cross-cut batched updates must hit BOTH targets in either request order.
    target_b2_phi, target_remote_phi = -101.099, -95.991
    for names, targets in (
        (["phi", "remote_phi"], [target_b2_phi, target_remote_phi]),
        (["remote_phi", "phi"], [target_remote_phi, target_b2_phi]),
    ):
        moved = set_named_torsions(
            pose, 0, 2, names, targets, fold_forest=ff, degrees=True
        )
        _assert_torsion_close(moved, 2, "phi", target_b2_phi)
        _assert_torsion_close(moved, 2, "remote_phi", target_remote_phi)

    # 4. Cyclic cross-cut dependencies raise ValueError cleanly.
    cyc_parents = numpy.array([0, 0, 1, 2, 0, 4, 5], dtype=numpy.int32)
    cyc_doftypes = numpy.array([0, 1, 2, 2, 1, 2, 2], dtype=numpy.int32)
    cyc_map = {(0, 0, 0): (2, (6, 1, 2, 3)), (0, 1, 0): (5, (3, 4, 5, 6))}
    with pytest.raises(ValueError, match="cyclic dependency"):
        plan_torsion_updates(
            [(0, 0, 0, "tor_a"), (0, 1, 0, "tor_b")],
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
    parents, doftypes = [0, 0], [int(NodeType.root), int(NodeType.jump)]

    def add_chain(anchor: int, length: int) -> list[int]:
        ids, prev = [], anchor
        for _ in range(length):
            idx = len(parents)
            parents.append(prev)
            doftypes.append(int(NodeType.bond))
            ids.append(idx)
            prev = idx
        return ids

    trunk = add_chain(1, trunk_len)
    anchor = trunk[min(10, trunk_len - 1)]
    for count, length in (short_branches, med_branches, long_branches):
        for _ in range(count):
            add_chain(anchor, length)

    n = len(parents)
    id_t = torch.arange(n, dtype=torch.int32, device=device)
    id_t[0] = -1
    z = torch.zeros(n, dtype=torch.int32, device=device)
    return KinForest(
        id=id_t,
        doftype=torch.tensor(doftypes, dtype=torch.int32, device=device),
        parent=torch.tensor(parents, dtype=torch.int32, device=device),
        frame_x=z,
        frame_y=z,
        frame_z=z,
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "trunk_len,short_b,med_b,long_b",
    [
        (650, (140, 8), (6, 70), (1, 600)),
        (650, (240, 7), (6, 70), (1, 600)),
        (300, (90, 8), (4, 64), (1, 260)),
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
    kintree = torch.stack([getattr(forest, f) for f in _FOREST_FIELDS], dim=1)
    n_atoms = forest.id.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(17)
    dofs = torch.zeros((n_atoms, 9), dtype=dtype)
    dofs[1, :3] = torch.randn(3, generator=gen, dtype=dtype) * 0.5
    dofs[1, 3:6] = torch.randn(3, generator=gen, dtype=dtype) * 0.2
    dofs[2:, 0] = (torch.rand(n_atoms - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dofs[2:, 1] = 1.8 + 0.3 * torch.rand(n_atoms - 2, generator=gen, dtype=dtype)
    dofs[2:, 2] = 1.2 + 0.3 * torch.rand(n_atoms - 2, generator=gen, dtype=dtype)
    dofs[2:, 3] = (torch.rand(n_atoms - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dVdx = torch.randn((n_atoms, 3), generator=gen, dtype=dtype)

    fw, bw = ordering.forward_scan_paths, ordering.backward_scan_paths

    def run_gpu(d, g):
        xyz, hts = cops._forward_with_ht_op(d, fw.nodes, fw.scans, fw.gens, kintree)
        return (
            xyz,
            hts,
            cops._kin_deriv_op(g, hts, d, bw.nodes, bw.scans, bw.gens, kintree),
        )

    dofs_g, dVdx_g = dofs.to(device), dVdx.to(device)
    xyz_g, hts_g, dd_g = run_gpu(dofs_g, dVdx_g)
    xyz_c, hts_c = cops._forward_with_ht_op(
        dofs, fw.nodes.cpu(), fw.scans.cpu(), fw.gens, kintree.cpu()
    )
    dd_c = cops._kin_deriv_op(
        dVdx, hts_c, dofs, bw.nodes.cpu(), bw.scans.cpu(), bw.gens, kintree.cpu()
    )

    if dtype == torch.float64:
        assert_close(xyz_g.cpu(), xyz_c, atol=1e-12, rtol=1e-12)
        assert_close(hts_g.cpu(), hts_c, atol=1e-12, rtol=1e-12)
        assert_close(dd_g.cpu(), dd_c, atol=1e-11, rtol=1e-12)
    else:
        for gpu_t, cpu_t in ((xyz_g, xyz_c), (dd_g, dd_c)):
            assert (
                float((gpu_t.cpu() - cpu_t).abs().max() / (cpu_t.abs().max() + 1e-30))
                < 1e-5
            )

    # Verify zero host-device syncs via CUDA graph capture and replay.
    dofs_buf, dVdx_buf = dofs_g.clone(), dVdx_g.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            run_gpu(dofs_buf, dVdx_buf)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        xyz_cap, hts_cap, dd_cap = run_gpu(dofs_buf, dVdx_buf)

    dofs_new = dofs_g.clone()
    dofs_new[2:, 0] += 0.15
    dVdx_new = dVdx_g * 0.75 + 0.1
    dofs_buf.copy_(dofs_new)
    dVdx_buf.copy_(dVdx_new)
    graph.replay()

    xyz_ref, hts_ref, dd_ref = run_gpu(dofs_new, dVdx_new)
    assert_close(xyz_cap, xyz_ref, atol=0.0, rtol=0.0)
    assert_close(hts_cap, hts_ref, atol=0.0, rtol=0.0)
    tol = 1e-12 if dtype == torch.float64 else 0.0
    assert_close(dd_cap, dd_ref, atol=tol, rtol=tol)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_relative_frames_matches_cpu_after_translation(dtype):
    gen = torch.Generator().manual_seed(913)
    coords = torch.randn(37, 3, generator=gen, dtype=dtype)
    nodes = torch.arange(len(coords), dtype=torch.int32)
    parent, types = (nodes - 1).clamp(min=0), 1 + nodes % 2
    types[0] = 0
    args = [parent, nodes, (nodes + 1) % len(nodes), (nodes + 2) % len(nodes), types]
    args_gpu = [v.cuda() for v in args]
    for shift in (0.0, 7.25):
        x = coords + shift
        expected = cops._inverse_kin(x, *args)
        actual = cops._inverse_kin(x.cuda(), *args_gpu).cpu()
        cut = (types == NodeType.bond) & torch.isclose(
            expected[:, 0].abs(),
            expected.new_tensor(torch.pi),
            rtol=0,
            atol=4 * torch.finfo(dtype).eps,
        )
        assert_close(actual[:, 1:], expected[:, 1:])
        assert_close(actual[~cut, 0], expected[~cut, 0])
        assert_close(actual[cut, 0].sin(), expected[cut, 0].sin())
        assert_close(actual[cut, 0].cos(), expected[cut, 0].cos())
