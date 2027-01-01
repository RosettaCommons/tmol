import attr
import numpy as np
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
    "coords block_coord_offset block_coord_offset64 inter_residue_connections "
    "inter_residue_connections64 inter_block_bondsep block_type_ind "
    "block_type_ind64 chain_id chain_id64"
).split()


def _torsion(name, *specs):
    u = [
        (
            UnresolvedAtom(atom=s)
            if isinstance(s, str)
            else UnresolvedAtom(connection="up", bond_sep_from_conn=s)
        )
        for s in specs
    ]
    return Torsion(name=name, a=u[0], b=u[1], c=u[2], d=u[3])


_REMOTE_PHI = _torsion("remote_phi", "C", 0, 1, 2)


def _edges(*rows):
    return np.asarray([[[*r, 0] if len(r) == 3 else list(r) for r in rows]], dtype=int)


def _cut_jump3_ff() -> FoldForest:
    return FoldForest.from_edges(
        _edges((_R, -1, 1), (_P, 1, 0), (_P, 1, 2), (_J, 1, 3), (_P, 3, 5))
    )


def _active_devs(dev: torch.device) -> list[torch.device]:
    return [torch.device("cpu")] + ([dev] if dev.type == "cuda" else [])


def _ubq_pose(ubq_pdb: str, dev: torch.device, end: int) -> PoseStack:
    co, pbt = _default_canonical_ordering(), _default_packed_block_types(dev)
    cf = _canonical_form_from_pdb(co, ubq_pdb, dev, residue_start=0, residue_end=end)
    return _pose_stack_from_canonical_form(co, pbt, *cf)


def _wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _assert_tor(pose: PoseStack, blk: int, name: str, target: float):
    after = float(get_named_torsions(pose, 0, blk, name, degrees=True))
    assert abs(_wrap_deg(after - target)) < 1e-2, (blk, name, target, after)


def _roundtrip_tor(pose, blk, name, delta, ff):
    target = _wrap_deg(
        float(get_named_torsions(pose, 0, blk, name, degrees=True)) + delta
    )
    moved = set_named_torsions(pose, 0, blk, name, target, fold_forest=ff, degrees=True)
    _assert_tor(moved, blk, name, target)


def _rt(pose: PoseStack, blk: int) -> RefinedResidueType:
    return pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, blk])]


def _atom_node(
    pose: PoseStack, km: PoseStackKinematicsModule, blk: int, name: str
) -> int:
    aid = int(pose.block_coord_offset[0, blk]) + _rt(pose, blk).atom_to_idx[name]
    return int((km.kmd.forest.id == aid).nonzero()[0])


def _mm(pose, *ops, global_on=None, non_ideal=None) -> MoveMap:
    mm = MoveMap.from_pose_stack(pose)
    if global_on is not None:
        mm.move_all_named_torsions = global_on
    if non_ideal is not None:
        mm.non_ideal = non_ideal
    for method, *args in ops:
        getattr(mm, method)(*args)
    return mm


def _mask(pose: PoseStack, km: PoseStackKinematicsModule, mm: MoveMap):
    return MinimizerMap(pose, km.kmd, mm).dof_mask


def _phi_c_nodes(pose, km, mm):
    return _mask(pose, km, mm)[:, _PHI_C].nonzero().flatten().tolist()


def _check_cross_dev_masks(poses, kms, configs, repeats, check=None):
    for non_ideal in (False, True):
        for global_on, ops, extra in configs:
            masks = {}
            for k, p in poses.items():
                mm = _mm(p, *ops, global_on=global_on, non_ideal=non_ideal)
                m = _mask(p, kms[k], mm)
                for _ in range(repeats):
                    assert torch.equal(_mask(p, kms[k], mm), m)
                if check is not None:
                    check(kms[k], m, non_ideal, extra)
                masks[k] = m
            if "cuda" in masks:
                assert torch.equal(masks["cuda"].cpu(), masks["cpu"])


def _clone_rt(rt: RefinedResidueType, **overrides) -> RefinedResidueType:
    base = RefinedResidueType.__bases__[0]
    fields = {f.name: getattr(rt, f.name) for f in base.__attrs_attrs__ if f.init}
    return RefinedResidueType(**(fields | overrides))


def _pose_with_rts(pose: PoseStack, repl: dict[int, RefinedResidueType]) -> PoseStack:
    pbt0 = pose.packed_block_types
    rts = [
        repl.get(pos, pbt0.active_block_types[int(i)])
        for pos, i in enumerate(pose.block_type_ind[0].tolist())
    ]
    pbt = PackedBlockTypes.from_restype_list(
        pbt0.chem_db, pbt0.restype_set, rts, device=pose.device
    )
    seq = torch.arange(len(rts), dtype=torch.int32, device=pose.device)[None]
    return attr.evolve(
        pose, packed_block_types=pbt, block_type_ind=seq, block_type_ind64=seq.long()
    )


def _gradcheck(kop, start_dofs):
    def eval_kin(dofs_x):
        full = start_dofs.clone()
        full[:, :6] = dofs_x
        return kop(full)

    torch.autograd.gradcheck(
        eval_kin, start_dofs[:, :6], atol=1e-5, rtol=1e-3, nondet_tol=1e-6
    )


def _kin_dofs(pose: PoseStack, km: PoseStackKinematicsModule, dev):
    kf = km.kmd.forest
    kc = torch.zeros((kf.id.shape[0], 3), dtype=torch.float64, device=dev)
    kc[1:] = pose.coords.view(-1, 3)[kf.id[1:]].to(torch.float64)
    return kc, inverseKin(kf, kc, requires_grad=True)


def coord_weights_for_device(torch_device):
    return (torch.arange(3, dtype=torch.float32, device=torch_device) + 1).unsqueeze(0)


@pytest.fixture
def coord_weights(torch_device):
    # Non-uniform xyz weights avoid zero-stride dVdx collapse in torch backward.
    return coord_weights_for_device(torch_device)


@pytest.fixture
def pose_stack_system1(ubq_pdb: str, torch_device: torch.device):
    edges = _edges((_R, -1, 0), (_P, 0, 1))
    return _ubq_pose(ubq_pdb, torch_device, 2), FoldForest(
        max_n_edges=1, n_edges=np.full((1,), 1, dtype=int), edges=edges
    )


@pytest.fixture
def pose_stack_system2(ubq_pdb: str, torch_device: torch.device):
    # Capital letter H fold forest rooted at residue 1: 1->{0,2}, 1-jump->4, 4->{3,5}.
    e = ((_P, 1, 0), (_P, 1, 2), (_J, 1, 4), (_P, 4, 3), (_P, 4, 5), (_R, -1, 1))
    return _ubq_pose(ubq_pdb, torch_device, 6), FoldForest.from_edges(_edges(*e))


def _gc_sys(system, dev):
    pose, ff = system
    km = PoseStackKinematicsModule(pose, ff)
    return pose, km, *_kin_dofs(pose, km, dev)


@pytest.fixture
def pose_stack_gradcheck_test_system1(pose_stack_system1, torch_device):
    return _gc_sys(pose_stack_system1, torch_device)


@pytest.fixture
def pose_stack_gradcheck_test_system2(pose_stack_system2, torch_device):
    return _gc_sys(pose_stack_system2, torch_device)


def test_pose_stack_kinematics_module_smoke(
    pose_stack_gradcheck_test_system1, torch_backward_coverage, coord_weights
):
    """Smoke test of kinematic operation with backward-pass code coverage."""
    _, km, _, dofs = pose_stack_gradcheck_test_system1
    coords = km(dofs.raw)
    coords.register_hook(torch_backward_coverage)
    torch.sum(coord_weights * coords[:, :]).backward()
    assert dofs.raw.grad is not None


def _perturbed_gc(system, coord_weights):
    _, km, _, dofs = system
    torch.random.manual_seed(1663)
    start = (dofs.raw + (torch.rand_like(dofs.raw) - 0.5) * 0.01).detach().clone()
    _gradcheck(lambda d: torch.sum(coord_weights * km(d)[:, :]), start.requires_grad_())


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed(
    pose_stack_gradcheck_test_system1, coord_weights, torch_device
):
    _perturbed_gc(pose_stack_gradcheck_test_system1, coord_weights)


def test_pose_stack_kinematic_torch_op_gradcheck_perturbed2(
    pose_stack_gradcheck_test_system2, coord_weights, torch_device
):
    _perturbed_gc(pose_stack_gradcheck_test_system2, coord_weights)


def test_pose_stack_kinematic_torch_op_gradcheck(pose_stack_gradcheck_test_system1):
    _, km, _, dofs = pose_stack_gradcheck_test_system1
    _gradcheck(km, dofs.raw)


@requires_cuda
def test_pose_stack_kinematics_op_device(pose_stack_system1, torch_device):
    if torch_device.type != "cpu":
        return
    cpu, cuda = torch_device, torch.device("cuda")
    p_cpu, ff = pose_stack_system1
    b = p_cpu.packed_block_types
    p_gpu = PoseStack(
        packed_block_types=PackedBlockTypes.from_restype_list(
            b.chem_db, b.restype_set, b.active_block_types, device=cuda
        ),
        **{f: getattr(p_cpu, f).to(cuda) for f in _POSE_TENSOR_FIELDS},
        pdb_info=p_cpu.pdb_info,
        constraint_set=p_cpu.constraint_set,
        device=cuda,
    )
    km_c, km_g = PoseStackKinematicsModule(p_cpu, ff), PoseStackKinematicsModule(
        p_gpu, ff
    )
    d_c, d_g = _kin_dofs(p_cpu, km_c, cpu)[1], _kin_dofs(p_gpu, km_g, cuda)[1]
    assert km_c.kmd.forest.id.device.type == "cpu"
    assert km_g.kmd.forest.id.device.type == "cuda"
    for attr_name in ("nodes_b", "scans_b"):
        assert_close(getattr(km_c, attr_name), getattr(km_g, attr_name).to(cpu))
    assert_close(km_c.gens_b, km_g.gens_b)
    for km, wrong in ((km_c, d_g.raw), (km_g, d_c.raw)):
        with pytest.raises(RuntimeError):
            km(wrong)
    c_cpu, c_gpu = km_c(d_c.raw), km_g(d_g.raw)
    assert_close(c_cpu, c_gpu.to(cpu))
    for dev, c in ((cpu, c_cpu), (cuda, c_gpu)):
        torch.sum(coord_weights_for_device(dev) * c[:, :]).backward()
    assert_close(d_c.raw.grad, d_g.raw.grad.to(cpu))


def test_forward_with_ht_and_kin_deriv_match_autograd(
    pose_stack_gradcheck_test_system1,
):
    _, mod, _, kd = pose_stack_gradcheck_test_system1
    dofs = kd.raw
    coords, hts = cops._forward_with_ht_op(
        dofs, mod.nodes_f, mod.scans_f, mod.gens_f, mod.kinforest
    )
    assert_close(coords, mod(dofs))
    w = torch.randn(
        coords.shape, dtype=coords.dtype, generator=torch.Generator().manual_seed(0)
    ).to(coords.device)
    tracked = dofs.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad((mod(tracked) * w).sum(), tracked)
    actual = cops._kin_deriv_op(
        w, hts, dofs, mod.nodes_b, mod.scans_b, mod.gens_b, mod.kinforest
    )
    assert_close(actual, expected)


def test_kinematics_module_caches_forest_and_invalidates_on_change(pose_stack_system2):
    pose, ff = pose_stack_system2
    mod1 = PoseStackKinematicsModule(pose, ff)
    clone = pose.clone()
    assert clone.inter_residue_connections is not pose.inter_residue_connections
    for var in (
        pose.replace(coords=pose.coords + 0.1),
        pose.clone_sharing_topology(),
        clone,
    ):
        mod = PoseStackKinematicsModule(var, ff)
        assert mod.kmd is mod1.kmd and mod.kinforest is mod1.kinforest
    assert (
        PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose)).kmd
        is not mod1.kmd
    )
    mut = pose.clone_sharing_topology()
    assert PoseStackKinematicsModule(mut, ff).kmd is mod1.kmd
    mut.block_type_ind.copy_(mut.block_type_ind)
    # irc fallback finds identical values
    assert PoseStackKinematicsModule(mut, ff).kmd is mod1.kmd

    pbt = pose.packed_block_types
    if pbt.n_types > 1:
        diff = pose.clone_sharing_topology()
        orig = int(diff.block_type_ind[0, 0])
        alt = next(
            (
                i
                for i in range(pbt.n_types)
                if i != orig and pbt.n_atoms[i] == pbt.n_atoms[orig]
            ),
            None,
        )
        if alt is not None:
            diff.block_type_ind[0, 0] = alt
            assert PoseStackKinematicsModule(diff, ff).kmd is not mod1.kmd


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
        for fn in (
            lambda: cops._forward_with_ht_batched_op(*bad),
            lambda: cops._kin_deriv_batched_op(grad, hts, *bad),
        ):
            with pytest.raises((RuntimeError, ValueError), match=msg):
                fn()


def test_movemap_named_torsions_for_blocks_and_atom_dof_phi_c(pose_stack_system2):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)

    def m_for(*ops, global_on=None):
        return _mask(pose, km, _mm(pose, *ops, global_on=global_on))

    s_all = "set_move_all_named_torsions_for_blocks"
    s_mc, s_sc = "set_move_all_mc_tors_for_blocks", "set_move_all_sc_tors_for_blocks"
    s_dof = "set_move_atom_dof_for_blocks"

    m_named = m_for((s_all, 0, 2, True))
    assert int(m_named.sum()) > 0
    assert torch.equal(m_named, m_for((s_mc, 0, 2, True), (s_sc, 0, 2, True)))
    assert torch.equal(
        m_for((s_all, 0, 2, True), (s_mc, 0, 2, False)), m_for((s_sc, 0, 2, True))
    )
    assert torch.equal(
        m_for((s_all, 0, 2, False), global_on=True), m_for(global_on=True) & ~m_named
    )
    assert int(m_for((s_dof, 0, 2, 0, _PHI_C, True))[:, _PHI_C].sum()) == 1

    # Slicing all padded block atoms must stop at block 2's actual atom count.
    m_slice = m_for((s_dof, 0, 2, slice(None), _PHI_C, True))
    n2, n3 = (
        int(pose.packed_block_types.n_atoms[int(pose.block_type_ind[0, b])])
        for b in (2, 3)
    )
    b2, b3 = (int(pose.block_coord_offset[0, b]) for b in (2, 3))
    assert n2 == 19 and pose.max_n_block_atoms > n2
    enabled = torch.sort(km.kmd.forest.id[m_slice[:, _PHI_C]]).values
    assert torch.equal(
        enabled, torch.arange(b2, b2 + n2, dtype=enabled.dtype, device=enabled.device)
    )
    assert int(m_slice.sum()) == n2
    b3_nodes = (km.kmd.forest.id >= b3) & (km.kmd.forest.id < b3 + n3)
    assert int(b3_nodes.sum()) == n3 and not bool(m_slice[b3_nodes].any())


def test_movemap_cutpoint_torsions_do_not_alias_or_race(
    ubq_pdb, pose_stack_system2, torch_device
):
    pose, ff = pose_stack_system2
    km = PoseStackKinematicsModule(pose, ff)
    b2, b3 = (int(pose.block_coord_offset[0, b]) for b in (2, 3))
    b3_n = int((km.kmd.forest.id == b3).nonzero()[0])
    s_all = "set_move_all_named_torsions_for_blocks"
    mms = (
        _mm(pose, (s_all, 0, 2, True)),
        _mm(pose, (s_all, 0, 3, True)),
        _mm(pose, (s_all, 0, 2, False), global_on=True),
    )
    refs = [_mask(pose, km, mm) for mm in mms]
    en_b2 = km.kmd.forest.id[refs[0][:, _PHI_C]]
    assert bool(((en_b2 >= b2) & (en_b2 < b3)).all()) and not bool(
        refs[0][b3_n, _PHI_C]
    )
    assert bool(refs[1][b3_n, _PHI_C]) and bool(refs[2][b3_n, _PHI_C])
    for _ in range(20):
        for mm, ref in zip(mms, refs, strict=True):
            assert torch.equal(_mask(pose, km, mm), ref)

    labels, lnodes = torsion_labels(pose, km, 0)
    assert len(set(lnodes.tolist())) == int(lnodes.numel())
    rejected, accepted = {(2, "psi"), (2, "omega"), (3, "phi")}, 0
    for blk in range(pose.max_n_blocks):
        for tor in _rt(pose, blk).torsions:
            if (blk, tor.name) in rejected:
                t = _wrap_deg(
                    float(get_named_torsions(pose, 0, blk, tor.name, degrees=True))
                    + 25.0
                )
                with pytest.raises(ValueError, match="not a bonded degree of freedom"):
                    set_named_torsions(
                        pose, 0, blk, tor.name, t, fold_forest=ff, degrees=True
                    )
            else:
                _roundtrip_tor(pose, blk, tor.name, 25.0, ff)
                accepted += 1
    assert len(labels) == accepted

    # Stress multi-pose cutpoints across reverse-polymer and jump-entered boundaries.
    poses = {
        d.type: PoseStackBuilder.from_poses([_ubq_pose(ubq_pdb, d, 12)] * 4, device=d)
        for d in _active_devs(torch_device)
    }
    row = _edges(
        (_R, -1, 1),
        (_P, 1, 0),
        (_P, 1, 2),
        (_J, 1, 4),
        (_P, 4, 3),
        (_P, 4, 5),
        (_J, 4, 6, 1),
        (_P, 6, 8),
        (_J, 6, 10, 2),
        (_P, 10, 9),
        (_P, 10, 11),
    )
    ff_m = FoldForest(
        max_n_edges=11,
        n_edges=np.full((4,), 11, dtype=int),
        edges=np.repeat(row, 4, axis=0),
    )
    kms = {k: PoseStackKinematicsModule(p, ff_m) for k, p in poses.items()}
    cfgs = [
        (g, [(s_all, slice(None), b, not g) for b in blks], None)
        for g, blks in ((False, [2, 5, 8]), (True, [2, 5, 8]), (False, [3, 6, 9]))
    ]
    _check_cross_dev_masks(poses, kms, cfgs, 5)


def test_movemap_and_named_torsions_central_bond_counterexamples(pose_stack_system2):
    pose0, ff_cut = pose_stack_system2
    ile_rt, phe_rt = _rt(pose0, 2), _rt(pose0, 3)

    # Counterexample 1: custom torsion C2-N3-CA3-C3 across cutpoint 2-/-3 with block 3 rooted on H.
    ile1 = _clone_rt(ile_rt, name="ILE_CE1", torsions=ile_rt.torsions + (_REMOTE_PHI,))
    phe1 = _clone_rt(
        phe_rt,
        name="PHE_HROOT",
        default_jump_connection_atom="H",
        torsions=tuple(t for t in phe_rt.torsions if t.name != "phi"),
    )
    pose1, ff1 = _pose_with_rts(pose0, {2: ile1, 3: phe1}), _cut_jump3_ff()
    km1 = PoseStackKinematicsModule(pose1, ff1)
    n3, ca3 = _atom_node(pose1, km1, 3, "N"), _atom_node(pose1, km1, 3, "CA")
    assert int(km1.kmd.forest.parent[ca3]) == n3
    assert int(km1.kmd.forest.doftype[ca3]) == int(NodeType.bond)

    s_one = "set_move_named_torsion_for_blocks"
    mm1 = _mm(pose1, (s_one, 0, 2, len(ile1.torsions) - 1, True))
    assert _phi_c_nodes(pose1, km1, mm1) == [ca3]
    labels1, nodes1 = torsion_labels(pose1, km1, 0)
    assert ca3 in nodes1.tolist()
    assert labels1[nodes1.tolist().index(ca3)].endswith(" remote_phi")
    _roundtrip_tor(pose1, 2, "remote_phi", 30.0, ff1)

    # Counterexample 2: reversed-atom-order block 2 omega (CA3-N3-C2-CA2) across cutpoint 2-/-3.
    rev_om = _torsion("omega", 1, 0, "C", "CA")
    ile2 = _clone_rt(
        ile_rt,
        name="ILE_REV_OMEGA",
        torsions=tuple(rev_om if t.name == "omega" else t for t in ile_rt.torsions),
    )
    pose2 = _pose_with_rts(pose0, {2: ile2})
    km2 = PoseStackKinematicsModule(pose2, ff_cut)
    c2 = _atom_node(pose2, km2, 2, "C")
    names2 = [t.name for t in ile2.torsions]
    psi_i, om_i = names2.index("psi"), names2.index("omega")
    mm_om = _mm(pose2, (s_one, 0, 2, om_i, True))
    assert int(_mask(pose2, km2, mm_om).sum()) == 0
    mm_on = _mm(pose2, (s_one, 0, 2, psi_i, True), (s_one, 0, 2, om_i, False))
    mm_off = _mm(pose2, (s_one, 0, 2, psi_i, False), (s_one, 0, 2, om_i, True))
    for _ in range(20):
        assert bool(_mask(pose2, km2, mm_on)[c2, _PHI_C])
        assert not bool(_mask(pose2, km2, mm_off)[c2, _PHI_C])
    with pytest.raises(ValueError, match="not a bonded degree of freedom"):
        set_named_torsions(pose2, 0, 2, "omega", 170.0, fold_forest=ff_cut)

    # Without the cutpoint, reversed-atom-order omega is a valid forest bond on N3.
    ff_nc = FoldForest.reasonable_fold_forest(pose2)
    km_nc = PoseStackKinematicsModule(pose2, ff_nc)
    assert _phi_c_nodes(pose2, km_nc, mm_om) == [_atom_node(pose2, km_nc, 3, "N")]
    _roundtrip_tor(pose2, 2, "omega", 20.0, ff_nc)


def test_aliased_torsions_precedence_and_coupled_batched_updates(ubq_pdb, torch_device):
    ff = _cut_jump3_ff()
    poses, kms = {}, {}
    for dev in _active_devs(torch_device):
        p0 = _ubq_pose(ubq_pdb, dev, 6)
        ile_rt, phe_rt = _rt(p0, 2), _rt(p0, 3)
        # Keep PHE's native phi AND add remote_phi on ILE so both resolve to CA3.
        pa = _pose_with_rts(
            p0,
            {
                2: _clone_rt(
                    ile_rt, name="ILE_ALIAS", torsions=ile_rt.torsions + (_REMOTE_PHI,)
                ),
                3: _clone_rt(
                    phe_rt, name="PHE_HROOT_WITH_PHI", default_jump_connection_atom="H"
                ),
            },
        )
        poses[dev.type], kms[dev.type] = pa, PoseStackKinematicsModule(pa, ff)

    pose, km = poses[torch_device.type], kms[torch_device.type]
    ile_bt, phe_bt = pose.packed_block_types.active_block_types[2:4]
    r_idx, p_idx = len(ile_bt.torsions) - 1, [t.name for t in phe_bt.torsions].index(
        "phi"
    )
    ca3 = _atom_node(pose, km, 3, "CA")
    s_one = "set_move_named_torsion_for_blocks"

    # 1. Deterministic precedence merge in MinimizerMap (CPU == CUDA, ideal & non-ideal).
    cfgs = [
        (g, [(s_one, 0, b, i, f) for b, i, f in ovs], exp)
        for g, ovs, exp in (
            (False, [(2, r_idx, True)], True),
            (True, [(2, r_idx, False)], False),
            (False, [(2, r_idx, True), (3, p_idx, False)], True),
            (False, [(2, r_idx, False), (3, p_idx, True)], True),
        )
    ]

    def check_ca3(k, m, non_ideal, exp):
        for d in ([0, 1, 2, _PHI_C] if non_ideal else [_PHI_C]):
            if not bool(k.kmd.keep_atom_fixed[ca3, d]):
                assert bool(m[ca3, d]) is exp

    _check_cross_dev_masks(poses, kms, cfgs, 10, check_ca3)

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
    t_phi, t_rem = -101.099, -95.991
    for names, targets in (
        (["phi", "remote_phi"], [t_phi, t_rem]),
        (["remote_phi", "phi"], [t_rem, t_phi]),
    ):
        moved = set_named_torsions(
            pose, 0, 2, names, targets, fold_forest=ff, degrees=True
        )
        _assert_tor(moved, 2, "phi", t_phi)
        _assert_tor(moved, 2, "remote_phi", t_rem)

    # 4. Cyclic cross-cut dependencies raise ValueError cleanly.
    cyc_p = np.array([0, 0, 1, 2, 0, 4, 5], dtype=np.int32)
    cyc_d = np.array([0, 1, 2, 2, 1, 2, 2], dtype=np.int32)
    cyc_m = {(0, 0, 0): (2, (6, 1, 2, 3)), (0, 1, 0): (5, (3, 4, 5, 6))}
    with pytest.raises(ValueError, match="cyclic dependency"):
        plan_torsion_updates(
            [(0, 0, 0, "tor_a"), (0, 1, 0, "tor_b")],
            lambda p, b, t: cyc_m[(p, b, t)],
            cyc_p,
            cyc_d,
        )


def _unbalanced_kinforest(trunk_len, branches, dev: torch.device) -> KinForest:
    parents, dts = [0, 0], [int(NodeType.root), int(NodeType.jump)]

    def add_chain(anchor: int, length: int) -> list[int]:
        s = len(parents)
        parents.extend([anchor, *range(s, s + length - 1)])
        dts.extend([int(NodeType.bond)] * length)
        return list(range(s, s + length))

    trunk = add_chain(1, trunk_len)
    anchor = trunk[min(10, trunk_len - 1)]
    for count, length in branches:
        for _ in range(count):
            add_chain(anchor, length)

    n = len(parents)
    id_t = torch.arange(n, dtype=torch.int32, device=dev)
    id_t[0] = -1
    z = torch.zeros(n, dtype=torch.int32, device=dev)
    return KinForest(
        id=id_t,
        doftype=torch.tensor(dts, dtype=torch.int32, device=dev),
        parent=torch.tensor(parents, dtype=torch.int32, device=dev),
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
    dev = torch.device("cuda")
    forest = _unbalanced_kinforest(trunk_len, (short_b, med_b, long_b), dev)
    ordering = KinForestScanOrdering.calculate_from_kinforest(forest)
    kt = torch.stack([getattr(forest, f) for f in _FOREST_FIELDS], dim=1)
    n = forest.id.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(17)
    dofs = torch.zeros((n, 9), dtype=dtype)
    dofs[1, :3] = torch.randn(3, generator=gen, dtype=dtype) * 0.5
    dofs[1, 3:6] = torch.randn(3, generator=gen, dtype=dtype) * 0.2
    dofs[2:, 0] = (torch.rand(n - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dofs[2:, 1] = 1.8 + 0.3 * torch.rand(n - 2, generator=gen, dtype=dtype)
    dofs[2:, 2] = 1.2 + 0.3 * torch.rand(n - 2, generator=gen, dtype=dtype)
    dofs[2:, 3] = (torch.rand(n - 2, generator=gen, dtype=dtype) - 0.5) * 3.0
    dVdx = torch.randn((n, 3), generator=gen, dtype=dtype)
    fw, bw = ordering.forward_scan_paths, ordering.backward_scan_paths

    def run_op(d, g, *, cpu=False):
        t = (lambda x: x.cpu()) if cpu else (lambda x: x)
        xyz, hts = cops._forward_with_ht_op(d, t(fw.nodes), t(fw.scans), fw.gens, t(kt))
        return (
            xyz,
            hts,
            cops._kin_deriv_op(g, hts, d, t(bw.nodes), t(bw.scans), bw.gens, t(kt)),
        )

    d_g, g_g = dofs.to(dev), dVdx.to(dev)
    xyz_g, hts_g, dd_g = run_op(d_g, g_g)
    xyz_c, hts_c, dd_c = run_op(dofs, dVdx, cpu=True)
    if dtype == torch.float64:
        for gt, ct, atol in (
            (xyz_g, xyz_c, 1e-12),
            (hts_g, hts_c, 1e-12),
            (dd_g, dd_c, 1e-11),
        ):
            assert_close(gt.cpu(), ct, atol=atol, rtol=1e-12)
    else:
        for gt, ct in ((xyz_g, xyz_c), (dd_g, dd_c)):
            assert float((gt.cpu() - ct).abs().max() / (ct.abs().max() + 1e-30)) < 1e-5

    # Verify zero host-device syncs via CUDA graph capture and replay.
    d_buf, g_buf = d_g.clone(), g_g.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            run_op(d_buf, g_buf)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        xyz_cap, hts_cap, dd_cap = run_op(d_buf, g_buf)
    d_new, g_new = d_g.clone(), g_g * 0.75 + 0.1
    d_new[2:, 0] += 0.15
    d_buf.copy_(d_new)
    g_buf.copy_(g_new)
    graph.replay()
    xyz_ref, hts_ref, dd_ref = run_op(d_new, g_new)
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
    args_g = [v.cuda() for v in args]
    for shift in (0.0, 7.25):
        x = coords + shift
        exp = cops._inverse_kin(x, *args)
        act = cops._inverse_kin(x.cuda(), *args_g).cpu()
        cut = (types == NodeType.bond) & torch.isclose(
            exp[:, 0].abs(),
            exp.new_tensor(torch.pi),
            rtol=0,
            atol=4 * torch.finfo(dtype).eps,
        )
        assert_close(act[:, 1:], exp[:, 1:])
        assert_close(act[~cut, 0], exp[~cut, 0])
        assert_close(act[cut, 0].sin(), exp[cut, 0].sin())
        assert_close(act[cut, 0].cos(), exp[cut, 0].cos())
