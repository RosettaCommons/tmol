"""Regression tests for dock backend/GA slimming and boundary invariants."""

from dataclasses import replace
import math
import subprocess
import sys

import attr
import biotite.structure as struc
import numpy as np
import pytest
import torch
from torch.testing import assert_close
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from tmol import ligand as _lig, pose_stack_from_atom_array
from tmol.dock import (
    ExactBackend,
    GridBackend,
    _metal_context as _mc,
    ga as _ga,
    ligand_dofs as _ld,
    scoring_backend as _sb,
)
from tmol.pose import repeat_pose_stack
from tmol.score import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.score.gridscore._movable import movable_pose_stack
from tmol_core.io.split_block_mapping import SplitBlockMapping

_NAN, _INF = float("nan"), float("inf")


class _OpCounter(TorchDispatchMode):
    def __init__(self):
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        key = str(func)
        self.counts[key] = self.counts.get(key, 0) + 1
        return func(*args, **(kwargs or {}))


@pytest.fixture(scope="module")
def _metal_case():
    kw = dict(res_name="LIG", protonate=False, seed=17)
    db, _ = _lig.prepare_ligand_from_smiles("CCCS", **kw)
    lig = _lig.nonstandard_residue_info_from_smiles_via_mol2("CCCS", **kw).atom_array
    s0 = lig.coord[np.where(lig.element == "S")[0][0]]
    m, r = struc.AtomArray(1), struc.AtomArray(4)
    m.coord[0] = s0 + [2.3, 0, 0]
    m.atom_name[:], m.element[:], m.res_name[:] = "ZN", "Zn", "ZN"
    m.chain_id[:], m.res_id[:], m.hetero[:] = "Z", 1, True
    r.coord[:] = s0 + [[6, 0, 0], [7.4, 0, 0], [8.1, 1.3, 0], [7.5, 2.4, 0]]
    r.atom_name[:], r.element[:] = ["N", "CA", "C", "O"], ["N", "C", "C", "O"]
    r.res_name[:], r.chain_id[:], r.res_id[:], r.hetero[:] = "GLY", "A", 1, 0
    raw = pose_stack_from_atom_array(
        lig + m + r, device=torch.device("cpu"), param_db=db, optimize_hydrogens=False
    )
    ps = _mc.released_ligand(raw, 0)
    gb = GridBackend.from_pose_stack(
        ps, 0, db, voxel_spacing=0.5, kin_dtype=torch.float64
    )
    return ps, db, gb, lig, r, s0


def _build_mixed_metal_poses(
    _metal_case,
    shift_rows: tuple[bool, ...],
    *,
    use_grid_backend: bool = False,
    perturb: bool = False,
):
    ps, db, gb, _, _, _ = _metal_case
    be = gb if use_grid_backend else ExactBackend.from_pose_stack(ps, 0, param_db=db)
    view = _ga.search_layout(ps, be)
    pop = repeat_pose_stack(view.pose_stack, len(shift_rows))
    pop = attr.evolve(pop, coords=pop.coords.double())
    lay = _ga.LigandGeneLayout.from_pose_stack(
        pop, _ld.build_ligand_docking_dofs(pop, 0)
    )
    g0 = lay.genes_from_raw_dofs(lay.base_raw_dofs).clone()
    for p, sh in enumerate(shift_rows):
        if sh:
            g0[p, 0] += 12.0
    sb = view.backend.for_ligand_block(0) if use_grid_backend else view.backend
    det, reb = _ga.detect_metal_variants(lay.pose_stack_from_genes(g0), lay, sb)
    if not perturb:
        return det, reb, sb, lay
    g_rot = reb.genes_from_pose_stack(det).clone()
    g_rot[:, :3] += torch.tensor([0.2, -0.15, 0.3], dtype=torch.float64)
    g_rot[:, 3:6] += torch.tensor([0.15, -0.25, 0.1], dtype=torch.float64)
    g_rot[:, 6:] += 0.43
    return reb.pose_stack_from_genes(g_rot), reb, sb, lay


def _single_variant_oracle_genes(lay: _ga.LigandGeneLayout, ps):
    out = torch.zeros((ps.n_poses, lay.n_dof), dtype=ps.coords.dtype, device=ps.device)
    for p in range(ps.n_poses):
        t_p, c_p = lay.template.split(p), ps.split(p)
        l_p = _ga.LigandGeneLayout.from_pose_stack(
            t_p, _ld.build_ligand_docking_dofs(t_p, 0)
        )
        gs = l_p.genes_from_pose_stack(c_p)[0]
        out[p, :6] = gs[:6]
        v = int(t_p.block_type_ind64[0, 0])
        for col, idx in enumerate(lay.variants.torsion_map_host(v)):
            if idx >= 0:
                out[p, 6 + col] = gs[6 + idx]
    return out


def test_ga_module_namespace_preserves_legacy_bindings():
    assert hasattr(_ga, "Sequence") and hasattr(_ga, "metal_blocks")


@pytest.mark.parametrize(
    "bad",
    [
        -0.1,
        _NAN,
        _INF,
        1e100,
        True,
        np.bool_(True),
        np.array(True),
        torch.tensor(True),
        torch.tensor(1.0),
        np.array(1.0),
        torch.tensor([1.0]),
        np.array([1.0]),
    ],
)
def test_backend_rejects_invalid_rep_scale_and_metal_weight(
    cpu_grid_case, _metal_case, bad
):
    c = cpu_grid_case
    mps, _, mgb, _, _, _ = _metal_case
    sp, sb0, _ = mgb.search_view(mps)
    sb = sb0.for_ligand_block(0)
    eb = ExactBackend.from_pose_stack(c.reference, c.ligand_block, c.param_db)
    sb.set_metal_term(sp, 0.5)
    eb.set_metal_term(c.reference, 0.5)
    for b, ps in ((sb, sp), (eb, c.reference)):
        with pytest.raises((TypeError, ValueError), match="rep_scale"):
            with b.rep_scale(bad):
                pass
        with pytest.raises((TypeError, ValueError), match="metal weight"):
            b.set_metal_term(ps, bad)
    assert sb._metal_weight == 0.5 and eb._metal_weight == 0.5


def test_grid_search_view_reflects_receptor_only_and_weight_changes(cpu_grid_case):
    c = cpu_grid_case
    sched = _ga.GASchedule(npool=2, generations=1, maxiter=2)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
    with gb.receptor_terms_only():
        sp, sb, _ = gb.search_view(c.reference)
        assert_close(sb.score(sp), gb.for_ligand_block(0).score(sp), atol=0.0, rtol=0.0)

    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_ljrep, 1.0)
    gb2 = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    _ga.run_docking(c.reference, gb2, schedule=sched, seed=0)
    sf.set_weight(ScoreType.fa_ljrep, 0.0)
    sp2, sb2, _ = gb2.search_view(c.reference)
    assert_close(
        sb2.score(sp2),
        torch.zeros(sp2.n_poses, dtype=torch.float64),
        atol=0.0,
        rtol=0.0,
    )


def test_backend_atomicity_and_grid_view_isolation(cpu_grid_case, monkeypatch):
    c = cpu_grid_case
    gb, ps = c.backend, c.reference
    eb = ExactBackend.from_pose_stack(ps, c.ligand_block, c.param_db)
    boom = lambda *_: (_ for _ in ()).throw(RuntimeError("boom"))  # noqa: E731
    monkeypatch.setattr(eb, "_apply_weights", boom)
    with pytest.raises(RuntimeError, match="boom"):
        eb._score_function(torch.device("cpu"))
    assert not eb._score_functions
    monkeypatch.setattr(eb, "_apply_rep_scale", boom)
    with pytest.raises(RuntimeError, match="boom"):
        with eb.rep_scale(0.25):
            pass
    assert eb._rep_scale == 1.0
    pop = repeat_pose_stack(movable_pose_stack(ps, c.ligand_block), 2)
    dofs = _ld.build_ligand_docking_dofs(pop, 0)
    vals = (torch.ones(1),)
    assert _sb._write_into((torch.empty(1, device="meta"),), vals) is vals
    with torch.inference_mode():
        v = gb.for_ligand_block(0)
    assert v._scorers is not gb._scorers and v.ligand_variants is not gb.ligand_variants
    if gb.live_hbond is not None:
        f0 = gb.live_hbond._variant_fields[0]
        assert (
            getattr(v.live_hbond, f0).data_ptr()
            != getattr(gb.live_hbond, f0).data_ptr()
        )
    bt = int(pop.block_type_ind64[0, 0])
    abts = pop.packed_block_types.active_block_types
    variants = _ld.merge_ligand_variant_dofs({bt: dofs}, abts, pop.device)
    with torch.inference_mode():
        v.set_ligand_variants(variants, pop)
        v.apply_pose_variants(pop)
    assert not gb.ligand_variants and gb._pose_atom_state is None
    assert not any(t.is_inference() for t in v._pose_atom_state)
    v._atom_index_cache["k"] = "stale"
    wide = tuple(f"A{i}" for i in range(len(v.ligand_atom_types) + 1))
    with pytest.raises(ValueError, match="wider"):
        v.set_ligand_variants(replace(variants, atom_names=wide), pop)
    assert v.ligand_variant_dofs is variants and "k" in v._atom_index_cache
    v.set_ligand_variants(variants, pop)
    assert not v._atom_index_cache


def test_metal_term_validation_rerender_mixed_poses_and_inference_mode(_metal_case):
    ps, db, gb, lig, r, s0 = _metal_case
    sp, sb, _ = gb.search_view(ps)
    pop = repeat_pose_stack(sp, 2)
    with pytest.raises(ValueError, match="not configured"):
        sb._metal_energy_and_gradient(torch.zeros((2, 1, 3)))
    with pytest.raises(ValueError, match="None"):
        sb.set_metal_term(None, 1.0)
    mixed = pop.clone()
    mixed.block_type_ind[0, 1] = -1
    assert _ga._metal_reachable(mixed, 0, 0.5).tolist() == [False, True]
    sf4_res = next(res for res in db.chemical.residues if res.name == "SF4")
    sf4 = struc.AtomArray(8)
    for i, a in enumerate(sf4_res.atoms[:8]):
        sf4.coord[i] = s0 + [20.0 + 0.5 * i, 0.0, 0.0]
        sf4.atom_name[i] = a.name
        sf4.element[i] = "FE" if a.name.startswith("FE") else "S"
    sf4.res_name[:], sf4.chain_id[:], sf4.res_id[:], sf4.hetero[:] = "SF4", "Z", 1, True
    sf4_ps = _mc.released_ligand(
        pose_stack_from_atom_array(
            lig + sf4 + r,
            device=torch.device("cpu"),
            param_db=db,
            optimize_hydrogens=False,
        ),
        0,
    )
    sf4_pair = repeat_pose_stack(sf4_ps, 2)
    sf4_pair.block_type_ind64[0, 1] = -1
    sf4_pair.block_type_ind[0, 1] = -1
    assert _ga._metal_reachable(sf4_pair, 0, 0.0).tolist() == [False, True]

    with torch.inference_mode():
        sb.set_metal_term(mixed, 1.0)
        coords = sb._gather_movable_coords(mixed)
        e1, g1 = sb._metal_energy_and_gradient(coords)
    assert sb._metal_module and torch.isfinite(e1).all() and torch.isfinite(g1).all()
    r0 = sb._metal_render
    sb.set_metal_term(mixed, 2.0)
    sh = mixed.clone()
    sh.coords = torch.cat([torch.zeros_like(sh.coords[:, :1]), sh.coords], dim=1)
    sh.block_coord_offset = sh.block_coord_offset + 1
    sb.set_metal_term(sh, 2.0)
    assert sb._metal_render == r0 + 2
    cv = sb.for_ligand_block(0)
    assert (
        cv._metal_stack is not sb._metal_stack
        and cv._metal_module is not sb._metal_module
    )

    b_neg, b_off, b_ovf = mixed.clone(), mixed.clone(), mixed.clone()
    b_con, b_abs, b_slot = mixed.clone(), mixed.clone(), mixed.clone()
    b_neg.block_type_ind = torch._neg_view(torch.full_like(b_neg.block_type_ind, 2))
    b_off.block_coord_offset[0, 0] = mixed.max_n_pose_atoms
    b_ovf.block_coord_offset64[0, 0] = (1 << 63) - 1
    b_con.inter_residue_connections[0, 0, 0, 0] = mixed.max_n_blocks
    b_abs.inter_residue_connections64[1, 1, 0, 0] = 0
    b_abs.inter_residue_connections64[1, 1, 0, 1] = 0
    b_abs.block_type_ind64[1, 0] = -1
    b_slot.inter_residue_connections64[1, 0, 0, 0] = 1
    b_slot.inter_residue_connections64[1, 0, 0, 1] = 0
    for bad_ps in (b_neg, b_off, b_ovf, b_con, b_abs, b_slot):
        with pytest.raises(ValueError):
            sb.set_metal_term(bad_ps, 1.0)
    with pytest.raises(TypeError):
        sb._metal_energy_and_gradient(coords.to(torch.int64))
    for bad_c in (torch.tensor(1.0), coords[0], coords[:1], coords[:0], coords[:, :-1]):
        with pytest.raises(ValueError, match="cannot score"):
            sb._metal_energy_and_gradient(bad_c)
    sb.set_metal_term(None, 0.0)
    assert not (sb._metal_module or sb._metal_index or sb._metal_weight)


def test_mixed_variant_recover_genes_autograd_and_hot_loop_ops(_metal_case):
    ps, _, gb, _, _, _ = _metal_case
    det, reb, _, lay = _build_mixed_metal_poses(_metal_case, (False, True))
    assert len(reb.variants.dofs) == 2

    # Homogeneous 2-pose gene recovery triggers 0 host scalar reads.
    with _OpCounter() as c_hom:
        lay.genes_from_pose_stack(lay.template)
    assert c_hom.counts.get("aten._local_scalar_dense.default", 0) == 0

    g_rot = reb.genes_from_pose_stack(det).clone()
    g_rot[:, 6:] += 0.5
    ps_rot = reb.pose_stack_from_genes(g_rot)
    rec = reb.pose_stack_from_genes(reb.genes_from_pose_stack(ps_rot))
    assert_close(rec.coords, ps_rot.coords, atol=1e-12, rtol=1e-12)

    c_req = ps_rot.coords.detach().clone().requires_grad_(True)
    g_ad = reb.genes_from_pose_stack(attr.evolve(ps_rot, coords=c_req))
    g_ad[:, 6:].sum().backward()
    assert c_req.grad is not None and float(c_req.grad.abs().max()) > 0.1
    g_ref = reb.genes_from_pose_stack(ps_rot)
    g_split = reb.genes_from_pose_stack(
        attr.evolve(ps_rot, split_block_mapping=SplitBlockMapping(()))
    )
    assert_close(g_split, g_ref, atol=0.0, rtol=0.0)
    assert_close(g_ad.detach(), g_ref, atol=1e-14, rtol=1e-14)

    _, sb, _ = gb.search_view(ps)
    sb.set_ligand_variants(reb.variants, det)
    _, pres = sb._packed_from_union(det)
    mc = sb._gather_movable_coords(det)
    assert not bool(pres.all()) and bool((mc[~pres] == 0.0).all())

    with _OpCounter() as c_apply:
        sb.apply_pose_variants(det)
    assert c_apply.counts.get("aten.clone.default", 0) <= 3

    sb._ligand_variant_rows_cache = None
    with _OpCounter() as c_cold:
        sb._gather_movable_coords(det)
    assert c_cold.counts.get("aten._local_scalar_dense.default", 0) <= 1

    with _OpCounter() as c_warm:
        sb._gather_movable_coords(det)
    assert c_warm.counts.get("aten._local_scalar_dense.default", 0) == 0

    with _OpCounter() as c_zero:
        sb.set_metal_term(det, 0.0)
    assert c_zero.counts.get("aten._local_scalar_dense.default", 0) == 0


def test_search_view_invalidation_fake_tensor_and_zero_sync(cpu_grid_case):
    c = cpu_grid_case
    sched = _ga.GASchedule(npool=2, generations=1, maxiter=2)
    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_ljrep, 1.0)
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    # Positive cache-hit check after run_docking on unchanged backend.
    _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
    assert gb._search_view is not None
    cached0 = gb._search_view[1]
    _, sb0, _ = gb.search_view(c.reference)
    assert sb0 is cached0
    _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
    assert gb._search_view is not None
    cached_run = gb._search_view[1]
    _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
    assert gb._search_view is not None and gb._search_view[1] is cached_run

    # Zero aten::_local_scalar_dense under torch.profiler with tensor term_options.
    for opts in (
        {"soft_rep": torch.tensor(True)},
        {"ref_weights": {"LEU": torch.tensor(25.0)}},
    ):
        sf.set_options(opts)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            k_opt = gb._view_key()
        syncs = sum(
            e.count for e in prof.key_averages() if "aten::_local_scalar_dense" in e.key
        )
        assert syncs == 0
        with FakeTensorMode(allow_non_fake_inputs=True):
            assert gb._view_key() == k_opt
    sf.term_options["ref_weights"]["LEU"].fill_(30.0)
    assert gb._view_key() != k_opt
    sf.set_options({})

    def _prime_and_check_miss(mutate_fn):
        _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
        assert gb._search_view is not None
        prev = gb._search_view[1]
        mutate_fn()
        _, nxt, _ = gb.search_view(c.reference)
        assert nxt is not prev
        return nxt

    _prime_and_check_miss(lambda: sf.remove_term_for_score_type(ScoreType.fa_elec))
    _prime_and_check_miss(lambda: sf.retrieve_term_for_score_type(ScoreType.fa_elec))
    sb3 = _prime_and_check_miss(lambda: setattr(gb, "kin_dtype", torch.float32))
    assert sb3.kin_dtype == torch.float32
    sb4 = _prime_and_check_miss(
        lambda: setattr(gb, "ligand_charges", torch.zeros_like(gb.ligand_charges))
    )
    assert bool((sb4.ligand_charges == 0).all())
    _prime_and_check_miss(lambda: gb.ligand_charges.fill_(0.25))


def test_pose_blocks_shape_and_gather_offset_validation(_metal_case):
    ps, _, gb, _, _, _ = _metal_case
    sp, sb, _ = gb.search_view(ps)
    pop = repeat_pose_stack(sp, 2)

    q_bad_off = pop.clone()
    q_bad_off.block_coord_offset[1, 1] = -1
    with pytest.raises(ValueError, match="out of range"):
        sb.score(q_bad_off)

    bad_off_shape = attr.evolve(pop, block_coord_offset=pop.block_coord_offset[:, :1])
    bad_coords_ndim = attr.evolve(pop, coords=pop.coords[0])
    bad_coords_n = attr.evolve(pop, coords=pop.coords[:1])
    bad_conn_shape = attr.evolve(
        pop, inter_residue_connections=pop.inter_residue_connections[:, :1]
    )
    for bad in (bad_off_shape, bad_coords_ndim, bad_coords_n):
        with pytest.raises(ValueError, match="shape"):
            _sb._pose_blocks(bad)
    with pytest.raises(ValueError, match="shape"):
        _sb._pose_blocks(bad_conn_shape, check_conns=True)

    # Reject wrong connection widths {0, 1, max_n_conn + 1} before any mutation.
    max_c = pop.packed_block_types.max_n_conn
    sb_cfg = sb.for_ligand_block(0)
    sb_cfg.set_metal_term(pop, 1.0)
    pres_before = sb_cfg._metal_present.clone()
    for w in (0, 1, max_c + 1):
        bad_c = torch.full(
            (pop.n_poses, pop.max_n_blocks, w, 2),
            -1,
            dtype=pop.inter_residue_connections.dtype,
            device=pop.device,
        )
        bad_w = attr.evolve(pop, inter_residue_connections=bad_c)
        with pytest.raises(ValueError, match="shape"):
            _sb._pose_blocks(bad_w, check_conns=True)
        bad_w_no_metal = bad_w.clone()
        bad_w_no_metal.block_type_ind[:, 1] = -1
        with pytest.raises(ValueError, match="shape"):
            sb_cfg.set_metal_term(bad_w_no_metal, 1.0)
    assert sb_cfg._metal_module is not None
    assert_close(sb_cfg._metal_present, pres_before, atol=0, rtol=0)


def test_metal_term_atomic_rollback_on_failure(_metal_case, monkeypatch):
    ps, db, gb, _, _, _ = _metal_case
    sp, sb0, _ = gb.search_view(ps)
    sb = sb0.for_ligand_block(0)
    pop = repeat_pose_stack(sp, 2)
    sb.set_metal_term(pop, 1.0)
    idx_before = sb._metal_index.clone()
    pres_before = sb._metal_present.clone()
    bti_before = sb._metal_stack.block_type_ind64.clone()
    render_before = sb._metal_render

    alt = pop.clone()
    alt.block_type_ind[1, 1] = -1

    class _FailSecondCopy(TorchDispatchMode):
        def __init__(self):
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.copy_.default:
                self.n += 1
                if self.n == 2:
                    raise RuntimeError("injected copy failure")
            return func(*args, **(kwargs or {}))

    with pytest.raises(RuntimeError, match="injected copy failure"):
        with _FailSecondCopy():
            sb.set_metal_term(alt, 1.0)
    assert_close(sb._metal_index, idx_before, atol=0, rtol=0)
    assert_close(sb._metal_present, pres_before, atol=0, rtol=0)
    assert_close(sb._metal_stack.block_type_ind64, bti_before, atol=0, rtol=0)
    assert sb._metal_weight == 1.0 and sb._metal_render == render_before

    # One-shot TorchDispatchMode that executes copy_ into _metal_present THEN raises.
    class _FailAfterPresentCopy(TorchDispatchMode):
        def __init__(self, target):
            self.target = target
            self.fired = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if (
                not self.fired
                and func is torch.ops.aten.copy_.default
                and args
                and args[0] is self.target
            ):
                self.fired = True
                raise RuntimeError("post-copy boom")
            return out

    with pytest.raises(RuntimeError, match="post-copy boom"):
        with _FailAfterPresentCopy(sb._metal_present):
            sb.set_metal_term(alt, 1.0)
    assert_close(sb._metal_index, idx_before, atol=0, rtol=0)
    assert_close(sb._metal_present, pres_before, atol=0, rtol=0)
    assert_close(sb._metal_stack.block_type_ind64, bti_before, atol=0, rtol=0)
    assert sb._metal_weight == 1.0 and sb._metal_render == render_before

    # ExactBackend rollback: preserves trainable weight tensor object & membership.
    eb = ExactBackend.from_pose_stack(ps, 0, param_db=db)
    sf = eb._score_function(torch.device("cpu"))
    eb.set_metal_term(ps, 0.5)
    assert sf.get_weight(ScoreType.metal_coordination) == pytest.approx(0.5)

    sf.set_weight(ScoreType.metal_coordination, torch.tensor(0.375, requires_grad=True))
    orig_tw = sf.get_weight(ScoreType.metal_coordination)
    assert (
        orig_tw.requires_grad and ScoreType.metal_coordination in sf._trainable_weights
    )

    def _boom_before(sf_arg):
        raise RuntimeError("before-write boom")

    monkeypatch.setattr(eb, "_apply_weights", _boom_before)
    with pytest.raises(RuntimeError, match="before-write boom"):
        eb.set_metal_term(ps, 2.0)
    assert eb._metal_weight == 0.5
    assert sf.get_weight(ScoreType.metal_coordination) is orig_tw
    assert sf.get_weight(ScoreType.metal_coordination).requires_grad
    assert sf._trainable_weights[ScoreType.metal_coordination] is orig_tw

    def _boom_after(sf_arg):
        sf_arg.set_weight(ScoreType.metal_coordination, 2.0)
        raise RuntimeError("after-write boom")

    monkeypatch.setattr(eb, "_apply_weights", _boom_after)
    with pytest.raises(RuntimeError, match="after-write boom"):
        eb.set_metal_term(ps, 2.0)
    assert eb._metal_weight == 0.5
    assert sf.get_weight(ScoreType.metal_coordination) is orig_tw
    assert sf.get_weight(ScoreType.metal_coordination).requires_grad

    # ExactBackend rollback must not reactivate a previously removed metal term.
    sf.set_weight(ScoreType.metal_coordination, 0.5)
    sf.remove_term_for_score_type(ScoreType.metal_coordination)
    assert not sf.score_type_covered_by_contained_term(ScoreType.metal_coordination)
    with pytest.raises(RuntimeError, match="after-write boom"):
        eb.set_metal_term(ps, 2.0)
    assert not sf.score_type_covered_by_contained_term(ScoreType.metal_coordination)
    assert ScoreType.metal_coordination not in sf.all_score_types()


def test_union_cache_local_atom_swap_inference_backward_and_mixed_312_313_312(
    _metal_case,
):
    ps, _, gb, _, _, _ = _metal_case
    det, reb, _, _ = _build_mixed_metal_poses(_metal_case, (True, False, True))
    bts = det.block_type_ind64[:, 0].tolist()
    assert bts[0] == bts[2] and bts[1] != bts[0]

    # Mixed [312, 313, 312] matches per-pose single-variant oracle on active slots,
    # keeps inactive torsion slots exact 0.0, and ignores metal atom shifts.
    ps_rot, reb_r, _, _ = _build_mixed_metal_poses(
        _metal_case, (True, False, True), perturb=True
    )
    with torch.no_grad():
        g_ng = reb_r.genes_from_pose_stack(ps_rot)
        g_oracle = _single_variant_oracle_genes(reb_r, ps_rot)
    # Batched and single-pose rotations can round differently in float64.
    assert_close(g_ng, g_oracle, atol=1e-15, rtol=0.0)
    assert bool((g_ng[:, 6:][~reb_r.torsion_valid] == 0.0).all())
    ps_m = ps_rot.clone()
    ps_m.coords[1, int(ps_m.block_coord_offset64[1, 1])] += 0.8
    assert_close(reb_r.genes_from_pose_stack(ps_m), g_ng, atol=0.0, rtol=0.0)

    c_req = ps_rot.coords.detach().clone().requires_grad_(True)
    g_ad = reb_r.genes_from_pose_stack(attr.evolve(ps_rot, coords=c_req))
    assert_close(g_ad.detach(), g_ng, atol=0.0, rtol=0.0)
    g_ad.sum().backward()
    assert c_req.grad is not None and float(c_req.grad.abs().max()) > 0.1
    assert (
        float(c_req.grad[1, int(ps_rot.block_coord_offset64[1, 1])].abs().max()) == 0.0
    )

    # High 3: cold mixed-variant gather under inference_mode -> eager backward works.
    _, sb0, _ = gb.search_view(ps)
    sb = sb0.for_ligand_block(0)
    sb.set_ligand_variants(reb.variants, det)
    sb._atom_index_cache.clear()
    sb._packed_ligand_variants = sb._ligand_variant_rows_cache = None
    with torch.inference_mode():
        mc_inf = sb._gather_movable_coords(det)
    assert not sb._atom_index_cache
    assert sb._packed_ligand_variants is None and sb._ligand_variant_rows_cache is None
    c_eg = det.coords.detach().clone().requires_grad_(True)
    mc_eg = sb._gather_movable_coords(attr.evolve(det, coords=c_eg))
    assert_close(mc_eg.detach(), mc_inf, atol=0.0, rtol=0.0)
    mc_eg.sum().backward()
    assert c_eg.grad is not None and float(c_eg.grad.abs().sum()) > 0.0

    # High 1: in-place swap of variant local_atom invalidates _atom_index_cache.
    mc_before = sb._gather_movable_coords(det).clone()
    la = sb.ligand_variants[bts[0]].local_atom
    a0, a1 = int(la[0]), int(la[1])
    assert a0 >= 0 and a1 >= 0 and a0 != a1
    la[0], la[1] = a1, a0
    sb.apply_pose_variants(det)
    mc_after = sb._gather_movable_coords(det)
    assert_close(mc_after[0, 0], mc_before[0, 1], atol=0.0, rtol=0.0)
    assert_close(mc_after[0, 1], mc_before[0, 0], atol=0.0, rtol=0.0)
    sb._atom_index_cache.clear()
    assert_close(mc_after, sb._gather_movable_coords(det), atol=0.0, rtol=0.0)


def test_recover_genes_full_autograd_matches_finite_diff(_metal_case):
    ps, db, _, _, _, _ = _metal_case
    view = _ga.search_layout(ps, ExactBackend.from_pose_stack(ps, 0, param_db=db))
    pop = attr.evolve(
        repeat_pose_stack(view.pose_stack, 2),
        coords=repeat_pose_stack(view.pose_stack, 2).coords.double(),
    )
    dofs = _ld.build_ligand_docking_dofs(pop, 0)
    single_lay = _ga.LigandGeneLayout.from_pose_stack(pop, dofs)
    g0 = single_lay.genes_from_raw_dofs(single_lay.base_raw_dofs).clone()
    g0[0, :3] += torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64)
    g0[0, 3:6] += torch.tensor([0.25, -0.35, 0.15], dtype=torch.float64)
    g0[1, 0] += 12.0
    g0[:, 6:] += 0.3
    moved = single_lay.pose_stack_from_genes(g0)
    det, mixed_lay = _ga.detect_metal_variants(moved, single_lay, view.backend)

    eps = 1e-6
    gen = torch.Generator().manual_seed(0)
    for lay, cur in ((single_lay, moved), (mixed_lay, det)):
        base_c = cur.coords.detach().clone()
        n_genes = lay.genes_from_raw_dofs(lay.base_raw_dofs).shape[1]
        w = torch.arange(1, n_genes - 5, dtype=torch.float64) * 0.1
        d = torch.randn(base_c.shape, dtype=torch.float64, generator=gen)
        d = d / d.norm()
        c_req = base_c.clone().requires_grad_(True)
        g_ad = lay.genes_from_pose_stack(attr.evolve(cur, coords=c_req))
        (g_ad[:, 6:] * w).sum().backward()
        with torch.no_grad():
            g_ng = lay.genes_from_pose_stack(cur)
            g_p = lay.genes_from_pose_stack(attr.evolve(cur, coords=base_c + eps * d))
            g_m = lay.genes_from_pose_stack(attr.evolve(cur, coords=base_c - eps * d))
        assert torch.equal(g_ad.detach(), g_ng)
        fd_dir = ((g_p[:, 6:] - g_m[:, 6:]) * w).sum() / (2.0 * eps)
        ad_dir = (c_req.grad * d).sum()
        assert abs(float(ad_dir - fd_dir)) < 1e-6
        for p in range(cur.n_poses):
            for col in range(6, n_genes):
                c_col = base_c.clone().requires_grad_(True)
                lay.genes_from_pose_stack(attr.evolve(cur, coords=c_col))[
                    p, col
                ].backward()
                fd_col = float((g_p[p, col] - g_m[p, col]) / (2.0 * eps))
                ad_col = float((c_col.grad * d).sum())
                assert abs(ad_col - fd_col) < 1e-6
                active = bool(lay.torsion_valid[p, col - 6])
                assert (abs(ad_col) > 1e-3) if active else (ad_col == 0.0)


def test_search_view_live_table_mutation_invalidation_and_inference_guard(
    cpu_grid_case,
):
    c = cpu_grid_case
    sched = _ga.GASchedule(npool=2, generations=1, maxiter=2)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    assert gb.live_hbond is not None
    assert gb.live_lk_ball is not None
    assert gb.live_ligand_intra is not None

    def _prime_and_check_miss(mutate_fn):
        _ga.run_docking(c.reference, gb, schedule=sched, seed=0)
        assert gb._search_view is not None
        prev = gb._search_view[1]
        mutate_fn()
        _, nxt, _ = gb.search_view(c.reference)
        assert nxt is not prev
        return nxt

    # In-place and cloned-tensor mutations across live_hbond, live_lk_ball,
    # live_ligand_intra, and grids must all invalidate the cached search_view.
    _prime_and_check_miss(lambda: gb.live_hbond.global_params.add_(0.0))
    _prime_and_check_miss(
        lambda: object.__setattr__(
            gb.live_hbond,
            "ligand_donor_atoms",
            gb.live_hbond.ligand_donor_atoms.clone(),
        )
    )
    _prime_and_check_miss(lambda: gb.live_lk_ball.ligand_atom_params.add_(0.0))
    _prime_and_check_miss(
        lambda: object.__setattr__(
            gb.live_lk_ball,
            "ligand_atom_params",
            gb.live_lk_ball.ligand_atom_params.clone(),
        )
    )
    _prime_and_check_miss(lambda: gb.live_ligand_intra._weights.add_(0.0))
    _prime_and_check_miss(
        lambda: object.__setattr__(
            gb.live_ligand_intra, "_weights", gb.live_ligand_intra._weights.clone()
        )
    )
    _prime_and_check_miss(
        lambda: gb.live_ligand_intra.ligand_pose_stack.coords.add_(0.0)
    )

    # Finding 2: score-changing in-place mutation of FP64 grid coeffs under FP32
    # scoring must invalidate cached GridSet._device_copies and match a cold backend.
    sf_atr = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf_atr.set_weight(ScoreType.fa_ljatr, 1.0)
    gb_f32 = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf_atr,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    assert gb_f32.grids.fa_atr_coeffs.dtype == torch.float64
    r_before = _ga.run_docking(c.reference, gb_f32, schedule=sched, seed=7)
    assert gb_f32._search_view is not None
    prev_f32 = gb_f32._search_view[1]
    gb_f32.grids.fa_atr_coeffs.add_(1.0)
    r_warm = _ga.run_docking(c.reference, gb_f32, schedule=sched, seed=7)
    assert gb_f32._search_view is not None and gb_f32._search_view[1] is not prev_f32
    gb_cold = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf_atr,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    gb_cold.grids.fa_atr_coeffs.add_(1.0)
    r_cold = _ga.run_docking(c.reference, gb_cold, schedule=sched, seed=7)
    assert_close(r_warm.ranked_energies, r_cold.ranked_energies, atol=0.0, rtol=0.0)
    assert float((r_warm.ranked_energies - r_before.ranked_energies).abs().min()) > 10.0

    # Mutating the search view's own cloned live table prevents re-caching.
    _, sb_mut, _ = gb.search_view(c.reference)
    sb_mut.live_hbond.ligand_donor_atoms.add_(0)
    gb._cache_search_view(sb_mut)
    assert gb._search_view is None

    # Zero aten::_local_scalar_dense under torch.profiler and FakeTensorMode parity.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        k_live = gb._view_key()
    syncs = sum(
        e.count for e in prof.key_averages() if "aten::_local_scalar_dense" in e.key
    )
    assert syncs == 0
    with FakeTensorMode(allow_non_fake_inputs=True):
        assert gb._view_key() == k_live

    # Inference tensors on live tables must never be cached into _search_view.
    orig_gp = gb.live_hbond.global_params
    with torch.inference_mode():
        inf_gp = orig_gp.clone()
    assert inf_gp.is_inference()
    object.__setattr__(gb.live_hbond, "global_params", inf_gp)
    try:
        _, sb_inf, _ = gb.search_view(c.reference)
        gb._cache_search_view(sb_inf)
        assert gb._search_view is None
    finally:
        object.__setattr__(gb.live_hbond, "global_params", orig_gp)


def test_set_metal_term_incompatible_block_type_ind_dtype_and_rollback(_metal_case):
    ps, _, gb, _, _, _ = _metal_case
    sp, sb0, _ = gb.search_view(ps)
    sb = sb0.for_ligand_block(0)
    pop = repeat_pose_stack(sp, 2)
    assert pop.block_type_ind.dtype == torch.int32

    sb.set_metal_term(pop, 1.0)
    render0 = sb._metal_render

    alt64 = attr.evolve(pop.clone(), block_type_ind=pop.block_type_ind.to(torch.int64))
    alt64.block_type_ind[1, 1] = -1
    sb.set_metal_term(alt64, 1.0)
    assert sb._metal_render == render0 + 1
    assert sb._metal_stack.block_type_ind.dtype == torch.int64
    assert int(sb._metal_stack.block_type_ind[1, 1]) == -1
    assert int(sb._metal_stack.block_type_ind64[1, 1]) == -1

    fresh = sb0.for_ligand_block(0)
    fresh.set_metal_term(alt64, 1.0)
    mc = sb._gather_movable_coords(alt64)
    e_upd, g_upd = sb._metal_energy_and_gradient(mc)
    e_ref, g_ref = fresh._metal_energy_and_gradient(mc)
    assert_close(e_upd, e_ref, atol=0.0, rtol=0.0)
    assert_close(g_upd, g_ref, atol=0.0, rtol=0.0)
    assert float(e_upd[1]) == 0.0

    # Post-copy rollback on int64 block_type_ind (where block_type_ind64 aliases it).
    idx_before = sb._metal_index.clone()
    pres_before = sb._metal_present.clone()
    bti_before = sb._metal_stack.block_type_ind.clone()
    render1 = sb._metal_render
    alt64_full = attr.evolve(
        pop.clone(), block_type_ind=pop.block_type_ind.to(torch.int64)
    )

    class _FailOnLastCopy(TorchDispatchMode):
        def __init__(self, target):
            self.target = target
            self.fired = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if (
                not self.fired
                and func is torch.ops.aten.copy_.default
                and args
                and args[0] is self.target
            ):
                self.fired = True
                raise RuntimeError("int64 post-copy boom")
            return out

    with pytest.raises(RuntimeError, match="int64 post-copy boom"):
        with _FailOnLastCopy(sb._metal_stack.inter_residue_connections64):
            sb.set_metal_term(alt64_full, 1.0)
    assert_close(sb._metal_index, idx_before, atol=0, rtol=0)
    assert_close(sb._metal_present, pres_before, atol=0, rtol=0)
    assert_close(sb._metal_stack.block_type_ind, bti_before, atol=0, rtol=0)
    assert_close(sb._metal_stack.block_type_ind64, bti_before, atol=0, rtol=0)
    assert sb._metal_render == render1


def test_recover_genes_unified_forward_and_full_column_fd_parity(_metal_case):
    # Both [312, 313, 312] and [313, 312] mixed-variant layouts.
    ps_3, lay_3, _, _ = _build_mixed_metal_poses(
        _metal_case, (True, False, True), perturb=True
    )
    ps_2, lay_2, _, _ = _build_mixed_metal_poses(
        _metal_case, (False, True), perturb=True
    )
    b3 = ps_3.block_type_ind64[:, 0].tolist()
    b2 = ps_2.block_type_ind64[:, 0].tolist()
    assert b3[0] == b3[2] and b3[1] != b3[0]
    assert b2[0] == b3[1] and b2[1] == b3[0]

    eps = 1e-6
    gen = torch.Generator().manual_seed(7)
    for cur, lay in ((ps_3, lay_3), (ps_2, lay_2)):
        base_c = cur.coords.detach().clone()
        with torch.no_grad():
            g_ng = lay.genes_from_pose_stack(cur)
            g_oracle = _single_variant_oracle_genes(lay, cur)
        assert_close(g_ng, g_oracle, atol=1e-15, rtol=0.0)
        assert bool((g_ng[:, 6:][~lay.torsion_valid] == 0.0).all())
        c_req = base_c.clone().requires_grad_(True)
        g_ad = lay.genes_from_pose_stack(attr.evolve(cur, coords=c_req))
        assert_close(g_ad.detach(), g_ng, atol=0.0, rtol=0.0)

        d = torch.randn(base_c.shape, dtype=torch.float64, generator=gen)
        d = d / d.norm()
        with torch.no_grad():
            g_p = lay.genes_from_pose_stack(attr.evolve(cur, coords=base_c + eps * d))
            g_m = lay.genes_from_pose_stack(attr.evolve(cur, coords=base_c - eps * d))
        for p in range(cur.n_poses):
            for col in range(6, g_ad.shape[1]):
                c_col = base_c.clone().requires_grad_(True)
                lay.genes_from_pose_stack(attr.evolve(cur, coords=c_col))[
                    p, col
                ].backward()
                fd_col = float((g_p[p, col] - g_m[p, col]) / (2.0 * eps))
                ad_col = float((c_col.grad * d).sum())
                assert abs(ad_col - fd_col) < 1e-7
                if not bool(lay.torsion_valid[p, col - 6]):
                    assert ad_col == 0.0

    # Check the same single-variant reference at gimbal lock.
    jn = lay_2.index.jump_nodes
    lR0 = _ga._zyx_rotation_matrix(lay_2.base_raw_dofs[jn, 6:9])
    r_gim = _ga._zyx_rotation_matrix(
        torch.tensor([[0.3, math.pi / 2.0, 0.0]], dtype=torch.float64)
    ).expand(2, 3, 3)
    g_gim = lay_2.genes_from_pose_stack(lay_2.template).clone()
    g_gim[:, 3:6] = _ga._rotation_matrix_to_zyx(lR0.transpose(-1, -2) @ r_gim)
    ps_gim = lay_2.pose_stack_from_genes(g_gim)
    with torch.no_grad():
        assert_close(
            lay_2.genes_from_pose_stack(ps_gim),
            _single_variant_oracle_genes(lay_2, ps_gim),
            atol=1e-15,
            rtol=0.0,
        )


def test_set_metal_term_updates_buffers_under_python_dash_o():
    code = (
        "import biotite.structure as struc, numpy as np, torch\n"
        "from torch.testing import assert_close\n"
        "from tmol import ligand as _lig, pose_stack_from_atom_array\n"
        "from tmol.dock import GridBackend, _metal_context as _mc, ga as _ga, ligand_dofs as _ld\n"
        "from tmol.pose import repeat_pose_stack\n"
        "if __debug__: raise AssertionError('expected -O')\n"
        "kw = dict(res_name='LIG', protonate=False, seed=17)\n"
        "db, _ = _lig.prepare_ligand_from_smiles('CCCS', **kw)\n"
        "lig = _lig.nonstandard_residue_info_from_smiles_via_mol2('CCCS', **kw).atom_array\n"
        "s0 = lig.coord[np.where(lig.element == 'S')[0][0]]\n"
        "m, r = struc.AtomArray(1), struc.AtomArray(4)\n"
        "m.coord[0] = s0 + [2.3, 0, 0]\n"
        "m.atom_name[:], m.element[:], m.res_name[:] = 'ZN', 'Zn', 'ZN'\n"
        "m.chain_id[:], m.res_id[:], m.hetero[:] = 'Z', 1, True\n"
        "r.coord[:] = s0 + [[6, 0, 0], [7.4, 0, 0], [8.1, 1.3, 0], [7.5, 2.4, 0]]\n"
        "r.atom_name[:], r.element[:] = ['N', 'CA', 'C', 'O'], ['N', 'C', 'C', 'O']\n"
        "r.res_name[:], r.chain_id[:], r.res_id[:], r.hetero[:] = 'GLY', 'A', 1, 0\n"
        "raw = pose_stack_from_atom_array(lig + m + r, device=torch.device('cpu'), param_db=db, optimize_hydrogens=False)\n"
        "ps = _mc.released_ligand(raw, 0)\n"
        "gb = GridBackend.from_pose_stack(ps, 0, db, voxel_spacing=0.5, kin_dtype=torch.float64)\n"
        "sp, sb, _ = gb.search_view(ps)\n"
        "pop = repeat_pose_stack(sp, 2)\n"
        "lay = _ga.LigandGeneLayout.from_pose_stack(pop, _ld.build_ligand_docking_dofs(pop, 0))\n"
        "det, reb = _ga.detect_metal_variants(pop, lay, sb)\n"
        "sb.set_ligand_variants(reb.variants, det)\n"
        "sb.set_metal_term(det, 1.0)\n"
        "mc = sb._gather_movable_coords(det)\n"
        "det2 = det.clone()\n"
        "det2.inter_residue_connections[1] = -1\n"
        "det2.inter_residue_connections64[1] = -1\n"
        "sb.set_metal_term(det2, 1.0)\n"
        "e_w, g_w = sb._metal_energy_and_gradient(mc)\n"
        "fresh = gb.for_ligand_block(0)\n"
        "fresh.set_ligand_variants(reb.variants, det2)\n"
        "fresh.set_metal_term(det2, 1.0)\n"
        "e_f, g_f = fresh._metal_energy_and_gradient(mc)\n"
        "assert_close(e_w, e_f, atol=0.0, rtol=0.0)\n"
        "assert_close(g_w, g_f, atol=0.0, rtol=0.0)\n"
        "if not (abs(float(e_w[1])) < 1e-6): raise AssertionError(e_w)\n"
    )
    subprocess.run([sys.executable, "-O", "-c", code], check=True)


def test_minimize_invalidates_on_variant_local_atom_swap_and_inference_guard(
    _metal_case,
):
    det, reb, sb, _ = _build_mixed_metal_poses(
        _metal_case, (False, True), use_grid_backend=True
    )
    bts = det.block_type_ind64[:, 0].tolist()
    assert bts[0] != bts[1]

    sb.set_ligand_variants(reb.variants, det)
    sb.apply_pose_variants(det)

    res0 = sb.minimize(det, reb.docking_dofs, maxiter=0)
    e0 = sb.score(det)
    assert_close(res0.energies, e0, atol=1e-10, rtol=1e-10)
    assert len(sb._minimizers) == 1
    min0 = next(iter(sb._minimizers.values()))[1]

    # In-place swap of local_atom[0]/[1] invalidates _minimizers and matches rescore.
    la = sb.ligand_variants[bts[0]].local_atom
    a0, a1 = int(la[0]), int(la[1])
    assert a0 >= 0 and a1 >= 0 and a0 != a1
    la[0], la[1] = a1, a0
    sb.apply_pose_variants(det)
    e1 = sb.score(det)
    res1 = sb.minimize(det, reb.docking_dofs, maxiter=0)
    assert_close(res1.energies, e1, atol=1e-10, rtol=1e-10)
    assert next(iter(sb._minimizers.values()))[1] is not min0

    # Swapping chemically distinct slots (e.g. C vs S) yields a large energy delta.
    a0, a3 = int(la[0]), int(la[3])
    assert a0 >= 0 and a3 >= 0 and a0 != a3
    la[0], la[3] = a3, a0
    sb.apply_pose_variants(det)
    e2 = sb.score(det)
    res2 = sb.minimize(det, reb.docking_dofs, maxiter=0)
    assert_close(res2.energies, e2, atol=1e-10, rtol=1e-10)
    assert abs(float(e2[0] - e0[0])) > 100.0

    # Inference-tensor local_atom must not populate _minimizers.
    with torch.inference_mode():
        inf_la = la.clone()
    assert inf_la.is_inference()
    sb.ligand_variants[bts[0]] = replace(sb.ligand_variants[bts[0]], local_atom=inf_la)
    sb._minimizers.clear()
    res_inf = sb.minimize(det, reb.docking_dofs, maxiter=0)
    assert_close(res_inf.energies, sb.score(det), atol=1e-10, rtol=1e-10)
    assert not sb._minimizers


def test_receptor_terms_only_grid_mutation_and_shared_gridset_invalidation(
    cpu_grid_case,
):
    c = cpu_grid_case
    ref32 = attr.evolve(c.reference, coords=c.reference.coords.float())

    # Finding 1: grid mutation inside receptor_terms_only() must not leak a
    # live_ligand_intra=None replacement scorer past context exit.
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    e_before = float(gb.score(ref32)[0])
    with gb.receptor_terms_only():
        gb.grids.fa_atr_coeffs.add_(0.0)
        e_inside = float(gb.score(ref32)[0])
    e_after = float(gb.score(ref32)[0])
    assert abs(e_inside - e_before) > 1.0
    assert e_after == pytest.approx(e_before, abs=0.0)

    # Finding 2: second GridBackend built on a mutated shared FP64 GridSet must
    # invalidate stale GridSet._device_copies and match a cold backend.
    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_ljatr, 1.0)
    grids = GridBackend.pocket_grids(
        c.reference, c.ligand_block, c.param_db, score_function=sf, voxel_spacing=0.5
    )
    gb_a = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        grids=grids,
        kin_dtype=torch.float32,
    )
    e_warm = float(gb_a.score(ref32)[0])
    grids.fa_atr_coeffs.add_(1.0)
    gb_b = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        grids=grids,
        kin_dtype=torch.float32,
    )
    e_second = float(gb_b.score(ref32)[0])
    e_first_after = float(gb_a.score(ref32)[0])
    grids_cold = GridBackend.pocket_grids(
        c.reference, c.ligand_block, c.param_db, score_function=sf, voxel_spacing=0.5
    )
    grids_cold.fa_atr_coeffs.add_(1.0)
    gb_cold = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        grids=grids_cold,
        kin_dtype=torch.float32,
    )
    e_cold = float(gb_cold.score(ref32)[0])
    assert abs(e_second - e_warm) > 10.0
    assert e_second == pytest.approx(e_cold, abs=0.0)
    assert e_first_after == pytest.approx(e_cold, abs=0.0)


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_recover_genes_under_cpu_autocast(cpu_grid_case, _metal_case, amp_dtype):
    c = cpu_grid_case
    pop = repeat_pose_stack(c.reference, 2)
    pop32 = attr.evolve(pop, coords=pop.coords.float())
    lay32 = _ga.LigandGeneLayout.from_pose_stack(
        pop32, _ld.build_ligand_docking_dofs(pop32, c.ligand_block)
    )
    g_eager = lay32.genes_from_pose_stack(pop32)
    with torch.autocast("cpu", amp_dtype):
        g_amp = lay32.genes_from_pose_stack(pop32)
    assert g_amp.dtype == torch.float32
    assert_close(g_amp, g_eager, atol=0.0, rtol=0.0)

    # Also exercise multi-variant index_put path under CPU autocast.
    det, reb, _, _ = _build_mixed_metal_poses(_metal_case, (False, True), perturb=True)
    det32 = attr.evolve(det, coords=det.coords.float())
    reb32 = _ga.LigandGeneLayout.from_pose_stack_union(det32, reb.variants)
    g_mix_eager = reb32.genes_from_pose_stack(det32)
    with torch.autocast("cpu", amp_dtype):
        g_mix_amp = reb32.genes_from_pose_stack(det32)
    assert g_mix_amp.dtype == torch.float32
    assert_close(g_mix_amp, g_mix_eager, atol=0.0, rtol=0.0)


def test_inference_mode_docking_and_inference_grid_mutation(cpu_grid_case):
    c = cpu_grid_case
    ref32 = attr.evolve(c.reference, coords=c.reference.coords.float())
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    e_eager = gb.score(ref32)
    pop32 = attr.evolve(
        repeat_pose_stack(c.reference, 2),
        coords=repeat_pose_stack(c.reference, 2).coords.float(),
    )
    lay32 = _ga.LigandGeneLayout.from_pose_stack(
        pop32, _ld.build_ligand_docking_dofs(pop32, c.ligand_block)
    )
    g_eager = lay32.genes_from_pose_stack(pop32)
    sched = _ga.GASchedule(npool=2, generations=1, maxiter=0)

    with torch.inference_mode():
        e_inf = gb.score(ref32)
        g_inf = lay32.genes_from_pose_stack(pop32)
        r_inf = _ga.run_docking(ref32, gb, schedule=sched, seed=0)
        ref_inf = ref32.clone()
        assert ref_inf.coords.is_inference() and ref_inf.block_type_ind64.is_inference()
        r_ps_inf = _ga.run_docking(ref_inf, gb, schedule=sched, seed=0)
        groups_inf = _ga.LigandGeneLayout.from_pose_stack(
            pop32, _ld.build_ligand_docking_dofs(pop32, c.ligand_block)
        ).torsion_groups
        cols, mask, _ = _ga._sample_groups(
            g_inf,
            groups_inf,
            lay32.n_ligand_torsions,
            0.5,
            torch.Generator().manual_seed(0),
        )
        assert cols.shape == (g_inf.shape[1] - 6,) and mask.shape[0] == g_inf.shape[0]

    assert_close(e_inf, e_eager, atol=0.0, rtol=0.0)
    assert_close(g_inf, g_eager, atol=0.0, rtol=0.0)
    assert r_inf.ranked_energies.shape == (1, 2)
    assert r_ps_inf.ranked_energies.shape == (1, 2)

    # Mutating an inference-tensor grid must bypass scorer and _device_copies caching.
    orig_c = gb.grids.fa_atr_coeffs
    try:
        with torch.inference_mode():
            inf_c = orig_c.clone()
            object.__setattr__(gb.grids, "fa_atr_coeffs", inf_c)
            e0 = float(gb.score(ref32)[0])
            inf_c.add_(1.0)
            e1 = float(gb.score(ref32)[0])
        assert not gb._scorers and "_device_copies" not in gb.grids.__dict__
        assert abs(e1 - e0) > 10.0
    finally:
        object.__setattr__(gb.grids, "fa_atr_coeffs", orig_c)


@pytest.mark.parametrize("mode", ["zero_", "numpy"])
def test_grid_backend_ligand_charges_inplace_mutation(cpu_grid_case, mode):
    c = cpu_grid_case
    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    e0 = float(gb.score(c.reference)[0])
    k0 = gb._view_key()
    if mode == "zero_":
        gb.ligand_charges.zero_()
    else:
        gb.ligand_charges.numpy()[:] = 0.0
    assert gb._view_key() != k0
    e1 = float(gb.score(c.reference)[0])
    gb_fresh = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float64,
    )
    gb_fresh.ligand_charges.zero_()
    e_fresh = float(gb_fresh.score(c.reference)[0])
    assert abs(e0 - e1) > 3.0
    assert e1 == pytest.approx(e_fresh, abs=0.0)


@pytest.mark.parametrize(
    ("smiles", "expected_energy"),
    [("CCCS", -2.003133773803711), ("OCCS", -0.3077521324157715)],
)
def test_grid_backend_variant_reset_restores_live_tables_and_context(
    smiles, expected_energy
):
    kw = dict(res_name="LIG", protonate=False, seed=17)
    db, _ = _lig.prepare_ligand_from_smiles(smiles, **kw)
    lig = _lig.nonstandard_residue_info_from_smiles_via_mol2(smiles, **kw).atom_array
    s0 = lig.coord[np.where(lig.element == "S")[0][0]]
    m, r = struc.AtomArray(1), struc.AtomArray(4)
    m.coord[0] = s0 + [2.3, 0, 0]
    m.atom_name[:], m.element[:], m.res_name[:] = "ZN", "Zn", "ZN"
    m.chain_id[:], m.res_id[:], m.hetero[:] = "Z", 1, True
    r.coord[:] = s0 + [[6, 0, 0], [7.4, 0, 0], [8.1, 1.3, 0], [7.5, 2.4, 0]]
    r.atom_name[:], r.element[:] = ["N", "CA", "C", "O"], ["N", "C", "C", "O"]
    r.res_name[:], r.chain_id[:], r.res_id[:], r.hetero[:] = "GLY", "A", 1, 0
    raw = pose_stack_from_atom_array(
        lig + m + r, device=torch.device("cpu"), param_db=db, optimize_hydrogens=False
    )
    ps = _mc.released_ligand(raw, 0)
    gb = GridBackend.from_pose_stack(
        ps, 0, db, voxel_spacing=0.5, kin_dtype=torch.float64
    )
    view = _ga.search_layout(ps, gb)
    sp, sb = view.pose_stack, view.backend.for_ligand_block(0)
    e_ref = sb.score(sp)
    assert float(e_ref[0]) == pytest.approx(expected_energy, abs=1e-6)

    pop2 = repeat_pose_stack(sp, 2)
    lay2 = _ga.LigandGeneLayout.from_pose_stack(
        pop2, _ld.build_ligand_docking_dofs(pop2, 0)
    )
    g0 = lay2.genes_from_raw_dofs(lay2.base_raw_dofs).clone()
    g0[1, 0] += 12.0

    # Ordinary variant reset restores live tables and rebinds metal term without set_metal_term(..., 0.0).
    det, _ = _ga.detect_metal_variants(lay2.pose_stack_from_genes(g0), lay2, sb)
    _ = sb.score(det)
    sb.ligand_variants.clear()
    sb.ligand_variant_dofs = None
    sb.apply_pose_variants(sp)
    assert_close(sb.score(sp), e_ref, atol=0.0, rtol=0.0)

    with sb.receptor_terms_only():
        e_rto_ref = sb.score(sp)

    # Variant reset inside receptor_terms_only() matches clean singleton bit-for-bit and restores on exit.
    det2, _ = _ga.detect_metal_variants(lay2.pose_stack_from_genes(g0), lay2, sb)
    _ = sb.score(det2)
    with sb.receptor_terms_only():
        sb.ligand_variants.clear()
        sb.ligand_variant_dofs = None
        sb.apply_pose_variants(sp)
        e_rto = sb.score(sp)
        assert_close(e_rto, e_rto_ref, atol=0.0, rtol=0.0)
    assert_close(sb.score(sp), e_ref, atol=0.0, rtol=0.0)


def test_grid_backend_search_view_bfloat16_charges(cpu_grid_case):
    c = cpu_grid_case
    ref32 = attr.evolve(c.reference, coords=c.reference.coords.float())
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    gb.ligand_charges = gb.ligand_charges.bfloat16()
    ref_view, sv, _ = gb.search_view(ref32)
    e_parent = gb.score(ref32)
    e_view = sv.score(ref_view)
    assert_close(e_view, e_parent, atol=0.0, rtol=0.0)


def test_grid_backend_warm_search_view_reused_across_run_docking(cpu_grid_case):
    c = cpu_grid_case
    ref32 = attr.evolve(c.reference, coords=c.reference.coords.float())
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    sched = _ga.GASchedule(npool=2, generations=1, maxiter=2)
    r1 = _ga.run_docking(ref32, gb, schedule=sched, seed=7)
    assert gb._search_view is not None
    sb1 = gb._search_view[1]
    assert sb1._active_scorer is None
    r2 = _ga.run_docking(ref32, gb, schedule=sched, seed=7)
    assert gb._search_view is not None and gb._search_view[1] is sb1
    assert sb1._active_scorer is None
    assert_close(r2.best_energies, r1.best_energies, atol=0.0, rtol=0.0)
    assert_close(r2.best_genes, r1.best_genes, atol=0.0, rtol=0.0)


def _base_inverse_recover(layout: _ga.LigandGeneLayout, ps):
    raw_dofs = _ld._inverse_dofs(ps, layout.kin_module)
    genes = layout.genes_from_raw_dofs(raw_dofs)
    if genes.shape[1] > 6:
        bg = layout.genes_from_raw_dofs(layout.base_raw_dofs)[:, 6:]
        ba = _ld._docking_torsions_from_coords(layout.template, layout.docking_dofs)
        tg = bg + _ld._wrap_angle(
            _ld._docking_torsions_from_coords(ps, layout.docking_dofs) - ba
        )
        genes[:, 6:] = torch.where(
            (tg > -math.pi) & (tg <= math.pi), tg, _ld._wrap_angle(tg)
        )
    jn, rg = layout.index.jump_nodes, genes.clone()
    rg[:, 3:6] = 0.0
    rd = _ld._inverse_dofs(layout.pose_stack_from_genes(rg), layout.kin_module)
    r0 = _ga._zyx_rotation_matrix(rd[jn, 6:9]).transpose(-1, -2)
    genes[:, 3:6] = _ga._rotation_matrix_to_zyx(
        r0 @ _ga._zyx_rotation_matrix(raw_dofs[jn, 6:9])
    )
    return genes


def test_recover_genes_flexible_sidechains_zero_scalar_sync(cpu_grid_case):
    c = cpu_grid_case
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        flexible_residues=(73, 74),
        voxel_spacing=0.5,
    )
    view = _ga.search_layout(_ga.released_ligand(c.reference, c.ligand_block), gb)
    dofs = _ld.build_ligand_docking_dofs(
        view.pose_stack, view.ligand_block, sidechain_blocks=view.sidechain_blocks
    )
    layout = _ga._population_layout(repeat_pose_stack(view.pose_stack, 2), dofs)
    with _OpCounter() as counter:
        recovered = layout.genes_from_pose_stack(layout.template)
    assert counter.counts.get("aten._local_scalar_dense.default", 0) == 0
    expected = _base_inverse_recover(layout, layout.template)
    assert torch.equal(recovered, expected)

    # Perturbed genes, recovered coords, energies, strided, Tensor subclass, inference tensors.
    gp = expected.clone()
    gp[:, :3] += 0.35
    gp[:, 3:6] += 0.12
    gp[:, 6:] += 0.37
    ps_p = layout.pose_stack_from_genes(gp)
    rec_p = layout.genes_from_pose_stack(ps_p)
    exp_p = _base_inverse_recover(layout, ps_p)
    assert torch.equal(rec_p, exp_p)
    assert torch.equal(
        layout.pose_stack_from_genes(rec_p).coords,
        layout.pose_stack_from_genes(exp_p).coords,
    )
    assert torch.equal(
        view.backend.score(layout.pose_stack_from_genes(rec_p)),
        view.backend.score(layout.pose_stack_from_genes(exp_p)),
    )
    strided = ps_p.coords.transpose(0, 1).contiguous().transpose(0, 1)
    assert not strided.is_contiguous()
    assert torch.equal(
        layout.genes_from_pose_stack(attr.evolve(ps_p, coords=strided)), exp_p
    )

    class _SubTensor(torch.Tensor):
        pass

    assert torch.equal(
        layout.genes_from_pose_stack(
            attr.evolve(ps_p, coords=ps_p.coords.as_subclass(_SubTensor))
        ),
        exp_p,
    )
    with torch.inference_mode():
        inf_c = ps_p.coords.clone()
    assert torch.equal(
        layout.genes_from_pose_stack(attr.evolve(ps_p, coords=inf_c)), exp_p
    )

    # Iterative FP32 minimization amplifies platform-specific rounding.
    ref32 = attr.evolve(c.reference, coords=c.reference.coords.float())
    gb32 = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    res32 = _ga.run_docking(
        ref32,
        gb32,
        schedule=_ga.GASchedule(npool=2, generations=1, maxiter=2),
        seed=7,
        initialization="jitter",
    )
    assert res32.ranked_energies[0].tolist() == pytest.approx(
        [-13.853391647338867, 879.18505859375], rel=1e-4
    )


def test_grid_backend_search_view_rebound_ligand_charges_no_alias(cpu_grid_case):
    c = cpu_grid_case
    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        score_function=sf,
    )
    _ga.run_docking(
        c.reference,
        gb,
        schedule=_ga.GASchedule(npool=2, generations=1, maxiter=1),
        seed=0,
        initialization="jitter",
    )
    p32 = attr.evolve(c.reference, coords=c.reference.coords.float())
    expected = gb.score(p32).clone()
    assert float(expected[0]) == pytest.approx(-5.4809699058532715, abs=2e-6)
    old = gb.ligand_charges
    gb.ligand_charges = old.clone()
    old.zero_()
    sp32, sb, _ = gb.search_view(p32)
    assert sb.ligand_charges is gb.ligand_charges
    assert_close(gb.score(p32), expected, atol=0.0, rtol=0.0)
    assert_close(sb.score(sp32), expected, atol=0.0, rtol=0.0)


def test_grid_backend_neg_view_ligand_charges_normal_dispatch_inference(cpu_grid_case):
    c = cpu_grid_case
    sf = ScoreFunction(c.param_db, device=torch.device("cpu"))
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        voxel_spacing=0.5,
        score_function=sf,
    )
    q = gb.ligand_charges.clone()
    expected_initial = float(gb.score(c.reference)[0])
    assert expected_initial == pytest.approx(-5.480970650109883, abs=1e-12)
    gb.ligand_charges = torch.zeros_like(q)
    expected_zero = float(gb.score(c.reference)[0])
    assert expected_zero == pytest.approx(-1.7914794259414355, abs=1e-12)
    neg_q = torch._neg_view(-q)
    gb.ligand_charges = neg_q

    class _NoopMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    for expected in (expected_initial, expected_zero):
        assert float(gb.score(c.reference)[0]) == pytest.approx(expected, abs=0.0)
        with _NoopMode():
            assert float(gb.score(c.reference)[0]) == pytest.approx(expected, abs=0.0)
        with torch.inference_mode():
            assert float(gb.score(c.reference)[0]) == pytest.approx(expected, abs=0.0)
        neg_q.zero_()


def test_grid_backend_aligner_retained_view_never_reused(cpu_grid_case):
    c = cpu_grid_case
    ref = c.reference
    sf = ScoreFunction(c.param_db, device=ref.device)
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        ref,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    retained = []

    class _RetainView(_ga.LigandAligner):
        def seed_genes(self, layout, backend, random_genes, **kwargs):
            retained.append(backend)
            return random_genes

    _ga.run_docking(
        attr.evolve(ref, coords=ref.coords.float()),
        gb,
        schedule=_ga.GASchedule(npool=2, generations=0, maxiter=1),
        seed=17,
        initialization="aligner",
        ligand_aligner=_RetainView(),
    )
    sp, sv, _ = gb.search_view(ref)
    assert sv is not retained[0]
    expected = gb.for_ligand_block(0).score(sp)
    with retained[0].receptor_terms_only():
        assert_close(sv.score(sp), expected, atol=0.0, rtol=0.0)
        sp2, sv2, _ = gb.search_view(ref)
        assert sv2 is not retained[0]
        assert_close(sv2.score(sp2), expected, atol=0.0, rtol=0.0)
    retained[0].ligand_block = 279
    sp3, sv3, _ = gb.search_view(ref)
    assert sv3.ligand_block == 0
    assert_close(sv3.score(sp3), expected, atol=0.0, rtol=0.0)


def test_grid_backend_jitter_numpy_hbond_mutation_invalidates_view(cpu_grid_case):
    c = cpu_grid_case
    ref = c.reference
    sf = ScoreFunction(c.param_db, device=ref.device)
    sf.set_weight(ScoreType.fa_ljatr, 1.0)
    sf.set_weight(ScoreType.fa_elec, 1.0)
    sf.set_weight(ScoreType.hbond, 1.0)
    gb = GridBackend.from_pose_stack(
        ref,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )
    sched = _ga.GASchedule(npool=2, generations=0, maxiter=1)
    p32 = attr.evolve(ref, coords=ref.coords.float())
    _ga.run_docking(p32, gb, schedule=sched, seed=1, initialization="jitter")
    assert gb._search_view is not None
    gb.live_hbond.ligand_donor_types.numpy()[:] = -1
    gb.live_hbond.ligand_acceptor_types.numpy()[:] = -1
    warm = _ga.run_docking(p32, gb, schedule=sched, seed=1, initialization="jitter")
    gb._search_view = None
    fresh = _ga.run_docking(p32, gb, schedule=sched, seed=1, initialization="jitter")
    assert_close(warm.ranked_energies, fresh.ranked_energies, atol=0.0, rtol=0.0)


def test_grid_backend_constructor_functorch_and_compile(cpu_grid_case):
    c = cpu_grid_case
    ref = c.reference
    sf = ScoreFunction(c.param_db, device=ref.device)
    sf.set_weight(ScoreType.fa_elec, 1.0)
    gb = GridBackend.from_pose_stack(
        ref,
        c.ligand_block,
        c.param_db,
        score_function=sf,
        voxel_spacing=0.5,
        kin_dtype=torch.float32,
    )

    def _charges(q):
        return GridBackend(
            gb.grids, c.ligand_block, gb.ligand_atom_types, q
        ).ligand_charges

    q = gb.ligand_charges
    batched = torch.vmap(_charges)(torch.stack((q, q * 0)))
    assert_close(batched[0], q, atol=0.0, rtol=0.0)
    assert_close(batched[1], torch.zeros_like(q), atol=0.0, rtol=0.0)
    primal, tangent = torch.func.jvp(_charges, (q,), (torch.ones_like(q),))
    assert_close(primal, q, atol=0.0, rtol=0.0)
    assert_close(tangent, torch.zeros_like(q), atol=0.0, rtol=0.0)
    compiled = torch.compile(_charges, backend="eager", fullgraph=True)(q)
    assert_close(compiled, q, atol=0.0, rtol=0.0)
