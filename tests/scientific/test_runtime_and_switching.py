"""Torch/JAX runtime backend switching and native runtime/workspace contracts."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.data import DATA
from tmol_core.array import exclusive_cumsum
from tmol_core.runtime import get_runtime

ROOT = Path(__file__).resolve().parents[2]
UBIQUITIN = DATA / "pdb/1ubq.pdb"


def test_default_frontend_and_device(request):
    """An ordinary test without a backend argument still runs in each scope."""
    from tmol_core.backend import active_backend, get_backend

    fw, dev = request.node.callspec.params["backend"].split("-")
    assert active_backend() == get_runtime().name == fw
    assert get_backend() is get_backend(fw)
    pose = get_backend().pose_stack_from_file(
        UBIQUITIN, residue_end=2, optimize_hydrogens=False
    )
    assert get_runtime().device_kind(pose.device) == ("cpu" if dev == "mps" else dev)


def _const_factory(value):
    return lambda: value


def test_cache_preserves_hit_and_none_semantics(backend):
    from tests.scientific.database import Owner, cached_resolver

    if backend.framework == "torch":
        from tmol.utility.weak_identity_cache import WeakIdentityLRU
    else:
        from tmol_core.weak_identity_cache import WeakIdentityLRU

    cache, owner = WeakIdentityLRU(), Owner(backend.framework)
    val = cached_resolver(backend.array([1.0], dtype=np.float32))
    for k, v in (("value", val), ("none", None)):
        assert cache.get_or_create(owner, k, _const_factory(v)) is v
        assert cache.get_or_create(owner, k, pytest.fail) is v


def _require_tmol(*, both=False):
    tmol = pytest.importorskip("tmol")
    if not hasattr(tmol, "active_backend"):
        pytest.skip("tmol PyTorch frontend is not installed")
    if both:
        pytest.importorskip("jax")
    return tmol


def _device_array(b, vals, dt=np.float32):
    return b.module.device_put(np.asarray(vals, dtype=dt), b.device)


def _int32_array(b, vals):
    return _device_array(b, vals, np.int32)


def _assert_bad_row_indices(dl, b, src, nrows, *, reuse=False):
    for bad in (-1, 3):
        gather_idx = _int32_array(b, [bad])
        with pytest.raises(ValueError, match="gather index"):
            dl.dlpack_gather_rows(src, gather_idx)
        scatter_idx = gather_idx if reuse else _int32_array(b, [bad])
        with pytest.raises(ValueError, match="scatter index"):
            dl.dlpack_scatter_rows(src, scatter_idx, nrows)


def _run_unified_workflow(mod):
    pose = mod.pose_stack_from_file(UBIQUITIN, residue_start=0, residue_end=8)
    sf = mod.beta2016_score_function()
    sc = sf.render_whole_pose_scoring_module(pose)
    score = np.asarray(sc(pose.coords))
    ff, mm = mod.FoldForest.reasonable_fold_forest(pose), mod.MoveMap.from_pose_stack(
        pose
    )
    mm.move_all_sc = True
    kin = np.asarray(
        sc(mod.run_kin_min(pose, sf, ff, mm, optimizer_kwargs={"max_iter": 2}).coords)
    )
    cart = np.asarray(
        sc(mod.run_cart_min(pose, sf, optimizer_kwargs={"max_iter": 10}).coords)
    )
    rx = mod.fast_relax(pose, sf, seed=7, num_repeats=1, schedule=[0.5, 1.0])
    return (
        score,
        kin,
        cart,
        np.asarray(sf.render_whole_pose_scoring_module(rx)(rx.coords)),
    )


@pytest.mark.cross_backend
def test_explicit_frontends_survive_switches():
    from contextvars import copy_context

    tmol = _require_tmol(both=True)
    from tmol_core.pack.samplers import SidechainSampler

    tbe, jbe = tmol.get_backend("torch"), tmol.get_backend("jax")
    tdb, tst = tbe.ParameterDatabase, tbe.score.EnergyTensorStore
    with tmol.use_backend("jax") as fe:
        scoped = copy_context()
        assert (
            tbe.ParameterDatabase is tdb
            and tmol.ParameterDatabase is jbe.ParameterDatabase
        )
        assert (
            tbe.score.EnergyTensorStore is tst and fe.score.EnergyTensorStore is not tst
        )
    assert tmol.ParameterDatabase is tdb
    assert scoped.run(lambda: tmol.ParameterDatabase) is jbe.ParameterDatabase
    assert scoped.run(tmol.get_backend) is jbe
    for other, fe in (("torch", jbe), ("jax", tbe)):
        db = fe.ParameterDatabase.get_default()
        with tmol.use_backend(other):
            for dev in (None, "cpu"):
                s = SidechainSampler.from_database(db, device=dev)
                assert isinstance(s.samplers[0], fe.pack.DunbrackChiSampler)


@pytest.mark.cross_backend
def test_relax_minimizers_follow_pose_across_backend_switches():
    tmol = _require_tmol(both=True)
    mins = (
        tmol.CartesianRelaxMinimizer(max_iter=1),
        tmol.KinematicRelaxMinimizer(max_iter=1),
    )
    for name, other in (("torch", "jax"), ("jax", "torch")):
        fe = tmol.get_backend(name)
        pose = fe.pose_stack_from_file(
            UBIQUITIN, residue_end=4, optimize_hydrogens=False
        )
        sf = fe.beta2016_score_function()
        with tmol.use_backend(other):
            for m in mins:
                res = m(pose, sf)
                assert (
                    type(res.coords) is type(pose.coords)
                    and res.coords.shape == pose.coords.shape
                )
                assert np.isfinite(np.asarray(res.coords)).all()


@pytest.mark.cross_backend
def test_runtime_backend_switching_and_parity():
    tmol = _require_tmol()
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    import tmol_jax

    assert tmol.active_backend() == "torch"
    assert {"torch", "jax"} <= set(tmol.available_backends())
    with pytest.raises(ValueError, match="unknown TMol backend"):
        tmol.set_backend("unknown_backend")
    with pytest.raises(TypeError, match="backend name must be a string"):
        tmol.set_backend(123)

    t_vals = _run_unified_workflow(tmol)
    with tmol.use_backend("jax") as jns:
        assert jns is tmol_jax and tmol.active_backend() == "jax"
        assert tmol.pose_stack_from_file is tmol_jax.pose_stack_from_file
        tv = tmol.get_backend("torch")
        assert tv.pose_stack_from_file is not tmol_jax.pose_stack_from_file
        assert tv.score.ScoreFunction is tv.ScoreFunction
        with tmol.use_backend("torch"):
            assert tmol.active_backend() == "torch"
            assert tmol.pose_stack_from_file is not tmol_jax.pose_stack_from_file
        assert tmol.active_backend() == "jax"
        assert callable(tmol_jax.redetect_metal_coordination)
        assert callable(tmol_jax.recombine_fragmented_ligands)
        tst, jsf = tv.ScoreType.fa_ljatr, tmol.beta2016_score_function()
        assert float(jsf.get_weight(tst)) > 0
        jsf.set_weight(tst, 0.5)
        assert np.isclose(float(jsf.get_weight(tst)), 0.5)
        j_vals = _run_unified_workflow(tmol)
        jp = tmol_jax.pose_stack_from_file(UBIQUITIN, residue_start=0, residue_end=4)
        assert tmol_jax.MoveMap.from_pose_stack(jp, device=None) is not None
        mp = tmol_jax.run_cart_min(jp, sfxn=jsf, optimizer_kwargs={"max_iter": 1})
        assert mp.coords.shape == jp.coords.shape

    assert tmol.active_backend() == "torch"
    assert tmol.pose_stack_from_file is not tmol_jax.pose_stack_from_file
    assert all(np.isfinite(v).all() for v in (*t_vals, *j_vals))
    assert_allclose(j_vals[0], t_vals[0], rtol=1e-4, atol=5e-3)
    assert_allclose(j_vals[2].sum(), t_vals[2].sum(), rtol=5e-2, atol=0.5)
    for vs in (t_vals, j_vals):
        assert float(vs[1].sum()) <= float(vs[0].sum()) + 1e-3
        assert float(vs[2].sum()) <= float(vs[0].sum()) + 1e-3


@pytest.fixture
def native_runtime():
    from tmol_jax.score import _native

    return _native


@pytest.mark.jax_only
def test_jax_device_resolution():
    import jax
    from tmol_jax._ffi import resolve_device

    cpus = jax.devices("cpu")
    for d in (cpus[0], "cpu", "cpu:0"):
        assert resolve_device(d) == cpus[0]
    for d in ("cpu", cpus[0]):
        with jax.default_device(d):
            assert resolve_device() == cpus[0]
    for bad in ("cpu:", "cpu:-1", "cpu:abc", "cpu:0:1", ":0"):
        with pytest.raises(ValueError, match="nonnegative index"):
            resolve_device(bad)
    with pytest.raises(ValueError, match="out of range"):
        resolve_device(f"cpu:{len(cpus)}")


@pytest.mark.parametrize("mode", ("env_jax", "lazy_import", "after_jax"))
@pytest.mark.jax_only
def test_fresh_interpreter_import_isolation(native_runtime, mode):
    env, pkg_root = os.environ.copy(), str(Path(native_runtime.__file__).parents[2])
    if mode == "env_jax":
        _require_tmol()
        env.update(TMOL_BACKEND="jax", JAX_PLATFORMS="cpu")
        env["PYTHONPATH"] = str(ROOT) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        code = textwrap.dedent(f"""
            import math, sys, tmol
            assert tmol.active_backend() == "jax" and "torch" not in sys.modules
            p = tmol.pose_stack_from_pdb({str(UBIQUITIN)!r})
            assert p.packed_block_types.chem_db is tmol.ParameterDatabase.get_default().chemical
            e = tmol.beta2016_score_function().render_whole_pose_scoring_module(p)(p.coords)
            assert math.isfinite(float(e.sum()))
            tmol.extended_pose_stack_from_sequences("ASL", device="cpu")
            assert {{"torch", "atomworks"}}.isdisjoint(sys.modules)
        """)
    elif mode == "lazy_import":
        code = textwrap.dedent("""
            import sys, tmol_jax
            assert not ({'jax', 'torch', 'tmol_jax_native'} & set(sys.modules))
            assert set(tmol_jax.__all__) <= set(dir(tmol_jax))
            from tmol_jax import io, view
            assert set(io.__all__) <= set(dir(io)) and view is io.view
            assert not ({'jax', 'torch', 'tmol_jax_native'} & set(sys.modules))
            from tmol_jax import ScoreType, PoseStack
            from tmol_jax.score import ScoreType as s_st
            from tmol_jax.pose import PoseStack as p_ps
            assert set(tmol_jax.pose.__all__) <= set(dir(tmol_jax.pose))
            assert ScoreType is s_st and PoseStack is p_ps and io is sys.modules['tmol_jax.io']
            assert 'torch' not in sys.modules
            try: tmol_jax.no_such_public_api
            except AttributeError: pass
            else: raise AssertionError('unknown public name must raise')
        """)
    else:
        env.update(TMOL_BACKEND="torch", JAX_PLATFORMS="cpu")
        code = textwrap.dedent("""
            import sys, jax, numpy as np
            x64 = jax.config.x64_enabled
            sys.path.insert(0, sys.argv[1])
            import tmol_jax
            from tmol_jax.score import ScoreFunction, EnergyTensorStore
            dev = jax.devices("cpu")[0]
            plan = (tmol_jax.io.MethylBranch("VAL", (0, 1, 2, 3), 1),)
            idx = tmol_jax.io.prepare_methyl_branch_indices(np.arange(4), plan, device=dev)
            assert idx.rows.device == dev and 'torch' not in sys.modules and jax.config.x64_enabled == x64
        """)
    proc = subprocess.run(
        [sys.executable, "-c", code, pkg_root], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("failure", ("missing", "dependency", "abi"))
@pytest.mark.jax_only
def test_native_abi_mismatch_is_explicit(native_runtime, monkeypatch, failure):
    lib, plug = SimpleNamespace(), SimpleNamespace(
        library_path=lambda _: "/unused/plugin.so"
    )
    native_runtime.libraries.cache_clear()

    def ldr(name):
        if failure == "missing":
            raise ModuleNotFoundError(name=name)
        if failure == "dependency":
            raise ModuleNotFoundError("missing dependency", name="dependency")
        return plug

    monkeypatch.setattr(native_runtime, "import_module", ldr)
    monkeypatch.setattr(native_runtime.ctypes, "CDLL", lambda _: lib)
    try:
        if failure == "missing":
            assert native_runtime.libraries() == {}
            with pytest.raises(RuntimeError, match="requires tmol-jax-native"):
                native_runtime.native_symbol("cpu", "test_missing_native")
            with pytest.raises(RuntimeError, match="requires tmol-jax-native"):
                native_runtime.register("test_missing_native")
        elif failure == "dependency":
            with pytest.raises(ModuleNotFoundError, match="missing dependency"):
                native_runtime.libraries()
        else:
            for v in (9, 13, 14, 15, 16, native_runtime.ABI_VERSION + 1):
                lib.tmol_jax_native_abi_version = _const_factory(v)
                with pytest.raises(
                    RuntimeError, match=rf"ABI mismatch.*got {v}.*tmol-jax\[cu13\]"
                ):
                    native_runtime.libraries()
    finally:
        native_runtime.libraries.cache_clear()


@pytest.mark.jax_only
def test_eager_output_layouts_and_channel_weights():
    import jax
    from tmol_jax._dlpack import _output_metadata, dlpack_combine_channels

    val, wrk = jax.ShapeDtypeStruct((3, 5), np.float32), jax.ShapeDtypeStruct(
        (12,), np.uint8
    )
    sh, sep = _output_metadata((val,), (wrk,), ((0, 0),)), _output_metadata(
        (val, wrk), (), ()
    )
    assert (list(sh[3]), list(sh[4])) == ([0, -1], [1, 0])
    assert (list(sep[3]), list(sep[4])) == ([-1, -1], [1, 1])
    with pytest.raises(ValueError, match="one weight"):
        dlpack_combine_channels(np.ones((3, 5), np.float32), (0, 2), (1.0,))


@pytest.mark.jax_only
@pytest.mark.parametrize("width", [0, 3, 17])
def test_eager_row_addressing(backend, width):
    from tmol_jax import _dlpack as dl

    src = _device_array(
        backend, np.arange(3 * width, dtype=np.float32).reshape(3, width)
    )
    _assert_bad_row_indices(dl, backend, src, 2)
    for ids, rows, msg in (
        ([31, 31], 32, "duplicate scatter"),
        ([32, 32], 33, "duplicate scatter"),
        ([0], 0, "scatter index out of bounds"),
        ([32, 32, 33], 33, "scatter index out of bounds"),
    ):
        idx = _int32_array(backend, ids)
        with pytest.raises(ValueError, match=msg):
            dl.dlpack_scatter_rows(src, idx, rows)
    scattered = dl.dlpack_scatter_rows(src, _int32_array(backend, [32, 0, 31]), 33)
    exp = np.zeros((33, width), np.float32)
    exp[[32, 0, 31]] = np.asarray(src)
    assert_array_equal(scattered, exp)
    rep = dl.dlpack_gather_rows(src, _int32_array(backend, [1, 1]))
    assert_array_equal(rep, np.repeat(np.asarray(src)[1:2], 2, axis=0))


@pytest.mark.jax_only
def test_eager_ffi_alias_errors(backend):
    from tmol_jax import _dlpack as dl

    vals = np.arange(12, dtype=np.float32).reshape(4, 3)
    src = _device_array(backend, vals)
    for sh, msg in (
        ((4, 2), "aliased input and output sizes differ"),
        (vals.shape, "incorrect native FFI operand or result count"),
    ):
        out = backend.module.ShapeDtypeStruct(sh, vals.dtype)
        with pytest.raises(ValueError, match=msg):
            dl.dlpack_call_ffi(
                "tmol_inverse_kinematics", (src,), out, copy_aliases={0: 0}
            )
        assert_array_equal(src, vals)


@pytest.mark.jax_only
def test_eager_candidate_windows(backend):
    from tmol_jax import _dlpack as dl

    sph = _device_array(backend, [[0, 0, 0, 1], [4, 0, 0, 1]], np.float32)
    inps = (
        sph.reshape(1, 2, 4),
        *(_int32_array(backend, [r]) for r in ([0, 0], [1, 1], [0, 1])),
        sph,
        _int32_array(backend, [[-1, -1]]),
    )

    def cand(cnt, reach):
        return dl.dlpack_rotamer_candidates(
            1, inps, n_outputs=2, iattrs=(1, cnt, 2), fattrs=reach
        )

    assert [a.shape for a in cand(0, (3, 1))] == [(3, 0), (3, 0)]
    far, near = cand(1, (3, 1))
    assert_array_equal(far, [[0], [0], [1]])
    assert near.shape == (3, 0)
    with pytest.raises(ValueError, match="reach must be finite and nonnegative"):
        cand(1, (3, np.nan))


@pytest.mark.jax_only
def test_eager_row_and_channel_operations(backend):
    from tmol_jax import _dlpack as dl

    src, idx = _device_array(backend, [[1, 2], [3, 4], [5, 6]]), _int32_array(
        backend, [2, 0]
    )
    rows = dl.dlpack_gather_rows(src, idx, leading_zero=True)
    assert_array_equal(rows, [[0, 0], [5, 6], [1, 2]])
    assert_array_equal(
        dl.dlpack_scatter_rows(rows, idx, 3, src_offset=1), [[1, 2], [0, 0], [5, 6]]
    )
    _assert_bad_row_indices(dl, backend, src, 3, reuse=True)
    emp = dl.dlpack_gather_rows(src, _int32_array(backend, []))
    assert emp.shape == (0, 2) and dl.dlpack_all_finite(emp)
    with backend.module.enable_x64():
        mix = (src, emp) * 17 + (_device_array(backend, [[1]], np.float64), src)
        assert dl.dlpack_all_finite(*mix)
        for v in (np.inf, -np.inf, np.nan):
            bad = _device_array(backend, [[0, v]])
            assert not dl.dlpack_all_finite(bad, src)
            assert not dl.dlpack_all_finite(*mix, bad)
    wt = dl.dlpack_combine_channels(src, [0, 2], [2, -1])
    assert_array_equal(wt, [-3, -2])
    assert_array_equal(dl.dlpack_combine_channels(src, [1], [1], wt), [0, 2])


@pytest.mark.parametrize("failure", ["native", "before", "after"])
@pytest.mark.jax_only
def test_eager_error_releases_partial_outputs(monkeypatch, failure):
    from tmol_jax import _dlpack as dl

    rel, ts = [], [dl._DLManagedTensor(), dl._DLManagedTensor()]
    for i, t in enumerate(ts):
        t.deleter = dl._DELETER_FN(lambda _p, i=i: rel.append(i))

    def prod(outs, err, _cap):
        outs[0] = ctypes.addressof(ts[0])
        if failure == "native":
            err.value = b"partial output"
            return 1
        outs[1] = ctypes.addressof(ts[1])
        return 0

    def cons(exp, *, device):
        if failure == "after":
            cap = ctypes.py_object(exp.__dlpack__())
            ctypes.pythonapi.PyCapsule_SetName(cap, b"used_dltensor")
        raise ValueError("partial output")

    monkeypatch.setattr(dl, "_dlpack_fn", lambda _p, _n: prod)
    monkeypatch.setattr(dl.jax.dlpack, "from_dlpack", cons)
    with pytest.raises(ValueError, match="partial output"):
        dl._invoke("test", (), 2, lambda _i, _n, o: (o,))
    assert rel == {"native": [0], "before": [0, 1], "after": [1]}[failure]


@pytest.mark.jax_only
def test_fused_scorer_targets_cpu_in_gpu_process(backend):
    if backend.requested_device != "cuda":
        pytest.skip("CUDA process placement contract")
    jax = backend.module
    from tmol_jax import beta2016_score_function, pose_stack_from_file

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        pose = pose_stack_from_file(
            str(UBIQUITIN), residue_start=0, residue_end=3, device=cpu
        )
        sc = beta2016_score_function().render_whole_pose_scoring_module(pose)
    for fn in (sc, jax.jit(sc)):
        v = fn(pose.coords)
        assert v.device.platform == "cpu" and np.isfinite(v).all()


@pytest.mark.jax_only
def test_cuda_memory_query_and_failure_restore_device(backend, native_runtime):
    from tmol_jax.pack.packing import cuda_memory_info
    from .molecules import DOMAIN_CASES

    jax = backend.module
    for bad in ("cuda", 0, jax.devices("cpu")[0]):
        with pytest.raises(ValueError, match="local JAX GPU device"):
            cuda_memory_info(bad)
    if backend.requested_device != "cuda":
        return

    devs = jax.local_devices(backend="gpu")
    gdev = ctypes.CDLL("libcuda.so.1").cuCtxGetDevice
    gdev.argtypes, gdev.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
    prev, cur = ctypes.c_int(), ctypes.c_int()
    assert gdev(ctypes.byref(prev)) == 0
    for d in devs:
        free, tot = cuda_memory_info(d)
        assert 0 < free <= tot
    assert gdev(ctypes.byref(cur)) == 0 and cur.value == prev.value

    vals = jax.device_put(np.arange(7, dtype=np.float32), devs[0])
    fn = jax.jit(lambda x: 2 * x + 1)
    exp = np.asarray(fn(vals)).copy()
    mol = backend.molecule(DOMAIN_CASES["ligand"])
    nat = mol.score_function.jitted_value_and_grad(mol.pose)
    ref = tuple(np.asarray(x) for x in nat(mol.pose.coords))
    assert np.linalg.norm(ref[1]) > 0
    clib = native_runtime.libraries()["cuda"]
    for bad in (-1, np.iinfo(np.int32).max):
        f, t = ctypes.c_uint64(17), ctypes.c_uint64(29)
        assert (
            clib.tmol_cuda_memory_info(int(bad), ctypes.byref(f), ctypes.byref(t)) != 0
        )
        assert (f.value, t.value) == (17, 29)
        assert gdev(ctypes.byref(cur)) == 0 and cur.value == prev.value
        assert_array_equal(fn(vals), exp)
        for act, r in zip(nat(mol.pose.coords), ref):
            assert_allclose(act, r, rtol=3e-6, atol=3e-5)


_WS_2D, _WS_3D = (2, 3), (2, 3, 17)
WORKSPACE_CASES = (
    ("dunbrack", (3, 7)),
    ("dunbrack_energy", (3, 7, 2)),
    ("nonbonded", _WS_2D),
    ("nonbonded_weighted", _WS_2D),
    ("nonbonded_precise", _WS_3D),
    ("nonbonded_weighted_precise", _WS_3D),
    ("ljlk", _WS_2D),
    ("ljlk_precise", _WS_3D),
    ("elec", _WS_2D),
    ("inverse_kinematics", (7,)),
    *(
        (name, _WS_3D)
        for name in (
            "lk_ball",
            "lk_ball_weighted",
            "lk_ball_precise",
            "lk_ball_weighted_precise",
            "hbond",
            "hbond_precise",
            "rotamer_lk_ball",
            "rotamer_hbond",
        )
    ),
)


@pytest.mark.parametrize("target,dims", WORKSPACE_CASES)
@pytest.mark.jax_only
def test_workspace_query_precision_and_invalid_extents(native_runtime, target, dims):
    q, name, inv = (
        native_runtime._workspace_query(),
        ("tmol_" + target).encode(),
        (1 << 64) - 1,
    )

    def call(ext, bits, dk):
        return q(name, (ctypes.c_int64 * len(ext))(*ext), len(ext), bits, dk)

    for dk in (0, 1):
        for bits in (32, 64):
            sz = call(dims, bits, dk)
            assert sz == 0 if target == "rotamer_hbond" else 0 < sz < inv
            for ax in range(len(dims)):
                for bad in (-1, 1 << 62):
                    cor = [bad if i == ax else v for i, v in enumerate(dims)]
                    assert call(cor, bits, dk) == inv
        assert all(call(dims, bits, dk) == inv for bits in (0, 16, 128))
    assert call(dims, 64, 0) >= call(dims, 32, 0)


@pytest.mark.jax_only
def test_workspace_sizes_precision_and_overflow(native_runtime):
    ws = native_runtime.workspace_sizes

    def bad_ws(t, ext):
        with pytest.raises(ValueError, match="workspace layout"):
            ws(t, ext, 32)

    for t, dims in (
        ("tmol_nonbonded", (2, 3)),
        ("tmol_nonbonded_weighted", (2, 3)),
        ("tmol_ljlk", (2, 3)),
        ("tmol_hbond", (2, 3, 17)),
    ):
        for bits in (32, 64):
            old, pr = ws(t, dims, bits), ws(t + "_precise", (2, 3, 17), bits)
            assert old[0] == pr[0] and (old == pr if bits == 64 else pr[1] > pr[0])
        bad_ws(t + "_precise", (1 << 20, 1, 1 << 20))
    for t in ("tmol_cartbonded_precise", "tmol_genbonded_precise"):
        e, dw = ws(t, (2, 17), 32)
        assert dw > e > 0 and ws(t, (2, 17), 64) == (0, 0)
        for bad in ((-1, 17), (1 << 62, 17), (1 << 20, 1 << 20)):
            bad_ws(t, bad)
    assert ws("tmol_backbone_torsion", (2,), 32) == (32, 32)
    assert ws("tmol_backbone_torsion", (2,), 64) == (0, 0)
    assert ws("tmol_backbone_torsion", (0,), 32) == (0, 0)
    for t, bad in (
        ("tmol_backbone_torsion", (-1,)),
        ("tmol_backbone_torsion", (1 << 30,)),
        ("tmol_dunbrack_energy", (1, 7, 1 << 30)),
    ):
        bad_ws(t, bad)


def test_from_numpy_preserves_scalar_and_reversed_shapes(backend):
    rows = np.arange(6, dtype=np.int32).reshape(2, 3)[::-1]
    for arr in (np.array(2, np.int32), rows, rows[:1], rows[:0]):
        assert_array_equal(backend.numpy(backend.array(arr)), arr, strict=True)


def test_stretch_i32(backend):
    v = backend.array([0, 1, 2, 3], np.int32)
    exp = backend.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], np.int32)
    backend.assert_close(get_runtime().repeat_interleave(v, 3, axis=-1), exp)


def test_stretch2_i32(backend):
    v = backend.array(np.arange(8, dtype=np.int32).reshape(2, 4))
    exp = backend.array(
        np.repeat(np.arange(8, dtype=np.int32).reshape(2, 4), 3, axis=-1)
    )
    backend.assert_close(get_runtime().repeat_interleave(v, 3, axis=-1), exp)


def test_stretch_accepts_scalar_tensor_count(backend):
    cnt, v = backend.array(2, np.int32), backend.array([1, 2], np.int32)
    exp, rep = backend.array([1, 1, 2, 2], np.int32), get_runtime().repeat_interleave
    backend.assert_close(rep(v, cnt, axis=-1), exp)
    backend.assert_close(rep(v[None], cnt, axis=-1), exp[None])


def test_exclusive_cumsum(backend):
    with backend.double_precision():
        act = exclusive_cumsum(backend.array(np.ones(50, np.int64)))
        backend.assert_close(act, backend.array(np.arange(50, dtype=np.int64)))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_exclusive_cumsums_preserve_empty_shapes(backend, dtype):
    with backend.double_precision():
        vec, rows = backend.array(np.empty(0, dtype)), backend.array(
            np.empty((3, 0), dtype)
        )
        assert exclusive_cumsum(vec).shape == vec.shape
        assert exclusive_cumsum(rows).shape == rows.shape
        offs, tots = exclusive_cumsum(rows, return_totals=True)
        assert offs.shape == rows.shape
        backend.assert_close(tots, backend.array(np.zeros(3, dtype)))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_exclusive_cumsums_preserve_values_and_dtype(backend, dtype):
    with backend.double_precision():
        vals = backend.array([[3, -1, 4], [0, 2, 5]], dtype)
        exp = backend.array([[0, 3, 2], [0, 0, 2]], dtype)
        backend.assert_close(exclusive_cumsum(vals[0]), exp[0])
        backend.assert_close(exclusive_cumsum(vals), exp)
        offs, tots = exclusive_cumsum(vals, return_totals=True)
        backend.assert_close(offs, exp)
        backend.assert_close(tots, backend.array([6, 7], dtype))
        assert offs.dtype == tots.dtype == vals.dtype
