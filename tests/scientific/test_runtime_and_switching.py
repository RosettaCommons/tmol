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
import pytest

from tests.data import DATA

ROOT = Path(__file__).resolve().parents[2]
UBIQUITIN = DATA / "pdb/1ubq.pdb"


def test_default_frontend_and_device(request):
    """An ordinary test without a backend argument still runs in each scope."""
    from tmol_core.backend import active_backend, get_backend
    from tmol_core.runtime import get_runtime

    lane = request.node.callspec.params["backend"]
    framework, device = lane.split("-")
    assert active_backend() == get_runtime().name == framework
    assert get_backend() is get_backend(framework)
    pose = get_backend().pose_stack_from_file(
        UBIQUITIN, residue_end=2, optimize_hydrogens=False
    )
    # Metal offload uses CPU tensors.
    assert get_runtime().device_kind(pose.device) == (
        "cpu" if device == "mps" else device
    )


def test_cache_preserves_hit_and_none_semantics(backend):
    from tests.scientific.database import Owner, cached_resolver

    if backend.framework == "torch":
        from tmol.utility.weak_identity_cache import WeakIdentityLRU
    else:
        from tmol_core.weak_identity_cache import WeakIdentityLRU

    cache = WeakIdentityLRU()
    owner = Owner(backend.framework)
    value = cached_resolver(backend.array([1.0], dtype=np.float32))

    assert cache.get_or_create(owner, "value", lambda: value) is value
    assert cache.get_or_create(owner, "value", pytest.fail) is value
    assert cache.get_or_create(owner, "none", lambda: None) is None
    assert cache.get_or_create(owner, "none", pytest.fail) is None


def _require_tmol_frontend():
    tmol = pytest.importorskip("tmol")
    if not hasattr(tmol, "active_backend"):
        pytest.skip("tmol PyTorch frontend is not installed")
    return tmol


def _run_unified_workflow(mod):
    pose = mod.pose_stack_from_file(UBIQUITIN, residue_start=0, residue_end=8)
    sfxn = mod.beta2016_score_function()
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    score = np.asarray(scorer(pose.coords))
    ff = mod.FoldForest.reasonable_fold_forest(pose)
    mm = mod.MoveMap.from_pose_stack(pose)
    mm.move_all_sc = True
    kin = np.asarray(
        scorer(
            mod.run_kin_min(pose, sfxn, ff, mm, optimizer_kwargs={"max_iter": 2}).coords
        )
    )
    cart = np.asarray(
        scorer(mod.run_cart_min(pose, sfxn, optimizer_kwargs={"max_iter": 10}).coords)
    )
    relaxed = mod.fast_relax(pose, sfxn, seed=7, num_repeats=1, schedule=[0.5, 1.0])
    rel = np.asarray(sfxn.render_whole_pose_scoring_module(relaxed)(relaxed.coords))
    return score, kin, cart, rel


@pytest.mark.cross_backend
def test_explicit_frontends_survive_switches():
    from contextvars import copy_context

    tmol = _require_tmol_frontend()
    pytest.importorskip("jax")
    from tmol_core.pack.samplers import SidechainSampler

    torch = tmol.get_backend("torch")
    jax = tmol.get_backend("jax")
    torch_db = torch.ParameterDatabase
    torch_store = torch.score.EnergyTensorStore
    with tmol.use_backend("jax") as frontend:
        scoped = copy_context()
        assert torch.ParameterDatabase is torch_db
        assert tmol.ParameterDatabase is jax.ParameterDatabase
        assert torch.score.EnergyTensorStore is torch_store
        assert frontend.score.EnergyTensorStore is not torch_store
    assert tmol.ParameterDatabase is torch_db
    assert scoped.run(lambda: tmol.ParameterDatabase) is jax.ParameterDatabase
    assert scoped.run(tmol.get_backend) is jax

    for other, frontend in (("torch", jax), ("jax", torch)):
        db = frontend.ParameterDatabase.get_default()
        with tmol.use_backend(other):
            for device in (None, "cpu"):
                sampler = SidechainSampler.from_database(db, device=device)
                assert isinstance(sampler.samplers[0], frontend.pack.DunbrackChiSampler)


@pytest.mark.cross_backend
def test_relax_minimizers_follow_pose_across_backend_switches():
    tmol = _require_tmol_frontend()
    pytest.importorskip("jax")
    minimizers = (
        tmol.CartesianRelaxMinimizer(max_iter=1),
        tmol.KinematicRelaxMinimizer(max_iter=1),
    )
    for name, other in (("torch", "jax"), ("jax", "torch")):
        frontend = tmol.get_backend(name)
        pose = frontend.pose_stack_from_file(
            UBIQUITIN, residue_end=4, optimize_hydrogens=False
        )
        sfxn = frontend.beta2016_score_function()
        with tmol.use_backend(other):
            for minimize in minimizers:
                result = minimize(pose, sfxn)
                assert type(result.coords) is type(pose.coords)
                assert result.coords.shape == pose.coords.shape
                assert np.isfinite(np.asarray(result.coords)).all()


@pytest.mark.cross_backend
def test_runtime_backend_switching_and_parity():
    tmol = _require_tmol_frontend()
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
    with tmol.use_backend("jax") as jax_ns:
        assert jax_ns is tmol_jax and tmol.active_backend() == "jax"
        assert tmol.pose_stack_from_file is tmol_jax.pose_stack_from_file
        torch_view = tmol.get_backend("torch")
        assert torch_view.pose_stack_from_file is not tmol_jax.pose_stack_from_file
        assert torch_view.score.ScoreFunction is torch_view.ScoreFunction
        with tmol.use_backend("torch"):
            assert tmol.active_backend() == "torch"
            assert tmol.pose_stack_from_file is not tmol_jax.pose_stack_from_file
        assert tmol.active_backend() == "jax"
        assert callable(tmol_jax.redetect_metal_coordination)
        assert callable(tmol_jax.recombine_fragmented_ligands)
        torch_st = torch_view.ScoreType.fa_ljatr
        jax_sfxn = tmol.beta2016_score_function()
        assert float(jax_sfxn.get_weight(torch_st)) > 0
        jax_sfxn.set_weight(torch_st, 0.5)
        assert np.isclose(float(jax_sfxn.get_weight(torch_st)), 0.5)
        j_vals = _run_unified_workflow(tmol)
        j_pose = tmol_jax.pose_stack_from_file(
            UBIQUITIN, residue_start=0, residue_end=4
        )
        assert tmol_jax.MoveMap.from_pose_stack(j_pose, device=None) is not None
        assert (
            tmol_jax.run_cart_min(
                j_pose, sfxn=jax_sfxn, optimizer_kwargs={"max_iter": 1}
            ).coords.shape
            == j_pose.coords.shape
        )

    assert tmol.active_backend() == "torch"
    assert tmol.pose_stack_from_file is not tmol_jax.pose_stack_from_file
    assert all(np.isfinite(v).all() for v in (*t_vals, *j_vals))
    np.testing.assert_allclose(j_vals[0], t_vals[0], rtol=1e-4, atol=5e-3)
    np.testing.assert_allclose(j_vals[2].sum(), t_vals[2].sum(), rtol=5e-2, atol=0.5)
    for vals in (t_vals, j_vals):
        assert float(vals[1].sum()) <= float(vals[0].sum()) + 1e-3
        assert float(vals[2].sum()) <= float(vals[0].sum()) + 1e-3


@pytest.fixture
def native_runtime():
    from tmol_jax.score import _native

    return _native


@pytest.mark.jax_only
def test_jax_device_resolution():
    import jax
    from tmol_jax._ffi import resolve_device

    cpus = jax.devices("cpu")
    for device in (cpus[0], "cpu", "cpu:0"):
        assert resolve_device(device) == cpus[0]
    for default in ("cpu", cpus[0]):
        with jax.default_device(default):
            assert resolve_device() == cpus[0]
    for invalid in ("cpu:", "cpu:-1", "cpu:abc", "cpu:0:1", ":0"):
        with pytest.raises(ValueError, match="nonnegative index"):
            resolve_device(invalid)
    with pytest.raises(ValueError, match="out of range"):
        resolve_device(f"cpu:{len(cpus)}")


@pytest.mark.parametrize("mode", ("env_jax", "lazy_import", "after_jax"))
@pytest.mark.jax_only
def test_fresh_interpreter_import_isolation(native_runtime, mode):
    env = os.environ.copy()
    pkg_root = str(Path(native_runtime.__file__).parents[2])
    if mode == "env_jax":
        _require_tmol_frontend()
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
            assert set(io.__all__) <= set(dir(io))
            assert view is io.view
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
            device = jax.devices("cpu")[0]
            plan = (tmol_jax.io.MethylBranch("VAL", (0, 1, 2, 3), 1),)
            indices = tmol_jax.io.prepare_methyl_branch_indices(
                np.arange(4), plan, device=device
            )
            assert indices.rows.device == device
            assert 'torch' not in sys.modules and jax.config.x64_enabled == x64
        """)
    proc = subprocess.run(
        [sys.executable, "-c", code, pkg_root], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("failure", ("missing", "abi"))
@pytest.mark.jax_only
def test_native_abi_mismatch_is_explicit(native_runtime, monkeypatch, failure):
    lib = SimpleNamespace()
    plugin = SimpleNamespace(library_path=lambda _: "/unused/plugin.so")
    native_runtime.libraries.cache_clear()
    monkeypatch.setattr(
        native_runtime,
        "import_module",
        (
            (lambda _: (_ for _ in ()).throw(ImportError()))
            if failure == "missing"
            else (lambda _: plugin)
        ),
    )
    monkeypatch.setattr(native_runtime.ctypes, "CDLL", lambda _: lib)
    try:
        if failure == "missing":
            assert native_runtime.libraries() == {}
            with pytest.raises(RuntimeError, match="requires tmol-jax-native"):
                native_runtime.native_symbol("cpu", "test_missing_native")
            with pytest.raises(RuntimeError, match="requires tmol-jax-native"):
                native_runtime.register("test_missing_native")
        else:
            # Older ABI 9 builds accept only one input for the finiteness check.
            for version in (9, native_runtime.ABI_VERSION + 1):
                lib.tmol_jax_native_abi_version = lambda v=version: v
                with pytest.raises(RuntimeError, match=f"ABI mismatch.*got {version}"):
                    native_runtime.libraries()
    finally:
        native_runtime.libraries.cache_clear()


@pytest.mark.jax_only
def test_eager_output_layouts_and_channel_weights():
    import jax
    from tmol_jax._dlpack import _output_metadata, dlpack_combine_channels

    value = jax.ShapeDtypeStruct((3, 5), np.float32)
    work = jax.ShapeDtypeStruct((12,), np.uint8)
    shared = _output_metadata((value,), (work,), ((0, 0),))
    separate = _output_metadata((value, work), (), ())
    assert list(shared[3]) == [0, -1]
    assert list(shared[4]) == [1, 0]
    assert list(separate[3]) == [-1, -1]
    assert list(separate[4]) == [1, 1]
    with pytest.raises(ValueError, match="one weight"):
        dlpack_combine_channels(np.ones((3, 5), np.float32), (0, 2), (1.0,))


@pytest.mark.jax_only
def test_eager_row_and_channel_operations(backend):
    from tmol_jax import _dlpack as dl

    def array(values, dtype=np.float32):
        return backend.module.device_put(
            np.asarray(values, dtype=dtype), backend.device
        )

    src = array([[1, 2], [3, 4], [5, 6]])
    idx = array([2, 0], np.int32)
    rows = dl.dlpack_gather_rows(src, idx, leading_zero=True)
    np.testing.assert_array_equal(rows, [[0, 0], [5, 6], [1, 2]])
    scattered = dl.dlpack_scatter_rows(rows, idx, 3, src_offset=1)
    np.testing.assert_array_equal(scattered, [[1, 2], [0, 0], [5, 6]])
    for bad in (-1, 3):
        invalid = array([bad], np.int32)
        with pytest.raises(ValueError, match="gather index"):
            dl.dlpack_gather_rows(src, invalid)
        with pytest.raises(ValueError, match="scatter index"):
            dl.dlpack_scatter_rows(src, invalid, 3)
    empty = dl.dlpack_gather_rows(src, array([], np.int32))
    assert empty.shape == (0, 2) and dl.dlpack_all_finite(empty)
    with backend.module.enable_x64():
        mixed = (src, empty) * 17 + (array([[1]], np.float64), src)
        assert dl.dlpack_all_finite(*mixed)
        for value in (np.inf, -np.inf, np.nan):
            bad = array([[0, value]])
            assert not dl.dlpack_all_finite(bad, src)
            assert not dl.dlpack_all_finite(*mixed, bad)
    weighted = dl.dlpack_combine_channels(src, [0, 2], [2, -1])
    np.testing.assert_array_equal(weighted, [-3, -2])
    result = dl.dlpack_combine_channels(src, [1], [1], weighted)
    np.testing.assert_array_equal(result, [0, 2])


@pytest.mark.parametrize("failure", ["native", "before", "after"])
@pytest.mark.jax_only
def test_eager_error_releases_partial_outputs(monkeypatch, failure):
    from tmol_jax import _dlpack as dl

    released = []
    tensors = [dl._DLManagedTensor(), dl._DLManagedTensor()]
    for i, tensor in enumerate(tensors):
        tensor.deleter = dl._DELETER_FN(lambda ptr, i=i: released.append(i))

    def produce(outputs, error, capacity):
        outputs[0] = ctypes.addressof(tensors[0])
        if failure == "native":
            error.value = b"partial output"
            return 1
        outputs[1] = ctypes.addressof(tensors[1])
        return 0

    def consume(export, *, device):
        if failure == "after":
            # A DLPack consumer renames the capsule when it takes ownership.
            ctypes.pythonapi.PyCapsule_SetName(
                ctypes.py_object(export.__dlpack__()), b"used_dltensor"
            )
        raise ValueError("partial output")

    monkeypatch.setattr(dl, "_dlpack_fn", lambda platform, name: produce)
    monkeypatch.setattr(dl.jax.dlpack, "from_dlpack", consume)
    with pytest.raises(ValueError, match="partial output"):
        dl._invoke("test", (), 2, lambda inputs, n, outputs: (outputs,))
    assert released == {"native": [0], "before": [0, 1], "after": [1]}[failure]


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
        score = beta2016_score_function().render_whole_pose_scoring_module(pose)
    for fn in (score, jax.jit(score)):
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

    devices = jax.local_devices(backend="gpu")
    get_dev = ctypes.CDLL("libcuda.so.1").cuCtxGetDevice
    get_dev.argtypes, get_dev.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
    prev, cur = ctypes.c_int(), ctypes.c_int()
    assert get_dev(ctypes.byref(prev)) == 0
    for dev in devices:
        free, total = cuda_memory_info(dev)
        assert 0 < free <= total
    assert get_dev(ctypes.byref(cur)) == 0 and cur.value == prev.value

    vals = jax.device_put(np.arange(7, dtype=np.float32), devices[0])
    fn = jax.jit(lambda x: 2 * x + 1)
    expected = np.asarray(fn(vals)).copy()
    mol = backend.molecule(DOMAIN_CASES["ligand"])
    native = mol.score_function.jitted_value_and_grad(mol.pose)
    ref = tuple(np.asarray(x) for x in native(mol.pose.coords))
    assert np.linalg.norm(ref[1]) > 0
    for bad in (-1, np.iinfo(np.int32).max):
        f, t = ctypes.c_uint64(17), ctypes.c_uint64(29)
        assert (
            native_runtime.libraries()["cuda"].tmol_cuda_memory_info(
                int(bad), ctypes.byref(f), ctypes.byref(t)
            )
            != 0
        )
        assert (f.value, t.value) == (17, 29)
        assert get_dev(ctypes.byref(cur)) == 0 and cur.value == prev.value
        np.testing.assert_array_equal(fn(vals), expected)
        for act, r in zip(native(mol.pose.coords), ref):
            np.testing.assert_allclose(act, r, rtol=3e-6, atol=3e-5)


WORKSPACE_CASES = (
    ("dunbrack", (3, 7)),
    ("dunbrack_energy", (3, 7, 2)),
    ("nonbonded", (2, 3)),
    ("nonbonded_weighted", (2, 3)),
    ("nonbonded_precise", (2, 3, 17)),
    ("nonbonded_weighted_precise", (2, 3, 17)),
    ("ljlk", (2, 3)),
    ("ljlk_precise", (2, 3, 17)),
    ("elec", (2, 3)),
    ("inverse_kinematics", (7,)),
    ("lk_ball", (2, 3, 17)),
    ("lk_ball_weighted", (2, 3, 17)),
    ("lk_ball_precise", (2, 3, 17)),
    ("lk_ball_weighted_precise", (2, 3, 17)),
    ("hbond", (2, 3, 17)),
    ("hbond_precise", (2, 3, 17)),
    ("rotamer_lk_ball", (2, 3, 17)),
    ("rotamer_hbond", (2, 3, 17)),
)


@pytest.mark.parametrize("target,dims", WORKSPACE_CASES)
@pytest.mark.jax_only
def test_workspace_query_precision_and_invalid_extents(native_runtime, target, dims):
    query, name, invalid = (
        native_runtime._workspace_query(),
        ("tmol_" + target).encode(),
        (1 << 64) - 1,
    )

    def call(d, b, dv):
        return query(name, (ctypes.c_int64 * len(d))(*d), len(d), b, dv)

    for dv in (0, 1):
        for bits in (32, 64):
            sz = call(dims, bits, dv)
            if target == "rotamer_hbond":
                assert sz == 0
            else:
                assert 0 < sz < invalid
            for ax in range(len(dims)):
                for bad in (-1, 1 << 62):
                    assert (
                        call(
                            [bad if i == ax else v for i, v in enumerate(dims)],
                            bits,
                            dv,
                        )
                        == invalid
                    )
        assert all(call(dims, b, dv) == invalid for b in (0, 16, 128))
    assert call(dims, 64, 0) >= call(dims, 32, 0)


@pytest.mark.jax_only
def test_workspace_sizes_precision_and_overflow(native_runtime):
    ws = native_runtime.workspace_sizes
    for target, dims in (
        ("tmol_nonbonded", (2, 3)),
        ("tmol_nonbonded_weighted", (2, 3)),
        ("tmol_ljlk", (2, 3)),
        ("tmol_hbond", (2, 3, 17)),
    ):
        for bits in (32, 64):
            old, prec = ws(target, dims, bits), ws(
                target + "_precise", (2, 3, 17), bits
            )
            assert old[0] == prec[0] and (
                old == prec if bits == 64 else prec[1] > prec[0]
            )
        with pytest.raises(ValueError, match="workspace layout"):
            ws(target + "_precise", (1 << 20, 1, 1 << 20), 32)
    for target in ("tmol_cartbonded_precise", "tmol_genbonded_precise"):
        e, d = ws(target, (2, 17), 32)
        assert d > e > 0 and ws(target, (2, 17), 64) == (0, 0)
        for bad in ((-1, 17), (1 << 62, 17), (1 << 20, 1 << 20)):
            with pytest.raises(ValueError, match="workspace layout"):
                ws(target, bad, 32)
    assert ws("tmol_backbone_torsion", (2,), 32) == (32, 32)
    assert ws("tmol_backbone_torsion", (2,), 64) == (0, 0) and ws(
        "tmol_backbone_torsion", (0,), 32
    ) == (0, 0)
    for target, bad in (
        ("tmol_backbone_torsion", (-1,)),
        ("tmol_backbone_torsion", (1 << 30,)),
        ("tmol_dunbrack_energy", (1, 7, 1 << 30)),
    ):
        with pytest.raises(ValueError, match="workspace layout"):
            ws(target, bad, 32)


def test_from_numpy_preserves_scalar_and_reversed_shapes(backend):
    rows = np.arange(6, dtype=np.int32).reshape(2, 3)[::-1]
    for array in (np.array(2, dtype=np.int32), rows, rows[:1], rows[:0]):
        np.testing.assert_array_equal(
            backend.numpy(backend.array(array)), array, strict=True
        )


def _stretch(backend, values, count):
    if backend.framework == "torch":
        from tmol.utility.tensor import _common_operations as ops

        repeat = ops._stretch if values.ndim == 1 else ops._stretch2
        return repeat(values, count)
    from tmol_core.runtime import get_runtime

    return get_runtime().repeat_interleave(values, count, axis=-1)


def test_stretch_i32(backend):
    values = backend.array([0, 1, 2, 3], np.int32)
    expected = backend.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], np.int32)
    backend.assert_close(_stretch(backend, values, 3), expected)


def test_stretch2_i32(backend):
    values = np.arange(8, dtype=np.int32).reshape(2, 4)
    expected = np.array(
        [[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], [4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7]],
        np.int32,
    )
    backend.assert_close(
        _stretch(backend, backend.array(values), 3), backend.array(expected)
    )


def test_stretch_accepts_scalar_tensor_count(backend):
    count = backend.array(2, np.int32)
    values = backend.array([1, 2], np.int32)
    expected = backend.array([1, 1, 2, 2], np.int32)
    backend.assert_close(_stretch(backend, values, count), expected)
    backend.assert_close(_stretch(backend, values[None], count), expected[None])


def _prefix(backend, values, *, totals=False):
    if backend.framework == "torch":
        from tmol.utility.tensor import _common_operations as ops

        if totals:
            return ops._exclusive_cumsum2d_and_totals(values)
        prefix = (
            ops._exclusive_cumsum1d if values.ndim == 1 else ops._exclusive_cumsum2d
        )
        return prefix(values)
    from tmol_core.array import exclusive_cumsum

    return exclusive_cumsum(values, return_totals=totals)


def test_exclusive_cumsum(backend):
    with backend.double_precision():
        values = backend.array(np.ones(50, np.int64))
        backend.assert_close(
            _prefix(backend, values), backend.array(np.arange(50, dtype=np.int64))
        )


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_exclusive_cumsums_preserve_empty_shapes(backend, dtype):
    with backend.double_precision():
        vector = backend.array(np.empty(0, dtype))
        rows = backend.array(np.empty((3, 0), dtype))
        assert _prefix(backend, vector).shape == vector.shape
        assert _prefix(backend, rows).shape == rows.shape
        offsets, totals = _prefix(backend, rows, totals=True)
        assert offsets.shape == rows.shape
        backend.assert_close(totals, backend.array(np.zeros(3, dtype)))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_exclusive_cumsums_preserve_values_and_dtype(backend, dtype):
    with backend.double_precision():
        values = backend.array([[3, -1, 4], [0, 2, 5]], dtype)
        expected = backend.array([[0, 3, 2], [0, 0, 2]], dtype)
        backend.assert_close(_prefix(backend, values[0]), expected[0])
        backend.assert_close(_prefix(backend, values), expected)
        offsets, totals = _prefix(backend, values, totals=True)
        backend.assert_close(offsets, expected)
        backend.assert_close(totals, backend.array([6, 7], dtype))
        assert offsets.dtype == totals.dtype == values.dtype
