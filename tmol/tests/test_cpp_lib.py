"""Tests for precompiled extension load error messages."""

from tmol._cpp_lib import TmolExtensionNotBuiltError, _extension_load_error_details


def _setup_jit_no_load(monkeypatch):
    import tmol._cpp_lib as cpp_lib

    def must_not_load():
        raise AssertionError("precompiled library loaded in JIT mode")

    monkeypatch.setenv("TMOL_USE_JIT", "1")
    monkeypatch.setattr(cpp_lib, "_ensure_loaded", must_not_load)
    return cpp_lib


def test_missing_extension_explains_both_installation_paths():
    details = str(TmolExtensionNotBuiltError())
    for s in ("pip install tmol", "tmol-core", "installation.html#build-from-source"):
        assert s in details


def test_glibcxx_error_mentions_libstdc():
    msg = "/lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found"
    details = _extension_load_error_details(OSError(msg))
    for s in ("libstdc++", "installation.html#build-from-source", "TMOL_JIT_FALLBACK"):
        assert s in details
    assert "PyTorch/CUDA" not in details


def test_glibc_error_mentions_build_from_source():
    msg = "/lib64/libc.so.6: version `GLIBC_2.32' not found"
    details = _extension_load_error_details(OSError(msg))
    assert "glibc" in details.lower()
    assert "installation.html#build-from-source" in details


def test_generic_error_mentions_wheel_tags():
    details = _extension_load_error_details(
        OSError("undefined symbol: some_missing_op")
    )
    assert "PyTorch >=2.11, and the CUDA major" in details


def test_native_boundary_gradients(torch_device):
    """Exercise strided tensors and derivative graphs through the native ABI."""
    import pytest
    import torch
    from tmol._cpp_lib import _ensure_loaded

    _ensure_loaded()
    ag, close, dt = torch.autograd, torch.testing.assert_close, torch.double
    coords = torch.randn(4, 4, 3, dtype=dt, device=torch_device)[::2].requires_grad_(
        True
    )
    weighted = torch.ops.tmol_constraint.weighted_torsion
    for op, up_shape in (
        (torch.ops.tmol_constraint.get_torsion_angle, (2,)),
        (weighted, (2, 2)),
    ):
        assert ag.gradcheck(op, (coords,))
        assert ag.gradcheck(op, (torch._neg_view(coords),))
        exp = ag.grad(op(-coords).sum(), coords)[0]
        close(ag.grad(op(torch._neg_view(coords)).sum(), coords)[0], exp)
        up = torch.ones(up_shape, dtype=dt, device=torch_device, requires_grad=True)
        grad = ag.grad(op(coords), coords, up, create_graph=True)[0]
        assert ag.grad(grad.square().sum(), up)[0].isfinite().all()
        # Hooks may replace saved tensors; the native bridge must use the unpacked tensor.
        with ag.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
            hooked = ag.grad(op(coords).sum(), coords)[0]
        close(hooked, grad.detach())
        assert not op(coords.detach()).requires_grad

    empty = torch.empty(0, 4, 3, dtype=dt, device=torch_device, requires_grad=True)
    out_empty = weighted(empty)
    assert out_empty.shape == (2, 0)
    assert ag.grad(out_empty.sum(), empty)[0].shape == (0, 4, 3)

    bad = torch.zeros(2, 3, 3, device=torch_device)
    with pytest.raises(RuntimeError, match=r"\(N, 4, 3\)"):
        weighted(bad)


def test_native_boundary_saved_input_version(ubq_pdb, torch_device):
    import pytest
    import torch
    from tmol import beta2016_score_function, pose_stack_from_file

    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=4,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    coords = pose.coords.clone().requires_grad_(True)
    scores = scorer(coords.view_as(coords))
    with torch.no_grad():
        coords.add_(0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        scores.sum().backward()

    # Resolved negative view owns a copy; mutating source preserves stored grad and leaf.
    scores = scorer(torch._neg_view(coords)).sum()
    expected = torch.autograd.grad(scores, coords, retain_graph=True)[0]
    with torch.no_grad():
        coords.add_(0.3)
    torch.testing.assert_close(torch.autograd.grad(scores, coords)[0], expected)


def test_backend_selection(monkeypatch):
    import pytest
    import tmol._cpp_lib as loader

    monkeypatch.setattr(loader, "version", lambda _: "0.1.63")
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda _: object())
    cases = (
        ("13.0", "tmol_ops_cu13._C"),
        ("12.8", "tmol_ops_cu12._C"),
        (None, "tmol._C"),
    )
    for cuda_ver, expected in cases:
        monkeypatch.setattr(loader.torch.version, "cuda", cuda_ver)
        assert loader._native_module_name() == expected

    monkeypatch.setattr(loader.torch.version, "cuda", "13.0")
    monkeypatch.setattr(
        loader, "version", lambda n: "0.1.64" if n == "tmol" else "0.1.63"
    )
    with pytest.raises(loader.TmolExtensionIncompatibleError, match="same version"):
        loader._native_module_name()


def test_has_cuda_in_jit_mode_does_not_load_precompiled_library(monkeypatch):
    """Loading ``tmol._C`` after JIT builds registered the same ops would raise."""
    import torch

    cpp_lib = _setup_jit_no_load(monkeypatch)
    for avail in (True, False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda v=avail: v)
        assert cpp_lib.has_cuda() is avail


def test_has_mps_in_jit_mode_is_false_without_loading_precompiled_library(
    monkeypatch,
):
    """JIT builds have no Metal kernels; asking must not load ``tmol._C``."""
    assert _setup_jit_no_load(monkeypatch).has_mps() is False


def test_register_namespace_dispatch_cold_discovery():
    """Cold namespace discovery registers Autograd, BackendSelect, and Negative handlers."""
    import uuid

    import pytest
    import torch
    import tmol._cpp_lib as cpp_lib

    ns = f"_tmol_cold_ns_{uuid.uuid4().hex[:8]}"
    lib_def = torch.library.Library(ns, "DEF")
    lib_def.define("add_one_(Tensor(a!) x) -> Tensor(a!)")

    def _add_one_cpu(x):
        # Factory ops (BackendSelect) work inside the kernel, and raw storage
        # mutates like a native C++ kernel without bumping _version.
        delta = torch.ones(x.shape, dtype=x.dtype, device=x.device)
        x.detach().numpy()[...] += delta.numpy()
        return x

    lib_impl = torch.library.Library(ns, "IMPL", "CPU")
    lib_impl.impl("add_one_", _add_one_cpu)
    # Register dispatch BEFORE ever touching getattr(torch.ops, ns).add_one_.
    cpp_lib._register_namespace_dispatch(ns)

    for key in ("Autograd", "BackendSelect", "Negative"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            f"{ns}::add_one_", key
        ), key

    op = getattr(getattr(torch.ops, ns), "add_one_")
    # BackendSelect guard rejects leaf requires_grad tensor when grad is enabled.
    leaf = torch.zeros(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="in-place"):
        op(leaf)

    # Version counter increments under no_grad.
    saved = torch.ones(3, requires_grad=True) * 2.0
    loss, v0 = saved.square().sum(), saved._version
    with torch.no_grad():
        op(saved)
    assert saved._version == v0 + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Negative handler resolves and writes back into negated views.
    raw = torch.tensor([1.0, 2.0, 3.0])
    neg = raw._neg_view()
    assert op(neg) is neg
    torch.testing.assert_close(neg, torch.tensor([0.0, -1.0, -2.0]))
    torch.testing.assert_close(raw, torch.tensor([0.0, 1.0, 2.0]))


def test_tmol_constraint_dispatch_registration(monkeypatch):
    """tmol_constraint has Autograd and Negative handlers without warnings in AOT and JIT."""
    import warnings

    import torch
    import tmol._cpp_lib as cpp_lib
    import tmol._load_ext as load_ext

    cpp_lib._ensure_loaded()
    ops = ("expand_constraint_candidates", "weighted_torsion", "get_torsion_angle")
    for op_name in ops:
        for key in ("Autograd", "Negative"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(
                f"tmol_constraint::{op_name}", key
            )

    coords = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = torch.ops.tmol_constraint.get_torsion_angle(torch._neg_view(coords))
        out.sum().backward()
    assert not caught, [str(w.message) for w in caught]

    # JIT _load_bridge must register both tmol_bridge and tmol_constraint.
    registered = []
    monkeypatch.setattr(load_ext, "_ensure_compiled_or_jit", lambda: True)
    import tmol.utility._cpp_extension as cpp_ext

    monkeypatch.setattr(cpp_ext, "_load", lambda *a, **kw: None)
    monkeypatch.setattr(cpp_lib, "_register_namespace_dispatch", registered.append)
    load_ext._load_bridge.cache_clear()
    try:
        load_ext._load_bridge()
    finally:
        load_ext._load_bridge.cache_clear()
    assert registered == ["tmol_bridge", "tmol_constraint"]


def test_mps_tensors_overlap_uses_storage_identity_and_offset():
    """MPS data_ptr() is an MTLBuffer handle; overlap must check storage identity + offset."""
    import math
    from types import SimpleNamespace

    import pytest
    import torch
    import tmol._cpp_lib as cpp_lib

    def fake_mps(cdata, ptr, offset=0, shape=(4,), strides=(1,), elem=4):
        numel, st = math.prod(shape), SimpleNamespace(_cdata=cdata)
        return SimpleNamespace(
            device=torch.device("mps", 0),
            nbytes=numel * elem,
            untyped_storage=lambda: st,
            data_ptr=lambda: ptr,
            storage_offset=lambda: offset,
            element_size=lambda: elem,
            numel=lambda: numel,
            dim=lambda: len(shape),
            size=lambda d: shape[d],
            stride=lambda d: strides[d],
            is_contiguous=lambda: strides == (1,),
            is_inference=lambda: False,
        )

    # Distinct MTLBuffer handles 64B apart with 4096B payloads must NOT overlap.
    buf_a = fake_mps(101, 0x600000000000, shape=(1024,))
    buf_b = fake_mps(202, 0x600000000040, shape=(1024,))
    assert cpp_lib._tensors_overlap(buf_a, buf_b) is False
    cpp_lib._check_ro_aliases([buf_a], [buf_b], False)

    # Views of the same MPS storage use storage_offset * element_size for exact overlap.
    v_lo, v_hi, v_mid = (fake_mps(303, 0x600000001000, o) for o in (0, 4, 2))
    v_even, v_odd = (fake_mps(303, 0x600000001000, o, strides=(2,)) for o in (0, 1))
    assert cpp_lib._tensors_overlap(v_lo, v_hi) is False
    assert cpp_lib._tensors_overlap(v_even, v_odd) is False
    assert cpp_lib._tensors_overlap(v_lo, v_mid) is True
    with pytest.raises(RuntimeError, match="aliases a read-only operand"):
        cpp_lib._check_ro_aliases([v_lo], [v_mid], False)
