"""Tests for precompiled extension load error messages."""

from tmol._cpp_lib import TmolExtensionNotBuiltError, _extension_load_error_details


def test_missing_extension_explains_both_installation_paths():
    details = str(TmolExtensionNotBuiltError())
    assert "pip install tmol" in details
    assert "tmol-core" in details
    assert "installation.html#build-from-source" in details


def test_glibcxx_error_mentions_libstdc():
    exc = OSError(
        "/lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found"
    )
    details = _extension_load_error_details(exc)
    assert "libstdc++" in details
    assert "installation.html#build-from-source" in details
    assert "TMOL_JIT_FALLBACK" in details
    assert "PyTorch/CUDA" not in details


def test_glibc_error_mentions_build_from_source():
    exc = OSError("/lib64/libc.so.6: version `GLIBC_2.32' not found")
    details = _extension_load_error_details(exc)
    assert "glibc" in details.lower()
    assert "installation.html#build-from-source" in details


def test_generic_error_mentions_wheel_tags():
    exc = OSError("undefined symbol: some_missing_op")
    details = _extension_load_error_details(exc)
    assert "PyTorch >=2.11, and the CUDA major" in details


def test_native_boundary_gradients(torch_device):
    """Exercise strided tensors and derivative graphs through the native ABI."""
    import torch
    from tmol._cpp_lib import _ensure_loaded

    _ensure_loaded()
    coords = torch.randn(4, 4, 3, dtype=torch.double, device=torch_device)
    coords = coords[::2].requires_grad_(True)
    torsion = torch.ops.tmol_constraint.get_torsion_angle
    assert torch.autograd.gradcheck(torsion, (coords,))
    assert torch.autograd.gradcheck(torsion, (torch._neg_view(coords),))
    expected = torch.autograd.grad(torsion(-coords).sum(), coords)[0]
    actual = torch.autograd.grad(torsion(torch._neg_view(coords)).sum(), coords)[0]
    torch.testing.assert_close(actual, expected)
    upstream = torch.ones(
        2, dtype=torch.double, device=torch_device, requires_grad=True
    )
    gradient = torch.autograd.grad(
        torsion(coords), coords, upstream, create_graph=True
    )[0]
    assert torch.autograd.grad(gradient.square().sum(), upstream)[0].isfinite().all()
    # Hooks may replace saved tensors; the native bridge must use the unpacked
    # tensor instead of retaining a private copy that bypasses the hooks.
    with torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: tensor.detach().clone(), lambda tensor: tensor
    ):
        hooked = torch.autograd.grad(torsion(coords).sum(), coords)[0]
    torch.testing.assert_close(hooked, gradient.detach())
    assert not torsion(coords.detach()).requires_grad

    weighted = torch.ops.tmol_constraint.weighted_torsion
    assert torch.autograd.gradcheck(weighted, (coords,))
    assert torch.autograd.gradcheck(weighted, (torch._neg_view(coords),))
    expected_w = torch.autograd.grad(weighted(-coords).sum(), coords)[0]
    actual_w = torch.autograd.grad(weighted(torch._neg_view(coords)).sum(), coords)[0]
    torch.testing.assert_close(actual_w, expected_w)
    upstream_w = torch.ones(
        2, 2, dtype=torch.double, device=torch_device, requires_grad=True
    )
    gradient_w = torch.autograd.grad(
        weighted(coords), coords, upstream_w, create_graph=True
    )[0]
    assert (
        torch.autograd.grad(gradient_w.square().sum(), upstream_w)[0].isfinite().all()
    )
    with torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: tensor.detach().clone(), lambda tensor: tensor
    ):
        hooked_w = torch.autograd.grad(weighted(coords).sum(), coords)[0]
    torch.testing.assert_close(hooked_w, gradient_w.detach())
    assert not weighted(coords.detach()).requires_grad

    empty = torch.empty(
        0, 4, 3, dtype=torch.double, device=torch_device, requires_grad=True
    )
    out_empty = weighted(empty)
    assert out_empty.shape == (2, 0)
    assert torch.autograd.grad(out_empty.sum(), empty)[0].shape == (0, 4, 3)

    import pytest

    with pytest.raises(RuntimeError, match=r"\(N, 4, 3\)"):
        weighted(torch.zeros(2, 3, 3, device=torch_device))


def test_native_boundary_saved_input_version(ubq_pdb, torch_device):
    import pytest
    import torch
    from tmol import pose_stack_from_file
    from tmol import beta2016_score_function

    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=4,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    coords = pose.coords.clone().requires_grad_(True)
    scores = scorer(coords.view_as(coords))
    with torch.no_grad():
        coords.add_(0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        scores.sum().backward()

    # A resolved negative view owns a copy; mutation of its source must preserve
    # the stored gradient and its connection to the original leaf.
    scores = scorer(torch._neg_view(coords)).sum()
    expected = torch.autograd.grad(scores, coords, retain_graph=True)[0]
    with torch.no_grad():
        coords.add_(0.3)
    actual = torch.autograd.grad(scores, coords)[0]
    torch.testing.assert_close(actual, expected)


def test_backend_selection(monkeypatch):
    import tmol._cpp_lib as loader

    monkeypatch.setattr(loader.torch.version, "cuda", "13.0")
    monkeypatch.setattr(loader, "version", lambda name: "0.1.63")
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda name: object())
    assert loader._native_module_name() == "tmol_ops_cu13._C"
    monkeypatch.setattr(loader.torch.version, "cuda", "12.8")
    assert loader._native_module_name() == "tmol_ops_cu12._C"
    monkeypatch.setattr(loader.torch.version, "cuda", None)
    assert loader._native_module_name() == "tmol._C"

    import pytest

    monkeypatch.setattr(loader.torch.version, "cuda", "13.0")
    monkeypatch.setattr(
        loader, "version", lambda name: "0.1.64" if name == "tmol" else "0.1.63"
    )
    with pytest.raises(loader.TmolExtensionIncompatibleError, match="same version"):
        loader._native_module_name()


def test_has_cuda_in_jit_mode_does_not_load_precompiled_library(monkeypatch):
    """Loading ``tmol._C`` after JIT builds registered the same ops would raise."""
    import torch
    import tmol._cpp_lib as cpp_lib

    def must_not_load():
        raise AssertionError("precompiled library loaded in JIT mode")

    monkeypatch.setenv("TMOL_USE_JIT", "1")
    monkeypatch.setattr(cpp_lib, "_ensure_loaded", must_not_load)
    for available in (True, False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda value=available: value)
        assert cpp_lib.has_cuda() is available


def test_has_mps_in_jit_mode_is_false_without_loading_precompiled_library(
    monkeypatch,
):
    """JIT builds have no Metal kernels; asking must not load ``tmol._C``."""
    import tmol._cpp_lib as cpp_lib

    def must_not_load():
        raise AssertionError("precompiled library loaded in JIT mode")

    monkeypatch.setenv("TMOL_USE_JIT", "1")
    monkeypatch.setattr(cpp_lib, "_ensure_loaded", must_not_load)
    assert cpp_lib.has_mps() is False


def test_register_namespace_dispatch_cold_discovery():
    """Cold namespace discovery registers Autograd, BackendSelect, and Negative handlers."""
    import uuid

    import pytest
    import torch
    import tmol._cpp_lib as cpp_lib

    ns = f"_tmol_cold_ns_{uuid.uuid4().hex[:8]}"
    lib_def = torch.library.Library(ns, "DEF")
    lib_def.define("add_one_(Tensor(a!) x) -> Tensor(a!)")
    lib_cpu = torch.library.Library(ns, "IMPL", "CPU")

    def _add_one_cpu(x):
        # Verify factory ops (which dispatch via BackendSelect) work inside the kernel,
        # and mutate raw storage like a native C++ kernel without bumping _version.
        delta = torch.ones(x.shape, dtype=x.dtype, device=x.device)
        x.detach().numpy()[...] += delta.numpy()
        return x

    lib_cpu.impl("add_one_", _add_one_cpu)

    # Register dispatch BEFORE ever touching getattr(torch.ops, ns).add_one_.
    cpp_lib._register_namespace_dispatch(ns)

    qualname = f"{ns}::add_one_"
    for key in ("Autograd", "BackendSelect", "Negative"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, key), key

    op = getattr(getattr(torch.ops, ns), "add_one_")

    # BackendSelect guard rejects leaf requires_grad tensor when grad is enabled.
    leaf = torch.zeros(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="in-place"):
        op(leaf)

    # Version counter increments under no_grad.
    base = torch.ones(3, requires_grad=True)
    saved = base * 2.0
    loss = saved.square().sum()
    v0 = saved._version
    with torch.no_grad():
        op(saved)
    assert saved._version == v0 + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Negative handler resolves and writes back into negated views.
    raw = torch.tensor([1.0, 2.0, 3.0])
    neg = raw._neg_view()
    ret = op(neg)
    assert ret is neg
    torch.testing.assert_close(neg, torch.tensor([0.0, -1.0, -2.0]))
    torch.testing.assert_close(raw, torch.tensor([0.0, 1.0, 2.0]))


def test_tmol_constraint_dispatch_registration(monkeypatch):
    """tmol_constraint has Autograd and Negative handlers without warnings in AOT and JIT."""
    import warnings

    import torch
    import tmol._cpp_lib as cpp_lib
    import tmol._load_ext as load_ext

    cpp_lib._ensure_loaded()
    for op_name in (
        "expand_constraint_candidates",
        "weighted_torsion",
        "get_torsion_angle",
    ):
        qualname = f"tmol_constraint::{op_name}"
        assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Autograd")
        assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Negative")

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
    monkeypatch.setattr(
        cpp_lib, "_register_namespace_dispatch", lambda ns: registered.append(ns)
    )
    load_ext._load_bridge.cache_clear()
    try:
        load_ext._load_bridge()
    finally:
        load_ext._load_bridge.cache_clear()
    assert registered == ["tmol_bridge", "tmol_constraint"]


def test_mps_tensors_overlap_uses_storage_identity_and_offset():
    """MPS data_ptr() is an MTLBuffer handle; overlap must check storage identity + offset."""
    from types import SimpleNamespace

    import pytest
    import torch
    import tmol._cpp_lib as cpp_lib

    class _FakeMPSTensor:
        def __init__(self, *, cdata, ptr, offset, shape, strides, elem=4):
            self.device = torch.device("mps", 0)
            self._storage = SimpleNamespace(_cdata=cdata)
            self._ptr = ptr
            self._offset = offset
            self._shape = shape
            self._strides = strides
            self._elem = elem
            self._numel = 1
            for s in shape:
                self._numel *= s
            self.nbytes = self._numel * elem

        def untyped_storage(self):
            return self._storage

        def data_ptr(self):
            return self._ptr

        def storage_offset(self):
            return self._offset

        def element_size(self):
            return self._elem

        def numel(self):
            return self._numel

        def dim(self):
            return len(self._shape)

        def size(self, d):
            return self._shape[d]

        def stride(self, d):
            return self._strides[d]

        def is_contiguous(self):
            return self._strides == (1,)

        def is_inference(self):
            return False

    # Two distinct MTLBuffer handles 64 bytes apart with 4096-byte payloads must NOT overlap.
    buf_a = _FakeMPSTensor(
        cdata=101, ptr=0x600000000000, offset=0, shape=(1024,), strides=(1,)
    )
    buf_b = _FakeMPSTensor(
        cdata=202, ptr=0x600000000040, offset=0, shape=(1024,), strides=(1,)
    )
    assert cpp_lib._tensors_overlap(buf_a, buf_b) is False
    cpp_lib._check_ro_aliases([buf_a], [buf_b], False)

    # Views of the same MPS storage use storage_offset * element_size for exact overlap.
    v_lo = _FakeMPSTensor(
        cdata=303, ptr=0x600000001000, offset=0, shape=(4,), strides=(1,)
    )
    v_hi = _FakeMPSTensor(
        cdata=303, ptr=0x600000001000, offset=4, shape=(4,), strides=(1,)
    )
    v_mid = _FakeMPSTensor(
        cdata=303, ptr=0x600000001000, offset=2, shape=(4,), strides=(1,)
    )
    v_even = _FakeMPSTensor(
        cdata=303, ptr=0x600000001000, offset=0, shape=(4,), strides=(2,)
    )
    v_odd = _FakeMPSTensor(
        cdata=303, ptr=0x600000001000, offset=1, shape=(4,), strides=(2,)
    )
    assert cpp_lib._tensors_overlap(v_lo, v_hi) is False
    assert cpp_lib._tensors_overlap(v_even, v_odd) is False
    assert cpp_lib._tensors_overlap(v_lo, v_mid) is True
    with pytest.raises(RuntimeError, match="aliases a read-only operand"):
        cpp_lib._check_ro_aliases([v_lo], [v_mid], False)
