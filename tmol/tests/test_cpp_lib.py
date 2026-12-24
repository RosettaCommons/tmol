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
