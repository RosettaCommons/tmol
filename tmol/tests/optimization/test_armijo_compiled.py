import pytest
import torch

from tmol.optimization._lbfgs_armijo import (
    _armijo_classify,
    _armijo_finalize,
    _armijo_start,
    _armijo_trial,
    _armijo_update,
)

_LS_DONE = 0
_LS_INCREASE = 1
_LS_BACKTRACK = 2
_LS_FAILED = 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_armijo_start_and_classify(torch_device, dtype):
    # Inactive, increase, accept, backtrack, and a decrease too small to
    # represent when added to the initial energy.
    searching = torch.tensor([False, True, True, True, True], device=torch_device)
    alpha0 = torch.ones(5, dtype=dtype, device=torch_device)
    phi0 = torch.full_like(alpha0, 10.0)
    derphi0 = alpha0.new_tensor([-1, -1, -1, -1, -1e-20])
    phi = alpha0.new_tensor([20, 9, 9.5, 10, 10])

    alpha = _armijo_start(searching, alpha0)
    accepted, phi_accepted, status, active = _armijo_classify(
        searching, alpha, phi, phi0, derphi0, 0.8, 0.1
    )
    expected_status = torch.tensor(
        [_LS_DONE, _LS_INCREASE, _LS_DONE, _LS_BACKTRACK, _LS_BACKTRACK],
        device=torch_device,
    )
    torch.testing.assert_close(
        (alpha, accepted, phi_accepted, status, active),
        (
            alpha0.new_tensor([0, 1, 1, 1, 1]),
            alpha0.new_tensor([0, 1, 1, 0, 0]),
            phi0.new_tensor([10, 9, 9.5, 10, 10]),
            expected_status,
            searching.new_tensor([False, True, False, True, True]),
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_armijo_trial_and_update(torch_device, dtype):
    # First two try a larger step. Of the four backtracks, one succeeds,
    # two reach the floor (downhill and uphill), and one must keep searching.
    status = torch.tensor(
        [
            _LS_INCREASE,
            _LS_INCREASE,
            _LS_BACKTRACK,
            _LS_BACKTRACK,
            _LS_BACKTRACK,
            _LS_BACKTRACK,
            _LS_DONE,
        ],
        device=torch_device,
    )
    alpha = torch.tensor([1, 1, 1, 0.1, 0.1, 1, 0], dtype=dtype, device=torch_device)
    accepted = alpha.new_tensor([1, 1, 0, 0, 0, 0, 0])
    phi = alpha.new_tensor([9, 9, 10, 10, 10, 10, 10])
    phi_trial = alpha.new_tensor([8, 9.5, 9.8, 9.999, 10.1, 10, 123])
    phi0 = torch.full_like(alpha, 10.0)
    derphi0 = alpha.new_tensor([-1, -1, -1, -1, -1, -1e-20, -1])

    trial = _armijo_trial(status, alpha, accepted, 0.5)
    updated = _armijo_update(
        status, trial, accepted, phi.clone(), phi, phi_trial, phi0, derphi0, 0.1, 0.03
    )
    expected_status = status.new_tensor(
        [_LS_DONE, _LS_DONE, _LS_DONE, _LS_DONE, _LS_FAILED, _LS_BACKTRACK, _LS_DONE]
    )
    torch.testing.assert_close(
        (trial, *updated),
        (
            alpha.new_tensor([2, 2, 0.25, 0.025, 0.025, 0.25, 0]),
            alpha.new_tensor([2, 1, 0.25, 0.025, 0, 0, 0]),
            phi0.new_tensor([8, 9, 9.8, 9.999, 10, 10, 10]),
            expected_status,
            expected_status == _LS_FAILED,
            expected_status == _LS_BACKTRACK,
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_armijo_finalize(torch_device, dtype):
    status = torch.tensor(
        [_LS_DONE, _LS_FAILED, _LS_FAILED, _LS_DONE],
        dtype=torch.int64,
        device=torch_device,
    )
    derphi0 = torch.tensor([-4.0, -4.0, -0.25, -1.0], dtype=dtype, device=torch_device)
    accepted = torch.tensor([0.5, 0.0, 0.0, 0.75], dtype=dtype, device=torch_device)
    start = torch.tensor([1.0, 0.8, 0.6, 0.4], dtype=dtype, device=torch_device)
    searching = torch.tensor([True, True, True, False], device=torch_device)
    minstep = 1e-12

    step, failed = _armijo_finalize(
        status, derphi0, accepted, start, searching, minstep
    )
    torch.testing.assert_close(
        step, start.new_tensor([0.5, 0.5, 1.0, 0.4]), rtol=0, atol=0
    )
    torch.testing.assert_close(failed, status == _LS_FAILED, rtol=0, atol=0)
