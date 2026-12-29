import pytest
import math
import torch
import torch.autograd

from tmol_core.units import _parse_angle

import numpy

from tmol.tests import gradcheck
from tmol.score._chemical_database import AtomTypeParamResolver

_D = torch.DoubleTensor
_NAN_WATER = _D([math.nan, math.nan, math.nan])
assert_close = torch.testing.assert_close


def _scalar(val):
    return _D([val]).reshape(())


def _deg(*angles):
    return _D([_parse_angle(f"{a} deg") for a in angles])


def _acceptor_waters(A, B, B0, dist, angle, torsions, extra=()):
    from ._compiled import BuildAcceptorWater

    return torch.stack(
        [BuildAcceptorWater.apply(A, B, B0, dist, angle, t) for t in torsions]
        + list(extra)
    )


def _gp_waters(gp, kind, A, B, B0, extra=()):
    return _acceptor_waters(
        A,
        B,
        B0,
        gp.lkb_water_dist,
        getattr(gp, f"lkb_water_angle_{kind}"),
        getattr(gp, f"lkb_water_tors_{kind}"),
        extra,
    )


def _req(*tensors):
    return tuple(t.requires_grad_(True) for t in tensors)


def _gradcheck_fraction(WI, coords_J, radius, **kwargs):
    from ._compiled import LKFraction

    gradcheck(lambda W, J: LKFraction.apply(W, J, radius), _req(WI, coords_J), **kwargs)


def _gradcheck_bridge(coords_I, coords_J, WI, WJ, dist, *, eps):
    from ._compiled import LKBridgeFraction

    gradcheck(
        lambda I, J, W_I, W_J: LKBridgeFraction.apply(I, J, W_I, W_J, dist),
        _req(coords_I, coords_J, WI, WJ),
        eps=eps,
    )


@pytest.fixture
def atype_params(default_database):
    return AtomTypeParamResolver.from_database(
        default_database.chemical, torch.device("cpu")
    )


def test_build_acc_waters():
    from ._compiled import BuildAcceptorWater

    A = _D((-6.071, -0.619, -3.193))
    B = _D((-5.250, -1.595, -2.543))
    B0 = _D((-5.489, 0.060, -3.542))
    dist, angle = 2.65, _parse_angle("109.0 deg")
    waters_ref = _D(
        [[-7.42086525, -1.79165583, -5.14882262], [-7.75428876, 0.40906314, -1.4232189]]
    )

    for torsion, water_ref in zip(_deg(120.0, 240.0), waters_ref):
        assert_close(
            BuildAcceptorWater.apply(A, B, B0, dist, angle, torsion), water_ref
        )
        gradcheck(
            lambda A, B, B0: BuildAcceptorWater.apply(A, B, B0, dist, angle, torsion),
            _req(A, B, B0),
        )


def test_build_don_water():
    from ._compiled import BuildDonorWater

    D, H, dist = _D((-6.007, 4.706, -0.074)), _D((-6.747, 4.361, 0.549)), 2.65
    assert not any(t.requires_grad for t in (D, H))
    assert_close(
        BuildDonorWater.apply(D, H, dist), _D([-7.91642236, 3.81579633, 1.5335272])
    )
    gradcheck(lambda D, H: BuildDonorWater.apply(D, H, dist), _req(D, H))


def test_lk_fraction():
    from ._compiled import LKFraction

    dist, angle = _scalar(2.65), _scalar(_parse_angle("109.0 deg"))
    WI = _acceptor_waters(
        _D((0.0, 0.0, 0.0)),
        _D((0.0, 0.0, -1.0)),
        _D((1.0, 0.0, 0.0)),
        dist,
        angle,
        _deg(120.0, 240.0),
    )
    coords_J = _D((-2.5, 0.1, 2.5))
    assert float(LKFraction.apply(WI, coords_J, _scalar(1.8))) == pytest.approx(
        0.65, abs=0.01
    )
    _gradcheck_fraction(WI, coords_J, dist)


def test_lk_bridge_fraction():
    from ._compiled import LKBridgeFraction

    dist, angle = _scalar(2.65), _scalar(_parse_angle("109.0 deg"))
    A_I, A_J = _D((0.0, 3.0, 3.0)), _D((0.0, 0.0, 0.0))
    WI = _acceptor_waters(
        A_I, _D((0.0, 3.0, 4.0)), _D((1.0, 0.0, 0.0)), dist, angle, _deg(60.0, 300.0)
    )
    WJ = _acceptor_waters(
        A_J, _D((0.0, 0.0, -1.0)), _D((1.0, 0.0, 0.0)), dist, angle, _deg(120.0, 240.0)
    )
    assert float(LKBridgeFraction.apply(A_I, A_J, WI, WJ, dist)) == pytest.approx(
        0.025, abs=0.001
    )
    _gradcheck_bridge(A_I, A_J, WI, WJ, dist, eps=1e-4)


def test_lk_bridge_fraction_overlapping_waters():
    # Regression test: forward V() must clamp overlapfrac to 1 when wted_d2_delta < 0,
    # matching the analytic dV() assumption for strongly-bridged acceptors/donors.
    from ._compiled import LKBridgeFraction

    dist = _scalar(2.65)
    coords_I, coords_J = _D((0.0, 0.0, 0.0)), _D((4.32664, 0.0, 0.0))
    WI = _D([[0.00, 0.00, 0.00], [0.10, 0.00, 0.00]])
    WJ = _D([[0.05, 0.05, 0.00], [0.00, 0.10, 0.05]])
    assert float(
        LKBridgeFraction.apply(coords_I, coords_J, WI, WJ, dist)
    ) == pytest.approx(1.0, abs=1e-3)
    _gradcheck_bridge(coords_I, coords_J, WI, WJ, dist, eps=1e-4)


def test_lk_ball_skips_sparse_nan_waters(ljlk_params, atype_params):
    from ._compiled import LKBallScore

    water_i, water_j = _D([0.0, 0.0, 0.0]), _D([0.1, 0.1, 0.0])
    score, bpl = LKBallScore(ljlk_params, atype_params), _scalar(5.0)

    def score_and_coord_grads(waters_i, waters_j):
        coord_i = _D([0.0, 0.0, 0.0]).requires_grad_(True)
        coord_j = _D([4.32664, 0.0, 0.0]).requires_grad_(True)
        energies = score.apply(coord_i, coord_j, waters_i, waters_j, bpl, "OOC", "OOC")
        return energies, torch.autograd.grad(energies.sum(), (coord_i, coord_j))

    sparse_e, sparse_g = score_and_coord_grads(
        torch.stack([_NAN_WATER, water_i]), torch.stack([_NAN_WATER, water_j])
    )
    packed_e, packed_g = score_and_coord_grads(
        torch.stack([water_i, _NAN_WATER]), torch.stack([water_j, _NAN_WATER])
    )
    assert torch.any(sparse_e != 0)
    assert_close(sparse_e, packed_e)
    assert_close(sparse_g, packed_g)

    no_waters = torch.stack([_NAN_WATER, _NAN_WATER])
    zero_e, zero_g = score_and_coord_grads(no_waters, no_waters)
    assert_close(zero_e, torch.zeros_like(zero_e))
    for grad in zero_g:
        assert_close(grad, torch.zeros_like(grad))


def _lkball_checker(ljlk_params, atype_params):
    from ._compiled import LKBallScore

    op, bpl = LKBallScore(ljlk_params, atype_params), _scalar(5.0)
    water_dist = ljlk_params.global_params.lkb_water_dist

    def check(c_i, c_j, w_i, w_j, at_i, at_j):
        if w_j is None:
            w_j = torch.full_like(w_i, math.nan)
        aidx_j = ljlk_params.atom_type_index.get_loc(at_j)
        score = op.apply(c_i, c_j, w_i, w_j, bpl, at_i, at_j)
        _gradcheck_fraction(
            w_i, c_j, ljlk_params.type_params[aidx_j].lj_radius, eps=2e-3
        )
        _gradcheck_bridge(c_i, c_j, w_i, w_j, water_dist, eps=2e-3)
        gradcheck(
            lambda I, J, W_I, W_J: op.apply(I, J, W_I, W_J, bpl, at_i, at_j),
            (
                c_i.requires_grad_(True),
                c_j.requires_grad_(False),
                w_i.requires_grad_(False),
                w_j.requires_grad_(False),
            ),
            eps=2e-4,
        )
        return score

    return check


def test_lk_ball_donor_donor_spotcheck(ljlk_params, atype_params):
    from ._compiled import BuildDonorWater

    dist = ljlk_params.global_params.lkb_water_dist
    coords = _D(
        [
            [-6.007, 4.706, -0.074],
            [-6.747, 4.361, 0.549],
            [-5.791, 5.657, 0.240],
            [-6.305, 4.706, -1.040],
            [-10.018, 6.062, -2.221],
            [-9.160, 5.711, -2.665],
            [-9.745, 6.899, -1.697],
            [-10.429, 5.372, -1.610],
        ]
    )
    waters_i, waters_j = [
        torch.stack(
            [BuildDonorWater.apply(coords[i], h, dist) for h in coords[i + 1 : i + 4]]
        )
        for i in (0, 4)
    ]
    coord_i, coord_j = coords[0], coords[4]
    check = _lkball_checker(ljlk_params, atype_params)
    i_by_j = check(coord_i, coord_j, waters_i, waters_j, "Nlys", "Nlys")
    j_by_i = check(coord_j, coord_i, waters_j, waters_i, "Nlys", "Nlys")
    assert_close(
        i_by_j + j_by_i, _D([0.3355, 0.0, 0.2649, 0.7896]), atol=1e-4, rtol=1e-4
    )


def test_lk_ball_sp2_nonpolar_spotcheck(ljlk_params, atype_params):
    coords = _D(
        [
            [-5.282, -0.190, -0.858],
            [-6.520, 0.686, -0.931],
            [-6.652, 1.379, -1.961],
            [-6.932, 4.109, -5.683],
        ]
    )
    sp2_w = _gp_waters(
        ljlk_params.global_params, "sp2", coords[2], coords[1], coords[0]
    )
    check = _lkball_checker(ljlk_params, atype_params)
    assert_close(
        check(coords[2], coords[3], sp2_w, None, "OOC", "CH3"),
        _D([0.14107985, 0.04765878, 0.0, 0.0]),
    )


def test_lk_ball_sp3_ring_spotcheck(ljlk_params, atype_params):
    from ._compiled import BuildDonorWater

    gp = ljlk_params.global_params
    coords = _D(
        [
            [-5.250, -1.595, -2.543],  # SER CB
            [-6.071, -0.619, -3.193],  # SER OG
            [-5.489, 0.060, -3.542],  # SER HG
            [-10.628, 2.294, -1.933],  # HIS CG
            [-9.991, 1.160, -1.435],  # HIS ND1
            [-10.715, 0.960, -0.319],  # HIS CE1
        ]
    )
    atom_types = ["CH2", "OH", "Hpol", "CH0", "NhisDDepro", "Caro"]
    don_w = BuildDonorWater.apply(coords[1], coords[2], gp.lkb_water_dist)
    sp3_w = _gp_waters(gp, "sp3", coords[1], coords[0], coords[2], [don_w])
    ring_w = _gp_waters(
        gp,
        "ring",
        coords[4],
        0.5 * (coords[3] + coords[5]),
        coords[5],
        [_NAN_WATER] * 2,
    )
    assert ring_w.shape == sp3_w.shape

    sp3_c, ring_c = coords[1], coords[4]
    check = _lkball_checker(ljlk_params, atype_params)
    sp3_by_ring = check(sp3_c, ring_c, sp3_w, ring_w, "OH", "NhisDDepro")
    ring_by_sp3 = check(ring_c, sp3_c, ring_w, sp3_w, "NhisDDepro", "OH")
    scores = numpy.array(
        [i + j for i, j in zip(sp3_by_ring.detach(), ring_by_sp3.detach())]
    )
    assert scores == pytest.approx(
        numpy.array([0.09018922, 0.0901892, 0.0441963, 0.4900393]), abs=1e-4
    )

    for c_i, w_i, at_i, j, expected in (
        (sp3_c, sp3_w, "OH", 3, [0.00385956, 0.0001626, 0.0, 0.0]),
        (sp3_c, sp3_w, "OH", 5, [0.00369549, 0.0028072, 0.0, 0.0]),
        (ring_c, ring_w, "NhisDDepro", 0, [0.01360676, 0.0135272, 0.0, 0.0]),
    ):
        score = check(c_i, coords[j], w_i, None, at_i, atom_types[j])
        assert_close(score, _D(expected), atol=1e-4, rtol=1e-4)
