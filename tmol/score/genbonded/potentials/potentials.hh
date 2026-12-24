#pragma once

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol::score::genbonded::potentials::detail {

using portable::Vec;

// Proper terms use four Fourier coefficients and an additive offset.
// Impropers store the quadratic force constant and reference angle.
template <typename Real>
TMOL_HOST_DEVICE_FUNC auto torsion(
    Vec<Real, 3> a,
    Vec<Real, 3> b,
    Vec<Real, 3> c,
    Vec<Real, 3> d,
    Vec<Real, 5> p,
    bool improper,
    bool derivatives) -> common::tuple<Real, Vec<Vec<Real, 3>, 4>> {
  using portable::math::cos;
  using portable::math::sin;
  using Angle = common::weighted_dihedral<Real>;
  typename Angle::V_dV_T angle;
  if (derivatives)
    angle = Angle::V_dV(a, b, c, d);
  else
    angle.value = Angle::V(a, b, c, d);
  if (angle.value.weight == 0) return {};
  Real const theta = angle.value.angle;
  Real energy, slope;
  if (improper) {
    Real const delta = theta - p[1];
    energy = p[0] * delta * delta;
    slope = 2 * p[0] * delta;
  } else {
    energy = p[0] * (1 + cos(theta)) + p[1] * (1 + cos(2 * theta))
             + p[2] * (1 + cos(3 * theta)) + p[3] * (1 + cos(4 * theta));
    for (int i = 0; i < 4; ++i)
      if (p[i] < 0) energy += -2.0 * p[i];
    energy += p[4];
    if (derivatives) {
      slope = -p[0] * sin(theta) - 2 * p[1] * sin(2 * theta)
              - 3 * p[2] * sin(3 * theta) - 4 * p[3] * sin(4 * theta);
    }
  }
  if (derivatives) return angle.apply(energy, slope);
  return {angle.value.weight * energy, Vec<Vec<Real, 3>, 4>{}};
}

}  // namespace tmol::score::genbonded::potentials::detail
