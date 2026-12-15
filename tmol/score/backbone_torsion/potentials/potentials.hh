#pragma once

#include <tmol/numeric/bspline_compiled/bspline_kernel.hh>
#include <tmol/score/backbone_torsion/potentials/params_types.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::score::backbone_torsion::potentials::detail {

using portable::Vec;

template <typename Real>
TMOL_HOST_DEVICE_FUNC Vec<Real, 2> grid_position(
    Real phi, Real psi, RamaTableParams<Real> const& params) {
  return {
      (phi - params.bbstarts[0]) / params.bbsteps[0],
      (psi - params.bbstarts[1]) / params.bbsteps[1]};
}

// Derivatives are with respect to grid coordinates. Apply the grid step
// after multiplying by the angle derivative to preserve rounding.
template <bool Derivatives, typename Int, typename Real, Device D>
TMOL_HOST_DEVICE_FUNC Real sample(
    TensorAccessor<Real, 2, D> table,
    Vec<Real, 2> position,
    Vec<Real, 2>& derivative) {
  using Spline = numeric::bspline::ndspline_kernel<2, 3, D, Real, Int>;
  auto result = Spline::template interpolate<Derivatives>(table, position);
  if constexpr (Derivatives) derivative = common::get<1>(result);
  return common::get<0>(result);
}

// Cis bonds and residues missing phi or psi use the nearest planar minimum.
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real simple_omega(Real angle, Real& derivative) {
  Real const pi = portable::math::pi<Real>();
  if (angle > 0.5 * pi)
    angle -= pi;
  else if (angle < -0.5 * pi)
    angle += pi;
  Real const k = Real(32.8);
  derivative = 2 * k * angle;
  return k * angle * angle;
}

template <bool Derivatives, typename Int, typename Real, Device D>
TMOL_HOST_DEVICE_FUNC Real trans_omega(
    Real angle,
    TensorAccessor<Real, 3, D> tables,
    Vec<Real, 2> position,
    Vec<Real, 2>& dgrid,
    Real& dangle) {
  using portable::math::log;
  using portable::math::sqrt;
  Real const pi = portable::math::pi<Real>();
  Vec<Real, 2> dmu, dsigma;
  Real const mu = sample<Derivatives, Int>(tables[0], position, dmu);
  Real const sigma = sample<Derivatives, Int>(tables[1], position, dsigma);
  Real const baseline =
      log(1. / (6. * sqrt(2. * pi))) - log(1. / (sigma * sqrt(2. * pi)));
  Real offset = angle * 180.0 / pi - mu;
  if (offset < -180.0) offset += 360.0;
  Real const logprob = offset * offset / (2 * sigma * sigma);
  if constexpr (Derivatives) {
    dangle = (180.0 / pi) * offset / (sigma * sigma);
    Real const dVdmu = -offset / (sigma * sigma);
    Real const dVdsigma = 1 / sigma - 2.0 * logprob / sigma;
    for (int i = 0; i < 2; ++i)
      dgrid[i] = dVdmu * dmu[i] + dVdsigma * dsigma[i];
  }
  return baseline + logprob;
}

}  // namespace tmol::score::backbone_torsion::potentials::detail
