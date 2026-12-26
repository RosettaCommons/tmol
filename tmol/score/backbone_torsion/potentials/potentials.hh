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

// Separable periodic cubic B-spline axis in grid coordinates, matching
// ndspline_kernel<2, 3> while avoiding FP64 literal promotion on FP32 and
// sharing axis weights/offsets across tables that sample the same grid point.
template <typename Real, bool Derivatives>
struct CubicGridAxis {
  int idx0;
  Real w[4];
  Real dw[4];

  static TMOL_HOST_DEVICE_FUNC CubicGridAxis make(Real coord) {
    CubicGridAxis a;
    int const base = static_cast<int>(portable::math::floor(coord));
    Real const f = coord - Real(base);
    a.idx0 = base - 1;
    Real const f2 = f * f;
    Real const f3 = f2 * f;
    Real const inv6 = Real(1) / Real(6);
    a.w[3] = inv6 * f3;
    a.w[0] = inv6 + Real(0.5) * f * (f - Real(1)) - a.w[3];
    a.w[2] = f + a.w[0] - Real(2) * a.w[3];
    a.w[1] = Real(1) - a.w[0] - a.w[2] - a.w[3];
    if constexpr (Derivatives) {
      a.dw[3] = Real(0.5) * f2;
      a.dw[0] = (f - Real(0.5)) - a.dw[3];
      a.dw[2] = Real(1) + a.dw[0] - Real(2) * a.dw[3];
      a.dw[1] = -a.dw[0] - a.dw[2] - a.dw[3];
    }
    return a;
  }

  TMOL_HOST_DEVICE_FUNC void wrapped_offsets(
      int64_t size, int64_t stride, int64_t out[4]) const {
    int const sz = static_cast<int>(size);
    int i0 = idx0 % sz;
    if (i0 < 0) i0 += sz;
    if (sz >= 4) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        int const idx = i0 + t;
        out[t] = static_cast<int64_t>(idx >= sz ? idx - sz : idx) * stride;
      }
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        out[t] = static_cast<int64_t>((i0 + t) % sz) * stride;
      }
    }
  }
};

template <bool Derivatives, typename Real>
TMOL_HOST_DEVICE_FUNC Real eval_cubic_2d(
    Real const* __restrict__ table,
    int64_t const off0[4],
    int64_t const off1[4],
    CubicGridAxis<Real, Derivatives> const& a0,
    CubicGridAxis<Real, Derivatives> const& a1,
    Vec<Real, 2>& derivative) {
  Real val = Real(0);
  Real d0 = Real(0);
  Real d1 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* __restrict__ row = table + off0[i];
    Real const c0 = row[off1[0]];
    Real const c1 = row[off1[1]];
    Real const c2 = row[off1[2]];
    Real const c3 = row[off1[3]];
    Real const r = a1.w[0] * c0 + a1.w[1] * c1 + a1.w[2] * c2 + a1.w[3] * c3;
    val += a0.w[i] * r;
    if constexpr (Derivatives) {
      d0 += a0.dw[i] * r;
      Real const dr =
          a1.dw[0] * c0 + a1.dw[1] * c1 + a1.dw[2] * c2 + a1.dw[3] * c3;
      d1 += a0.w[i] * dr;
    }
  }
  if constexpr (Derivatives) {
    derivative[0] = d0;
    derivative[1] = d1;
  }
  return val;
}

// Derivatives are with respect to grid coordinates. Apply the grid step
// after multiplying by the angle derivative to preserve rounding.
template <bool Derivatives, typename Int, typename Real, Device D>
TMOL_HOST_DEVICE_FUNC Real sample(
    TensorAccessor<Real, 2, D> table,
    Vec<Real, 2> position,
    Vec<Real, 2>& derivative) {
  auto const a0 = CubicGridAxis<Real, Derivatives>::make(position[0]);
  auto const a1 = CubicGridAxis<Real, Derivatives>::make(position[1]);
  int64_t off0[4], off1[4];
  a0.wrapped_offsets(table.size(0), table.stride(0), off0);
  a1.wrapped_offsets(table.size(1), table.stride(1), off1);
  return eval_cubic_2d<Derivatives>(
      table.data(), off0, off1, a0, a1, derivative);
}

// Cis bonds and residues missing phi or psi use the nearest planar minimum.
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real simple_omega(Real angle, Real& derivative) {
  Real const pi = portable::math::pi<Real>();
  if (angle > Real(0.5) * pi)
    angle -= pi;
  else if (angle < -Real(0.5) * pi)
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
  Real const pi = portable::math::pi<Real>();
  auto const a0 = CubicGridAxis<Real, Derivatives>::make(position[0]);
  auto const a1 = CubicGridAxis<Real, Derivatives>::make(position[1]);
  int64_t off0[4], off1[4];
  a0.wrapped_offsets(tables.size(1), tables.stride(1), off0);
  a1.wrapped_offsets(tables.size(2), tables.stride(2), off1);
  Vec<Real, 2> dmu, dsigma;
  Real const mu =
      eval_cubic_2d<Derivatives>(tables.data(), off0, off1, a0, a1, dmu);
  Real const sigma = eval_cubic_2d<Derivatives>(
      tables.data() + tables.stride(0), off0, off1, a0, a1, dsigma);
  Real const baseline = log(sigma / Real(6));
  Real offset = angle * Real(180) / pi - mu;
  if (offset < -Real(180)) offset += Real(360);
  Real const inv_sigma = Real(1) / sigma;
  Real const inv_sigma2 = inv_sigma * inv_sigma;
  Real const logprob = Real(0.5) * offset * offset * inv_sigma2;
  if constexpr (Derivatives) {
    dangle = (Real(180) / pi) * offset * inv_sigma2;
    Real const dVdmu = -offset * inv_sigma2;
    Real const dVdsigma = (Real(1) - Real(2) * logprob) * inv_sigma;
    for (int i = 0; i < 2; ++i)
      dgrid[i] = dVdmu * dmu[i] + dVdsigma * dsigma[i];
  }
  return baseline + logprob;
}

}  // namespace tmol::score::backbone_torsion::potentials::detail
