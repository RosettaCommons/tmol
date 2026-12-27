#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>

namespace tmol {
namespace score {
namespace dunbrack {
namespace potentials {

using namespace tmol::score::common;

using tmol::portable::Vec;

template <typename Real>
TMOL_HOST_DEVICE_FUNC auto periodic_chi_difference(Real chi, Real mean)
    -> Real {
  Real difference = chi - mean;
  while (difference > Real(M_PI)) difference -= Real(2 * M_PI);
  while (difference < Real(-M_PI)) difference += Real(2 * M_PI);
  return difference;
}

constexpr double chi_boundary = 2 * M_PI / 3;

// Rosetta's ordinary chi wells: g+ [0, 120], trans outside (-120, 120]
// and g- (-120, 0). Classify at the precision of the measured angle.
template <typename Real>
TMOL_HOST_DEVICE_FUNC int rotamer_bin(Real chi) {
  constexpr Real boundary = Real(chi_boundary);
  if (chi <= -boundary || chi > boundary) return 1;
  return chi < 0 ? 2 : 0;
}

template <typename T>
TMOL_HOST_DEVICE_FUNC T load_ro(T const* ptr) {
#ifdef __CUDA_ARCH__
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

// Separable cubic B-spline basis along one periodic axis.
template <typename Real, bool Derivs>
struct CubicAxis {
  int base;
  Real w[4];
  Real dw[4];
  Real inv_step;

  TMOL_HOST_DEVICE_FUNC static CubicAxis make(
      Real angle, Real start, Real step, Real period) {
    CubicAxis a{};
    Real wrap = angle - start;
    constexpr Real two_pi = Real(2.0 * M_PI);
    while (wrap < Real(0)) wrap += two_pi;
    while (wrap >= period) wrap -= period;
    a.inv_step = Real(1) / step;
    Real const x = wrap / step;
    int const idx = static_cast<int>(tmol::portable::math::floor(x));
    Real const f = x - Real(idx);
    a.base = idx - 1;
    Real const f2 = f * f;
    a.w[3] = Real(1.0 / 6.0) * f2 * f;
    a.w[0] = Real(1.0 / 6.0) + Real(0.5) * (f2 - f) - a.w[3];
    a.w[2] = f + a.w[0] - Real(2.0) * a.w[3];
    a.w[1] = Real(1.0) - a.w[0] - a.w[2] - a.w[3];
    if constexpr (Derivs) {
      a.dw[3] = Real(0.5) * f2;
      a.dw[0] = (f - Real(0.5)) - a.dw[3];
      a.dw[2] = Real(1.0) + a.dw[0] - Real(2.0) * a.dw[3];
      a.dw[1] = -a.dw[0] - a.dw[2] - a.dw[3];
    }
    return a;
  }

  TMOL_HOST_DEVICE_FUNC void wrapped_offsets(
      int64_t size, int64_t stride, int64_t out[4]) const {
    int const s = static_cast<int>(size);
    int b = base;
    if (b == -1)
      b = s - 1;
    else if (b < 0 || b >= s) {
      b %= s;
      if (b < 0) b += s;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      out[t] = static_cast<int64_t>(b) * stride;
      if (++b == s) b = 0;
    }
  }
};

template <typename Real, bool Derivs>
TMOL_HOST_DEVICE_FUNC void eval_cubic_2d(
    Real const* data,
    int64_t const off0[4],
    int64_t const off1[4],
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    Real& val,
    Real& d0,
    Real& d1) {
  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* row = data + off0[i];
    Real r = Real(0);
    Real dr1 = Real(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Real const c = load_ro(row + off1[j]);
      r += a1.w[j] * c;
      if constexpr (Derivs) dr1 += a1.dw[j] * c;
    }
    val += a0.w[i] * r;
    if constexpr (Derivs) {
      d0 += a0.dw[i] * r;
      d1 += a0.w[i] * dr1;
    }
  }
  if constexpr (Derivs) {
    d0 *= a0.inv_step;
    d1 *= a1.inv_step;
  }
}

template <typename Real, bool Derivs>
TMOL_HOST_DEVICE_FUNC void eval_cubic_3d(
    Real const* data,
    int64_t const off0[4],
    int64_t const off1[4],
    int64_t const off2[4],
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    CubicAxis<Real, Derivs> const& a2,
    Real& val,
    Real& d0,
    Real& d1,
    Real& d2) {
  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
  d2 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* plane = data + off0[i];
    Real p = Real(0);
    Real dp1 = Real(0);
    Real dp2 = Real(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Real const* row = plane + off1[j];
      Real r = Real(0);
      Real dr2 = Real(0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        Real const c = load_ro(row + off2[k]);
        r += a2.w[k] * c;
        if constexpr (Derivs) dr2 += a2.dw[k] * c;
      }
      p += a1.w[j] * r;
      if constexpr (Derivs) {
        dp1 += a1.dw[j] * r;
        dp2 += a1.w[j] * dr2;
      }
    }
    val += a0.w[i] * p;
    if constexpr (Derivs) {
      d0 += a0.dw[i] * p;
      d1 += a0.w[i] * dp1;
      d2 += a0.w[i] * dp2;
    }
  }
  if constexpr (Derivs) {
    d0 *= a0.inv_step;
    d1 *= a1.inv_step;
    d2 *= a2.inv_step;
  }
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC auto chi_deviation(
    Real chi,
    Real mean,
    Vec<Real, 2> dmean_dbb,
    Real sdev,
    Vec<Real, 2> dsdev_dbb) {
  Real const chi_dev = periodic_chi_difference(chi, mean);
  // From Rosetta3:
  // Backbone derivatives for chi-dev penalty.
  // Xmean and sd both depend on phi and psi.
  // Let: f = (X_i-Xmean_i)**2
  // Let: g = 2 sd_i**2
  // Then, chidevpen = f/g
  // and, dchidevpen = (f'g - fg')/(gg)

  Real const f = chi_dev * chi_dev;
  Real const fprime = -2 * chi_dev;
  Real const g = 2 * sdev * sdev;
  Real const invg = 1 / g;
  Real const gprime = 4 * sdev;
  Real const invgg = invg * invg;

  Real const deviation_penalty = f * invg;
  Real const dpen_dchi = 2 * (chi_dev)*invg;

  tmol::portable::Vec<Real, 2> ddev_dbb;
  for (int ii = 0; ii < 2; ++ii) {
    ddev_dbb[ii] =
        (g * fprime * dmean_dbb[ii] - f * gprime * dsdev_dbb[ii]) * invgg;
  }

  return make_tuple(
      deviation_penalty, Vec<Real, 3>{ddev_dbb[0], ddev_dbb[1], dpen_dchi});
}

}  // namespace potentials
}  // namespace dunbrack
}  // namespace score
}  // namespace tmol
