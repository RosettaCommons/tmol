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

// Exact FP64 rotamer bin tie-breaker for FP32 chi angles near 0 or +-2pi/3.
// Avoids libdevice atan2(double, double) in FP32 kernels by classifying
// (cosine, sine) directly against tan(+-2pi/3) = -+sqrt(3).
TMOL_HOST_DEVICE_FUNC int rotamer_bin_exact_fp64(
    Vec<float, 3> const& i,
    Vec<float, 3> const& j,
    Vec<float, 3> const& k,
    Vec<float, 3> const& l) {
  Vec<double, 3> const I{double(i[0]), double(i[1]), double(i[2])};
  Vec<double, 3> const J{double(j[0]), double(j[1]), double(j[2])};
  Vec<double, 3> const K{double(k[0]), double(k[1]), double(k[2])};
  Vec<double, 3> const L{double(l[0]), double(l[1]), double(l[2])};
  auto const F = I - J;
  auto const G = J - K;
  auto const H = L - K;
  auto const A = F.cross(G);
  auto const B = H.cross(G);
  double const norm_G = G.norm();
  double sine = (A.dot(H)) * norm_G;
  if (sine == 0.0) sine = -0.0;
  double const cosine = A.dot(B);
  if (tmol::portable::math::isnan(sine) || tmol::portable::math::isnan(cosine))
    return 0;
  if (cosine >= 0.0) return sine < 0.0 ? 2 : 0;
  constexpr double sqrt3 = 1.73205080756887729353;
  double const thresh = sqrt3 * (-cosine);
  if (sine > 0.0) return sine < thresh ? 1 : 0;
  return (-sine) <= thresh ? 1 : 2;
}

// Emits Blondel/Karplus dihedral gradients one atom at a time without
// calling atan2 or holding four 3-vectors live simultaneously.
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real dihedral_v_fast(
    Vec<Real, 3> const& I,
    Vec<Real, 3> const& J,
    Vec<Real, 3> const& K,
    Vec<Real, 3> const& L) {
  auto const F = I - J;
  auto const G = J - K;
  auto const H = L - K;
  auto const A = F.cross(G);
  auto const B = H.cross(G);
  Real sine = (A.dot(H)) * G.norm();
  if (sine == Real(0)) sine = -Real(0);
  Real const cosine = A.dot(B);
  if (tmol::portable::math::isnan(sine) || tmol::portable::math::isnan(cosine))
    return Real(0);
  return tmol::portable::math::atan2(sine, cosine);
}

template <typename Real, typename EmitAtom>
TMOL_HOST_DEVICE_FUNC void dihedral_grad_emit(
    Vec<Real, 3> const& I,
    Vec<Real, 3> const& J,
    Vec<Real, 3> const& K,
    Vec<Real, 3> const& L,
    Real scale,
    EmitAtom&& emit_atom) {
  auto const F = I - J;
  auto const G = J - K;
  auto const H = L - K;
  auto const cA = F.cross(G);
  auto const cB = H.cross(G);
  Real const norm_G = G.norm();
  Real const inv_norm_G = Real(1) / norm_G;
  auto const A = cA * (Real(1) / cA.dot(cA));
  auto const B = cB * (Real(1) / cB.dot(cB));
  Real const fg = F.dot(G) * inv_norm_G;
  Real const hg = H.dot(G) * inv_norm_G;
  emit_atom(0, (scale * (-norm_G)) * A);
  emit_atom(1, (scale * (norm_G + fg)) * A - (scale * hg) * B);
  emit_atom(2, (scale * (-fg)) * A + (scale * (hg - norm_G)) * B);
  emit_atom(3, (scale * norm_G) * B);
}

template <typename T>
TMOL_HOST_DEVICE_FUNC T load_ro(T const* ptr) {
#ifdef __CUDA_ARCH__
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

// Compact separable cubic B-spline axis (base, f, inv_step) to keep live
// register pressure low across 2D and 3D evaluations.
template <typename Real, bool Derivs>
struct CubicAxis {
  int base;
  Real f;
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
    a.f = x - Real(idx);
    a.base = idx - 1;
    return a;
  }

  TMOL_HOST_DEVICE_FUNC int wrapped_start(int64_t size) const {
    int const s = static_cast<int>(size);
    int b = base;
    if (b == -1)
      b = s - 1;
    else if (b < 0 || b >= s) {
      b %= s;
      if (b < 0) b += s;
    }
    return b;
  }

  TMOL_HOST_DEVICE_FUNC void weights(
      Real& w0, Real& w1, Real& w2, Real& w3) const {
    Real const f2 = f * f;
    w3 = Real(1.0 / 6.0) * f2 * f;
    w0 = Real(1.0 / 6.0) + Real(0.5) * (f2 - f) - w3;
    w2 = f + w0 - Real(2.0) * w3;
    w1 = Real(1.0) - w0 - w2 - w3;
  }

  TMOL_HOST_DEVICE_FUNC void dweights(
      Real& dw0, Real& dw1, Real& dw2, Real& dw3) const {
    Real const f2 = f * f;
    dw3 = Real(0.5) * f2;
    dw0 = (f - Real(0.5)) - dw3;
    dw2 = Real(1.0) + dw0 - Real(2.0) * dw3;
    dw1 = -dw0 - dw2 - dw3;
  }

  TMOL_HOST_DEVICE_FUNC void weight_at(int t, Real& w, Real& dw) const {
    Real const f2 = f * f;
    Real const w3 = Real(1.0 / 6.0) * f2 * f;
    Real const w0 = Real(1.0 / 6.0) + Real(0.5) * (f2 - f) - w3;
    Real const w2 = f + w0 - Real(2.0) * w3;
    w = (t == 0)   ? w0
        : (t == 1) ? (Real(1.0) - w0 - w2 - w3)
                   : (t == 2 ? w2 : w3);
    if constexpr (Derivs) {
      Real const dw3 = Real(0.5) * f2;
      Real const dw0 = (f - Real(0.5)) - dw3;
      Real const dw2 = Real(1.0) + dw0 - Real(2.0) * dw3;
      dw = (t == 0)   ? dw0
           : (t == 1) ? (-dw0 - dw2 - dw3)
                      : (t == 2 ? dw2 : dw3);
    } else {
      dw = Real(0);
    }
  }
};

template <typename Real, bool Derivs>
TMOL_HOST_DEVICE_FUNC void eval_cubic_2d(
    Real const* data,
    int64_t size0,
    int64_t stride0,
    int64_t size1,
    int64_t stride1,
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    Real& val,
    Real& d0,
    Real& d1) {
  int const s0 = static_cast<int>(size0);
  int const s1 = static_cast<int>(size1);
  int b0 = a0.wrapped_start(size0);
  int const b1_start = a1.wrapped_start(size1);

  Real w1_0, w1_1, w1_2, w1_3;
  a1.weights(w1_0, w1_1, w1_2, w1_3);
  Real dw1_0 = Real(0), dw1_1 = Real(0), dw1_2 = Real(0), dw1_3 = Real(0);
  if constexpr (Derivs) a1.dweights(dw1_0, dw1_1, dw1_2, dw1_3);

  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* row = data + static_cast<int64_t>(b0) * stride0;
    if (++b0 == s0) b0 = 0;
    int b1 = b1_start;
    Real r = Real(0);
    Real dr1 = Real(0);
    auto accum_j = [&](Real w1, Real dw1) {
      Real const c = load_ro(row + static_cast<int64_t>(b1) * stride1);
      if (++b1 == s1) b1 = 0;
      r += w1 * c;
      if constexpr (Derivs) dr1 += dw1 * c;
    };
    accum_j(w1_0, dw1_0);
    accum_j(w1_1, dw1_1);
    accum_j(w1_2, dw1_2);
    accum_j(w1_3, dw1_3);
    Real w0_i, dw0_i;
    a0.weight_at(i, w0_i, dw0_i);
    val += w0_i * r;
    if constexpr (Derivs) {
      d0 += dw0_i * r;
      d1 += w0_i * dr1;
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
    int64_t size0,
    int64_t stride0,
    int64_t size1,
    int64_t stride1,
    int64_t size2,
    int64_t stride2,
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    CubicAxis<Real, Derivs> const& a2,
    Real& val,
    Real& d0,
    Real& d1,
    Real& d2) {
  int const s0 = static_cast<int>(size0);
  int const s1 = static_cast<int>(size1);
  int const s2 = static_cast<int>(size2);
  int b0 = a0.wrapped_start(size0);
  int const b1_start = a1.wrapped_start(size1);
  int const b2_start = a2.wrapped_start(size2);

  Real w2_0, w2_1, w2_2, w2_3;
  a2.weights(w2_0, w2_1, w2_2, w2_3);
  Real dw2_0 = Real(0), dw2_1 = Real(0), dw2_2 = Real(0), dw2_3 = Real(0);
  if constexpr (Derivs) a2.dweights(dw2_0, dw2_1, dw2_2, dw2_3);

  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
  d2 = Real(0);
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    Real const* plane = data + static_cast<int64_t>(b0) * stride0;
    if (++b0 == s0) b0 = 0;
    int b1 = b1_start;
    Real p = Real(0);
    Real dp1 = Real(0);
    Real dp2 = Real(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Real const* row = plane + static_cast<int64_t>(b1) * stride1;
      if (++b1 == s1) b1 = 0;
      int b2 = b2_start;
      Real r = Real(0);
      Real dr2 = Real(0);
      auto accum_k = [&](Real w2, Real dw2) {
        Real const c = load_ro(row + static_cast<int64_t>(b2) * stride2);
        if (++b2 == s2) b2 = 0;
        r += w2 * c;
        if constexpr (Derivs) dr2 += dw2 * c;
      };
      accum_k(w2_0, dw2_0);
      accum_k(w2_1, dw2_1);
      accum_k(w2_2, dw2_2);
      accum_k(w2_3, dw2_3);
      Real w1_j, dw1_j;
      a1.weight_at(j, w1_j, dw1_j);
      p += w1_j * r;
      if constexpr (Derivs) {
        dp1 += dw1_j * r;
        dp2 += w1_j * dr2;
      }
    }
    Real w0_i, dw0_i;
    a0.weight_at(i, w0_i, dw0_i);
    val += w0_i * p;
    if constexpr (Derivs) {
      d0 += dw0_i * p;
      d1 += w0_i * dp1;
      d2 += w0_i * dp2;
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
