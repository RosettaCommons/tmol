#pragma once

#include <tmol/score/backbone_torsion/potentials/params_types.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::score::backbone_torsion::potentials::detail {

using portable::Vec;

// Periodic grid coordinate decomposed into starting knot index and fractional
// offset in [0, 1). Keeping only (idx0, f) avoids holding 16-element weight
// arrays live across two-table spline evaluations in FP64 derivative kernels.
template <typename Real>
struct GridCoord {
  int idx0;
  Real f;

  static TMOL_HOST_DEVICE_FUNC GridCoord make(Real coord) {
    int const base = static_cast<int>(portable::math::floor(coord));
    return {base - 1, coord - Real(base)};
  }

  TMOL_HOST_DEVICE_FUNC int wrapped_start(int size) const {
    int i0 = idx0 % size;
    if (i0 < 0) i0 += size;
    return i0;
  }

  TMOL_HOST_DEVICE_FUNC void wrapped_indices(int size, int out[4]) const {
    int idx = wrapped_start(size);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      out[t] = idx;
      if (++idx == size) idx = 0;
    }
  }
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cubic_weights(Real f, Real w[4]) {
  Real const f2 = f * f;
  Real const f3 = f2 * f;
  Real const inv6 = Real(1) / Real(6);
  w[3] = inv6 * f3;
  w[0] = inv6 + Real(0.5) * f * (f - Real(1)) - w[3];
  w[2] = f + w[0] - Real(2) * w[3];
  w[1] = Real(1) - w[0] - w[2] - w[3];
}

// Separable periodic cubic B-spline evaluation in grid coordinates, matching
// ndspline_kernel<2, 3> while staying strictly in Real precision.
// Value-only uses precomputed 4-point weights (lowest FP64 op count);
// derivative mode uses Horner form per row with on-the-fly outer weights so
// only (f0, f1) remain live across multi-table evaluations.
template <bool Derivatives, bool ComputeValue = true, typename Real>
TMOL_HOST_DEVICE_FUNC Real eval_cubic_2d(
    Real const* __restrict__ table,
    int sz0,
    int sz1,
    int64_t stride0,
    int64_t stride1,
    int row_idx,
    int col0,
    Real f0,
    Real f1,
    Vec<Real, 2>& derivative) {
  int const col1 = (col0 + 1 == sz1) ? 0 : (col0 + 1);
  int const col2 = (col1 + 1 == sz1) ? 0 : (col1 + 1);
  int const col3 = (col2 + 1 == sz1) ? 0 : (col2 + 1);
  Real const* __restrict__ row =
      table + static_cast<int64_t>(row_idx) * stride0;
  if constexpr (!Derivatives) {
    Real w0[4], w1[4];
    cubic_weights(f0, w0);
    cubic_weights(f1, w1);
    Real val = Real(0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      Real const c0 = row[static_cast<int64_t>(col0) * stride1];
      Real const c1 = row[static_cast<int64_t>(col1) * stride1];
      Real const c2 = row[static_cast<int64_t>(col2) * stride1];
      Real const c3 = row[static_cast<int64_t>(col3) * stride1];
      Real const r = w1[0] * c0 + w1[1] * c1 + w1[2] * c2 + w1[3] * c3;
      val += w0[i] * r;
      if (++row_idx == sz0) {
        row_idx = 0;
        row = table;
      } else {
        row += stride0;
      }
    }
    return val;
  } else {
    Real val = Real(0);
    Real d0 = Real(0);
    Real d1 = Real(0);
    Real const f02 = f0 * f0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      Real const c0 = row[static_cast<int64_t>(col0) * stride1];
      Real const c1 = row[static_cast<int64_t>(col1) * stride1];
      Real const c2 = row[static_cast<int64_t>(col2) * stride1];
      Real const c3 = row[static_cast<int64_t>(col3) * stride1];
      Real const s02 = c0 + c2;
      Real const k0 = s02 + Real(4) * c1;
      Real const k1 = Real(3) * (c2 - c0);
      Real const k2 = Real(3) * (s02 - Real(2) * c1);
      Real const k3 = (c3 - c0) + Real(3) * (c1 - c2);
      Real const k3f = k3 * f1;
      Real const r = ((k3f + k2) * f1 + k1) * f1 + k0;
      Real const dr = (Real(3) * k3f + Real(2) * k2) * f1 + k1;
      Real w, dw;
      if (i == 0) {
        Real const u = Real(1) - f0;
        Real const u2 = u * u;
        w = u2 * u;
        dw = -Real(3) * u2;
      } else if (i == 1) {
        w = (Real(3) * f0 - Real(6)) * f02 + Real(4);
        dw = (Real(9) * f0 - Real(12)) * f0;
      } else if (i == 2) {
        w = ((-Real(3) * f0 + Real(3)) * f0 + Real(3)) * f0 + Real(1);
        dw = (-Real(9) * f0 + Real(6)) * f0 + Real(3);
      } else {
        w = f02 * f0;
        dw = Real(3) * f02;
      }
      if constexpr (ComputeValue) {
        val += w * r;
      }
      d0 += dw * r;
      d1 += w * dr;
      if (++row_idx == sz0) {
        row_idx = 0;
        row = table;
      } else {
        row += stride0;
      }
    }
    Real const inv36 = Real(1) / Real(36);
    derivative[0] = d0 * inv36;
    derivative[1] = d1 * inv36;
    return ComputeValue ? val * inv36 : Real(0);
  }
}

// Derivatives are with respect to grid coordinates.
template <
    bool Derivatives,
    bool ComputeValue,
    typename Int,
    typename Real,
    Device D>
TMOL_HOST_DEVICE_FUNC Real sample(
    TensorAccessor<Real, 2, D> table,
    Vec<Real, 2> position,
    Vec<Real, 2>& derivative) {
  auto const g0 = GridCoord<Real>::make(position[0]);
  auto const g1 = GridCoord<Real>::make(position[1]);
  int const sz0 = static_cast<int>(table.size(0));
  int const sz1 = static_cast<int>(table.size(1));
  int const row0 = g0.wrapped_start(sz0);
  int const col0 = g1.wrapped_start(sz1);
  return eval_cubic_2d<Derivatives, ComputeValue>(
      table.data(),
      sz0,
      sz1,
      table.stride(0),
      table.stride(1),
      row0,
      col0,
      g0.f,
      g1.f,
      derivative);
}

// Cis bonds and residues missing phi or psi use the nearest planar minimum.
template <bool Derivatives, bool ComputeValue, typename Real>
TMOL_HOST_DEVICE_FUNC Real simple_omega(Real angle, Real& derivative) {
  Real const pi = portable::math::pi<Real>();
  if (angle > Real(0.5) * pi)
    angle -= pi;
  else if (angle < -Real(0.5) * pi)
    angle += pi;
  Real const k = Real(32.8);
  if constexpr (Derivatives) {
    derivative = Real(2) * k * angle;
  }
  if constexpr (ComputeValue) {
    return k * angle * angle;
  } else {
    return Real(0);
  }
}

template <
    bool Derivatives,
    bool ComputeValue,
    typename Int,
    typename Real,
    Device D>
TMOL_HOST_DEVICE_FUNC Real trans_omega(
    Real angle,
    TensorAccessor<Real, 3, D> tables,
    Vec<Real, 2> position,
    Vec<Real, 2>& dgrid,
    Real& dangle) {
  using portable::math::log;
  Real const pi = portable::math::pi<Real>();
  Real const rad_to_deg = Real(180) / pi;
  auto const g0 = GridCoord<Real>::make(position[0]);
  auto const g1 = GridCoord<Real>::make(position[1]);
  int const sz0 = static_cast<int>(tables.size(1));
  int const sz1 = static_cast<int>(tables.size(2));
  int const row0 = g0.wrapped_start(sz0);
  int const col0 = g1.wrapped_start(sz1);
  Real mu = Real(0), sigma = Real(0);
  Vec<Real, 2> dmu{}, dsigma{};
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    Vec<Real, 2> d{};
    Real const v = eval_cubic_2d<Derivatives, true>(
        tables.data() + (k ? tables.stride(0) : int64_t(0)),
        sz0,
        sz1,
        tables.stride(1),
        tables.stride(2),
        row0,
        col0,
        g0.f,
        g1.f,
        d);
    if (k == 0) {
      mu = v;
      if constexpr (Derivatives) dmu = d;
    } else {
      sigma = v;
      if constexpr (Derivatives) dsigma = d;
    }
  }
  Real offset = angle * rad_to_deg - mu;
  if (offset < -Real(180)) offset += Real(360);
  Real const inv_sigma = Real(1) / sigma;
  Real const z = offset * inv_sigma;
  Real const z2 = z * z;
  if constexpr (Derivatives) {
    Real const dVdmu = -z * inv_sigma;
    dangle = -rad_to_deg * dVdmu;
    Real const dVdsigma = (Real(1) - z2) * inv_sigma;
    dgrid[0] = dVdmu * dmu[0] + dVdsigma * dsigma[0];
    dgrid[1] = dVdmu * dmu[1] + dVdsigma * dsigma[1];
  }
  if constexpr (ComputeValue) {
    Real const baseline = log(sigma * (Real(1) / Real(6)));
    return baseline + Real(0.5) * z2;
  } else {
    return Real(0);
  }
}

}  // namespace tmol::score::backbone_torsion::potentials::detail
