#pragma once

#if !TMOL_PORTABLE_METAL
#include <type_traits>
#endif

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/polynomial.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/tuple_operators.hh>

#include "params_types.hh"

#undef B0

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

using namespace tmol::score::common;

#define def auto TMOL_HOST_DEVICE_FUNC

using tmol::portable::Vec;

#define Real3 Vec<Real, 3>

// Enumerators rather than static constexpr members: Metal requires every
// program-scope variable to live in the `constant` address space, and a static
// data member is program scope. An enumerator is not a variable. See traits.hh
// for the same problem solved the same way.
struct AcceptorHybridization {
  enum { none = 0, sp2 = 1, sp3 = 2, ring = 3 };
};

#ifdef __CUDA_ARCH__
TMOL_DEVICE_FUNC void hbond_double_to_df(double x, float& hi, float& lo) {
  unsigned long long const u =
      static_cast<unsigned long long>(__double_as_longlong(x));
  unsigned int const sign = static_cast<unsigned int>(u >> 32) & 0x80000000u;
  int const exp = static_cast<int>((u >> 52) & 0x7FFu) - 1023;
  if (exp < -126) {
    hi = 0.0f;
    lo = 0.0f;
    return;
  }
  if (exp > 127) {
    unsigned int const mant = static_cast<unsigned int>((u >> 29) & 0x7FFFFFu);
    hi = __uint_as_float(sign | 0x7F800000u | mant);
    lo = 0.0f;
    return;
  }
  unsigned int const mant_hi = static_cast<unsigned int>((u >> 29) & 0x7FFFFFu);
  hi = __uint_as_float(
      sign | (static_cast<unsigned int>(exp + 127) << 23) | mant_hi);
  unsigned int const mant_lo = static_cast<unsigned int>(u & 0x1FFFFFFFu);
  if (mant_lo == 0u || exp < -74) {
    lo = 0.0f;
  } else {
    float const scale = __uint_as_float(
        sign | (static_cast<unsigned int>(exp - 52 + 127) << 23));
    lo = __fmul_rn(__uint2float_rn(mant_lo), scale);
  }
}

TMOL_DEVICE_FUNC float hbond_double_to_float(double x) {
  float hi, lo;
  hbond_double_to_df(x, hi, lo);
  return __fadd_rn(hi, lo);
}
#endif

template <typename Real, typename PolyReal>
TMOL_HOST_DEVICE_FUNC Real
hbond_bound_poly_V(Real x, TMOL_DEVICE_REF(HBondPoly<PolyReal> const) p) {
#ifdef __CUDA_ARCH__
  if constexpr (
      std::is_same_v<Real, float> && std::is_same_v<PolyReal, double>) {
    if (x < hbond_double_to_float(p.range[0]))
      return hbond_double_to_float(p.bound[0]);
    if (x > hbond_double_to_float(p.range[1]))
      return hbond_double_to_float(p.bound[1]);
    float v_hi, v_lo;
    hbond_double_to_df(p.coeffs[0], v_hi, v_lo);
#pragma unroll
    for (int i = 1; i < 11; ++i) {
      float c_hi, c_lo;
      hbond_double_to_df(p.coeffs[i], c_hi, c_lo);
      float const prod = __fmul_rn(v_hi, x);
      float const pe = __fmaf_rn(v_hi, x, -prod);
      float const s = __fadd_rn(prod, c_hi);
      float const bb = __fsub_rn(s, prod);
      float const se =
          __fadd_rn(__fsub_rn(prod, __fsub_rn(s, bb)), __fsub_rn(c_hi, bb));
      v_hi = s;
      v_lo = __fmaf_rn(v_lo, x, __fadd_rn(__fadd_rn(pe, se), c_lo));
    }
    return __fadd_rn(v_hi, v_lo);
  }
#endif
  return bound_poly<11, Real, PolyReal, PolyReal>::V(
      x, p.coeffs, p.range, p.bound);
}

template <typename Real, typename PolyReal>
TMOL_HOST_DEVICE_FUNC typename poly<11, Real, PolyReal, PolyReal>::V_dV_T
hbond_bound_poly_V_dV(Real x, TMOL_DEVICE_REF(HBondPoly<PolyReal> const) p) {
#ifdef __CUDA_ARCH__
  if constexpr (
      std::is_same_v<Real, float> && std::is_same_v<PolyReal, double>) {
    if (x < hbond_double_to_float(p.range[0]))
      return {hbond_double_to_float(p.bound[0]), 0.0f};
    if (x > hbond_double_to_float(p.range[1]))
      return {hbond_double_to_float(p.bound[1]), 0.0f};
    float v_hi, v_lo;
    hbond_double_to_df(p.coeffs[0], v_hi, v_lo);
    float d_hi = v_hi, d_lo = v_lo;
#pragma unroll 1
    for (int i = 1; i < 10; ++i) {
      float c_hi, c_lo;
      hbond_double_to_df(p.coeffs[i], c_hi, c_lo);
      {
        float const prod = __fmul_rn(v_hi, x);
        float const pe = __fmaf_rn(v_hi, x, -prod);
        float const s = __fadd_rn(prod, c_hi);
        float const bb = __fsub_rn(s, prod);
        float const se =
            __fadd_rn(__fsub_rn(prod, __fsub_rn(s, bb)), __fsub_rn(c_hi, bb));
        v_hi = s;
        v_lo = __fmaf_rn(v_lo, x, __fadd_rn(__fadd_rn(pe, se), c_lo));
      }
      {
        float const prod = __fmul_rn(d_hi, x);
        float const pe = __fmaf_rn(d_hi, x, -prod);
        float const s = __fadd_rn(prod, v_hi);
        float const bb = __fsub_rn(s, prod);
        float const se =
            __fadd_rn(__fsub_rn(prod, __fsub_rn(s, bb)), __fsub_rn(v_hi, bb));
        d_hi = s;
        d_lo = __fmaf_rn(d_lo, x, __fadd_rn(__fadd_rn(pe, se), v_lo));
      }
    }
    {
      float c_hi, c_lo;
      hbond_double_to_df(p.coeffs[10], c_hi, c_lo);
      float const prod = __fmul_rn(v_hi, x);
      float const pe = __fmaf_rn(v_hi, x, -prod);
      float const s = __fadd_rn(prod, c_hi);
      float const bb = __fsub_rn(s, prod);
      float const se =
          __fadd_rn(__fsub_rn(prod, __fsub_rn(s, bb)), __fsub_rn(c_hi, bb));
      v_hi = s;
      v_lo = __fmaf_rn(v_lo, x, __fadd_rn(__fadd_rn(pe, se), c_lo));
    }
    return {__fadd_rn(v_hi, v_lo), __fadd_rn(d_hi, d_lo)};
  }
#endif
  return bound_poly<11, Real, PolyReal, PolyReal>::V_dV(
      x, p.coeffs, p.range, p.bound);
}

template <typename Real, typename PolyReal>
def AH_dist_V_dV(
    Real3 A, Real3 H, TMOL_DEVICE_REF(HBondPoly<PolyReal> const) AHdist_poly)
    -> tuple<Real, Real3, Real3> {
  auto dist = distance<Real>::V_dV(A, H);
  auto poly = hbond_bound_poly_V_dV<Real, PolyReal>(dist.V, AHdist_poly);

  return {poly.V, poly.dV_dX * dist.dV_dA, poly.dV_dX * dist.dV_dB};
}

template <typename Real, typename PolyReal>
def AH_dist_V(
    Real3 A, Real3 H, TMOL_DEVICE_REF(HBondPoly<PolyReal> const) AHdist_poly)
    -> Real {
  Real dist = distance<Real>::V(A, H);
  return hbond_bound_poly_V<Real, PolyReal>(dist, AHdist_poly);
}

// An angle with a collapsed arm has no coordinate derivative. Keep the
// value-only convention and choose the zero derivative at that point.
template <typename Real>
def hbond_angle_V_dV(Real3 A, Real3 B, Real3 C) ->
    typename pt_interior_angle<Real>::V_dV_T {
  if ((A - B).squaredNorm() == 0 || (C - B).squaredNorm() == 0)
    return {pt_interior_angle<Real>::V(A, B, C), {}, {}, {}};
  return pt_interior_angle<Real>::V_dV(A, B, C);
}

template <typename Real, typename PolyReal>
def AHD_angle_V_dV(
    Real3 A,
    Real3 H,
    Real3 D,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosAHD_poly)
    -> tuple<Real, Real3, Real3, Real3> {
  // In non-cos space
  auto AHD = hbond_angle_V_dV(A, H, D);
  auto poly = hbond_bound_poly_V_dV<Real, PolyReal>(AHD.V, cosAHD_poly);

  return {
      poly.V,
      poly.dV_dX * AHD.dV_dA,
      poly.dV_dX * AHD.dV_dB,
      poly.dV_dX * AHD.dV_dC};
}

template <typename Real, typename PolyReal>
def AHD_angle_V(
    Real3 A,
    Real3 H,
    Real3 D,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosAHD_poly) -> Real {
  // In non-cos space
  Real AHD = pt_interior_angle<Real>::V(A, H, D);
  return hbond_bound_poly_V<Real, PolyReal>(AHD, cosAHD_poly);
}

template <typename Real, typename PolyReal>
def _BAH_angle_base_form_V_dV(
    Real3 B,
    Real3 A,
    Real3 H,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosBAH_poly)
    -> tuple<Real, Real3, Real3, Real3> {
  Real3 AH = H - A;
  Real3 BA = A - B;

  // With no direction the cosine is undefined. Use zero in both passes.
  bool const collapsed = AH.squaredNorm() == 0 || BA.squaredNorm() == 0;
  auto cosT = collapsed ? typename cos_interior_angle<Real>::V_dV_T{}
                        : cos_interior_angle<Real>::V_dV(AH, BA);
  auto poly = hbond_bound_poly_V_dV<Real, PolyReal>(cosT.V, cosBAH_poly);

  return {
      poly.V,
      poly.dV_dX * (-cosT.dV_dB),
      poly.dV_dX * (cosT.dV_dB - cosT.dV_dA),
      poly.dV_dX * cosT.dV_dA};
}

template <typename Real, typename PolyReal>
def _BAH_angle_base_form_V(
    Real3 B,
    Real3 A,
    Real3 H,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosBAH_poly) -> Real {
  Real3 AH = H - A;
  Real3 BA = A - B;

  Real cosT = AH.squaredNorm() == 0 || BA.squaredNorm() == 0
                  ? Real(0)
                  : cos_interior_angle<Real>::V(AH, BA);
  return hbond_bound_poly_V<Real, PolyReal>(cosT, cosBAH_poly);
}

template <typename Real, typename Int, typename PolyReal>
def BAH_angle_V_dV(
    Real3 B,
    Real3 B0,
    Real3 A,
    Real3 H,
    Int acceptor_hybridization,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosBAH_poly,
    Real hb_sp3_softmax_fade) -> tuple<Real, Real3, Real3, Real3, Real3> {
  using tmol::portable::math::exp;
  using tmol::portable::math::log;

  if (acceptor_hybridization == AcceptorHybridization::sp2) {
    Real PxH;
    Real3 dPxH_dB, dPxH_dA, dPxH_dH;
    tie(PxH, dPxH_dB, dPxH_dA, dPxH_dH) =
        _BAH_angle_base_form_V_dV(B, A, H, cosBAH_poly);

    return {PxH, dPxH_dB, Real3({0, 0, 0}), dPxH_dA, dPxH_dH};

  } else if (acceptor_hybridization == AcceptorHybridization::ring) {
    Real3 Bm = (B + B0) / 2;
    Real PxHm;
    Real3 dPxH_dBm, dPxH_dA, dPxH_dH;
    tie(PxHm, dPxH_dBm, dPxH_dA, dPxH_dH) =
        _BAH_angle_base_form_V_dV(Bm, A, H, cosBAH_poly);

    return {PxHm, dPxH_dBm / 2, dPxH_dBm / 2, dPxH_dA, dPxH_dH};

  } else if (acceptor_hybridization == AcceptorHybridization::sp3) {
    Real PxH;
    Real3 dPxH_dB, dPxH_dA, dPxH_dH;
    tie(PxH, dPxH_dB, dPxH_dA, dPxH_dH) =
        _BAH_angle_base_form_V_dV(B, A, H, cosBAH_poly);

    Real PxH0;
    Real3 dPxH0_dB0, dPxH0_dA, dPxH0_dH;
    tie(PxH0, dPxH0_dB0, dPxH0_dA, dPxH0_dH) =
        _BAH_angle_base_form_V_dV(B0, A, H, cosBAH_poly);

    Real const e0 = exp(PxH * hb_sp3_softmax_fade);
    Real const e1 = exp(PxH0 * hb_sp3_softmax_fade);
    Real const sum_e = e0 + e1;
    Real const inv_sum_e = Real(1) / sum_e;
    Real const PxHfade = log(sum_e) / hb_sp3_softmax_fade;
    Real const dPxHfade_dPxH = e0 * inv_sum_e;
    Real const dPxHfade_dPxH0 = e1 * inv_sum_e;

    return {
        PxHfade,
        dPxHfade_dPxH * dPxH_dB,
        dPxHfade_dPxH0 * dPxH0_dB0,
        (dPxHfade_dPxH * dPxH_dA) + (dPxHfade_dPxH0 * dPxH0_dA),
        (dPxHfade_dPxH * dPxH_dH) + (dPxHfade_dPxH0 * dPxH0_dH)};
  } else {
#if !defined(__CUDACC__) && !TMOL_PORTABLE_METAL
    throw std::runtime_error("Invalid acceptor_hybridization.");
#endif
  }
}

template <typename Real, typename Int, typename PolyReal>
def BAH_angle_V(
    Real3 B,
    Real3 B0,
    Real3 A,
    Real3 H,
    Int acceptor_hybridization,
    TMOL_DEVICE_REF(HBondPoly<PolyReal> const) cosBAH_poly,
    Real hb_sp3_softmax_fade) -> Real {
  using tmol::portable::math::exp;
  using tmol::portable::math::log;

  if (acceptor_hybridization == AcceptorHybridization::sp2) {
    return _BAH_angle_base_form_V(B, A, H, cosBAH_poly);

  } else if (acceptor_hybridization == AcceptorHybridization::ring) {
    Real3 Bm = (B + B0) / 2;
    return _BAH_angle_base_form_V(Bm, A, H, cosBAH_poly);

  } else if (acceptor_hybridization == AcceptorHybridization::sp3) {
    Real PxH = _BAH_angle_base_form_V(B, A, H, cosBAH_poly);

    Real PxH0 = _BAH_angle_base_form_V(B0, A, H, cosBAH_poly);

    return log(exp(PxH * hb_sp3_softmax_fade) + exp(PxH0 * hb_sp3_softmax_fade))
           / hb_sp3_softmax_fade;

  } else {
    // printf("bad acceptor hybridization %d", acceptor_hybridization);
#if !defined(__CUDACC__) && !TMOL_PORTABLE_METAL
    throw std::runtime_error("Invalid acceptor_hybridization.");
#endif
  }
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void hbond_sincos(Real x, Real& s, Real& c) {
#ifdef __CUDA_ARCH__
  // Cody-Waite range reduction + minimax polynomial on [-pi/4, pi/4].
  // Avoids libdevice's 40-byte FP64 Payne-Hanek stack array and FP32->FP64
  // slow-path promotion while achieving < 1 ULP accuracy.
  if constexpr (std::is_same_v<Real, float>) {
    constexpr float inv_pio2 = 0.63661977236758134f;
    constexpr float pio2_1 = 1.5707855224609375f;
    constexpr float pio2_2 = 1.0804334124259185e-5f;
    constexpr float pio2_3 = 1.2610157e-11f;
    float const qf = rintf(x * inv_pio2);
    int const q = __float2int_rn(qf);
    float r = fmaf(-qf, pio2_1, x);
    r = fmaf(-qf, pio2_2, r);
    r = fmaf(-qf, pio2_3, r);
    float const r2 = r * r;
    float const sr = fmaf(
        r * r2,
        fmaf(
            r2,
            fmaf(r2, -1.9515295891e-4f, 8.3321608736e-3f),
            -1.6666654611e-1f),
        r);
    float const cr = fmaf(
        r2 * r2,
        fmaf(
            r2,
            fmaf(r2, 2.443315711809948e-5f, -1.388731625493765e-3f),
            4.166664568298827e-2f),
        fmaf(-0.5f, r2, 1.0f));
    bool const swap = (q & 1) != 0;
    float s_out = swap ? cr : sr;
    float c_out = swap ? -sr : cr;
    if (q & 2) {
      s_out = -s_out;
      c_out = -c_out;
    }
    s = s_out;
    c = c_out;
    return;
  } else {
    constexpr double inv_pio2 = 0.63661977236758134308;
    constexpr double pio2_1 = 1.57079632673412561417e+00;
    constexpr double pio2_2 = 6.07710050650619224932e-11;
    constexpr double pio2_3 = 2.02226624879595063154e-21;
    double const qf = rint(x * inv_pio2);
    int const q = static_cast<int>(qf);
    double r = fma(-qf, pio2_1, x);
    r = fma(-qf, pio2_2, r);
    r = fma(-qf, pio2_3, r);
    double const r2 = r * r;
    double const sr =
        fma(r * r2,
            fma(r2,
                fma(r2,
                    fma(r2,
                        fma(r2,
                            fma(r2,
                                1.58969099521155010221e-10,
                                -2.50507602534068634195e-08),
                            2.75573137070700676789e-06),
                        -1.98412698298579493134e-04),
                    8.33333333332248946124e-03),
                -1.66666666666666324348e-01),
            r);
    double const cr =
        fma(r2 * r2,
            fma(r2,
                fma(r2,
                    fma(r2,
                        fma(r2,
                            fma(r2,
                                -1.13596475577881948265e-11,
                                2.08757232129817482790e-09),
                            -2.75573143513906633035e-07),
                        2.48015872894767294178e-05),
                    -1.38888888888741095749e-03),
                4.16666666666666019037e-02),
            fma(-0.5, r2, 1.0));
    bool const swap = (q & 1) != 0;
    double s_out = swap ? cr : sr;
    double c_out = swap ? -sr : cr;
    if (q & 2) {
      s_out = -s_out;
      c_out = -c_out;
    }
    s = s_out;
    c = c_out;
    return;
  }
#else
  s = tmol::portable::math::sin(x);
  c = tmol::portable::math::cos(x);
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real hbond_cos(Real x) {
#ifdef __CUDA_ARCH__
  Real s, c;
  hbond_sincos(x, s, c);
  return c;
#else
  return tmol::portable::math::cos(x);
#endif
}

template <typename Real>
def sp2chi_energy_V_dV(Real ang, Real chi, Real d, Real m, Real l)
    -> tuple<Real, Real, Real> {
  const Real pi = tmol::portable::math::pi<Real>();
  const Real two_thirds = Real(2) / Real(3);

  Real s2chi, c2chi;
  hbond_sincos(Real(2) * chi, s2chi, c2chi);
  Real const H = Real(0.5) * (c2chi + Real(1));

  if (ang > pi * two_thirds) {
    Real s3a, c3a;
    hbond_sincos(Real(3) * ang, s3a, c3a);
    Real const F = d * Real(0.5) * (Real(1) - c3a) - Real(0.5);
    Real const G = d - Real(0.5);
    Real const E = H * F + (Real(1) - H) * G;

    Real const dE_dang = Real(1.5) * d * s3a * H;
    Real const dE_dchi = Real(0.5) * d * (c3a + Real(1)) * s2chi;

    return {E, dE_dang, dE_dchi};
  } else if (ang >= pi * (two_thirds - l)) {
    Real const inv_l = Real(1) / l;
    Real su, cu;
    hbond_sincos((ang - pi * two_thirds) * inv_l, su, cu);
    Real const outer_rise = -cu;

    Real const F = m * Real(0.5) * (outer_rise + Real(1)) - Real(0.5);
    Real const G = (m - d) * Real(0.5) * (outer_rise + Real(1)) + d - Real(0.5);

    Real const E = H * F + (Real(1) - H) * G;

    Real const dE_dang = Real(0.5) * (-d * (Real(1) - H) + m) * su * inv_l;
    Real const dE_dchi = Real(0.5) * d * (cu + Real(1)) * s2chi;

    return {E, dE_dang, dE_dchi};
  } else {
    return {m - Real(0.5), Real(0), Real(0)};
  }
}

template <typename Real>
def sp2chi_energy_V(Real ang, Real chi, Real d, Real m, Real l) -> Real {
  const Real pi = tmol::portable::math::pi<Real>();
  const Real two_thirds = Real(2) / Real(3);

  Real const H = Real(0.5) * (hbond_cos(Real(2) * chi) + Real(1));

  if (ang > pi * two_thirds) {
    Real const F =
        d * Real(0.5) * (Real(1) - hbond_cos(Real(3) * ang)) - Real(0.5);
    Real const G = d - Real(0.5);
    return H * F + (Real(1) - H) * G;
  } else if (ang >= pi * (two_thirds - l)) {
    Real const outer_rise = -hbond_cos((ang - pi * two_thirds) / l);

    Real const F = m * Real(0.5) * (outer_rise + Real(1)) - Real(0.5);
    Real const G = (m - d) * Real(0.5) * (outer_rise + Real(1)) + d - Real(0.5);

    return H * F + (Real(1) - H) * G;

  } else {
    return m - Real(0.5);
  }
}

template <typename Real, typename Int>
def B0BAH_chi_V_dV(
    Real3 B0,
    Real3 B,
    Real3 A,
    Real3 H,
    Int acceptor_hybridization,
    Real hb_sp2_BAH180_rise,
    Real hb_sp2_range_span,
    Real hb_sp2_outer_width) -> tuple<Real, Real3, Real3, Real3, Real3> {
  if (acceptor_hybridization == AcceptorHybridization::sp2) {
    // SP-2 Chi Angle
    Real BAH;
    Real3 dBAH_dB, dBAH_dA, dBAH_dH;
    tie(BAH, dBAH_dB, dBAH_dA, dBAH_dH) = hbond_angle_V_dV(B, A, H).astuple();

    Real B0BAH;
    Real3 dB0BAH_dB0, dB0BAH_dB, dB0BAH_dA, dB0BAH_dH;
    auto const axis = B - A;
    if ((B0 - B).cross(axis).squaredNorm() == 0
        || (H - A).cross(axis).squaredNorm() == 0) {
      // A collapsed plane has a value convention but no torsion gradient.
      B0BAH = dihedral_angle<Real>::V(B0, B, A, H);
      dB0BAH_dB0 = dB0BAH_dB = dB0BAH_dA = dB0BAH_dH = Real3{};
    } else {
      tie(B0BAH, dB0BAH_dB0, dB0BAH_dB, dB0BAH_dA, dB0BAH_dH) =
          dihedral_angle<Real>::V_dV(B0, B, A, H).astuple();
    }

    Real E, dE_dBAH, dE_dB0BAH;
    tie(E, dE_dBAH, dE_dB0BAH) = sp2chi_energy_V_dV(
        BAH, B0BAH, hb_sp2_BAH180_rise, hb_sp2_range_span, hb_sp2_outer_width);

    return {
        E,
        dE_dB0BAH * dB0BAH_dB0,
        dE_dB0BAH * dB0BAH_dB + dE_dBAH * dBAH_dB,
        dE_dB0BAH * dB0BAH_dA + dE_dBAH * dBAH_dA,
        dE_dB0BAH * dB0BAH_dH + dE_dBAH * dBAH_dH,
    };
  } else {
    return {
        0,
        Real3({0, 0, 0}),
        Real3({0, 0, 0}),
        Real3({0, 0, 0}),
        Real3({0, 0, 0})};
  }
}

template <typename Real, typename Int>
def B0BAH_chi_V(
    Real3 B0,
    Real3 B,
    Real3 A,
    Real3 H,
    Int acceptor_hybridization,
    Real hb_sp2_BAH180_rise,
    Real hb_sp2_range_span,
    Real hb_sp2_outer_width) -> Real {
  if (acceptor_hybridization == AcceptorHybridization::sp2) {
    // SP-2 Chi Angle
    Real BAH = pt_interior_angle<Real>::V(B, A, H);

    Real B0BAH = dihedral_angle<Real>::V(B0, B, A, H);

    return sp2chi_energy_V(
        BAH, B0BAH, hb_sp2_BAH180_rise, hb_sp2_range_span, hb_sp2_outer_width);

  } else {
    return 0;
  }
}

template <typename Real>
struct hbond_score_V_dV_t {
  Real V;

  Real3 dV_dD;
  Real3 dV_dH;

  Real3 dV_dA;
  Real3 dV_dB;
  Real3 dV_dB0;
};

template <typename Real, typename Int>
struct hbond_score {
  // PolyReal is deduced: float64 on the host and CUDA, a hi/lo float32 pair on
  // Metal. The two tables come by device reference and are read in place, all
  // the way down into the Horner loop in common/polynomial.hh -- they are
  // elements of a parameter view, so copying one to thread space would move
  // 360 bytes of coefficients through registers to no purpose.
  template <typename PolyReal>
  static def V_dV(
      // coordinates
      Real3 D,
      Real3 H,
      Real3 A,
      Real3 B,
      Real3 B0,

      TMOL_DEVICE_REF(HBondPairParams<Real> const) pair_params,
      TMOL_DEVICE_REF(HBondPolynomials<PolyReal> const) polynomials,
      HBondGlobalParams<Real> global_params) -> hbond_score_V_dV_t<Real> {
    Real E = Real(0);
    Real3 dE_dD = {0, 0, 0};
    Real3 dE_dH = {0, 0, 0};
    Real3 dE_dA = {0, 0, 0};
    Real3 dE_dB = {0, 0, 0};
    Real3 dE_dB0 = {0, 0, 0};

    // A-H Distance Component
    auto const E_AHdist = AH_dist_V_dV(A, H, polynomials.AHdist_poly);
    iadd(tie(E, dE_dA, dE_dH), E_AHdist);

    // AHD Angle Component
    auto const E_AHDang = AHD_angle_V_dV(A, H, D, polynomials.cosAHD_poly);
    iadd(tie(E, dE_dA, dE_dH, dE_dD), E_AHDang);

    // BAH Angle Component
    auto const E_BAHang = BAH_angle_V_dV(
        B,
        B0,
        A,
        H,
        int(pair_params.acceptor_hybridization),
        polynomials.cosBAH_poly,
        global_params.hb_sp3_softmax_fade);
    iadd(tie(E, dE_dB, dE_dB0, dE_dA, dE_dH), E_BAHang);

    // B0BAH Chi Component
    auto const E_B0BAHchi = B0BAH_chi_V_dV(
        B0,
        B,
        A,
        H,
        int(pair_params.acceptor_hybridization),
        global_params.hb_sp2_BAH180_rise,
        global_params.hb_sp2_range_span,
        global_params.hb_sp2_outer_width);
    iadd(tie(E, dE_dB0, dE_dB, dE_dA, dE_dH), E_B0BAHchi);

    // Donor/Acceptor Weighting
    float const ad_weight =
        pair_params.acceptor_weight * pair_params.donor_weight;

    E *= ad_weight;
    dE_dD *= ad_weight;
    dE_dH *= ad_weight;
    dE_dA *= ad_weight;
    dE_dB *= ad_weight;
    dE_dB0 *= ad_weight;

    // Truncate and Fade [-0.1,0.1] to [-0.1,0.0]
    if (E > Real(0.1)) {
      E = Real(0);
      dE_dD = {0, 0, 0};
      dE_dH = {0, 0, 0};
      dE_dA = {0, 0, 0};
      dE_dB = {0, 0, 0};
      dE_dB0 = {0, 0, 0};

    } else if (E > Real(-0.1)) {
      Real const E0 = E;
      Real const fade = Real(-5) * E0 + Real(0.5);
      E = (Real(-0.025) + Real(0.5) * E - Real(2.5) * E * E);
      dE_dD *= fade;
      dE_dH *= fade;
      dE_dA *= fade;
      dE_dB *= fade;
      dE_dB0 *= fade;
    }

    return {E, dE_dD, dE_dH, dE_dA, dE_dB, dE_dB0};
  }

  template <typename PolyReal>
  static def V(
      // coordinates
      Real3 D,
      Real3 H,
      Real3 A,
      Real3 B,
      Real3 B0,

      TMOL_DEVICE_REF(HBondPairParams<Real> const) pair_params,
      TMOL_DEVICE_REF(HBondPolynomials<PolyReal> const) polynomials,
      HBondGlobalParams<Real> global_params) -> Real {
    Real E = Real(0);

    // A-H Distance Component
    E += AH_dist_V(A, H, polynomials.AHdist_poly);

    // AHD Angle Component
    E += AHD_angle_V(A, H, D, polynomials.cosAHD_poly);

    // BAH Angle Component
    E += BAH_angle_V(
        B,
        B0,
        A,
        H,
        int(pair_params.acceptor_hybridization),
        polynomials.cosBAH_poly,
        global_params.hb_sp3_softmax_fade);

    // B0BAH Chi Component
    E += B0BAH_chi_V(
        B0,
        B,
        A,
        H,
        int(pair_params.acceptor_hybridization),
        global_params.hb_sp2_BAH180_rise,
        global_params.hb_sp2_range_span,
        global_params.hb_sp2_outer_width);

    // Donor/Acceptor Weighting
    float const ad_weight =
        pair_params.acceptor_weight * pair_params.donor_weight;

    E *= ad_weight;

    // Truncate and Fade [-0.1,0.1] to [-0.1,0.0]
    if (E > Real(0.1)) {
      E = Real(0);

    } else if (E > Real(-0.1)) {
      E = (Real(-0.025) + Real(0.5) * E - Real(2.5) * E * E);
    }

    return E;
  }

  // Lazy-load energy evaluation: keeps only H, A and at most one auxiliary
  // coordinate vector (D or B/B0) live at a time.
  template <typename PolyReal, typename LoadD, typename LoadB, typename LoadB0>
  static def V_lazy(
      LoadD&& load_D,
      Real3 H,
      Real3 A,
      LoadB&& load_B,
      LoadB0&& load_B0,
      TMOL_DEVICE_REF(HBondPairParams<Real> const) pair_params,
      TMOL_DEVICE_REF(HBondPolynomials<PolyReal> const) polynomials,
      HBondGlobalParams<Real> global_params) -> Real {
    Real E = AH_dist_V(A, H, polynomials.AHdist_poly);
    E += AHD_angle_V(A, H, load_D(), polynomials.cosAHD_poly);
    int const hyb = int(pair_params.acceptor_hybridization);
    Real3 const B = load_B();
    if (hyb == AcceptorHybridization::sp2) {
      E += _BAH_angle_base_form_V(B, A, H, polynomials.cosBAH_poly);
      Real const BAH = pt_interior_angle<Real>::V(B, A, H);
      Real const B0BAH = dihedral_angle<Real>::V(load_B0(), B, A, H);
      E += sp2chi_energy_V(
          BAH,
          B0BAH,
          global_params.hb_sp2_BAH180_rise,
          global_params.hb_sp2_range_span,
          global_params.hb_sp2_outer_width);
    } else if (hyb == AcceptorHybridization::ring) {
      Real3 const Bm = (B + load_B0()) * Real(0.5);
      E += _BAH_angle_base_form_V(Bm, A, H, polynomials.cosBAH_poly);
    } else if (hyb == AcceptorHybridization::sp3) {
      using tmol::portable::math::exp;
      using tmol::portable::math::log;
      Real const fade = global_params.hb_sp3_softmax_fade;
      Real const PxH = _BAH_angle_base_form_V(B, A, H, polynomials.cosBAH_poly);
      Real const PxH0 =
          _BAH_angle_base_form_V(load_B0(), A, H, polynomials.cosBAH_poly);
      E += log(exp(PxH * fade) + exp(PxH0 * fade)) / fade;
    } else {
#if !defined(__CUDACC__) && !TMOL_PORTABLE_METAL
      throw std::runtime_error("Invalid acceptor_hybridization.");
#endif
    }
    float const ad_weight =
        pair_params.acceptor_weight * pair_params.donor_weight;
    E *= ad_weight;
    if (E > Real(0.1)) {
      return Real(0);
    } else if (E > Real(-0.1)) {
      return Real(-0.025) + Real(0.5) * E - Real(2.5) * E * E;
    }
    return E;
  }

  // Two-phase energy + staged gradient emission: evaluates scalar E first to
  // skip all gradient work when E > 0.1, then scatters D, B, B0 as each
  // component completes so only dA and dH remain live across components.
  template <
      typename PolyReal,
      typename LoadD,
      typename LoadB,
      typename LoadB0,
      typename Emit>
  static def V_dV_emit(
      LoadD&& load_D,
      Real3 H,
      Real3 A,
      LoadB&& load_B,
      LoadB0&& load_B0,
      TMOL_DEVICE_REF(HBondPairParams<Real> const) pair_params,
      TMOL_DEVICE_REF(HBondPolynomials<PolyReal> const) polynomials,
      HBondGlobalParams<Real> global_params,
      Emit&& emit) -> Real {
    int const hyb = int(pair_params.acceptor_hybridization);
    Real E = AH_dist_V(A, H, polynomials.AHdist_poly);
    E += AHD_angle_V(A, H, load_D(), polynomials.cosAHD_poly);
    {
      Real3 const B = load_B();
      if (hyb == AcceptorHybridization::sp2) {
        E += _BAH_angle_base_form_V(B, A, H, polynomials.cosBAH_poly);
        Real const BAH = pt_interior_angle<Real>::V(B, A, H);
        Real const B0BAH = dihedral_angle<Real>::V(load_B0(), B, A, H);
        E += sp2chi_energy_V(
            BAH,
            B0BAH,
            global_params.hb_sp2_BAH180_rise,
            global_params.hb_sp2_range_span,
            global_params.hb_sp2_outer_width);
      } else if (hyb == AcceptorHybridization::ring) {
        Real3 const Bm = (B + load_B0()) * Real(0.5);
        E += _BAH_angle_base_form_V(Bm, A, H, polynomials.cosBAH_poly);
      } else if (hyb == AcceptorHybridization::sp3) {
        using tmol::portable::math::exp;
        using tmol::portable::math::log;
        Real const fade = global_params.hb_sp3_softmax_fade;
        Real const PxH =
            _BAH_angle_base_form_V(B, A, H, polynomials.cosBAH_poly);
        Real const PxH0 =
            _BAH_angle_base_form_V(load_B0(), A, H, polynomials.cosBAH_poly);
        E += log(exp(PxH * fade) + exp(PxH0 * fade)) / fade;
      } else {
#if !defined(__CUDACC__) && !TMOL_PORTABLE_METAL
        throw std::runtime_error("Invalid acceptor_hybridization.");
#endif
      }
    }

    float const ad_weight =
        pair_params.acceptor_weight * pair_params.donor_weight;
    E *= ad_weight;
    if (E > Real(0.1)) return Real(0);

    Real fade_deriv = Real(1);
    Real E_out = E;
    if (E > Real(-0.1)) {
      fade_deriv = Real(-5) * E + Real(0.5);
      E_out = Real(-0.025) + Real(0.5) * E - Real(2.5) * E * E;
    }
    Real const grad_scale = Real(ad_weight) * fade_deriv;

    // Component 1: AH distance
    Real3 dE_dA, dE_dH;
    {
      auto const ah = AH_dist_V_dV(A, H, polynomials.AHdist_poly);
      dE_dA = get<1>(ah);
      dE_dH = get<2>(ah);
    }

    // Component 2: AHD angle (scatter D immediately)
    {
      auto const ahd = AHD_angle_V_dV(A, H, load_D(), polynomials.cosAHD_poly);
      dE_dA += get<1>(ahd);
      dE_dH += get<2>(ahd);
      emit(0, get<3>(ahd) * grad_scale);
    }

    // Components 3 & 4: BAH angle and B0BAH chi (scatter B and B0)
    if (hyb == AcceptorHybridization::sp2) {
      Real3 const B = load_B();
      Real3 dE_dB;
      {
        auto const bah =
            _BAH_angle_base_form_V_dV(B, A, H, polynomials.cosBAH_poly);
        dE_dB = get<1>(bah);
        dE_dA += get<2>(bah);
        dE_dH += get<3>(bah);
      }
      Real3 const B0 = load_B0();
      Real const BAH = pt_interior_angle<Real>::V(B, A, H);
      Real const B0BAH = dihedral_angle<Real>::V(B0, B, A, H);
      Real dE_dBAH, dE_dB0BAH;
      {
        auto const sp2 = sp2chi_energy_V_dV(
            BAH,
            B0BAH,
            global_params.hb_sp2_BAH180_rise,
            global_params.hb_sp2_range_span,
            global_params.hb_sp2_outer_width);
        dE_dBAH = get<1>(sp2);
        dE_dB0BAH = get<2>(sp2);
      }
      if (dE_dBAH != Real(0)) {
        auto const ang = hbond_angle_V_dV(B, A, H);
        dE_dB += dE_dBAH * ang.dV_dA;
        dE_dA += dE_dBAH * ang.dV_dB;
        dE_dH += dE_dBAH * ang.dV_dC;
      }
      if (dE_dB0BAH != Real(0)) {
        auto const axis = B - A;
        if ((B0 - B).cross(axis).squaredNorm() != Real(0)
            && (H - A).cross(axis).squaredNorm() != Real(0)) {
          auto const tor = dihedral_angle<Real>::V_dV(B0, B, A, H);
          emit(4, (dE_dB0BAH * grad_scale) * tor.dV_dI);
          dE_dB += dE_dB0BAH * tor.dV_dJ;
          dE_dA += dE_dB0BAH * tor.dV_dK;
          dE_dH += dE_dB0BAH * tor.dV_dL;
        }
      }
      emit(3, dE_dB * grad_scale);
    } else if (hyb == AcceptorHybridization::ring) {
      Real3 const Bm = (load_B() + load_B0()) * Real(0.5);
      auto const bah =
          _BAH_angle_base_form_V_dV(Bm, A, H, polynomials.cosBAH_poly);
      Real3 const dBm = get<1>(bah) * (Real(0.5) * grad_scale);
      emit(3, dBm);
      emit(4, dBm);
      dE_dA += get<2>(bah);
      dE_dH += get<3>(bah);
    } else if (hyb == AcceptorHybridization::sp3) {
      using tmol::portable::math::exp;
      Real const fade = global_params.hb_sp3_softmax_fade;
      Real3 const B = load_B();
      Real const PxH = _BAH_angle_base_form_V(B, A, H, polynomials.cosBAH_poly);
      Real3 const B0 = load_B0();
      Real const PxH0 =
          _BAH_angle_base_form_V(B0, A, H, polynomials.cosBAH_poly);
      Real const e0 = exp(PxH * fade);
      Real const e1 = exp(PxH0 * fade);
      Real const inv_sum = Real(1) / (e0 + e1);
      Real const w0 = e0 * inv_sum;
      Real const w1 = e1 * inv_sum;
      {
        auto const bah =
            _BAH_angle_base_form_V_dV(B, A, H, polynomials.cosBAH_poly);
        emit(3, (w0 * grad_scale) * get<1>(bah));
        dE_dA += w0 * get<2>(bah);
        dE_dH += w0 * get<3>(bah);
      }
      {
        auto const bah0 =
            _BAH_angle_base_form_V_dV(B0, A, H, polynomials.cosBAH_poly);
        emit(4, (w1 * grad_scale) * get<1>(bah0));
        dE_dA += w1 * get<2>(bah0);
        dE_dH += w1 * get<3>(bah0);
      }
    }

    emit(2, dE_dA * grad_scale);
    emit(1, dE_dH * grad_scale);
    return E_out;
  }
};

#undef Real3
#undef def
}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
