#pragma once

#include <type_traits>

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>

namespace tmol::score::cartbonded::potentials {

using namespace tmol::score::common;

#define def auto TMOL_HOST_DEVICE_FUNC

using tmol::portable::Vec;
#define Real3 Vec<Real, 3>

template <typename Real>
static def square(Real v) -> Real {
  return v * v;
}

template <typename Real>
def cblength_V(Real3 atm1, Real3 atm2, Real K, Real x0) -> Real {
  Real dist = distance<Real>::V(atm1, atm2);
  return Real(0.5) * K * square(dist - x0);
}

template <typename Real>
def cblength_V_dV(Real3 atm1, Real3 atm2, Real K, Real x0)
    -> tuple<Real, Vec<Real3, 2>> {
  auto dist = distance<Real>::V_dV(atm1, atm2);
  Real E = Real(0.5) * K * square(dist.V - x0);
  Real dE = K * (dist.V - x0);

  Vec<Real3, 2> dEout;
  dEout[0] = dE * dist.dV_dA;
  dEout[1] = dE * dist.dV_dB;
  return {E, dEout};
}

template <typename Real>
def cbangle_V_dV(Real3 atm1, Real3 atm2, Real3 atm3, Real K, Real x0)
    -> tuple<Real, Vec<Real3, 3>> {
  auto angle = pt_interior_angle<Real>::V_dV(atm1, atm2, atm3);
  Real E = Real(0.5) * K * square(angle.V - x0);
  Real dE = K * (angle.V - x0);

  Vec<Real3, 3> dEout;
  dEout[0] = dE * angle.dV_dA;
  dEout[1] = dE * angle.dV_dB;
  dEout[2] = dE * angle.dV_dC;
  return {E, dEout};
}

template <typename Real, typename EmitAtom>
TMOL_HOST_DEVICE_FUNC Real cblength_eval_emit(
    Real3 atm1, Real3 atm2, Real K, Real x0, EmitAtom&& emit_atom) {
  auto const d = atm1 - atm2;
  Real const dist = d.norm();
  Real const diff = dist - x0;
  Real const E = Real(0.5) * K * diff * diff;
  if (dist > Real(0)) {
    auto const g = (K * diff / dist) * d;
    emit_atom(0, g);
    emit_atom(1, -g);
  }
  return E;
}

template <typename Real, typename EmitAtom>
TMOL_HOST_DEVICE_FUNC Real cbangle_eval_emit(
    Real3 atm1, Real3 atm2, Real3 atm3, Real K, Real x0, EmitAtom&& emit_atom) {
  auto const angle = pt_interior_angle<Real>::V_dV(atm1, atm2, atm3);
  Real const diff = angle.V - x0;
  Real const dE = K * diff;
  emit_atom(0, dE * angle.dV_dA);
  emit_atom(1, dE * angle.dV_dB);
  emit_atom(2, dE * angle.dV_dC);
  return Real(0.5) * K * diff * diff;
}

template <typename Real>
def cbangle_V(Real3 atm1, Real3 atm2, Real3 atm3, Real K, Real x0) -> Real {
  Real angle = pt_interior_angle<Real>::V(atm1, atm2, atm3);
  return Real(0.5) * K * square(angle - x0);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cartbonded_sincos(Real x, Real& s, Real& c) {
#ifdef __CUDA_ARCH__
  // Cody-Waite range reduction + minimax polynomial on [-pi/4, pi/4].
  // Avoids libdevice's 40-byte FP64 Payne-Hanek stack array and FP32->FP64
  // slow-path promotion while achieving < 1 ULP accuracy.
  if constexpr (std::is_same_v<Real, float>) {
    if (fabsf(x) > 16384.0f) {
      constexpr float inv_2pi = 0.15915494309189534f;
      constexpr float two_pi = 6.2831853071795865f;
      x -= floorf(x * inv_2pi) * two_pi;
    }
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
    if (fabs(x) > 1e6) {
      constexpr double inv_2pi = 0.15915494309189533577;
      constexpr double two_pi = 6.28318530717958647693;
      x -= floor(x * inv_2pi) * two_pi;
    }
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
TMOL_HOST_DEVICE_FUNC Real cartbonded_cos(Real x) {
#ifdef __CUDA_ARCH__
  // Predicated single-Horner cosine on [-pi/4, pi/4]: selects sin vs cos
  // minimax coefficients by quadrant parity so only one polynomial evaluates.
  if constexpr (std::is_same_v<Real, float>) {
    if (fabsf(x) > 16384.0f) {
      constexpr float inv_2pi = 0.15915494309189534f;
      constexpr float two_pi = 6.2831853071795865f;
      x -= floorf(x * inv_2pi) * two_pi;
    }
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
    bool const odd = (q & 1) != 0;
    float const p3 = odd ? -1.9515295891e-4f : 2.443315711809948e-5f;
    float const p2 = odd ? 8.3321608736e-3f : -1.388731625493765e-3f;
    float const p1 = odd ? -1.6666654611e-1f : 4.166664568298827e-2f;
    float const tail = fmaf(r2, fmaf(r2, p3, p2), p1);
    float out = odd ? fmaf(r * r2, tail, r)
                    : fmaf(r2 * r2, tail, fmaf(-0.5f, r2, 1.0f));
    if (((q + 1) & 2) != 0) out = -out;
    return out;
  } else {
    if (fabs(x) > 1e6) {
      constexpr double inv_2pi = 0.15915494309189533577;
      constexpr double two_pi = 6.28318530717958647693;
      x -= floor(x * inv_2pi) * two_pi;
    }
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
    bool const odd = (q & 1) != 0;
    double const p6 =
        odd ? 1.58969099521155010221e-10 : -1.13596475577881948265e-11;
    double const p5 =
        odd ? -2.50507602534068634195e-08 : 2.08757232129817482790e-09;
    double const p4 =
        odd ? 2.75573137070700676789e-06 : -2.75573143513906633035e-07;
    double const p3 =
        odd ? -1.98412698298579493134e-04 : 2.48015872894767294178e-05;
    double const p2 =
        odd ? 8.33333333332248946124e-03 : -1.38888888888741095749e-03;
    double const p1 =
        odd ? -1.66666666666666324348e-01 : 4.16666666666666019037e-02;
    double const tail =
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, p6, p5), p4), p3), p2), p1);
    double out =
        odd ? fma(r * r2, tail, r) : fma(r2 * r2, tail, fma(-0.5, r2, 1.0));
    if (((q + 1) & 2) != 0) out = -out;
    return out;
  }
#else
  return tmol::portable::math::cos(x);
#endif
}

// Compute plane smoothstep value only (avoiding derivative vectors on the
// hot non-tapering path and across trig calls).
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real
plane_weight_value(Real3 const& u, Real3 const& v, Real3 const& n, bool& tap) {
  constexpr Real width = Real(0.05);
  Real const area2 = n.squaredNorm();
  if (area2 == Real(0)) {
    tap = false;
    return Real(0);
  }
  Real const scale = width * width * (u.squaredNorm() + v.squaredNorm());
  if (area2 >= scale || tmol::portable::math::isnan(area2)) {
    tap = false;
    return Real(1);
  }
  Real const q = area2 / scale;
  tap = true;
  return q * q * (Real(3) - Real(2) * q);
}

// Torsions use three cosine terms, K * (cos(n*x - phi) + 1).
// Evaluates trig before computing Cartesian torsion Jacobians so neither
// dangle nor dweight stay live across sin/cos calls.
template <typename Real, typename EmitAtom>
TMOL_HOST_DEVICE_FUNC Real cbtorsion_eval_emit(
    Real3 atm1,
    Real3 atm2,
    Real3 atm3,
    Real3 atm4,
    Real K1,
    Real K2,
    Real K3,
    Real phi1,
    Real phi2,
    Real phi3,
    bool compute_derivs,
    EmitAtom&& emit_atom) {
  bool tapering = false;
  Real weight = Real(0);
  Real theta = Real(0);
  {
    auto const F = atm1 - atm2;
    auto const G = atm2 - atm3;
    auto const H = atm4 - atm3;
    auto const A = F.cross(G);
    auto const B = H.cross(G);
    bool tap_a = false, tap_b = false;
    Real const wa = plane_weight_value(F, G, A, tap_a);
    Real const wb = plane_weight_value(H, G, B, tap_b);
    tapering = tap_a || tap_b;
    weight = wa * wb;
    if (weight == Real(0)) return Real(0);
    theta = dihedral_angle<Real>::from_normals(A, B, G);
  }

  Real E = Real(0), dE = Real(0);
  if (compute_derivs) {
    Real s, c;
    cartbonded_sincos(theta - phi1, s, c);
    E += K1 * (c + Real(1));
    dE -= K1 * s;
    cartbonded_sincos(Real(2) * theta - phi2, s, c);
    E += K2 * (c + Real(1));
    dE -= Real(2) * K2 * s;
    cartbonded_sincos(Real(3) * theta - phi3, s, c);
    E += K3 * (c + Real(1));
    dE -= Real(3) * K3 * s;
  } else {
    E = K1 * (cartbonded_cos(theta - phi1) + Real(1))
        + K2 * (cartbonded_cos(Real(2) * theta - phi2) + Real(1))
        + K3 * (cartbonded_cos(Real(3) * theta - phi3) + Real(1));
    return weight * E;
  }

  // Reconstruct Blondel/Karplus derivatives one atom at a time after trig so
  // all four 3-vectors never stay live concurrently.
  auto const F = atm1 - atm2;
  auto const G = atm2 - atm3;
  auto const H = atm4 - atm3;
  auto const cA = F.cross(G);
  auto const cB = H.cross(G);
  Real const norm_G = G.norm();
  Real const inv_norm_G = Real(1) / norm_G;
  auto const A = cA * (Real(1) / cA.dot(cA));
  auto const B = cB * (Real(1) / cB.dot(cB));
  Real const q = F.dot(G) * inv_norm_G;
  Real const r = H.dot(G) * inv_norm_G;
  Real const ws = weight * dE;

  if (!tapering) {
    emit_atom(0, (ws * (-norm_G)) * A);
    emit_atom(1, (ws * (norm_G + q)) * A - (ws * r) * B);
    emit_atom(2, (ws * (-q)) * A + (ws * (r - norm_G)) * B);
    emit_atom(3, (ws * norm_G) * B);
  } else {
    auto const pa = plane_weight(F, G);
    auto const pb = plane_weight(H, G);
    auto const dw0 = pb.value * pa.du;
    auto const dw3 = pa.value * pb.du;
    auto const middle = pb.value * pa.dv + pa.value * pb.dv;
    emit_atom(0, (ws * (-norm_G)) * A + E * dw0);
    emit_atom(1, (ws * (norm_G + q)) * A - (ws * r) * B + E * (middle - dw0));
    emit_atom(
        2, (ws * (-q)) * A + (ws * (r - norm_G)) * B + E * (-middle - dw3));
    emit_atom(3, (ws * norm_G) * B + E * dw3);
  }
  return weight * E;
}

// Indexed variant that keeps only 4 integer atom indices (not 12 coordinates
// or 6 torsion parameters) live across trig calls, cutting FP64 peak
// registers below the 96-register occupancy-5 ceiling.
template <
    bool Derivatives,
    typename Real,
    typename CoordsView,
    typename ParamsView,
    typename EmitAtom>
TMOL_HOST_DEVICE_FUNC Real cbtorsion_eval_indexed(
    CoordsView const& coords,
    int a0,
    int a1,
    int a2,
    int a3,
    ParamsView const& params,
    int param,
    EmitAtom&& emit_atom) {
  bool tapering = false;
  Real weight = Real(0);
  Real theta = Real(0);
  {
    auto const p1 = coords[a1];
    auto const p2 = coords[a2];
    auto const F = coords[a0] - p1;
    auto const G = p1 - p2;
    auto const H = coords[a3] - p2;
    auto const A = F.cross(G);
    auto const B = H.cross(G);
    bool tap_a = false, tap_b = false;
    Real const wa = plane_weight_value(F, G, A, tap_a);
    Real const wb = plane_weight_value(H, G, B, tap_b);
    tapering = tap_a || tap_b;
    weight = wa * wb;
    if (weight == Real(0)) return Real(0);
    theta = dihedral_angle<Real>::from_normals(A, B, G);
  }

  Real E = Real(0), dE = Real(0);
  if constexpr (Derivatives) {
    Real s, c;
    if (Real const k1 = params[param][1]; k1 != Real(0)) {
      cartbonded_sincos(theta - params[param][4], s, c);
      E += k1 * (c + Real(1));
      dE -= k1 * s;
    }
    if (Real const k2 = params[param][2]; k2 != Real(0)) {
      cartbonded_sincos(Real(2) * theta - params[param][5], s, c);
      E += k2 * (c + Real(1));
      dE -= Real(2) * k2 * s;
    }
    if (Real const k3 = params[param][3]; k3 != Real(0)) {
      cartbonded_sincos(Real(3) * theta - params[param][6], s, c);
      E += k3 * (c + Real(1));
      dE -= Real(3) * k3 * s;
    }
  } else {
    if (Real const k1 = params[param][1]; k1 != Real(0))
      E += k1 * (cartbonded_cos(theta - params[param][4]) + Real(1));
    if (Real const k2 = params[param][2]; k2 != Real(0))
      E += k2 * (cartbonded_cos(Real(2) * theta - params[param][5]) + Real(1));
    if (Real const k3 = params[param][3]; k3 != Real(0))
      E += k3 * (cartbonded_cos(Real(3) * theta - params[param][6]) + Real(1));
    return weight * E;
  }

  auto const p1 = coords[a1];
  auto const p2 = coords[a2];
  auto const F = coords[a0] - p1;
  auto const G = p1 - p2;
  auto const H = coords[a3] - p2;
  auto const cA = F.cross(G);
  auto const cB = H.cross(G);
  Real const norm_G = G.norm();
  Real const inv_norm_G = Real(1) / norm_G;
  auto const A = cA * (Real(1) / cA.dot(cA));
  auto const B = cB * (Real(1) / cB.dot(cB));
  Real const q = F.dot(G) * inv_norm_G;
  Real const r = H.dot(G) * inv_norm_G;
  Real const ws = weight * dE;

  emit_atom(a0, (ws * (-norm_G)) * A);
  emit_atom(a1, (ws * (norm_G + q)) * A - (ws * r) * B);
  emit_atom(a2, (ws * (-q)) * A + (ws * (r - norm_G)) * B);
  emit_atom(a3, (ws * norm_G) * B);
  if (tapering) {
    Real wa_val = Real(1), wb_val = Real(1);
    {
      bool tap_tmp = false;
      wa_val = plane_weight_value(F, G, cA, tap_tmp);
      wb_val = plane_weight_value(H, G, cB, tap_tmp);
    }
    if (wa_val < Real(1)) {
      auto const pa = plane_weight(F, G);
      Real const s = E * wb_val;
      emit_atom(a0, s * pa.du);
      emit_atom(a1, s * (pa.dv - pa.du));
      emit_atom(a2, (-s) * pa.dv);
    }
    if (wb_val < Real(1)) {
      auto const pb = plane_weight(H, G);
      Real const s = E * wa_val;
      emit_atom(a1, s * pb.dv);
      emit_atom(a2, (-s) * (pb.dv + pb.du));
      emit_atom(a3, s * pb.du);
    }
  }
  return weight * E;
}

template <typename Real>
def cbtorsion_V_dV(
    Real3 atm1,
    Real3 atm2,
    Real3 atm3,
    Real3 atm4,
    Real K1,
    Real K2,
    Real K3,
    Real phi1,
    Real phi2,
    Real phi3) -> tuple<Real, Vec<Real3, 4>> {
  Vec<Real3, 4> grad{};
  Real const E = cbtorsion_eval_emit(
      atm1,
      atm2,
      atm3,
      atm4,
      K1,
      K2,
      K3,
      phi1,
      phi2,
      phi3,
      true,
      [&](int idx, Real3 const& g) { grad[idx] = g; });
  return {E, grad};
}

template <typename Real>
def cbtorsion_V(
    Real3 atm1,
    Real3 atm2,
    Real3 atm3,
    Real3 atm4,
    Real K1,
    Real K2,
    Real K3,
    Real phi1,
    Real phi2,
    Real phi3) -> Real {
  auto const F = atm1 - atm2;
  auto const G = atm2 - atm3;
  auto const H = atm4 - atm3;
  auto const A = F.cross(G);
  auto const B = H.cross(G);
  bool tap_a = false, tap_b = false;
  Real const weight =
      plane_weight_value(F, G, A, tap_a) * plane_weight_value(H, G, B, tap_b);
  if (weight == Real(0)) return Real(0);
  Real const torsion = dihedral_angle<Real>::from_normals(A, B, G);
  Real const E = K1 * (cartbonded_cos(torsion - phi1) + Real(1))
                 + K2 * (cartbonded_cos(Real(2) * torsion - phi2) + Real(1))
                 + K3 * (cartbonded_cos(Real(3) * torsion - phi3) + Real(1));
  return weight * E;
}

#undef Real3
#undef def
}  // namespace tmol::score::cartbonded::potentials
