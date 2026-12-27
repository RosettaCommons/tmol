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
  auto const dist = distance<Real>::V_dV(atm1, atm2);
  Real const diff = dist.V - x0;
  Real const E = Real(0.5) * K * square(diff);
  Real const dE = K * diff;
  emit_atom(0, dE * dist.dV_dA);
  emit_atom(1, dE * dist.dV_dB);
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
  return Real(0.5) * K * square(diff);
}

template <typename Real>
def cbangle_V(Real3 atm1, Real3 atm2, Real3 atm3, Real K, Real x0) -> Real {
  Real angle = pt_interior_angle<Real>::V(atm1, atm2, atm3);
  return Real(0.5) * K * square(angle - x0);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cartbonded_sincos(Real x, Real& s, Real& c) {
#ifdef __CUDA_ARCH__
  if constexpr (std::is_same_v<Real, float>) {
    sincosf(x, &s, &c);
  } else {
    sincos(x, &s, &c);
  }
#else
  s = tmol::portable::math::sin(x);
  c = tmol::portable::math::cos(x);
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real cartbonded_cos(Real x) {
  return tmol::portable::math::cos(x);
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
  // all four 3-vectors never stay live concurrently, preserving the division
  // order of common::dihedral_angle::V_dV.
  auto const F = atm1 - atm2;
  auto const G = atm2 - atm3;
  auto const H = atm4 - atm3;
  auto const A = F.cross(G);
  auto const B = H.cross(G);
  Real const norm_G = G.norm();
  Real const a2 = A.dot(A);
  Real const b2 = B.dot(B);
  Real const p = norm_G / a2;
  Real const q = F.dot(G) / (a2 * norm_G);
  Real const r = H.dot(G) / (b2 * norm_G);
  Real const t = norm_G / b2;
  Real const ws = weight * dE;

  if (!tapering) {
    emit_atom(0, ((-p) * A) * ws);
    emit_atom(1, (p * A + q * A - r * B) * ws);
    emit_atom(2, ((-t) * B - q * A + r * B) * ws);
    emit_atom(3, (t * B) * ws);
  } else {
    auto const pa = plane_weight(F, G);
    auto const pb = plane_weight(H, G);
    auto const dw0 = pb.value * pa.du;
    auto const dw3 = pa.value * pb.du;
    auto const middle = pb.value * pa.dv + pa.value * pb.dv;
    emit_atom(0, ((-p) * A) * ws + E * dw0);
    emit_atom(1, (p * A + q * A - r * B) * ws + E * (middle - dw0));
    emit_atom(2, ((-t) * B - q * A + r * B) * ws + E * (-middle - dw3));
    emit_atom(3, (t * B) * ws + E * dw3);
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
  bool tap_a = false, tap_b = false;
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
    Real const wa = plane_weight_value(F, G, A, tap_a);
    Real const wb = plane_weight_value(H, G, B, tap_b);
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
  auto const A = F.cross(G);
  auto const B = H.cross(G);
  Real const norm_G = G.norm();
  Real const a2_norm = A.dot(A);
  Real const b2_norm = B.dot(B);
  Real const p = norm_G / a2_norm;
  Real const q = F.dot(G) / (a2_norm * norm_G);
  Real const r = H.dot(G) / (b2_norm * norm_G);
  Real const t = norm_G / b2_norm;
  Real const ws = weight * dE;

  emit_atom(a0, ((-p) * A) * ws);
  emit_atom(a1, (p * A + q * A - r * B) * ws);
  emit_atom(a2, ((-t) * B - q * A + r * B) * ws);
  emit_atom(a3, (t * B) * ws);
  if (tap_a || tap_b) {
    bool dummy = false;
    Real const wa_val = tap_a ? plane_weight_value(F, G, A, dummy) : Real(1);
    Real const wb_val = tap_b ? plane_weight_value(H, G, B, dummy) : Real(1);
    if (tap_a) {
      auto const pa = plane_weight(F, G);
      Real const s = E * wb_val;
      emit_atom(a0, s * pa.du);
      emit_atom(a1, s * (pa.dv - pa.du));
      emit_atom(a2, (-s) * pa.dv);
    }
    if (tap_b) {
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
