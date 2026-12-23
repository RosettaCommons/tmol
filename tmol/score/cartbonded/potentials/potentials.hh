#pragma once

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

template <typename Real>
def cbangle_V(Real3 atm1, Real3 atm2, Real3 atm3, Real K, Real x0) -> Real {
  Real angle = pt_interior_angle<Real>::V(atm1, atm2, atm3);
  return Real(0.5) * K * square(angle - x0);
}

template <typename Real>
struct PlaneWeight {
  Real value;
  Real3 du, dv;
  bool tapering;
};

// The sensitivity of the unit normal to the two vectors grows as
// sqrt(|u|^2 + |v|^2) / |u x v|. Fade the restraint only when its inverse
// falls below 0.05 Angstrom (a few degrees from collinear at bond lengths).
template <typename Real>
def plane_weight(Real3 u, Real3 v) -> PlaneWeight<Real> {
  constexpr Real width = Real(0.05);
  auto const n = u.cross(v);
  Real const area2 = n.squaredNorm();
  if (area2 == 0) return {};
  Real const scale = width * width * (u.squaredNorm() + v.squaredNorm());
  // Leave the missing-coordinate convention to dihedral_angle.
  if (area2 >= scale || tmol::portable::math::isnan(area2))
    return {1, {}, {}, false};

  // Smoothstep in squared distance gives zero slope at both endpoints
  // and suppresses the dihedral's inverse-distance gradient at collapse.
  Real const q = area2 / scale;
  Real const factor = 12 * q * (1 - q) / scale;
  Real const correction = q * width * width;
  return {
      q * q * (3 - 2 * q),
      factor * (v.cross(n) - correction * u),
      factor * (n.cross(u) - correction * v),
      true};
}

// Torsions use three cosine terms, K * (cos(n*x - phi) + 1).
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
  auto const axis = atm2 - atm3;
  auto const a = plane_weight(atm1 - atm2, axis);
  auto const b = plane_weight(atm4 - atm3, axis);
  Real const weight = a.value * b.value;
  // Never evaluate the singular dihedral gradient for a collapsed plane.
  if (weight == 0) return {};
  auto torsion = dihedral_angle<Real>::V_dV(atm1, atm2, atm3, atm4);

  Real const a1 = torsion.V - phi1;
  Real const a2 = Real(2) * torsion.V - phi2;
  Real const a3 = Real(3) * torsion.V - phi3;
  Real E = K1 * (tmol::portable::math::cos(a1) + Real(1))
           + K2 * (tmol::portable::math::cos(a2) + Real(1))
           + K3 * (tmol::portable::math::cos(a3) + Real(1));
  Real dE = -K1 * tmol::portable::math::sin(a1)
            - Real(2) * K2 * tmol::portable::math::sin(a2)
            - Real(3) * K3 * tmol::portable::math::sin(a3);

  dE *= weight;
  Vec<Real3, 4> dEout;
  dEout[0] = dE * torsion.dV_dI;
  dEout[1] = dE * torsion.dV_dJ;
  dEout[2] = dE * torsion.dV_dK;
  dEout[3] = dE * torsion.dV_dL;
  // The weight may round to one before its derivative reaches zero.
  if (a.tapering || b.tapering) {
    // Product rule for E * a * b. Both planes share the same oriented axis.
    auto const left = (E * b.value) * a.du;
    auto const right = (E * a.value) * b.du;
    auto const middle = E * (b.value * a.dv + a.value * b.dv);
    dEout[0] += left;
    dEout[1] += middle - left;
    dEout[2] -= middle + right;
    dEout[3] += right;
  }
  return {weight * E, dEout};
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
  auto const axis = atm2 - atm3;
  Real const weight = plane_weight(atm1 - atm2, axis).value
                      * plane_weight(atm4 - atm3, axis).value;
  if (weight == 0) return 0;
  Real torsion = dihedral_angle<Real>::V(atm1, atm2, atm3, atm4);
  Real const E =
      K1 * (tmol::portable::math::cos(torsion - phi1) + Real(1))
      + K2 * (tmol::portable::math::cos(Real(2) * torsion - phi2) + Real(1))
      + K3 * (tmol::portable::math::cos(Real(3) * torsion - phi3) + Real(1));
  return weight * E;
}

#undef Real3
#undef def
}  // namespace tmol::score::cartbonded::potentials
