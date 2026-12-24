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
  return 0.5 * K * square(dist - x0);
}

template <typename Real>
def cblength_V_dV(Real3 atm1, Real3 atm2, Real K, Real x0)
    -> tuple<Real, Vec<Real3, 2>> {
  auto dist = distance<Real>::V_dV(atm1, atm2);
  Real E = 0.5 * K * square(dist.V - x0);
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
  Real E = 0.5 * K * square(angle.V - x0);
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
  return 0.5 * K * square(angle - x0);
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
  auto const torsion = weighted_dihedral<Real>::V_dV(atm1, atm2, atm3, atm4);
  if (torsion.value.weight == 0) return {};
  Real const theta = torsion.value.angle;
  Real E = K1 * (tmol::portable::math::cos(1.0 * theta - phi1) + 1.0)
           + K2 * (tmol::portable::math::cos(2.0 * theta - phi2) + 1.0)
           + K3 * (tmol::portable::math::cos(3.0 * theta - phi3) + 1.0);
  Real dE = -1.0 * K1 * tmol::portable::math::sin(1.0 * theta - phi1)
            - 2.0 * K2 * tmol::portable::math::sin(2.0 * theta - phi2)
            - 3.0 * K3 * tmol::portable::math::sin(3.0 * theta - phi3);

  return torsion.apply(E, dE);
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
  auto const result = weighted_dihedral<Real>::V(atm1, atm2, atm3, atm4);
  if (result.weight == 0) return 0;
  Real const torsion = result.angle;
  Real const E = K1 * (tmol::portable::math::cos(torsion - phi1) + 1.0)
                 + K2 * (tmol::portable::math::cos(2.0 * torsion - phi2) + 1.0)
                 + K3 * (tmol::portable::math::cos(3.0 * torsion - phi3) + 1.0);
  return result.weight * E;
}

#undef Real3
#undef def
}  // namespace tmol::score::cartbonded::potentials
