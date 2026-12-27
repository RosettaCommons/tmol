#pragma once

#include <tmol/utility/portable/math.hh>

#include <tmol/score/common/cubic_hermite_polynomial.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/polynomial.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/tuple_operators.hh>

#include "params_types.hh"

#undef B0

namespace tmol {
namespace score {
namespace elec {
namespace potentials {

#define def                \
  template <typename Real> \
  auto TMOL_HOST_DEVICE_FUNC

using namespace tmol::score::common;

def connectivity_weight(Real bonded_path_length) -> Real {
  if (bonded_path_length > 4) {
    return Real(1);
  } else if (bonded_path_length == 4) {
    return Real(0.2);
  } else {
    return Real(0);
  }
}

// Sigmoidal distance-dependent dielectric and its radial derivative.
// Horner form `2 + ds * (2 + ds)` keeps the dielectric polynomial independent
// of `ds * ds` in the derivative term so FMA contraction matches between
// energy-only and energy+derivative evaluation on FMA-capable CPUs.
template <bool Derivatives, typename Real>
auto TMOL_HOST_DEVICE_FUNC eps_eval(Real dist, Real D, Real D0, Real S)
    -> tuple<Real, Real> {
  Real const ds = dist * S;
  Real const exp_term = tmol::portable::math::exp(-ds);
  Real const half_dd = Real(0.5) * (D - D0);
  Real const poly = Real(2) + ds * (Real(2) + ds);
  Real const val = D - half_dd * poly * exp_term;
  if constexpr (Derivatives) {
    return {val, half_dd * (ds * ds) * S * exp_term};
  } else {
    return {val, Real(0)};
  }
}

def eps_deps_ddist(Real dist, Real D, Real D0, Real S) -> tuple<Real, Real> {
  return eps_eval<true>(dist, D, D0, S);
}

def eps(Real dist, Real D, Real D0, Real S) -> Real {
  return get<0>(eps_eval<false>(dist, D, D0, S));
}

def deps_ddist(Real dist, Real D, Real D0, Real S) -> Real {
  return get<1>(eps_eval<true>(dist, D, D0, S));
}

template <bool Derivatives, typename Real>
auto TMOL_HOST_DEVICE_FUNC elec_eval(
    Real dist,
    Real e_i,
    Real e_j,
    Real bonded_path_length,
    TMOL_THREAD ElecGlobalParams<Real> const& params) -> tuple<Real, Real> {
  Real const hi_poly_end = params.max_dis;
  if (bonded_path_length < Real(4) || dist >= hi_poly_end) {
    return {Real(0), Real(0)};
  }
  Real const eiej = e_i * e_j;
  if (eiej == Real(0)) {
    // Early exit for virtual atoms / atoms with a charge of 0
    return {Real(0), Real(0)};
  }
  Real const low_poly_start = params.min_dis - Real(0.25);
  Real const low_poly_end = params.min_dis + Real(0.25);
  Real const hi_poly_start = hi_poly_end - Real(1);
  Real const weight = connectivity_weight<Real>(bonded_path_length);

  Real elecE = Real(0), delec_ddist = Real(0);

  if (dist < low_poly_start) {
    // flat part
    elecE = eiej * params.min_score;
  } else if (dist < low_poly_end) {
    // short range fade
    if constexpr (Derivatives) {
      tie(elecE, delec_ddist) = interpolate_V_dV<Real>(
          dist,
          low_poly_start,
          eiej * params.min_score,
          Real(0),
          low_poly_end,
          eiej * params.low_score,
          eiej * params.low_deriv);
    } else {
      elecE = interpolate<Real>(
          dist,
          low_poly_start,
          eiej * params.min_score,
          Real(0),
          low_poly_end,
          eiej * params.low_score,
          eiej * params.low_deriv);
    }
  } else if (dist < hi_poly_start) {
    // Coulombic part
    Real eps_elec;
    Real deps_elec_d_dist;
    tie(eps_elec, deps_elec_d_dist) =
        eps_eval<Derivatives>(dist, params.D, params.D0, params.S);

    Real const inv_de = Real(1) / (dist * eps_elec);
    elecE = eiej * (Real(322.0637) * inv_de - params.cutoff_offset);
    if constexpr (Derivatives) {
      delec_ddist = -Real(322.0637) * eiej
                    * (eps_elec + dist * deps_elec_d_dist) * (inv_de * inv_de);
    }
  } else {
    // long range fade
    if constexpr (Derivatives) {
      tie(elecE, delec_ddist) = interpolate_to_zero_V_dV(
          dist,
          hi_poly_start,
          eiej * params.high_score,
          eiej * params.high_deriv,
          hi_poly_end);
    } else {
      elecE = interpolate_to_zero(
          dist,
          hi_poly_start,
          eiej * params.high_score,
          eiej * params.high_deriv,
          hi_poly_end);
    }
  }

  return {weight * elecE, Derivatives ? weight * delec_ddist : Real(0)};
}

def elec_delec_ddist(
    Real dist,
    Real e_i,
    Real e_j,
    Real bonded_path_length,
    TMOL_THREAD ElecGlobalParams<Real> const& params) -> tuple<Real, Real> {
  return elec_eval<true>(dist, e_i, e_j, bonded_path_length, params);
}

def elec(
    Real dist,
    Real e_i,
    Real e_j,
    Real bonded_path_length,
    TMOL_THREAD ElecGlobalParams<Real> const& params) -> Real {
  return get<0>(elec_eval<false>(dist, e_i, e_j, bonded_path_length, params));
}

#undef def
}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
