#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/math.hh>

#include <tmol/score/common/cubic_hermite_polynomial.hh>
#include <tmol/score/common/tuple.hh>

#include "common.hh"

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

#define def auto TMOL_HOST_DEVICE_FUNC

using namespace tmol::score::common;

// the base vdw (no shift, linearizing, or fading applied)
template <typename Real>
struct vdw {
  struct dV_t {
    Real V;
    Real dV_ddist;

    def astuple() { return make_tuple(V, dV_ddist); }
  };

  static def V(Real dist, Real sigma, Real epsilon) -> Real {
    Real const sd = sigma / dist;
    Real const sd2 = sd * sd;
    Real const sd6 = sd2 * sd2 * sd2;
    Real const sd12 = sd6 * sd6;
    return epsilon * (sd12 - Real(2) * sd6);
  }

  static def V_dV(Real dist, Real sigma, Real epsilon) -> dV_t {
    Real const inv_dist = Real(1) / dist;
    Real const sd = sigma * inv_dist;
    Real const sd2 = sd * sd;
    Real const sd6 = sd2 * sd2 * sd2;
    Real const sd12 = sd6 * sd6;

    return {
        epsilon * (sd12 - Real(2) * sd6),
        Real(12) * epsilon * (sd6 - sd12) * inv_dist};
  }
};

// LJ energies, with shift, linearizing, and fading
template <typename Real>
struct lj_score {
  struct V_dV_t {
    Real Vatr;
    Real Vrep;
    Real dVatr_ddist;
    Real dVrep_ddist;

    def astuple() {
      return tmol::score::common::make_tuple(
          Vatr, Vrep, dVatr_ddist, dVrep_ddist);
    }
  };

  // Shared core after connectivity/cutoff screening and sigma/epsilon setup.
  template <bool Derivatives>
  static def eval_with_sigma(
      Real dist,
      Real weight,
      Real sigma,
      Real epsilon,
      LJGlobalParams<Real> global) -> V_dV_t {
    Real const cpoly_dmax = global.max_dis;
    Real const d_lin = sigma * global.lj_dlin_sigma_factor;
    Real const spline_start = cpoly_dmax - Real(1.5);
    Real cpoly_dmin = sigma > spline_start ? sigma : spline_start;
    Real const cpoly_dmin_cap = cpoly_dmax - Real(0.1);
    if (cpoly_dmin > cpoly_dmin_cap) cpoly_dmin = cpoly_dmin_cap;

    Real lj = Real(0);
    Real d_lj_d_dist = Real(0);

    if (dist < d_lin) {
      auto const vdw_at_d_lin = vdw<Real>::V_dV(d_lin, sigma, epsilon);
      lj = vdw_at_d_lin.V + vdw_at_d_lin.dV_ddist * (dist - d_lin);
      if constexpr (Derivatives) d_lj_d_dist = vdw_at_d_lin.dV_ddist;
    } else if (dist < cpoly_dmin) {
      if constexpr (Derivatives) {
        auto const vdw_at_dist = vdw<Real>::V_dV(dist, sigma, epsilon);
        lj = vdw_at_dist.V;
        d_lj_d_dist = vdw_at_dist.dV_ddist;
      } else {
        lj = vdw<Real>::V(dist, sigma, epsilon);
      }
    } else {
      auto const vdw_at_cpoly_dmin =
          vdw<Real>::V_dV(cpoly_dmin, sigma, epsilon);
      if constexpr (Derivatives) {
        tie(lj, d_lj_d_dist) = interpolate_to_zero_V_dV(
            dist,
            cpoly_dmin,
            vdw_at_cpoly_dmin.V,
            vdw_at_cpoly_dmin.dV_ddist,
            cpoly_dmax);
      } else {
        lj = interpolate_to_zero(
            dist,
            cpoly_dmin,
            vdw_at_cpoly_dmin.V,
            vdw_at_cpoly_dmin.dV_ddist,
            cpoly_dmax);
      }
    }

    Real Vatr, Vrep;
    Real d_Vatr_dd = Real(0), d_Vrep_dd = Real(0);
    if (dist < sigma) {
      Vatr = -epsilon;
      Vrep = lj + epsilon;
      if constexpr (Derivatives) d_Vrep_dd = d_lj_d_dist;
    } else {
      Vatr = lj;
      Vrep = Real(0);
      if constexpr (Derivatives) d_Vatr_dd = d_lj_d_dist;
    }

    return {
        weight * Vatr,
        weight * Vrep,
        Derivatives ? weight * d_Vatr_dd : Real(0),
        Derivatives ? weight * d_Vrep_dd : Real(0)};
  }

  static def V(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> tmol::portable::array<Real, 2> {
    if (bonded_path_length < Real(4) || dist >= global.max_dis) {
      return {Real(0), Real(0)};
    }
    auto const r = eval_with_sigma<false>(
        dist,
        connectivity_weight<Real, Real>(bonded_path_length),
        lj_sigma<Real>(i, j, global),
        i.lj_sqrt_wdepth * j.lj_sqrt_wdepth,
        global);
    return {r.Vatr, r.Vrep};
  }

  static def V_dV(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> V_dV_t {
    if (bonded_path_length < Real(4) || dist >= global.max_dis) {
      return {Real(0), Real(0), Real(0), Real(0)};
    }
    return eval_with_sigma<true>(
        dist,
        connectivity_weight<Real, Real>(bonded_path_length),
        lj_sigma<Real>(i, j, global),
        i.lj_sqrt_wdepth * j.lj_sqrt_wdepth,
        global);
  }
};

#undef def

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
