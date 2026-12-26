#pragma once

#include <tmol/utility/portable/math.hh>

#include <tmol/score/common/cubic_hermite_polynomial.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/tuple_operators.hh>

#include "common.hh"

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

#define def auto TMOL_HOST_DEVICE_FUNC

using namespace tmol::score::common;

template <typename Real>
struct f_desolv {
  struct V_dV_t {
    Real V;
    Real dV_ddist;

    def astuple() { return make_tuple(V, dV_ddist); }
  };

  template <bool Derivatives>
  static def eval_precomputed_inv_d(
      Real dist,
      Real inv_dist,
      Real inv_dist2,
      Real lj_radius_i,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real lk_volume_j) -> V_dV_t {
    Real const delta = dist - lj_radius_i;
    Real const desolv =
        lk_volume_j * lk_coeff_i * inv_dist2
        * tmol::portable::math::fast_exp(-delta * delta * lk_inv_lambda2_i);
    if constexpr (Derivatives) {
      Real const d_desolv_d_dist =
          desolv * (Real(-2) * inv_dist - Real(2) * delta * lk_inv_lambda2_i);
      return {desolv, d_desolv_d_dist};
    } else {
      return {desolv, Real(0)};
    }
  }

  static def V_precomputed(
      Real dist,
      Real lj_radius_i,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real lk_volume_j) -> Real {
    Real const inv_dist = Real(1) / dist;
    return eval_precomputed_inv_d<false>(
               dist,
               inv_dist,
               inv_dist * inv_dist,
               lj_radius_i,
               lk_coeff_i,
               lk_inv_lambda2_i,
               lk_volume_j)
        .V;
  }

  static def V_dV_precomputed(
      Real dist,
      Real lj_radius_i,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real lk_volume_j) -> V_dV_t {
    Real const inv_dist = Real(1) / dist;
    return eval_precomputed_inv_d<true>(
        dist,
        inv_dist,
        inv_dist * inv_dist,
        lj_radius_i,
        lk_coeff_i,
        lk_inv_lambda2_i,
        lk_volume_j);
  }

  static def V(
      Real dist,
      Real lj_radius_i,
      Real lk_dgfree_i,
      Real lk_lambda_i,
      Real lk_volume_j) -> Real {
    const Real pi_pow1p5 = Real(5.56832799683f);
    return V_precomputed(
        dist,
        lj_radius_i,
        -lk_dgfree_i / (Real(2) * pi_pow1p5 * lk_lambda_i),
        Real(1) / (lk_lambda_i * lk_lambda_i),
        lk_volume_j);
  }

  static def V_dV(
      Real dist,
      Real lj_radius_i,
      Real lk_dgfree_i,
      Real lk_lambda_i,
      Real lk_volume_j) -> V_dV_t {
    const Real pi_pow1p5 = Real(5.56832799683f);
    return V_dV_precomputed(
        dist,
        lj_radius_i,
        -lk_dgfree_i / (Real(2) * pi_pow1p5 * lk_lambda_i),
        Real(1) / (lk_lambda_i * lk_lambda_i),
        lk_volume_j);
  }
};

template <typename Real>
struct lk_close_range {
  Real minimum, lower, upper;

  TMOL_HOST_DEVICE_FUNC lk_close_range(Real sigma, bool carbon_pair) {
    minimum = sigma * Real(0.89);
    if (carbon_pair) minimum = tmol::portable::math::fmax(minimum, Real(4.2));
    // close-spline knots lie on etable bins spaced 1/20 A^2 apart
    Real const n = tmol::portable::math::floor(Real(20) * minimum * minimum);
    lower = tmol::portable::math::sqrt(
        tmol::portable::math::fmax(Real(0), n - Real(29)) / Real(20));
    upper = tmol::portable::math::sqrt(
        tmol::portable::math::fmin(n + Real(21), Real(405)) / Real(20));
  }
};

template <typename Real>
struct lk_isotropic_pair {
  struct V_dV_t {
    Real V;
    Real dV_ddist;

    def astuple() { return make_tuple(V, dV_ddist); }
  };

  // Unified energy/derivative core; tests close-spline knot indices in d^2*20
  // space so sqrt(lower^2) and sqrt(upper^2) execute only inside the spline.
  template <bool Derivatives>
  static def eval(
      Real dist,
      Real dist2,
      Real bonded_path_length,
      Real lj_sigma_ij,
      Real lj_radius_i,
      Real lk_volume_j,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real max_dis,
      bool is_cc_pair) -> V_dV_t {
    if (bonded_path_length < Real(4) || dist > max_dis) {
      return {Real(0), Real(0)};
    }
    Real const cpoly_far_dmax = max_dis;
    Real const cpoly_far_dmin = max_dis - Real(1.5);
    Real const weight = connectivity_weight<Real>(bonded_path_length);

    Real lk = Real(0);
    Real d_lk_d_dist = Real(0);

    if (dist > cpoly_far_dmin) {
      auto const f_at_dmin = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          lj_radius_i,
          lk_coeff_i,
          lk_inv_lambda2_i,
          lk_volume_j);
      if constexpr (Derivatives) {
        tie(lk, d_lk_d_dist) = interpolate_to_zero_V_dV(
            dist,
            cpoly_far_dmin,
            f_at_dmin.V,
            f_at_dmin.dV_ddist,
            cpoly_far_dmax);
      } else {
        lk = interpolate_to_zero(
            dist,
            cpoly_far_dmin,
            f_at_dmin.V,
            f_at_dmin.dV_ddist,
            cpoly_far_dmax);
      }
      return {weight * lk, Derivatives ? weight * d_lk_d_dist : Real(0)};
    }

    Real minimum = lj_sigma_ij * Real(0.89);
    if (is_cc_pair) minimum = tmol::portable::math::fmax(minimum, Real(4.2));
    Real const n = tmol::portable::math::floor(Real(20) * minimum * minimum);
    Real const upper_bin = tmol::portable::math::fmin(n + Real(21), Real(405));
    Real const d2_20 = Real(20) * dist2;

    if (d2_20 > upper_bin) {
      Real const inv_dist = Real(1) / dist;
      auto const f_at_dist =
          f_desolv<Real>::template eval_precomputed_inv_d<Derivatives>(
              dist,
              inv_dist,
              inv_dist * inv_dist,
              lj_radius_i,
              lk_coeff_i,
              lk_inv_lambda2_i,
              lk_volume_j);
      lk = f_at_dist.V;
      if constexpr (Derivatives) d_lk_d_dist = f_at_dist.dV_ddist;
    } else {
      Real const f_min = f_desolv<Real>::V_precomputed(
          minimum, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);
      Real const lower_bin = tmol::portable::math::fmax(Real(0), n - Real(29));
      if (d2_20 > lower_bin) {
        Real const lower = tmol::portable::math::sqrt(lower_bin / Real(20));
        Real const upper = tmol::portable::math::sqrt(upper_bin / Real(20));
        auto const f_at_upper = f_desolv<Real>::V_dV_precomputed(
            upper, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);
        if constexpr (Derivatives) {
          tie(lk, d_lk_d_dist) = interpolate_V_dV<Real>(
              dist,
              lower,
              f_min,
              Real(0),
              upper,
              f_at_upper.V,
              f_at_upper.dV_ddist);
        } else {
          lk = interpolate<Real>(
              dist,
              lower,
              f_min,
              Real(0),
              upper,
              f_at_upper.V,
              f_at_upper.dV_ddist);
        }
      } else {
        lk = f_min;
      }
    }

    return {weight * lk, Derivatives ? weight * d_lk_d_dist : Real(0)};
  }

  static def V(
      Real dist,
      Real bonded_path_length,
      Real lj_sigma_ij,
      Real lj_radius_i,
      Real lk_volume_j,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real max_dis,
      bool is_cc_pair) -> Real {
    return eval<false>(
               dist,
               dist * dist,
               bonded_path_length,
               lj_sigma_ij,
               lj_radius_i,
               lk_volume_j,
               lk_coeff_i,
               lk_inv_lambda2_i,
               max_dis,
               is_cc_pair)
        .V;
  }

  static def V_dV(
      Real dist,
      Real bonded_path_length,
      Real lj_sigma_ij,
      Real lj_radius_i,
      Real lk_volume_j,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real max_dis,
      bool is_cc_pair) -> V_dV_t {
    return eval<true>(
        dist,
        dist * dist,
        bonded_path_length,
        lj_sigma_ij,
        lj_radius_i,
        lk_volume_j,
        lk_coeff_i,
        lk_inv_lambda2_i,
        max_dis,
        is_cc_pair);
  }
};

template <typename Real>
struct lk_isotropic_score {
  using V_dV_t = typename lk_isotropic_pair<Real>::V_dV_t;

  // Evaluate both i->j and j->i desolvation at distance d with a single 1/d.
  template <bool Derivatives>
  static def f_desolv_pair(
      Real d,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j) -> V_dV_t {
    Real const inv_d = Real(1) / d;
    Real const inv_d2 = inv_d * inv_d;
    auto const f_ij =
        f_desolv<Real>::template eval_precomputed_inv_d<Derivatives>(
            d,
            inv_d,
            inv_d2,
            i.lj_radius,
            i.lk_coeff,
            i.lk_inv_lambda2,
            j.lk_volume);
    auto const f_ji =
        f_desolv<Real>::template eval_precomputed_inv_d<Derivatives>(
            d,
            inv_d,
            inv_d2,
            j.lj_radius,
            j.lk_coeff,
            j.lk_inv_lambda2,
            i.lk_volume);
    return {
        f_ij.V + f_ji.V,
        Derivatives ? (f_ij.dV_ddist + f_ji.dV_ddist) : Real(0)};
  }

  template <bool Derivatives>
  static def eval_with_sigma(
      Real dist,
      Real dist2,
      Real weight,
      Real lj_sigma_ij,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> V_dV_t {
    Real const cpoly_far_dmax = global.max_dis;
    Real const cpoly_far_dmin = cpoly_far_dmax - Real(1.5);

    Real lk = Real(0);
    Real d_lk_d_dist = Real(0);

    if (dist > cpoly_far_dmin) {
      auto const f_at_dmin = f_desolv_pair<true>(cpoly_far_dmin, i, j);
      if constexpr (Derivatives) {
        tie(lk, d_lk_d_dist) = interpolate_to_zero_V_dV(
            dist,
            cpoly_far_dmin,
            f_at_dmin.V,
            f_at_dmin.dV_ddist,
            cpoly_far_dmax);
      } else {
        lk = interpolate_to_zero(
            dist,
            cpoly_far_dmin,
            f_at_dmin.V,
            f_at_dmin.dV_ddist,
            cpoly_far_dmax);
      }
      return {weight * lk, Derivatives ? weight * d_lk_d_dist : Real(0)};
    }

    bool const is_cc_pair = ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
                             & LJLK_FLAG_IS_CARBON_LK)
                            != 0u;
    Real minimum = lj_sigma_ij * Real(0.89);
    if (is_cc_pair) minimum = tmol::portable::math::fmax(minimum, Real(4.2));
    Real const n = tmol::portable::math::floor(Real(20) * minimum * minimum);
    Real const upper_bin = tmol::portable::math::fmin(n + Real(21), Real(405));
    Real const d2_20 = Real(20) * dist2;

    if (d2_20 > upper_bin) {
      auto const f_at_dist = f_desolv_pair<Derivatives>(dist, i, j);
      lk = f_at_dist.V;
      if constexpr (Derivatives) d_lk_d_dist = f_at_dist.dV_ddist;
    } else {
      Real const f_min = f_desolv_pair<false>(minimum, i, j).V;
      Real const lower_bin = tmol::portable::math::fmax(Real(0), n - Real(29));
      if (d2_20 > lower_bin) {
        Real const lower = tmol::portable::math::sqrt(lower_bin / Real(20));
        Real const upper = tmol::portable::math::sqrt(upper_bin / Real(20));
        auto const f_at_upper = f_desolv_pair<true>(upper, i, j);
        if constexpr (Derivatives) {
          tie(lk, d_lk_d_dist) = interpolate_V_dV<Real>(
              dist,
              lower,
              f_min,
              Real(0),
              upper,
              f_at_upper.V,
              f_at_upper.dV_ddist);
        } else {
          lk = interpolate<Real>(
              dist,
              lower,
              f_min,
              Real(0),
              upper,
              f_at_upper.V,
              f_at_upper.dV_ddist);
        }
      } else {
        lk = f_min;
      }
    }
    return {weight * lk, Derivatives ? weight * d_lk_d_dist : Real(0)};
  }

  static def V(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> Real {
    if (bonded_path_length < Real(4) || dist > global.max_dis) {
      return Real(0);
    }
    return eval_with_sigma<false>(
               dist,
               dist * dist,
               connectivity_weight<Real>(bonded_path_length),
               lj_sigma<Real>(i, j, global),
               i,
               j,
               global)
        .V;
  }

  static def V_dV(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> V_dV_t {
    if (bonded_path_length < Real(4) || dist > global.max_dis) {
      return {Real(0), Real(0)};
    }
    return eval_with_sigma<true>(
        dist,
        dist * dist,
        connectivity_weight<Real>(bonded_path_length),
        lj_sigma<Real>(i, j, global),
        i,
        j,
        global);
  }
};

#undef def

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
