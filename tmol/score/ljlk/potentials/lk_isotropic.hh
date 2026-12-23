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

  static def V_precomputed(
      Real dist,
      Real lj_radius_i,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real lk_volume_j) -> Real {
    Real const delta = dist - lj_radius_i;
    Real const inv_dist = 1 / dist;
    return lk_volume_j * lk_coeff_i * inv_dist * inv_dist
           * tmol::portable::math::fast_exp(-delta * delta * lk_inv_lambda2_i);
  }

  static def V_dV_precomputed(
      Real dist,
      Real lj_radius_i,
      Real lk_coeff_i,
      Real lk_inv_lambda2_i,
      Real lk_volume_j) -> V_dV_t {
    Real const delta = dist - lj_radius_i;
    Real const inv_dist = 1 / dist;
    Real const desolv =
        lk_volume_j * lk_coeff_i * inv_dist * inv_dist
        * tmol::portable::math::fast_exp(-delta * delta * lk_inv_lambda2_i);
    Real const d_desolv_d_dist =
        desolv * (-2 * inv_dist - 2 * delta * lk_inv_lambda2_i);
    return {desolv, d_desolv_d_dist};
  }

  static def V(
      Real dist,
      Real lj_radius_i,
      Real lk_dgfree_i,
      Real lk_lambda_i,
      Real lk_volume_j) -> Real {
    const Real pi_pow1p5 = 5.56832799683f;
    return V_precomputed(
        dist,
        lj_radius_i,
        -lk_dgfree_i / (2 * pi_pow1p5 * lk_lambda_i),
        1 / (lk_lambda_i * lk_lambda_i),
        lk_volume_j);
  }

  static def V_dV(
      Real dist,
      Real lj_radius_i,
      Real lk_dgfree_i,
      Real lk_lambda_i,
      Real lk_volume_j) -> V_dV_t {
    const Real pi_pow1p5 = 5.56832799683f;
    return V_dV_precomputed(
        dist,
        lj_radius_i,
        -lk_dgfree_i / (2 * pi_pow1p5 * lk_lambda_i),
        1 / (lk_lambda_i * lk_lambda_i),
        lk_volume_j);
  }
};

template <typename Real>
struct lk_close_range {
  Real minimum, lower, upper;

  TMOL_HOST_DEVICE_FUNC lk_close_range(Real sigma, bool carbon_pair) {
    minimum = sigma * .89;
    if (carbon_pair) minimum = tmol::portable::math::fmax(minimum, Real(4.2));
    // close-spline knots lie on etable bins spaced 1/20 A^2 apart
    Real const n = tmol::portable::math::floor(Real(20) * minimum * minimum);
    lower = tmol::portable::math::sqrt(
        tmol::portable::math::fmax(Real(0), n - 29) / 20);
    upper = tmol::portable::math::sqrt(
        tmol::portable::math::fmin(n + 21, Real(405)) / 20);
  }
};

template <typename Real>
struct lk_isotropic_pair {
  struct V_dV_t {
    Real V;
    Real dV_ddist;

    def astuple() { return make_tuple(V, dV_ddist); }
  };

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
    if (bonded_path_length < Real(4)) {
      return 0.0;
    }
    Real cpoly_far_dmax = max_dis;
    Real cpoly_far_dmin = max_dis - Real(1.5);

    Real weight = connectivity_weight<Real>(bonded_path_length);

    Real lk;

    if (dist > cpoly_far_dmax) {
      lk = 0.0;
      return weight * lk;
    } else if (dist > cpoly_far_dmin) {
      auto f_desolv_at_dmin = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          lj_radius_i,
          lk_coeff_i,
          lk_inv_lambda2_i,
          lk_volume_j);

      lk = interpolate_to_zero(
          dist,
          cpoly_far_dmin,
          f_desolv_at_dmin.V,
          f_desolv_at_dmin.dV_ddist,
          cpoly_far_dmax);
      return weight * lk;
    }

    auto const close = lk_close_range<Real>(lj_sigma_ij, is_cc_pair);
    if (dist > close.upper) {
      lk = f_desolv<Real>::V_precomputed(
          dist, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);
    } else if (dist > close.lower) {
      auto f_desolv_at_dmax = f_desolv<Real>::V_dV_precomputed(
          close.upper, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);

      lk = interpolate<Real>(
          dist,
          close.lower,
          f_desolv<Real>::V_precomputed(
              close.minimum,
              lj_radius_i,
              lk_coeff_i,
              lk_inv_lambda2_i,
              lk_volume_j),
          0.0,
          close.upper,
          f_desolv_at_dmax.V,
          f_desolv_at_dmax.dV_ddist);
    } else {
      lk = f_desolv<Real>::V_precomputed(
          close.minimum,
          lj_radius_i,
          lk_coeff_i,
          lk_inv_lambda2_i,
          lk_volume_j);
    }

    return weight * lk;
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
    if (bonded_path_length < Real(4)) {
      return {0.0, 0.0};
    }
    Real cpoly_far_dmax = max_dis;
    if (dist > cpoly_far_dmax) {
      return {0.0, 0.0};
    }
    Real cpoly_far_dmin = max_dis - Real(1.5);
    Real weight = connectivity_weight<Real>(bonded_path_length);

    Real lk, d_lk_d_dist;
    if (dist > cpoly_far_dmin) {
      auto f_desolv_at_dmin = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          lj_radius_i,
          lk_coeff_i,
          lk_inv_lambda2_i,
          lk_volume_j);
      tie(lk, d_lk_d_dist) = interpolate_to_zero_V_dV(
          dist,
          cpoly_far_dmin,
          f_desolv_at_dmin.V,
          f_desolv_at_dmin.dV_ddist,
          cpoly_far_dmax);
      return {weight * lk, weight * d_lk_d_dist};
    }

    auto const close = lk_close_range<Real>(lj_sigma_ij, is_cc_pair);
    if (dist > close.upper) {
      auto f_desolv_at_dist = f_desolv<Real>::V_dV_precomputed(
          dist, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);
      lk = f_desolv_at_dist.V;
      d_lk_d_dist = f_desolv_at_dist.dV_ddist;
    } else if (dist > close.lower) {
      auto f_desolv_at_dmax = f_desolv<Real>::V_dV_precomputed(
          close.upper, lj_radius_i, lk_coeff_i, lk_inv_lambda2_i, lk_volume_j);
      tie(lk, d_lk_d_dist) = interpolate_V_dV<Real>(
          dist,
          close.lower,
          f_desolv<Real>::V_precomputed(
              close.minimum,
              lj_radius_i,
              lk_coeff_i,
              lk_inv_lambda2_i,
              lk_volume_j),
          0.0,
          close.upper,
          f_desolv_at_dmax.V,
          f_desolv_at_dmax.dV_ddist);
    } else {
      lk = f_desolv<Real>::V_precomputed(
          close.minimum,
          lj_radius_i,
          lk_coeff_i,
          lk_inv_lambda2_i,
          lk_volume_j);
      d_lk_d_dist = 0;
    }

    return {weight * lk, weight * d_lk_d_dist};
  }
};

template <typename Real>
struct lk_isotropic_score {
  using V_dV_t = typename lk_isotropic_pair<Real>::V_dV_t;

  static def V(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> Real {
    if (bonded_path_length < Real(4)) {
      return 0.0;
    }
    if (dist > global.max_dis) {
      return 0.0;
    }

    Real cpoly_far_dmax = global.max_dis;
    Real cpoly_far_dmin = global.max_dis - Real(1.5);

    Real weight = connectivity_weight<Real>(bonded_path_length);

    Real lk;
    if (dist > cpoly_far_dmin) {
      auto f_ij = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          i.lj_radius,
          i.lk_coeff,
          i.lk_inv_lambda2,
          j.lk_volume);
      auto f_ji = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          j.lj_radius,
          j.lk_coeff,
          j.lk_inv_lambda2,
          i.lk_volume);
      lk = interpolate_to_zero(
          dist,
          cpoly_far_dmin,
          f_ij.V + f_ji.V,
          f_ij.dV_ddist + f_ji.dV_ddist,
          cpoly_far_dmax);
      return weight * lk;
    }

    Real lj_sigma_ij = lj_sigma<Real>(i, j, global);

    bool is_cc_pair = ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
                       & LJLK_FLAG_IS_CARBON_LK)
                      != 0u;
    auto const close = lk_close_range<Real>(lj_sigma_ij, is_cc_pair);
    if (dist > close.upper) {
      lk = f_desolv<Real>::V_precomputed(
               dist, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume)
           + f_desolv<Real>::V_precomputed(
               dist, j.lj_radius, j.lk_coeff, j.lk_inv_lambda2, i.lk_volume);
    } else if (dist > close.lower) {
      auto f_ij_max = f_desolv<Real>::V_dV_precomputed(
          close.upper, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
      auto f_ji_max = f_desolv<Real>::V_dV_precomputed(
          close.upper, j.lj_radius, j.lk_coeff, j.lk_inv_lambda2, i.lk_volume);
      Real f_min = f_desolv<Real>::V_precomputed(
                       close.minimum,
                       i.lj_radius,
                       i.lk_coeff,
                       i.lk_inv_lambda2,
                       j.lk_volume)
                   + f_desolv<Real>::V_precomputed(
                       close.minimum,
                       j.lj_radius,
                       j.lk_coeff,
                       j.lk_inv_lambda2,
                       i.lk_volume);
      lk = interpolate<Real>(
          dist,
          close.lower,
          f_min,
          0.0,
          close.upper,
          f_ij_max.V + f_ji_max.V,
          f_ij_max.dV_ddist + f_ji_max.dV_ddist);
    } else {
      lk = f_desolv<Real>::V_precomputed(
               close.minimum,
               i.lj_radius,
               i.lk_coeff,
               i.lk_inv_lambda2,
               j.lk_volume)
           + f_desolv<Real>::V_precomputed(
               close.minimum,
               j.lj_radius,
               j.lk_coeff,
               j.lk_inv_lambda2,
               i.lk_volume);
    }
    return weight * lk;
  }

  static def V_dV(
      Real dist,
      Real bonded_path_length,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) i,
      TMOL_DEVICE_REF(LJLKTypeParams<Real> const) j,
      LJGlobalParams<Real> global) -> V_dV_t {
    if (bonded_path_length < Real(4)) {
      return {0.0, 0.0};
    }
    if (dist > global.max_dis) {
      return {0.0, 0.0};
    }

    Real cpoly_far_dmax = global.max_dis;
    Real cpoly_far_dmin = global.max_dis - Real(1.5);
    Real weight = connectivity_weight<Real>(bonded_path_length);

    Real lk, d_lk_d_dist;
    if (dist > cpoly_far_dmin) {
      auto f_ij = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          i.lj_radius,
          i.lk_coeff,
          i.lk_inv_lambda2,
          j.lk_volume);
      auto f_ji = f_desolv<Real>::V_dV_precomputed(
          cpoly_far_dmin,
          j.lj_radius,
          j.lk_coeff,
          j.lk_inv_lambda2,
          i.lk_volume);
      tie(lk, d_lk_d_dist) = interpolate_to_zero_V_dV(
          dist,
          cpoly_far_dmin,
          f_ij.V + f_ji.V,
          f_ij.dV_ddist + f_ji.dV_ddist,
          cpoly_far_dmax);
      return {weight * lk, weight * d_lk_d_dist};
    }

    Real lj_sigma_ij = lj_sigma<Real>(i, j, global);
    bool is_cc_pair = ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
                       & LJLK_FLAG_IS_CARBON_LK)
                      != 0u;
    auto const close = lk_close_range<Real>(lj_sigma_ij, is_cc_pair);
    if (dist > close.upper) {
      auto f_ij = f_desolv<Real>::V_dV_precomputed(
          dist, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
      auto f_ji = f_desolv<Real>::V_dV_precomputed(
          dist, j.lj_radius, j.lk_coeff, j.lk_inv_lambda2, i.lk_volume);
      lk = f_ij.V + f_ji.V;
      d_lk_d_dist = f_ij.dV_ddist + f_ji.dV_ddist;
    } else if (dist > close.lower) {
      auto f_ij_max = f_desolv<Real>::V_dV_precomputed(
          close.upper, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
      auto f_ji_max = f_desolv<Real>::V_dV_precomputed(
          close.upper, j.lj_radius, j.lk_coeff, j.lk_inv_lambda2, i.lk_volume);
      Real f_min = f_desolv<Real>::V_precomputed(
                       close.minimum,
                       i.lj_radius,
                       i.lk_coeff,
                       i.lk_inv_lambda2,
                       j.lk_volume)
                   + f_desolv<Real>::V_precomputed(
                       close.minimum,
                       j.lj_radius,
                       j.lk_coeff,
                       j.lk_inv_lambda2,
                       i.lk_volume);
      tie(lk, d_lk_d_dist) = interpolate_V_dV<Real>(
          dist,
          close.lower,
          f_min,
          0.0,
          close.upper,
          f_ij_max.V + f_ji_max.V,
          f_ij_max.dV_ddist + f_ji_max.dV_ddist);
    } else {
      lk = f_desolv<Real>::V_precomputed(
               close.minimum,
               i.lj_radius,
               i.lk_coeff,
               i.lk_inv_lambda2,
               j.lk_volume)
           + f_desolv<Real>::V_precomputed(
               close.minimum,
               j.lj_radius,
               j.lk_coeff,
               j.lk_inv_lambda2,
               i.lk_volume);
      d_lk_d_dist = 0;
    }
    return {weight * lk, weight * d_lk_d_dist};
  }
};

#undef def

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
