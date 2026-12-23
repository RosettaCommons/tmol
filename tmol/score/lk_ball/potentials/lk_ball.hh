#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

#include "params_types.hh"

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

using tmol::score::common::WorkgroupLane;

using tmol::portable::Vec;

enum lk_ball_score_type {
  w_lk_ball_iso = 0,
  w_lk_ball,
  w_lk_bridge,
  w_lk_bridge_uncpl,
  n_lk_ball_score_types  // keep this last
};

#define def auto TMOL_HOST_DEVICE_FUNC

// fd  these could be exposed as global parameters
//
// Spelled as functions rather than `static constexpr Real` members: Metal
// requires every program-scope variable to live in the `constant` address
// space, and a static data member of a class template is program scope. A
// static member function returning the literal costs nothing after inlining
// and needs no address space. See traits.hh for the same problem solved with
// enumerators, which only works for integral types.
template <typename Real>
struct lkball_globals {
  static TMOL_HOST_DEVICE_FUNC Real overlap_gap_A2() { return Real(0.5); }
  static TMOL_HOST_DEVICE_FUNC Real overlap_width_A2() { return Real(2.6); }
  static TMOL_HOST_DEVICE_FUNC Real angle_overlap_A2() {
    return Real(2.8) * overlap_width_A2();
  }
  static TMOL_HOST_DEVICE_FUNC Real ramp_width_A2() { return Real(3.709); }
};

template <typename Real, int MAX_WATER>
struct lk_fraction {
  typedef tmol::portable::Vec<Real, 3> Real3;
  typedef tmol::portable::Mat<Real, MAX_WATER, 3> WatersMat;

  struct dV_t {
    WatersMat dWI;
    Real3 dJ;

    def astuple() { return make_tuple(dWI, dJ); }

    static def Zero() -> dV_t { return {WatersMat::Zero(), Real3::Zero()}; }
  };

  struct V_dV_t {
    Real V;
    dV_t dV;
  };

  static TMOL_HOST_DEVICE_FUNC Real ramp_width_A2() {
    return lkball_globals<Real>::ramp_width_A2();
  }

  static def square(Real v) -> Real { return v * v; }

  static def V(WatersMat WI, Real3 J, Real lj_radius_j) -> Real {
    Real d2_low = square(Real(1.4) + lj_radius_j) - ramp_width_A2();
    if (d2_low < 0.0) d2_low = 0.0;

    Real wted_d2_delta = 0;
    for (int w = 0; w < MAX_WATER; ++w) {
      if (tmol::portable::math::isnan(WI(w, 0))) continue;
      Real d2_delta = (J - WI.row(w)).squaredNorm() - d2_low;
      wted_d2_delta += tmol::portable::math::fast_exp(-d2_delta);
    }

    // The piecewise ramp is already clamped when the exponential sum lies
    // outside (exp(-ramp_width_A2()), 1). Avoid a logarithm in those common
    // cases.
    if (wted_d2_delta >= Real(1)) return Real(1);
    if (wted_d2_delta <= tmol::portable::math::fast_exp(-ramp_width_A2()))
      return Real(0);
    wted_d2_delta = -tmol::portable::math::fast_log(wted_d2_delta);

    // The clamps above imply 0 < wted_d2_delta < ramp_width_A2().
    return square(1 - square(wted_d2_delta / ramp_width_A2()));
  }

  static def V_dV(WatersMat WI, Real3 J, Real lj_radius_j) -> V_dV_t {
    Real d2_low = square(Real(1.4) + lj_radius_j) - ramp_width_A2();
    if (d2_low < 0.0) d2_low = 0.0;

    Real wted_d2_delta = 0.0;
    Real3 d_wted_d2_delta_d_J = Real3::Zero();
    WatersMat d_wted_d2_delta_d_WI = WatersMat::Zero();

    for (int w = 0; w < MAX_WATER; ++w) {
      if (tmol::portable::math::isnan(WI(w, 0))) continue;
      Real3 delta_Jw = J - WI.row(w);
      Real d2_delta = delta_Jw.squaredNorm() - d2_low;
      Real exp_d2_delta = tmol::portable::math::fast_exp(-d2_delta);

      wted_d2_delta += exp_d2_delta;
      d_wted_d2_delta_d_J += exp_d2_delta * delta_Jw;
      tmol::portable::row_ref(d_wted_d2_delta_d_WI, w) =
          -exp_d2_delta * delta_Jw;
    }

    Real const exp_sum = wted_d2_delta;
    if (exp_sum >= Real(1)) {
      return V_dV_t{Real(1), dV_t::Zero()};
    }
    if (exp_sum <= tmol::portable::math::fast_exp(-ramp_width_A2())) {
      return V_dV_t{Real(0), dV_t::Zero()};
    }
    wted_d2_delta = -tmol::portable::math::fast_log(wted_d2_delta);

    // The clamps above imply 0 < wted_d2_delta < ramp_width_A2().
    Real frac = square(1 - square(wted_d2_delta / ramp_width_A2()));
    Real dfrac_dwted_d2 = Real(-4) * wted_d2_delta
                          * (square(ramp_width_A2()) - square(wted_d2_delta))
                          / square(square(ramp_width_A2()));
    Real const derivative_scale = 2 * dfrac_dwted_d2 / exp_sum;
    return V_dV_t{
        frac,
        dV_t{
            d_wted_d2_delta_d_WI * derivative_scale,
            d_wted_d2_delta_d_J * derivative_scale}};
  }

  static def dV(WatersMat WI, Real3 J, Real lj_radius_j) -> dV_t {
    return V_dV(WI, J, lj_radius_j).dV;
  }
};

template <typename Real, int MAX_WATER>
struct lk_bridge_fraction {
  typedef tmol::portable::Vec<Real, 3> Real3;
  typedef tmol::portable::Mat<Real, MAX_WATER, 3> WatersMat;

  struct dV_t {
    Real3 dI;
    Real3 dJ;
    WatersMat dWI;
    WatersMat dWJ;

    def astuple() { return make_tuple(dI, dJ, dWI, dWJ); }

    static def Zero() -> dV_t {
      return dV_t{
          Real3::Zero(), Real3::Zero(), WatersMat::Zero(), WatersMat::Zero()};
    }
  };

  struct V_dV_t {
    Real V;
    dV_t dV;
  };

  static TMOL_HOST_DEVICE_FUNC Real ramp_width_A2() {
    return lkball_globals<Real>::ramp_width_A2();
  }
  static TMOL_HOST_DEVICE_FUNC Real overlap_gap_A2() {
    return lkball_globals<Real>::overlap_gap_A2();
  }
  static TMOL_HOST_DEVICE_FUNC Real overlap_width_A2() {
    return lkball_globals<Real>::overlap_width_A2();
  }
  static TMOL_HOST_DEVICE_FUNC Real angle_overlap_A2() {
    return lkball_globals<Real>::angle_overlap_A2();
  }

  static def square(Real v) -> Real { return v * v; }

  static def V(
      Real3 I, Real3 J, WatersMat WI, WatersMat WJ, Real lkb_water_dist)
      -> Real {
    // The bridge score has compact support in the base-atom separation. Test
    // that inexpensive condition before evaluating any water-pair exponentials.
    Real overlap_target_len2 = Real(8) / Real(3) * square(lkb_water_dist);
    Real overlap_len2 = (I - J).squaredNorm();
    Real base_delta = fabs(overlap_len2 - overlap_target_len2);
    if (base_delta > angle_overlap_A2()) return Real(0);
    Real anglefrac = square(1 - square(base_delta / angle_overlap_A2()));

    // water overlap
    Real wted_d2_delta = 0.0;
    for (int wi = 0; wi < MAX_WATER; wi++) {
      if (tmol::portable::math::isnan(WI(wi, 0))) continue;
      for (int wj = 0; wj < MAX_WATER; wj++) {
        if (tmol::portable::math::isnan(WJ(wj, 0))) continue;
        Real d2_delta =
            (WI.row(wi) - WJ.row(wj)).squaredNorm() - overlap_gap_A2();
        wted_d2_delta += tmol::portable::math::fast_exp(-d2_delta);
      }
    }
    Real overlapfrac;
    if (wted_d2_delta <= tmol::portable::math::fast_exp(-overlap_width_A2())) {
      overlapfrac = 0;
    } else if (wted_d2_delta >= Real(1)) {
      overlapfrac = 1;
    } else {
      wted_d2_delta = -tmol::portable::math::fast_log(wted_d2_delta);
      // square-square -> 1 as x -> 0
      overlapfrac = square(1 - square(wted_d2_delta / overlap_width_A2()));
    }
    return overlapfrac * anglefrac;
  }

  static def V_dV(
      Real3 I, Real3 J, WatersMat WI, WatersMat WJ, Real lkb_water_dist)
      -> V_dV_t {
    // Reject geometrically impossible bridges before the water-overlap loop.
    Real overlap_target_len2 = Real(8) / Real(3) * square(lkb_water_dist);
    Real3 delta_ij = I - J;
    Real overlap_len2 = delta_ij.squaredNorm();
    Real base_delta = overlap_len2 - overlap_target_len2;
    if (tmol::portable::math::abs(base_delta) > angle_overlap_A2()) {
      return V_dV_t{Real(0), dV_t::Zero()};
    }
    Real3 d_wted_d2_delta_d_I = Real(2) * delta_ij;
    Real3 d_wted_d2_delta_d_J = Real(-2) * delta_ij;
    Real anglefrac = square(1 - square(base_delta / angle_overlap_A2()));
    Real d_anglefrac_d_base_delta =
        tmol::portable::math::abs(base_delta) > 0.0
            ? Real(-4) * base_delta
                  * (square(angle_overlap_A2()) - square(base_delta))
                  / square(square(angle_overlap_A2()))
            : Real(0);

    Real wted_d2_delta = 0.0;

    WatersMat d_wted_d2_delta_d_WI = WatersMat::Zero();
    WatersMat d_wted_d2_delta_d_WJ = WatersMat::Zero();

    for (int wi = 0; wi < MAX_WATER; wi++) {
      if (tmol::portable::math::isnan(WI(wi, 0))) continue;
      for (int wj = 0; wj < MAX_WATER; wj++) {
        if (tmol::portable::math::isnan(WJ(wj, 0))) continue;
        Real3 delta_ij = WI.row(wi) - WJ.row(wj);
        Real d2_delta = delta_ij.squaredNorm() - overlap_gap_A2();
        Real exp_d2_delta = tmol::portable::math::fast_exp(-d2_delta);

        tmol::portable::row_ref(d_wted_d2_delta_d_WI, wi) +=
            exp_d2_delta * delta_ij;
        tmol::portable::row_ref(d_wted_d2_delta_d_WJ, wj) -=
            exp_d2_delta * delta_ij;

        wted_d2_delta += exp_d2_delta;
      }
    }

    Real const exp_sum = wted_d2_delta;

    Real overlapfrac;
    Real d_overlapfrac_d_wted_d2;

    if (exp_sum <= tmol::portable::math::fast_exp(-overlap_width_A2())) {
      return V_dV_t{Real(0), dV_t::Zero()};
    } else if (exp_sum >= Real(1)) {
      overlapfrac = 1;
      d_overlapfrac_d_wted_d2 = 0;
    } else {
      wted_d2_delta = -tmol::portable::math::fast_log(wted_d2_delta);
      overlapfrac = square(1 - square(wted_d2_delta / overlap_width_A2()));
      d_overlapfrac_d_wted_d2 =
          Real(-4) * wted_d2_delta
          * (square(overlap_width_A2()) - square(wted_d2_delta))
          / square(square(overlap_width_A2()));
    }

    Real const water_derivative_scale =
        exp_sum != 0 ? 2 * anglefrac * d_overlapfrac_d_wted_d2 / exp_sum
                     : Real(0);
    return V_dV_t{
        overlapfrac * anglefrac,
        dV_t{
            overlapfrac * d_anglefrac_d_base_delta * d_wted_d2_delta_d_I,
            overlapfrac * d_anglefrac_d_base_delta * d_wted_d2_delta_d_J,
            water_derivative_scale * d_wted_d2_delta_d_WI,
            water_derivative_scale * d_wted_d2_delta_d_WJ}};
  }

  static def dV(
      Real3 I, Real3 J, WatersMat WI, WatersMat WJ, Real lkb_water_dist)
      -> dV_t {
    return V_dV(I, J, WI, WJ, lkb_water_dist).dV;
  }
};

template <typename Real>
struct lk_ball_Vt {
  Real lkball_iso;
  Real lkball;
  Real lkbridge;
  Real lkbridge_uncpl;
};

template <typename Real>
struct lk_ball_dV_dReal3 {
  typedef tmol::portable::Vec<Real, 3> Real3;

  Real3 d_lkball_iso;
  Real3 d_lkball;
  Real3 d_lkbridge;
  Real3 d_lkbridge_uncpl;

  static def Zero() -> lk_ball_dV_dReal3 {
    return {Real3::Zero(), Real3::Zero(), Real3::Zero(), Real3::Zero()};
  }
};

template <typename Real, int MAX_WATER>
struct lk_ball_dV_dWater {
  typedef tmol::portable::Mat<Real, MAX_WATER, 3> WatersMat;

  WatersMat d_lkball_iso;
  WatersMat d_lkball;
  WatersMat d_lkbridge;
  WatersMat d_lkbridge_uncpl;

  static def Zero() -> lk_ball_dV_dWater {
    return {
        WatersMat::Zero(),
        WatersMat::Zero(),
        WatersMat::Zero(),
        WatersMat::Zero()};
  }
};

template <typename Real, int MAX_WATER>
struct lk_ball_dVt {
  lk_ball_dV_dReal3<Real> dI;
  lk_ball_dV_dReal3<Real> dJ;
  lk_ball_dV_dWater<Real, MAX_WATER> dWI;
  lk_ball_dV_dWater<Real, MAX_WATER> dWJ;

  static def Zero() -> lk_ball_dVt {
    return {
        lk_ball_dV_dReal3<Real>::Zero(),
        lk_ball_dV_dReal3<Real>::Zero(),
        lk_ball_dV_dWater<Real, MAX_WATER>::Zero(),
        lk_ball_dV_dWater<Real, MAX_WATER>::Zero()};
  }
};

template <typename Real, int MAX_WATER>
struct lk_ball_weighted_dVt {
  typedef tmol::portable::Vec<Real, 3> Real3;
  typedef tmol::portable::Mat<Real, MAX_WATER, 3> WatersMat;

  Real3 dI;
  Real3 dJ;
  WatersMat dWI;
  WatersMat dWJ;
  Real weighted_V;

  static def Zero() -> lk_ball_weighted_dVt {
    return {
        Real3::Zero(),
        Real3::Zero(),
        WatersMat::Zero(),
        WatersMat::Zero(),
        Real(0)};
  }
};

template <typename Real, int MAX_WATER>
struct lk_ball_score {
  typedef tmol::portable::Vec<Real, 3> Real3;
  typedef tmol::portable::Mat<Real, MAX_WATER, 3> WatersMat;

  static def has_water(TMOL_THREAD WatersMat const& waters) -> bool {
    for (int w = 0; w < MAX_WATER; ++w) {
      if (!tmol::portable::math::isnan(waters(w, 0))) return true;
    }
    return false;
  }

  static def V(
      Real3 I,
      Real3 J,
      TMOL_THREAD WatersMat const& WI,
      TMOL_THREAD WatersMat const& WJ,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global) -> lk_ball_Vt<Real> {
    using tmol::score::common::distance;
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;

    // No j-against-i score if I has no attached waters.
    if (!has_water(WI)) {
      return {0, 0, 0, 0};
    }

    Real sigma = lj_sigma<Real>(i, j, global);

    Real dist = distance<Real>::V(I, J);

    Real lk_iso_IJ = lk_isotropic_pair<Real>::V(
        dist,
        bonded_path_length,
        sigma,
        i.lj_radius,
        j.lk_volume,
        i.lk_coeff,
        i.lk_inv_lambda2,
        global.distance_threshold,
        ((tmol::score::ljlk::potentials::ljlk_flag_bits(i.flags)
          & tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags))
         & tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
            != 0u);
    Real frac_IJ_desolv = lk_fraction<Real, MAX_WATER>::V(WI, J, j.lj_radius);

    Real frac_IJ_water_overlap;
    if ((tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags)
         & (tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR
            | tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      frac_IJ_water_overlap = lk_bridge_fraction<Real, MAX_WATER>::V(
          I, J, WI, WJ, global.lkb_water_dist);
    } else {
      frac_IJ_water_overlap = 0.0;
    }

    return lk_ball_Vt<Real>{
        lk_iso_IJ,
        lk_iso_IJ * frac_IJ_desolv,
        lk_iso_IJ * frac_IJ_water_overlap,
        frac_IJ_water_overlap / 2,
    };
  }

  static def dV(
      Real3 I,
      Real3 J,
      TMOL_THREAD WatersMat const& WI,
      TMOL_THREAD WatersMat const& WJ,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global) -> lk_ball_dVt<Real, MAX_WATER> {
    using tmol::score::common::distance;
    using tmol::score::common::get;
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;

    // No j-against-i score if I has no attached waters.
    if (!has_water(WI)) {
      return lk_ball_dVt<Real, MAX_WATER>::Zero();
    }

    Real sigma = lj_sigma<Real>(i, j, global);

    auto _dist = distance<Real>::V_dV(I, J);
    Real dist = _dist.V;
    Real3 d_dist_dI = _dist.dV_dA;
    Real3 d_dist_dJ = _dist.dV_dB;

    auto lk_iso_IJ = lk_isotropic_pair<Real>::V_dV(
        dist,
        bonded_path_length,
        sigma,
        i.lj_radius,
        j.lk_volume,
        i.lk_coeff,
        i.lk_inv_lambda2,
        global.distance_threshold,
        ((tmol::score::ljlk::potentials::ljlk_flag_bits(i.flags)
          & tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags))
         & tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
            != 0u);

    auto const frac_IJ_desolv =
        lk_fraction<Real, MAX_WATER>::V_dV(WI, J, j.lj_radius);

    typename lk_bridge_fraction<Real, MAX_WATER>::V_dV_t frac_IJ_water_overlap;
    if ((tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags)
         & (tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR
            | tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      frac_IJ_water_overlap = lk_bridge_fraction<Real, MAX_WATER>::V_dV(
          I, J, WI, WJ, global.lkb_water_dist);
    } else {
      frac_IJ_water_overlap = {0.0, decltype(frac_IJ_water_overlap.dV)::Zero()};
    }

    Real3 d_lk_iso_IJ_dI = lk_iso_IJ.dV_ddist * d_dist_dI;
    Real3 d_lk_iso_IJ_dJ = lk_iso_IJ.dV_ddist * d_dist_dJ;

    return lk_ball_dVt<Real, MAX_WATER>{
        // dI
        lk_ball_dV_dReal3<Real>{
            d_lk_iso_IJ_dI,
            // d(lk_iso_IJ.V * frac_IJ_desolv)
            // d(frac_IJ_desolv)/dI == 0
            d_lk_iso_IJ_dI * frac_IJ_desolv.V,
            // d(lk_iso_IJ.V * frac_IJ_water_overlap)
            d_lk_iso_IJ_dI * frac_IJ_water_overlap.V
                + lk_iso_IJ.V * frac_IJ_water_overlap.dV.dI,
            // d(frac_IJ_water_overlap / 2)
            frac_IJ_water_overlap.dV.dI / 2,
        },
        // dJ
        lk_ball_dV_dReal3<Real>{
            // d(lk_iso_IJ.V)
            d_lk_iso_IJ_dJ,
            // d(lk_iso_IJ.V * frac_IJ_desolv)
            d_lk_iso_IJ_dJ * frac_IJ_desolv.V
                + lk_iso_IJ.V * frac_IJ_desolv.dV.dJ,
            // d(lk_iso_IJ.V * frac_IJ_water_overlap)
            d_lk_iso_IJ_dJ * frac_IJ_water_overlap.V
                + lk_iso_IJ.V * frac_IJ_water_overlap.dV.dJ,
            // d(frac_IJ_water_overlap / 2)
            frac_IJ_water_overlap.dV.dJ / 2,
        },
        // dWI
        lk_ball_dV_dWater<Real, MAX_WATER>{
            // d(lk_iso_IJ.V)
            WatersMat::Zero(),

            // d(lk_iso_IJ.V * frac_IJ_desolv)
            // d(lk_iso_IJ.V)/dWI == 0
            lk_iso_IJ.V * frac_IJ_desolv.dV.dWI,

            // d(lk_iso_IJ.V * frac_IJ_water_overlap)
            // d(lk_iso_IJ.V)/dWI == 0
            lk_iso_IJ.V * frac_IJ_water_overlap.dV.dWI,

            // d(frac_IJ_water_overlap / 2)
            frac_IJ_water_overlap.dV.dWI / 2},
        // dWJ
        lk_ball_dV_dWater<Real, MAX_WATER>{
            // d(lk_iso_IJ.V)
            WatersMat::Zero(),

            // d(lk_iso_IJ.V * frac_IJ_desolv)
            WatersMat::Zero(),

            // d(lk_iso_IJ.V * frac_IJ_water_overlap)
            // d(lk_iso_IJ.V)/dWJ == 0
            lk_iso_IJ.V * frac_IJ_water_overlap.dV.dWJ,

            // d(frac_IJ_water_overlap / 2)
            frac_IJ_water_overlap.dV.dWJ / 2}};
  }

  template <bool UseSharedScratch = false>
  static def weighted_dV(
      Real3 I,
      Real3 J,
      TMOL_THREAD WatersMat const& WI,
      TMOL_THREAD WatersMat const& WJ,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global,
      Vec<Real, 4> weights) -> lk_ball_weighted_dVt<Real, MAX_WATER> {
    using tmol::score::common::distance;
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;

    if (!has_water(WI)) {
      return lk_ball_weighted_dVt<Real, MAX_WATER>::Zero();
    }

    Real const sigma = lj_sigma<Real>(i, j, global);
    auto const dist = distance<Real>::V_dV(I, J);
    auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
        dist.V,
        bonded_path_length,
        sigma,
        i.lj_radius,
        j.lk_volume,
        i.lk_coeff,
        i.lk_inv_lambda2,
        global.distance_threshold,
        ((tmol::score::ljlk::potentials::ljlk_flag_bits(i.flags)
          & tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags))
         & tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
            != 0u);

    auto frac_desolv = lk_fraction<Real, MAX_WATER>::V_dV(WI, J, j.lj_radius);

    typename lk_bridge_fraction<Real, MAX_WATER>::V_dV_t frac_bridge;
    if ((tmol::score::ljlk::potentials::ljlk_flag_bits(j.flags)
         & (tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR
            | tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      frac_bridge = lk_bridge_fraction<Real, MAX_WATER>::V_dV(
          I, J, WI, WJ, global.lkb_water_dist);
    } else {
      frac_bridge = {0.0, decltype(frac_bridge.dV)::Zero()};
    }

    Real const iso_scale = weights[w_lk_ball_iso]
                           + weights[w_lk_ball] * frac_desolv.V
                           + weights[w_lk_bridge] * frac_bridge.V;
    Real const bridge_scale = weights[w_lk_bridge] * lk_iso.V
                              + weights[w_lk_bridge_uncpl] * Real(0.5);
    Real3 const d_iso_dI = lk_iso.dV_ddist * dist.dV_dA;

    Real const weighted_V =
        lk_iso.V * iso_scale
        + weights[w_lk_bridge_uncpl] * Real(0.5) * frac_bridge.V;

    return lk_ball_weighted_dVt<Real, MAX_WATER>{
        d_iso_dI * iso_scale + frac_bridge.dV.dI * bridge_scale,
        -d_iso_dI * iso_scale
            + frac_desolv.dV.dJ * (weights[w_lk_ball] * lk_iso.V)
            + frac_bridge.dV.dJ * bridge_scale,
        frac_desolv.dV.dWI * (weights[w_lk_ball] * lk_iso.V)
            + frac_bridge.dV.dWI * bridge_scale,
        frac_bridge.dV.dWJ * bridge_scale,
        weighted_V};
  }

  // Register-lean streaming forward evaluation: reads waters directly from
  // water_coords without materializing WatersMat arrays in thread registers.
  static def eval_V_stream(
      Real3 I,
      Real3 J,
      Real dist2,
      TMOL_DEVICE_PTR(Real) wi_coords,
      int wi_base,
      TMOL_DEVICE_PTR(Real) wj_coords,
      int wj_base,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global) -> lk_ball_Vt<Real> {
    using tmol::score::common::coord_from_shared;
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::ljlk_flag_bits;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;
    auto sq = [](Real v) { return v * v; };

    Real const rw = lkball_globals<Real>::ramp_width_A2();
    Real d2_low = sq(Real(1.4) + j.lj_radius) - rw;
    if (d2_low < Real(0)) d2_low = Real(0);

    bool has_w = false;
    Real desolv_exp_sum = Real(0);
    for (int w = 0; w < MAX_WATER; ++w) {
      Real3 const W = coord_from_shared(wi_coords, wi_base + w);
      if (tmol::portable::math::isnan(W[0])) continue;
      has_w = true;
      Real const d2_delta = (J - W).squaredNorm() - d2_low;
      desolv_exp_sum += tmol::portable::math::fast_exp(-d2_delta);
    }
    if (!has_w) return {Real(0), Real(0), Real(0), Real(0)};

    Real const sigma = lj_sigma<Real>(i, j, global);
    Real const dist = tmol::portable::math::sqrt(dist2);
    Real const lk_iso_IJ = lk_isotropic_pair<Real>::V(
        dist,
        bonded_path_length,
        sigma,
        i.lj_radius,
        j.lk_volume,
        i.lk_coeff,
        i.lk_inv_lambda2,
        global.distance_threshold,
        ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
         & LJLK_FLAG_IS_CARBON_LK)
            != 0u);

    Real frac_desolv = Real(0);
    if (desolv_exp_sum >= Real(1)) {
      frac_desolv = Real(1);
    } else if (desolv_exp_sum > tmol::portable::math::fast_exp(-rw)) {
      Real const wd2 = -tmol::portable::math::fast_log(desolv_exp_sum);
      frac_desolv = sq(Real(1) - sq(wd2 / rw));
    }

    Real frac_bridge = Real(0);
    if ((ljlk_flag_bits(j.flags) & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      Real const ao = lkball_globals<Real>::angle_overlap_A2();
      Real const target_len2 = Real(8) / Real(3) * sq(global.lkb_water_dist);
      Real const base_delta = tmol::portable::math::abs(dist2 - target_len2);
      if (base_delta <= ao) {
        Real const og = lkball_globals<Real>::overlap_gap_A2();
        Real const ow = lkball_globals<Real>::overlap_width_A2();
        Real b_exp_sum = Real(0);
        for (int wi = 0; wi < MAX_WATER; ++wi) {
          Real3 const WI = coord_from_shared(wi_coords, wi_base + wi);
          if (tmol::portable::math::isnan(WI[0])) continue;
          for (int wj = 0; wj < MAX_WATER; ++wj) {
            Real3 const WJ = coord_from_shared(wj_coords, wj_base + wj);
            if (tmol::portable::math::isnan(WJ[0])) continue;
            b_exp_sum += tmol::portable::math::fast_exp(
                -((WI - WJ).squaredNorm() - og));
          }
        }
        if (b_exp_sum > tmol::portable::math::fast_exp(-ow)) {
          Real const anglefrac = sq(Real(1) - sq(base_delta / ao));
          Real overlapfrac = Real(1);
          if (b_exp_sum < Real(1)) {
            Real const wd2 = -tmol::portable::math::fast_log(b_exp_sum);
            overlapfrac = sq(Real(1) - sq(wd2 / ow));
          }
          frac_bridge = overlapfrac * anglefrac;
        }
      }
    }

    return lk_ball_Vt<Real>{
        lk_iso_IJ,
        lk_iso_IJ * frac_desolv,
        lk_iso_IJ * frac_bridge,
        frac_bridge * Real(0.5)};
  }

  // Register-lean streaming backward evaluation: computes scalar desolvation
  // and bridge terms without keeping WatersMat arrays live in registers,
  // scattering water gradients directly through add_dWI / add_dWJ.
  template <typename AddWI, typename AddWJ>
  static def eval_weighted_dV_stream(
      Real3 I,
      Real3 J,
      Real dist2,
      TMOL_DEVICE_PTR(Real) wi_coords,
      int wi_base,
      TMOL_DEVICE_PTR(Real) wj_coords,
      int wj_base,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global,
      Vec<Real, 4> weights,
      TMOL_THREAD Real3& dI_out,
      TMOL_THREAD Real3& dJ_out,
      TMOL_THREAD AddWI const& add_dWI,
      TMOL_THREAD AddWJ const& add_dWJ) -> Real {
    using tmol::score::common::coord_from_shared;
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::ljlk_flag_bits;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;
    auto sq = [](Real v) { return v * v; };

    dI_out = Real3::Zero();
    dJ_out = Real3::Zero();

    Real const rw = lkball_globals<Real>::ramp_width_A2();
    Real d2_low = sq(Real(1.4) + j.lj_radius) - rw;
    if (d2_low < Real(0)) d2_low = Real(0);

    bool has_w = false;
    Real desolv_exp_sum = Real(0);
    for (int w = 0; w < MAX_WATER; ++w) {
      Real3 const W = coord_from_shared(wi_coords, wi_base + w);
      if (tmol::portable::math::isnan(W[0])) continue;
      has_w = true;
      Real const d2_delta = (J - W).squaredNorm() - d2_low;
      desolv_exp_sum += tmol::portable::math::fast_exp(-d2_delta);
    }
    if (!has_w) return Real(0);

    Real const sigma = lj_sigma<Real>(i, j, global);
    Real3 const delta_ij = I - J;
    Real const dist = tmol::portable::math::sqrt(dist2);
    Real3 const d_dist_dI = delta_ij * (Real(1) / dist);
    auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
        dist,
        bonded_path_length,
        sigma,
        i.lj_radius,
        j.lk_volume,
        i.lk_coeff,
        i.lk_inv_lambda2,
        global.distance_threshold,
        ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
         & LJLK_FLAG_IS_CARBON_LK)
            != 0u);

    Real frac_desolv = Real(0);
    Real desolv_dscale = Real(0);
    if (desolv_exp_sum >= Real(1)) {
      frac_desolv = Real(1);
    } else if (desolv_exp_sum > tmol::portable::math::fast_exp(-rw)) {
      Real const wd2 = -tmol::portable::math::fast_log(desolv_exp_sum);
      Real const rw2 = sq(rw);
      Real const wd2_2 = sq(wd2);
      frac_desolv = sq(Real(1) - wd2_2 / rw2);
      Real const dfrac = Real(-4) * wd2 * (rw2 - wd2_2) / sq(rw2);
      desolv_dscale = Real(2) * dfrac / desolv_exp_sum;
    }

    Real const w_ball_iso = weights[w_lk_ball] * lk_iso.V;
    if (desolv_dscale != Real(0) && w_ball_iso != Real(0)) {
      Real const sc = w_ball_iso * desolv_dscale;
      for (int w = 0; w < MAX_WATER; ++w) {
        Real3 const W = coord_from_shared(wi_coords, wi_base + w);
        if (tmol::portable::math::isnan(W[0])) continue;
        Real3 const delta = J - W;
        Real const e =
            tmol::portable::math::fast_exp(-(delta.squaredNorm() - d2_low));
        Real3 const g = (sc * e) * delta;
        dJ_out += g;
        add_dWI(w, -g);
      }
    }

    Real frac_bridge = Real(0);
    if ((ljlk_flag_bits(j.flags) & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      Real const ao = lkball_globals<Real>::angle_overlap_A2();
      Real const target_len2 = Real(8) / Real(3) * sq(global.lkb_water_dist);
      Real const base_delta = dist2 - target_len2;
      if (tmol::portable::math::abs(base_delta) <= ao) {
        Real const og = lkball_globals<Real>::overlap_gap_A2();
        Real const ow = lkball_globals<Real>::overlap_width_A2();
        Real b_exp_sum = Real(0);
        for (int wi = 0; wi < MAX_WATER; ++wi) {
          Real3 const WI = coord_from_shared(wi_coords, wi_base + wi);
          if (tmol::portable::math::isnan(WI[0])) continue;
          for (int wj = 0; wj < MAX_WATER; ++wj) {
            Real3 const WJ = coord_from_shared(wj_coords, wj_base + wj);
            if (tmol::portable::math::isnan(WJ[0])) continue;
            b_exp_sum += tmol::portable::math::fast_exp(
                -((WI - WJ).squaredNorm() - og));
          }
        }
        if (b_exp_sum > tmol::portable::math::fast_exp(-ow)) {
          Real const ao2 = sq(ao);
          Real const bd2 = sq(base_delta);
          Real const anglefrac = sq(Real(1) - bd2 / ao2);
          Real const d_angle = tmol::portable::math::abs(base_delta) > Real(0)
                                   ? Real(-4) * base_delta * (ao2 - bd2)
                                         / sq(ao2)
                                   : Real(0);
          Real overlapfrac = Real(1);
          Real d_overlap = Real(0);
          if (b_exp_sum < Real(1)) {
            Real const wd2 = -tmol::portable::math::fast_log(b_exp_sum);
            Real const ow2 = sq(ow);
            Real const wd2_2 = sq(wd2);
            overlapfrac = sq(Real(1) - wd2_2 / ow2);
            d_overlap = Real(-4) * wd2 * (ow2 - wd2_2) / sq(ow2);
          }
          frac_bridge = overlapfrac * anglefrac;
          Real const bridge_scale = weights[w_lk_bridge] * lk_iso.V
                                    + weights[w_lk_bridge_uncpl] * Real(0.5);
          Real3 const d_base =
              (Real(2) * overlapfrac * d_angle * bridge_scale) * delta_ij;
          dI_out += d_base;
          dJ_out -= d_base;
          Real const w_dscale =
              (d_overlap != Real(0) && bridge_scale != Real(0))
                  ? (Real(2) * anglefrac * d_overlap / b_exp_sum) * bridge_scale
                  : Real(0);
          if (w_dscale != Real(0)) {
            for (int wi = 0; wi < MAX_WATER; ++wi) {
              Real3 const WI = coord_from_shared(wi_coords, wi_base + wi);
              if (tmol::portable::math::isnan(WI[0])) continue;
              Real3 dwi = Real3::Zero();
              for (int wj = 0; wj < MAX_WATER; ++wj) {
                Real3 const WJ = coord_from_shared(wj_coords, wj_base + wj);
                if (tmol::portable::math::isnan(WJ[0])) continue;
                Real3 const dw = WI - WJ;
                Real const e =
                    tmol::portable::math::fast_exp(-(dw.squaredNorm() - og));
                dwi += e * dw;
              }
              add_dWI(wi, w_dscale * dwi);
            }
            for (int wj = 0; wj < MAX_WATER; ++wj) {
              Real3 const WJ = coord_from_shared(wj_coords, wj_base + wj);
              if (tmol::portable::math::isnan(WJ[0])) continue;
              Real3 dwj = Real3::Zero();
              for (int wi = 0; wi < MAX_WATER; ++wi) {
                Real3 const WI = coord_from_shared(wi_coords, wi_base + wi);
                if (tmol::portable::math::isnan(WI[0])) continue;
                Real3 const dw = WJ - WI;
                Real const e =
                    tmol::portable::math::fast_exp(-(dw.squaredNorm() - og));
                dwj += e * dw;
              }
              add_dWJ(wj, w_dscale * dwj);
            }
          }
        }
      }
    }

    Real const iso_scale = weights[w_lk_ball_iso]
                           + weights[w_lk_ball] * frac_desolv
                           + weights[w_lk_bridge] * frac_bridge;
    Real3 const d_iso_dI = (lk_iso.dV_ddist * iso_scale) * d_dist_dI;
    dI_out += d_iso_dI;
    dJ_out -= d_iso_dI;
    return lk_iso.V * iso_scale
           + weights[w_lk_bridge_uncpl] * Real(0.5) * frac_bridge;
  }
};

template <typename Real>
class LKBallSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffer (and, on the CPU,
  // straight at the immutable source tensors). Metal makes the address space
  // part of the pointer type, so it has to be spelled; see metal_view.hh.
  TMOL_SHARED_PTR(Real) pose_coords;
  TMOL_DEVICE_PTR(Real) water_coords;
  unsigned char n_polars;
  unsigned char n_occluders;
  TMOL_SHARED_PTR(unsigned char) pol_occ_tile_inds;
  TMOL_DEVICE_PTR(LKBallTypeParams<Real>) lk_ball_params;
  TMOL_SHARED_PTR(unsigned char) path_dist;
};

template <typename Real>
struct LKBallScoringData {
  LKBallSingleResData<Real> r1, r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  LKBallGlobalParams<Real> global_params;
  tmol::portable::array<Real, n_lk_ball_score_types> totals;

  TMOL_DEVICE_FUNC void add(lk_ball_Vt<Real> score) {
    totals[w_lk_ball_iso] += score.lkball_iso;
    totals[w_lk_ball] += score.lkball;
    totals[w_lk_bridge] += score.lkbridge;
    totals[w_lk_bridge_uncpl] += score.lkbridge_uncpl;
  }
};

#undef def

// Both passes screen the same geometry and load waters for the same atoms.
// Only the derivative pass contracts the four channels and scatters forces.
template <
    class Potential,
    int MaxNWater,
    tmol::Device Dev,
    bool Derivatives,
    typename Real,
    typename Ctx>
TMOL_DEVICE_FUNC auto lk_ball_atom_pair(
    TMOL_THREAD Ctx const& ctx,
    int polar_ind,
    int occluder_ind,
    int polar_atom_tile_ind,
    int occluder_atom_tile_ind,
    TMOL_THREAD LKBallSingleResData<Real> const& polar_block_dat,
    TMOL_THREAD LKBallSingleResData<Real> const& occluder_block_dat,
    TMOL_THREAD LKBallGlobalParams<Real> const& global,
    int cp_separation,
    int polar_start,
    int occluder_start,
    Vec<Real, 4> weights) {
  using tmol::score::common::coord_from_shared;
  using Real3 = tmol::portable::Vec<Real, 3>;
  auto zero = []() {
    if constexpr (Derivatives)
      return Real(0);
    else
      return lk_ball_Vt<Real>{};
  };
  if (cp_separation <= 3) return zero();
  Real3 const polar_xyz =
      coord_from_shared(polar_block_dat.pose_coords, polar_atom_tile_ind);
  Real3 const occluder_xyz =
      coord_from_shared(occluder_block_dat.pose_coords, occluder_atom_tile_ind);
  Real const reach = global.distance_threshold;
  Real const dist2 = (polar_xyz - occluder_xyz).squaredNorm();
  if (dist2 >= reach * reach) return zero();

  auto const polar_params = polar_block_dat.lk_ball_params[polar_ind];
  auto const occluder_params = occluder_block_dat.lk_ball_params[occluder_ind];
  int const wi_base = MaxNWater * polar_atom_tile_ind;
  int const wj_base = MaxNWater * occluder_atom_tile_ind;

  if constexpr (!Derivatives) {
    return Potential::eval_V_stream(
        polar_xyz,
        occluder_xyz,
        dist2,
        polar_block_dat.water_coords,
        wi_base,
        occluder_block_dat.water_coords,
        wj_base,
        cp_separation,
        polar_params,
        occluder_params,
        global);
  } else {
    using tmol::score::common::accumulate_grad;
    using GradReal = typename Ctx::Gradient;
    int const polar_atom =
        polar_block_dat.rot_coord_offset + polar_start + polar_atom_tile_ind;
    int const occluder_atom = occluder_block_dat.rot_coord_offset
                              + occluder_start + occluder_atom_tile_ind;

    auto add_water = [&](int atom, int w, TMOL_THREAD Real3 const& g) {
      for (int axis = 0; axis < 3; ++axis) {
        if (g[axis] != Real(0))
          accumulate_grad<Dev, GradReal>::add(
              ctx.dV_d_water_coords[atom][w][axis], g[axis]);
      }
    };
    auto add_dWI = [&](int w, TMOL_THREAD Real3 const& g) {
      add_water(polar_atom, w, g);
    };
    auto add_dWJ = [&](int w, TMOL_THREAD Real3 const& g) {
      add_water(occluder_atom, w, g);
    };

    Real3 dI, dJ;
    Real const weighted_V = Potential::eval_weighted_dV_stream(
        polar_xyz,
        occluder_xyz,
        dist2,
        polar_block_dat.water_coords,
        wi_base,
        occluder_block_dat.water_coords,
        wj_base,
        cp_separation,
        polar_params,
        occluder_params,
        global,
        weights,
        dI,
        dJ,
        add_dWI,
        add_dWJ);

    for (int axis = 0; axis < 3; ++axis) {
      if (dI[axis] != Real(0))
        accumulate_grad<Dev, GradReal>::add(
            ctx.dV_d_pose_coords[polar_atom][axis], dI[axis]);
      if (dJ[axis] != Real(0))
        accumulate_grad<Dev, GradReal>::add(
            ctx.dV_d_pose_coords[occluder_atom][axis], dJ[axis]);
    }
    return weighted_V;
  }
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
