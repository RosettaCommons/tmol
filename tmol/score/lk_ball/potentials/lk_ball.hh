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
      WatersMat WI,
      WatersMat WJ,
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
        i.is_carbon_lk && j.is_carbon_lk);
    Real frac_IJ_desolv = lk_fraction<Real, MAX_WATER>::V(WI, J, j.lj_radius);

    Real frac_IJ_water_overlap;
    if (j.is_donor || j.is_acceptor) {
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
      WatersMat WI,
      WatersMat WJ,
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
        i.is_carbon_lk && j.is_carbon_lk);

    auto const frac_IJ_desolv =
        lk_fraction<Real, MAX_WATER>::V_dV(WI, J, j.lj_radius);

    typename lk_bridge_fraction<Real, MAX_WATER>::V_dV_t frac_IJ_water_overlap;
    if (j.is_donor || j.is_acceptor) {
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
      WatersMat WI,
      WatersMat WJ,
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
        i.is_carbon_lk && j.is_carbon_lk);

    auto frac_desolv = lk_fraction<Real, MAX_WATER>::V_dV(WI, J, j.lj_radius);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Hopper has enough shared memory to keep occupancy while these values
    // leave registers during the bridge calculation. Each lane owns its
    // column; volatile stores and reloads shorten the register lifetimes.
    __shared__ volatile Real desolv_scratch[4 + MAX_WATER * 3][32];
    if constexpr (UseSharedScratch) {
      desolv_scratch[0][threadIdx.x] = frac_desolv.V;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        desolv_scratch[1 + d][threadIdx.x] = frac_desolv.dV.dJ[d];
#pragma unroll
        for (int w = 0; w < MAX_WATER; ++w) {
          desolv_scratch[4 + d * MAX_WATER + w][threadIdx.x] =
              frac_desolv.dV.dWI(w, d);
        }
      }
    }
#endif

    typename lk_bridge_fraction<Real, MAX_WATER>::V_dV_t frac_bridge;
    if (j.is_donor || j.is_acceptor) {
      frac_bridge = lk_bridge_fraction<Real, MAX_WATER>::V_dV(
          I, J, WI, WJ, global.lkb_water_dist);
    } else {
      frac_bridge = {0.0, decltype(frac_bridge.dV)::Zero()};
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (UseSharedScratch) {
      frac_desolv.V = desolv_scratch[0][threadIdx.x];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        frac_desolv.dV.dJ[d] = desolv_scratch[1 + d][threadIdx.x];
#pragma unroll
        for (int w = 0; w < MAX_WATER; ++w) {
          frac_desolv.dV.dWI(w, d) =
              desolv_scratch[4 + d * MAX_WATER + w][threadIdx.x];
        }
      }
    }
#endif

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
class LKBallResPairData {
 public:
  // load global params once; store totalE's
  LKBallGlobalParams<Real> global_params;
  Real total_lk_ball_iso;
  Real total_lk_ball;
  Real total_lk_bridge;
  Real total_lk_bridge_uncpl;
};

template <typename Real>
class LKBallScoringData {
 public:
  LKBallSingleResData<Real> r1;
  LKBallSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  LKBallResPairData<Real> pair_data;
};

template <typename Real, int TileSize, int MaxNWater, int MaxNConn>
struct LKBallBlockPairSharedData {
  Real pose_coords1[TileSize * 3];  // 768 bytes for coords
  Real pose_coords2[TileSize * 3];

  unsigned char pol_occ_tile_inds1[TileSize];  // 64 bytes for indices
  unsigned char pol_occ_tile_inds2[TileSize];

  int conn_ats1[MaxNConn];  // Full residue atom indices, including atoms above
                            // 255.
  int conn_ats2[MaxNConn];
  unsigned char path_dist1[MaxNConn * TileSize];  // 384 bytes
  unsigned char path_dist2[MaxNConn * TileSize];
  unsigned char conn_seps[MaxNConn * MaxNConn];  // 144 bytes
};

#undef def

template <class Potential, int MaxNWater, typename Real>
TMOL_DEVICE_FUNC lk_ball_Vt<Real> lk_ball_atom_energy_full(
    int polar_ind,               // in [0:n_polar)
    int occluder_ind,            // in [0:n_occluders)
    int polar_atom_tile_ind,     // in [0:TileSize)
    int occluder_atom_tile_ind,  // in [0:TileSize)
    int polar_start,
    int occluder_start,
    TMOL_THREAD LKBallSingleResData<Real> const& polar_block_dat,
    TMOL_THREAD LKBallSingleResData<Real> const& occluder_block_dat,
    TMOL_THREAD LKBallResPairData<Real> const& block_pair_dat,
    int cp_separation) {
  using tmol::score::common::coord_from_shared;
  using Real3 = tmol::portable::Vec<Real, 3>;

  if (cp_separation <= 3) {
    return {0, 0, 0, 0};
  }

  Real3 polar_xyz =
      coord_from_shared(polar_block_dat.pose_coords, polar_atom_tile_ind);
  Real3 occluder_xyz =
      coord_from_shared(occluder_block_dat.pose_coords, occluder_atom_tile_ind);

  Real const distance_threshold =
      block_pair_dat.global_params.distance_threshold;
  if ((polar_xyz - occluder_xyz).squaredNorm()
      >= distance_threshold * distance_threshold) {
    return {0, 0, 0, 0};
  }

  auto const occluder_params = occluder_block_dat.lk_ball_params[occluder_ind];

  tmol::portable::Mat<Real, MaxNWater, 3> wmat_polar;
  tmol::portable::Mat<Real, MaxNWater, 3> wmat_occluder;

  for (int wi = 0; wi < MaxNWater; wi++) {
    tmol::portable::row_ref(wmat_polar, wi) = coord_from_shared(
        polar_block_dat.water_coords, MaxNWater * polar_atom_tile_ind + wi);
  }
  if (occluder_params.is_donor || occluder_params.is_acceptor) {
    for (int wi = 0; wi < MaxNWater; wi++) {
      tmol::portable::row_ref(wmat_occluder, wi) = coord_from_shared(
          occluder_block_dat.water_coords,
          MaxNWater * occluder_atom_tile_ind + wi);
    }
  }

  return Potential::V(
      polar_xyz,
      occluder_xyz,
      wmat_polar,
      wmat_occluder,
      cp_separation,
      polar_block_dat.lk_ball_params[polar_ind],
      occluder_params,
      block_pair_dat.global_params);
}

// Derivative evaluation, backward pass only.
//
// Templated on the two output views rather than naming TView, so a Metal
// translation unit -- which cannot include the torch tensor layer -- compiles
// the same source.
// Calculate and write to global memory only the derivatives for the two
// indicated atoms. Does not return the score
template <
    class Potential,
    int TileSize,
    int MaxNWater,
    typename Real,
    tmol::Device Dev,
    bool UseSharedScratch = false,
    typename GradReal = Real,
    typename PoseDerivView = void,
    typename WaterDerivView = void>
TMOL_DEVICE_FUNC Real lk_ball_atom_derivs_full(
    int polar_ind,               // in [0:n_polar)
    int occluder_ind,            // in [0:n_occluders)
    int polar_atom_tile_ind,     // in [0:TileSize)
    int occluder_atom_tile_ind,  // in [0:TileSize)
    int polar_start,
    int occluder_start,
    TMOL_THREAD LKBallSingleResData<Real> const& polar_block_dat,
    TMOL_THREAD LKBallSingleResData<Real> const& occluder_block_dat,
    TMOL_THREAD LKBallResPairData<Real> const& block_pair_dat,
    int cp_separation,
    Vec<Real, 4> dTdV,
    PoseDerivView dV_d_pose_coords,
    WaterDerivView dV_d_water_coords) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  // accumulate_grad, not accumulate: these adds land in a shared cell through
  // whatever order the hardware schedules, and float addition does not
  // commute. On Metal the gradient is snapped to an exactly representable
  // grid so the sum is reproducible; the line search thrashes otherwise.
  // See accumulate.hh.
  using tmol::score::common::accumulate_grad;
  using tmol::score::common::coord_from_shared;

  if (cp_separation <= 3) {
    return Real(0);
  }

  Real3 polar_xyz =
      coord_from_shared(polar_block_dat.pose_coords, polar_atom_tile_ind);
  Real3 occluder_xyz =
      coord_from_shared(occluder_block_dat.pose_coords, occluder_atom_tile_ind);

  Real const distance_threshold =
      block_pair_dat.global_params.distance_threshold;
  if ((polar_xyz - occluder_xyz).squaredNorm()
      >= distance_threshold * distance_threshold)
    return Real(0);

  tmol::portable::Mat<Real, MaxNWater, 3> wmat_polar;
  tmol::portable::Mat<Real, MaxNWater, 3> wmat_occluder;

  for (int wi = 0; wi < MaxNWater; wi++) {
    tmol::portable::row_ref(wmat_polar, wi) = coord_from_shared(
        polar_block_dat.water_coords, MaxNWater * polar_atom_tile_ind + wi);
    tmol::portable::row_ref(wmat_occluder, wi) = coord_from_shared(
        occluder_block_dat.water_coords,
        MaxNWater * occluder_atom_tile_ind + wi);
  }

  auto dV = Potential::template weighted_dV<UseSharedScratch>(
      polar_xyz,
      occluder_xyz,
      wmat_polar,
      wmat_occluder,
      cp_separation,
      polar_block_dat.lk_ball_params[polar_ind],
      occluder_block_dat.lk_ball_params[occluder_ind],
      block_pair_dat.global_params,
      dTdV);

  auto accum_derivs =
      ([&] TMOL_DEVICE_FUNC(
           TMOL_THREAD LKBallSingleResData<Real> const& block_dat,
           int atom_ind,
           TMOL_THREAD Real3 const& derivs) {
        for (int j = 0; j < 3; ++j) {
          if (derivs[j] != 0) {
            accumulate_grad<Dev, GradReal>::add(
                dV_d_pose_coords[block_dat.rot_coord_offset + atom_ind][j],
                derivs[j]);
          }
        }
      });

  auto water_accum_derivs =
      ([&] TMOL_DEVICE_FUNC(
           TMOL_THREAD LKBallSingleResData<Real> const& block_dat,
           int atom_ind,
           int water_ind,
           TMOL_THREAD tmol::portable::Mat<Real, MaxNWater, 3> const& derivs) {
        for (int j = 0; j < 3; ++j) {
          if (derivs(water_ind, j) != 0) {
            accumulate_grad<Dev, GradReal>::add(
                dV_d_water_coords[block_dat.rot_coord_offset + atom_ind]
                                 [water_ind][j],
                derivs(water_ind, j));
          }
        }
      });

  accum_derivs(polar_block_dat, polar_start + polar_atom_tile_ind, dV.dI);
  accum_derivs(
      occluder_block_dat, occluder_start + occluder_atom_tile_ind, dV.dJ);
  for (int i = 0; i < MaxNWater; ++i) {
    if (tmol::portable::math::isnan(
            polar_block_dat
                .water_coords[3 * (MaxNWater * polar_atom_tile_ind + i)]))
      continue;
    water_accum_derivs(
        polar_block_dat, polar_start + polar_atom_tile_ind, i, dV.dWI);
  }
  for (int i = 0; i < MaxNWater; ++i) {
    if (tmol::portable::math::isnan(
            occluder_block_dat
                .water_coords[3 * (MaxNWater * occluder_atom_tile_ind + i)]))
      continue;
    water_accum_derivs(
        occluder_block_dat, occluder_start + occluder_atom_tile_ind, i, dV.dWJ);
  }
  return dV.weighted_V;
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Func,
    typename Real>
void TMOL_DEVICE_FUNC eval_interres_pol_occ_pair_energies(
    TMOL_THREAD LKBallScoringData<Real>& inter_dat,
    int start_atom1,
    int start_atom2,
    Func f,
    // Trailing lane handle: empty and omissible on CPU and CUDA, required
    // by the Metal backend. See workgroup_lane.hh.
    WorkgroupLane<Dev> lane = {}) {
  if constexpr (Dev == tmol::Device::CPU) {
    // CPU workgroup lanes run serially; direct loops avoid flattened-index
    // division and modulo for every polar/occluder pair.
    for (int pol_ind = 0; pol_ind < inter_dat.r1.n_polars; ++pol_ind) {
      for (int occ_ind = 0; occ_ind < inter_dat.r2.n_occluders; ++occ_ind) {
        f(start_atom1, start_atom2, pol_ind, occ_ind, inter_dat, true);
      }
    }
    for (int pol_ind = 0; pol_ind < inter_dat.r2.n_polars; ++pol_ind) {
      for (int occ_ind = 0; occ_ind < inter_dat.r1.n_occluders; ++occ_ind) {
        f(start_atom2, start_atom1, pol_ind, occ_ind, inter_dat, false);
      }
    }
    return;
  }

  auto eval_scores_for_pol_occ_pairs = ([&](int tid) {
    int const n_pol_occ_pairs =
        inter_dat.r1.n_polars * inter_dat.r2.n_occluders
        + inter_dat.r1.n_occluders * inter_dat.r2.n_polars;
    for (int i = tid; i < n_pol_occ_pairs; i += nt) {
      bool r1_polar = i < inter_dat.r1.n_polars * inter_dat.r2.n_occluders;
      int pair_ind =
          r1_polar ? i : i - inter_dat.r1.n_polars * inter_dat.r2.n_occluders;
      TMOL_THREAD LKBallSingleResData<Real> const& pol_dat =
          r1_polar ? inter_dat.r1 : inter_dat.r2;
      TMOL_THREAD LKBallSingleResData<Real> const& occ_dat =
          r1_polar ? inter_dat.r2 : inter_dat.r1;
      int pol_ind = pair_ind / occ_dat.n_occluders;
      int occ_ind = pair_ind % occ_dat.n_occluders;
      int pol_start = r1_polar ? start_atom1 : start_atom2;
      int occ_start = r1_polar ? start_atom2 : start_atom1;

      // Now that we have the pair of polar/occluder atoms to focus on,
      // invoke the lambda function that will operate on them
      f(pol_start, occ_start, pol_ind, occ_ind, inter_dat, r1_polar);
    }
  });
  DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
      eval_scores_for_pol_occ_pairs, lane);
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Func,
    typename Real>
void TMOL_DEVICE_FUNC eval_intrares_pol_occ_pair_energies(
    TMOL_THREAD LKBallScoringData<Real>& intra_dat,
    int start_atom1,
    int start_atom2,
    Func f,
    // Trailing lane handle: empty and omissible on CPU and CUDA, required
    // by the Metal backend. See workgroup_lane.hh.
    WorkgroupLane<Dev> lane = {}) {
  if constexpr (Dev == tmol::Device::CPU) {
    if (start_atom1 == start_atom2) {
      for (int pol_ind = 0; pol_ind < intra_dat.r1.n_polars; ++pol_ind) {
        for (int occ_ind = 0; occ_ind < intra_dat.r1.n_occluders; ++occ_ind) {
          if (pol_ind == occ_ind) continue;
          f(start_atom1, start_atom1, pol_ind, occ_ind, intra_dat, true);
        }
      }
    } else {
      for (int pol_ind = 0; pol_ind < intra_dat.r1.n_polars; ++pol_ind) {
        for (int occ_ind = 0; occ_ind < intra_dat.r2.n_occluders; ++occ_ind) {
          f(start_atom1, start_atom2, pol_ind, occ_ind, intra_dat, true);
        }
      }
      for (int pol_ind = 0; pol_ind < intra_dat.r2.n_polars; ++pol_ind) {
        for (int occ_ind = 0; occ_ind < intra_dat.r1.n_occluders; ++occ_ind) {
          f(start_atom2, start_atom1, pol_ind, occ_ind, intra_dat, false);
        }
      }
    }
    return;
  }

  auto eval_scores_for_pol_occ_pairs = ([&](int tid) {
    if (start_atom1 == start_atom2) {
      int const n_pol_occ_pairs =
          intra_dat.r1.n_polars * intra_dat.r1.n_occluders;
      for (int i = tid; i < n_pol_occ_pairs; i += nt) {
        int pol_ind = i / intra_dat.r1.n_occluders;
        int occ_ind = i % intra_dat.r1.n_occluders;

        // No atom can occlude itself
        if (pol_ind == occ_ind) continue;

        // Now that we have the pair of polar/occluder atoms to focus on,
        // invoke the lambda function that will operate on them
        f(start_atom1, start_atom1, pol_ind, occ_ind, intra_dat, true);
      }
    } else {
      // Similar to the inter-residue case; all atoms of tile X
      // are evaluated against all atoms of tile Y
      int const n_pol_occ_pairs =
          intra_dat.r1.n_polars * intra_dat.r2.n_occluders
          + intra_dat.r1.n_occluders * intra_dat.r2.n_polars;
      for (int i = tid; i < n_pol_occ_pairs; i += nt) {
        bool r1_polar = i < intra_dat.r1.n_polars * intra_dat.r2.n_occluders;
        int pair_ind =
            r1_polar ? i : i - intra_dat.r1.n_polars * intra_dat.r2.n_occluders;
        TMOL_THREAD LKBallSingleResData<Real> const& occ_dat =
            r1_polar ? intra_dat.r2 : intra_dat.r1;
        int pol_ind = pair_ind / occ_dat.n_occluders;
        int occ_ind = pair_ind % occ_dat.n_occluders;
        int pol_start = r1_polar ? start_atom1 : start_atom2;
        int occ_start = r1_polar ? start_atom2 : start_atom1;

        // Now that we have the pair of polar/occluder atoms to focus on,
        // invoke the lambda function that will operate on them
        f(pol_start, occ_start, pol_ind, occ_ind, intra_dat, r1_polar);
      }
    }
  });

  DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
      eval_scores_for_pol_occ_pairs, lane);
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
