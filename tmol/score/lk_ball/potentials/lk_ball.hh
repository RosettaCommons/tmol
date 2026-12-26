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

template <typename Real>
struct lk_scalar_v_dv {
  Real V;
  Real dV;
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_square(Real v) {
  return v * v;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_d2_low(Real lj_radius_j) {
  Real const d2_low = lk_square(Real(1.4) + lj_radius_j)
                      - lkball_globals<Real>::ramp_width_A2();
  return d2_low < Real(0) ? Real(0) : d2_low;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_poly_ramp_V(Real x, Real width) {
  Real const inv_w2 = Real(1) / (width * width);
  return lk_square(Real(1) - (x * x) * inv_w2);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC lk_scalar_v_dv<Real> lk_poly_ramp_V_dV(
    Real x, Real width) {
  Real const inv_w2 = Real(1) / (width * width);
  Real const t = Real(1) - (x * x) * inv_w2;
  Real const V = t * t;
  Real const dV = x != Real(0) ? Real(-4) * x * t * inv_w2 : Real(0);
  return {V, dV};
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_exp_ramp_V(Real exp_sum, Real width) {
  if (exp_sum >= Real(1)) return Real(1);
  if (exp_sum <= tmol::portable::math::fast_exp(-width)) return Real(0);
  return lk_poly_ramp_V(-tmol::portable::math::fast_log(exp_sum), width);
}

// Returns {frac, deriv_scale} with deriv_scale = 2 * d(frac)/d(wted) / exp_sum.
template <typename Real>
TMOL_HOST_DEVICE_FUNC lk_scalar_v_dv<Real> lk_exp_ramp_V_dscale(
    Real exp_sum, Real width) {
  if (exp_sum >= Real(1)) return {Real(1), Real(0)};
  if (exp_sum <= tmol::portable::math::fast_exp(-width)) {
    return {Real(0), Real(0)};
  }
  auto const r =
      lk_poly_ramp_V_dV(-tmol::portable::math::fast_log(exp_sum), width);
  return {r.V, Real(2) * r.dV / exp_sum};
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real
lk_bridge_base_delta(Real dist2, Real lkb_water_dist) {
  return dist2 - (Real(8) / Real(3)) * lk_square(lkb_water_dist);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC lk_scalar_v_dv<Real> lk_bridge_angle_V_dV(
    Real dist2, Real lkb_water_dist) {
  Real const ao = lkball_globals<Real>::angle_overlap_A2();
  Real const base_delta = lk_bridge_base_delta(dist2, lkb_water_dist);
  if (tmol::portable::math::abs(base_delta) > ao) return {Real(0), Real(0)};
  return lk_poly_ramp_V_dV(base_delta, ao);
}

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
    Real const d2_low = lk_d2_low(lj_radius_j);

    Real wted_d2_delta = 0;
    for (int w = 0; w < MAX_WATER; ++w) {
      if (tmol::portable::math::isnan(WI(w, 0))) continue;
      Real d2_delta = (J - WI.row(w)).squaredNorm() - d2_low;
      wted_d2_delta += tmol::portable::math::fast_exp(-d2_delta);
    }

    return lk_exp_ramp_V(wted_d2_delta, ramp_width_A2());
  }

  static def V_dV(WatersMat WI, Real3 J, Real lj_radius_j) -> V_dV_t {
    Real const d2_low = lk_d2_low(lj_radius_j);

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

    auto const ramp = lk_exp_ramp_V_dscale(wted_d2_delta, ramp_width_A2());
    if (ramp.dV == Real(0)) {
      return V_dV_t{ramp.V, dV_t::Zero()};
    }
    return V_dV_t{
        ramp.V,
        dV_t{d_wted_d2_delta_d_WI * ramp.dV, d_wted_d2_delta_d_J * ramp.dV}};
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
    Real const base_delta = tmol::portable::math::abs(
        lk_bridge_base_delta((I - J).squaredNorm(), lkb_water_dist));
    if (base_delta > angle_overlap_A2()) return Real(0);
    Real const anglefrac = lk_poly_ramp_V(base_delta, angle_overlap_A2());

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
    return lk_exp_ramp_V(wted_d2_delta, overlap_width_A2()) * anglefrac;
  }

  static def V_dV(
      Real3 I, Real3 J, WatersMat WI, WatersMat WJ, Real lkb_water_dist)
      -> V_dV_t {
    // Reject geometrically impossible bridges before the water-overlap loop.
    Real3 const delta_ij = I - J;
    auto const angle =
        lk_bridge_angle_V_dV(delta_ij.squaredNorm(), lkb_water_dist);
    if (angle.V == Real(0)) {
      return V_dV_t{Real(0), dV_t::Zero()};
    }

    Real wted_d2_delta = 0.0;
    WatersMat d_wted_d2_delta_d_WI = WatersMat::Zero();
    WatersMat d_wted_d2_delta_d_WJ = WatersMat::Zero();

    for (int wi = 0; wi < MAX_WATER; wi++) {
      if (tmol::portable::math::isnan(WI(wi, 0))) continue;
      for (int wj = 0; wj < MAX_WATER; wj++) {
        if (tmol::portable::math::isnan(WJ(wj, 0))) continue;
        Real3 delta_w = WI.row(wi) - WJ.row(wj);
        Real d2_delta = delta_w.squaredNorm() - overlap_gap_A2();
        Real exp_d2_delta = tmol::portable::math::fast_exp(-d2_delta);

        tmol::portable::row_ref(d_wted_d2_delta_d_WI, wi) +=
            exp_d2_delta * delta_w;
        tmol::portable::row_ref(d_wted_d2_delta_d_WJ, wj) -=
            exp_d2_delta * delta_w;

        wted_d2_delta += exp_d2_delta;
      }
    }

    auto const overlap =
        lk_exp_ramp_V_dscale(wted_d2_delta, overlap_width_A2());
    if (overlap.V == Real(0)) {
      return V_dV_t{Real(0), dV_t::Zero()};
    }

    Real3 const d_base_dI = (Real(2) * overlap.V * angle.dV) * delta_ij;
    Real const water_derivative_scale = angle.V * overlap.dV;
    return V_dV_t{
        overlap.V * angle.V,
        dV_t{
            d_base_dI,
            -d_base_dI,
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

  template <typename WaterView>
  struct WaterRowView {
    TMOL_THREAD_PTR(WaterView const) view;
    int atom;

    TMOL_HOST_DEVICE_FUNC bool load(int w, TMOL_THREAD Real3& out) const {
      TMOL_DEVICE_REF(Real3 const) p = (*view)[atom][w];
      Real const x = p[0];
      if (tmol::portable::math::isnan(x)) return false;
      out[0] = x;
      out[1] = p[1];
      out[2] = p[2];
      return true;
    }

    TMOL_HOST_DEVICE_FUNC Real3 operator[](int w) const {
      return (*view)[atom][w];
    }
  };

  struct WatersMatRowView {
    TMOL_THREAD_PTR(WatersMat const) mat;

    TMOL_HOST_DEVICE_FUNC bool load(int w, TMOL_THREAD Real3& out) const {
      Real const x = (*mat)(w, 0);
      if (tmol::portable::math::isnan(x)) return false;
      out[0] = x;
      out[1] = (*mat)(w, 1);
      out[2] = (*mat)(w, 2);
      return true;
    }

    TMOL_HOST_DEVICE_FUNC Real3 operator[](int w) const {
      return Real3{(*mat)(w, 0), (*mat)(w, 1), (*mat)(w, 2)};
    }
  };

  // Register-lean streaming forward evaluation: reads waters through stride-
  // aware row views without materializing WatersMat arrays in thread registers.
  template <typename WIRow, typename WJRow>
  static def eval_V_stream(
      Real3 I,
      Real3 J,
      Real dist2,
      TMOL_THREAD WIRow const& wi_row,
      TMOL_THREAD WJRow const& wj_row,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global) -> lk_ball_Vt<Real> {
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::ljlk_flag_bits;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;

    Real const rw = lkball_globals<Real>::ramp_width_A2();
    Real const d2_low = lk_d2_low(j.lj_radius);

    unsigned int wi_mask = 0u;
    Real desolv_exp_sum = Real(0);
#ifdef __NVCC__
#pragma unroll 1
#endif
    for (int w = 0; w < MAX_WATER; ++w) {
      Real3 W;
      if (!wi_row.load(w, W)) continue;
      wi_mask |= (1u << w);
      Real const d2_delta = (J - W).squaredNorm() - d2_low;
      desolv_exp_sum += tmol::portable::math::fast_exp(-d2_delta);
    }
    if (wi_mask == 0u) return {Real(0), Real(0), Real(0), Real(0)};

    Real const sigma = lj_sigma<Real>(i, j, global);
    Real const dist = tmol::portable::math::sqrt(dist2);
    Real const lk_iso_IJ =
        lk_isotropic_pair<Real>::template eval<false>(
            dist,
            dist2,
            bonded_path_length,
            sigma,
            i.lj_radius,
            j.lk_volume,
            i.lk_coeff,
            i.lk_inv_lambda2,
            global.distance_threshold,
            ((ljlk_flag_bits(i.flags) & ljlk_flag_bits(j.flags))
             & LJLK_FLAG_IS_CARBON_LK)
                != 0u)
            .V;

    Real const frac_desolv = lk_exp_ramp_V(desolv_exp_sum, rw);

    Real frac_bridge = Real(0);
    if ((ljlk_flag_bits(j.flags) & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
        != 0u) {
      Real const ao = lkball_globals<Real>::angle_overlap_A2();
      Real const base_delta = tmol::portable::math::abs(
          lk_bridge_base_delta(dist2, global.lkb_water_dist));
      if (base_delta <= ao) {
        Real const og = lkball_globals<Real>::overlap_gap_A2();
        Real const ow = lkball_globals<Real>::overlap_width_A2();
        Real b_exp_sum = Real(0);
#ifdef __NVCC__
#pragma unroll 1
#endif
        for (int wi = 0; wi < MAX_WATER; ++wi) {
          if ((wi_mask & (1u << wi)) == 0u) continue;
          Real3 const WI = wi_row[wi];
#ifdef __NVCC__
#pragma unroll 1
#endif
          for (int wj = 0; wj < MAX_WATER; ++wj) {
            Real3 WJ;
            if (!wj_row.load(wj, WJ)) continue;
            b_exp_sum +=
                tmol::portable::math::fast_exp(-((WI - WJ).squaredNorm() - og));
          }
        }
        Real const overlapfrac = lk_exp_ramp_V(b_exp_sum, ow);
        if (overlapfrac > Real(0)) {
          frac_bridge = overlapfrac * lk_poly_ramp_V(base_delta, ao);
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
  template <typename WIRow, typename WJRow, typename AddWI, typename AddWJ>
  static def eval_weighted_dV_stream(
      Real3 I,
      Real3 J,
      Real dist2,
      TMOL_THREAD WIRow const& wi_row,
      TMOL_THREAD WJRow const& wj_row,
      Real bonded_path_length,
      LKBallTypeParams<Real> i,
      LKBallTypeParams<Real> j,
      LKBallGlobalParams<Real> global,
      Vec<Real, 4> weights,
      TMOL_THREAD Real3& dI_out,
      TMOL_THREAD Real3& dJ_out,
      TMOL_THREAD AddWI const& add_dWI,
      TMOL_THREAD AddWJ const& add_dWJ) -> Real {
    using tmol::score::ljlk::potentials::lj_sigma;
    using tmol::score::ljlk::potentials::ljlk_flag_bits;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK;
    using tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR;
    using tmol::score::ljlk::potentials::lk_isotropic_pair;

    dI_out = Real3::Zero();
    dJ_out = Real3::Zero();

    Real const rw = lkball_globals<Real>::ramp_width_A2();
    Real const d2_low = lk_d2_low(j.lj_radius);

    unsigned int valid_mask = 0u;
    Real desolv_exp_sum = Real(0);
    Real e_w[MAX_WATER];
    for (int w = 0; w < MAX_WATER; ++w) {
      Real3 W;
      if (!wi_row.load(w, W)) continue;
      valid_mask |= (1u << w);
      Real const d2_delta = (J - W).squaredNorm() - d2_low;
      Real const e = tmol::portable::math::fast_exp(-d2_delta);
      e_w[w] = e;
      desolv_exp_sum += e;
    }
    if (valid_mask == 0u) return Real(0);

    Real const sigma = lj_sigma<Real>(i, j, global);
    Real3 const delta_ij = I - J;
    Real const dist = tmol::portable::math::sqrt(dist2);
    auto const lk_iso = lk_isotropic_pair<Real>::template eval<true>(
        dist,
        dist2,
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

    auto const desolv = lk_exp_ramp_V_dscale(desolv_exp_sum, rw);
    Real const frac_desolv = desolv.V;
    Real const w_ball_iso = weights[w_lk_ball] * lk_iso.V;
    if (desolv.dV != Real(0) && w_ball_iso != Real(0)) {
      Real const sc = w_ball_iso * desolv.dV;
      for (int w = 0; w < MAX_WATER; ++w) {
        if ((valid_mask & (1u << w)) == 0u) continue;
        Real3 const W = wi_row[w];
        Real3 const g = (sc * e_w[w]) * (J - W);
        dJ_out += g;
        add_dWI(w, -g);
      }
    }

    Real frac_bridge = Real(0);
    if ((weights[w_lk_bridge] != Real(0)
         || weights[w_lk_bridge_uncpl] != Real(0))
        && (ljlk_flag_bits(j.flags)
            & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
               != 0u) {
      auto const angle = lk_bridge_angle_V_dV(dist2, global.lkb_water_dist);
      if (angle.V > Real(0)) {
        Real const og = lkball_globals<Real>::overlap_gap_A2();
        Real const ow = lkball_globals<Real>::overlap_width_A2();
        unsigned int wj_mask = 0u;
        Real b_exp_sum = Real(0);
#ifdef __NVCC__
#pragma unroll 1
#endif
        for (int wi = 0; wi < MAX_WATER; ++wi) {
          if ((valid_mask & (1u << wi)) == 0u) continue;
          Real3 const WI = wi_row[wi];
#ifdef __NVCC__
#pragma unroll 1
#endif
          for (int wj = 0; wj < MAX_WATER; ++wj) {
            Real3 WJ;
            if (!wj_row.load(wj, WJ)) continue;
            wj_mask |= (1u << wj);
            b_exp_sum +=
                tmol::portable::math::fast_exp(-((WI - WJ).squaredNorm() - og));
          }
        }
        auto const overlap = lk_exp_ramp_V_dscale(b_exp_sum, ow);
        if (overlap.V > Real(0)) {
          frac_bridge = overlap.V * angle.V;
          Real const bridge_scale = weights[w_lk_bridge] * lk_iso.V
                                    + weights[w_lk_bridge_uncpl] * Real(0.5);
          Real3 const d_base =
              (Real(2) * overlap.V * angle.dV * bridge_scale) * delta_ij;
          dI_out += d_base;
          dJ_out -= d_base;
          Real const w_dscale = angle.V * overlap.dV * bridge_scale;
          if (w_dscale != Real(0)) {
#ifdef __NVCC__
#pragma unroll 1
#endif
            for (int wi = 0; wi < MAX_WATER; ++wi) {
              if ((valid_mask & (1u << wi)) == 0u) continue;
              Real3 const WI = wi_row[wi];
              Real3 dwi = Real3::Zero();
#ifdef __NVCC__
#pragma unroll 1
#endif
              for (int wj = 0; wj < MAX_WATER; ++wj) {
                if ((wj_mask & (1u << wj)) == 0u) continue;
                Real3 const WJ = wj_row[wj];
                Real3 const dw = WI - WJ;
                Real const e =
                    tmol::portable::math::fast_exp(-(dw.squaredNorm() - og));
                Real3 const g = e * dw;
                dwi += g;
                add_dWJ(wj, (-w_dscale) * g);
              }
              add_dWI(wi, w_dscale * dwi);
            }
          }
        }
      }
    }

    Real const iso_scale = weights[w_lk_ball_iso]
                           + weights[w_lk_ball] * frac_desolv
                           + weights[w_lk_bridge] * frac_bridge;
    // Guard exact dist == 0 (overlapping finite atoms) while preserving NaN/inf
    // propagation, matching geom.hh::distance subgradient semantics.
    Real const d_iso_scale =
        dist == Real(0) ? Real(0) : (lk_iso.dV_ddist * iso_scale) / dist;
    Real3 const d_iso_dI = d_iso_scale * delta_ij;
    dI_out += d_iso_dI;
    dJ_out -= d_iso_dI;
    return lk_iso.V * iso_scale
           + weights[w_lk_bridge_uncpl] * Real(0.5) * frac_bridge;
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
    lk_ball_weighted_dVt<Real, MAX_WATER> out =
        lk_ball_weighted_dVt<Real, MAX_WATER>::Zero();
    WatersMatRowView const wi{&WI};
    WatersMatRowView const wj{&WJ};
    auto add_wi = [&](int w, TMOL_THREAD Real3 const& g) {
      out.dWI(w, 0) += g[0];
      out.dWI(w, 1) += g[1];
      out.dWI(w, 2) += g[2];
    };
    auto add_wj = [&](int w, TMOL_THREAD Real3 const& g) {
      out.dWJ(w, 0) += g[0];
      out.dWJ(w, 1) += g[1];
      out.dWJ(w, 2) += g[2];
    };
    out.weighted_V = eval_weighted_dV_stream(
        I,
        J,
        (I - J).squaredNorm(),
        wi,
        wj,
        bonded_path_length,
        i,
        j,
        global,
        weights,
        out.dI,
        out.dJ,
        add_wi,
        add_wj);
    return out;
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

namespace detail {

template <tmol::Device Dev, typename Ctx, typename Real>
struct WaterGradAdder {
  using Real3 = tmol::portable::Vec<Real, 3>;
  using GradReal = typename Ctx::Gradient;

  TMOL_THREAD_PTR(Ctx const) ctx;
  int atom;

  TMOL_DEVICE_FUNC void operator()(int w, TMOL_THREAD Real3 const& g) const {
    for (int axis = 0; axis < 3; ++axis) {
      if (g[axis] != Real(0))
        tmol::score::common::accumulate_grad<Dev, GradReal>::add(
            (*ctx).dV_d_water_coords[atom][w][axis], g[axis]);
    }
  }
};

}  // namespace detail

// Direct pre-screened pair evaluator taking resolved coordinates and global
// atom indices so CUDA kernels do not keep per-residue tile/water/param
// pointers live in registers across tile iterations.
template <
    class Potential,
    int MaxNWater,
    tmol::Device Dev,
    bool Derivatives,
    typename Real,
    typename Ctx>
TMOL_DEVICE_FUNC auto lk_ball_atom_pair_direct(
    TMOL_THREAD Ctx const& ctx,
    tmol::portable::Vec<Real, 3> polar_xyz,
    tmol::portable::Vec<Real, 3> occluder_xyz,
    int polar_atom,
    int occluder_atom,
    LKBallTypeParams<Real> polar_params,
    LKBallTypeParams<Real> occluder_params,
    LKBallGlobalParams<Real> global,
    int cp_separation,
    Vec<Real, 4> weights) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  using WaterView = decltype(ctx.water_coords);
  using WaterRow = typename Potential::template WaterRowView<WaterView>;
  Real const dist2 = (polar_xyz - occluder_xyz).squaredNorm();
  WaterRow const wi_row{&ctx.water_coords, polar_atom};
  WaterRow const wj_row{&ctx.water_coords, occluder_atom};

  if constexpr (!Derivatives) {
    return Potential::eval_V_stream(
        polar_xyz,
        occluder_xyz,
        dist2,
        wi_row,
        wj_row,
        cp_separation,
        polar_params,
        occluder_params,
        global);
  } else {
    using tmol::score::common::accumulate_grad;
    using GradReal = typename Ctx::Gradient;

    detail::WaterGradAdder<Dev, Ctx, Real> const add_dWI{&ctx, polar_atom};
    detail::WaterGradAdder<Dev, Ctx, Real> const add_dWJ{&ctx, occluder_atom};

    Real3 dI, dJ;
    Real const weighted_V = Potential::eval_weighted_dV_stream(
        polar_xyz,
        occluder_xyz,
        dist2,
        wi_row,
        wj_row,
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

// Both passes screen the same geometry and load waters for the same atoms.
// Only the derivative pass contracts the four channels and scatters forces.
template <
    class Potential,
    int MaxNWater,
    tmol::Device Dev,
    bool Derivatives,
    bool PreScreened = false,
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
  if constexpr (!PreScreened) {
    if (cp_separation <= 3) return zero();
  }
  Real3 const polar_xyz =
      coord_from_shared(polar_block_dat.pose_coords, polar_atom_tile_ind);
  Real3 const occluder_xyz =
      coord_from_shared(occluder_block_dat.pose_coords, occluder_atom_tile_ind);
  Real const dist2 = (polar_xyz - occluder_xyz).squaredNorm();
  if constexpr (!PreScreened) {
    Real const reach = global.distance_threshold;
    if (dist2 >= reach * reach) return zero();
  }

  int const polar_atom =
      polar_block_dat.rot_coord_offset + polar_start + polar_atom_tile_ind;
  int const occluder_atom = occluder_block_dat.rot_coord_offset + occluder_start
                            + occluder_atom_tile_ind;
  return lk_ball_atom_pair_direct<Potential, MaxNWater, Dev, Derivatives>(
      ctx,
      polar_xyz,
      occluder_xyz,
      polar_atom,
      occluder_atom,
      polar_block_dat.lk_ball_params[polar_ind],
      occluder_block_dat.lk_ball_params[occluder_ind],
      global,
      cp_separation,
      weights);
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
