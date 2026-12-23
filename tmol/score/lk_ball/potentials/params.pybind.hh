#pragma once

#include <pybind11/pybind11.h>
#include <tmol/utility/tensor/pybind.h>

#include "lk_ball.hh"
#include "params_types.hh"

namespace pybind11 {
namespace detail {

#define CAST_ATTR(SRC, TARGET, NAME)                             \
  try {                                                          \
    TARGET.NAME = SRC.attr(#NAME).cast<decltype(TARGET.NAME)>(); \
  } catch (pybind11::cast_error) {                               \
    pybind11::print("Error casting: ", #NAME);                   \
    return false;                                                \
  }

template <typename Real>
struct type_caster<tmol::score::lk_ball::potentials::LKBallTypeParams<Real>> {
 public:
  typedef tmol::score::lk_ball::potentials::LKBallTypeParams<Real> T;

  PYBIND11_TYPE_CASTER(T, _<T>());

  bool load(handle src, bool convert) {
    nvtx_range_function();

    CAST_ATTR(src, value, lj_radius);
    Real const lk_dgfree = src.attr("lk_dgfree").cast<Real>();
    Real const lk_lambda = src.attr("lk_lambda").cast<Real>();
    value.lk_coeff = -lk_dgfree / (Real(2) * Real(5.56832799683) * lk_lambda);
    value.lk_inv_lambda2 = Real(1) / (lk_lambda * lk_lambda);
    CAST_ATTR(src, value, lk_volume);
    unsigned int bits = 0u;
    if (src.attr("is_donor").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR;
    if (src.attr("is_hydroxyl").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_HYDROXYL;
    if (src.attr("is_polarh").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_POLARH;
    if (src.attr("is_acceptor").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR;
    if (src.attr("is_carbon_lk").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK;
    value.flags = Real(bits);

    return true;
  }
};

template <typename Real>
struct type_caster<tmol::score::lk_ball::potentials::LKBallGlobalParams<Real>> {
 public:
  typedef tmol::score::lk_ball::potentials::LKBallGlobalParams<Real> T;

  PYBIND11_TYPE_CASTER(T, _<T>());

  bool load(handle src, bool convert) {
    nvtx_range_function();

    CAST_ATTR(src, value, lj_hbond_dis);
    CAST_ATTR(src, value, lj_hbond_OH_donor_dis);
    CAST_ATTR(src, value, lj_hbond_hdis);
    CAST_ATTR(src, value, lkb_water_dist);
    CAST_ATTR(src, value, distance_threshold);

    return true;
  }
};

template <typename Real>
struct type_caster<
    tmol::score::lk_ball::potentials::LKBallWaterGenGlobalParams<Real>> {
 public:
  typedef tmol::score::lk_ball::potentials::LKBallWaterGenGlobalParams<Real> T;

  PYBIND11_TYPE_CASTER(T, _<T>());

  bool load(handle src, bool convert) {
    nvtx_range_function();

    CAST_ATTR(src, value, lkb_water_dist);
    CAST_ATTR(src, value, lkb_water_angle_sp2);
    CAST_ATTR(src, value, lkb_water_angle_sp3);
    CAST_ATTR(src, value, lkb_water_angle_ring);

    return true;
  }
};

template <typename Real>
struct type_caster<tmol::score::lk_ball::potentials::lk_ball_Vt<Real>> {
  typedef tmol::score::lk_ball::potentials::lk_ball_Vt<Real> T;
  PYBIND11_TYPE_CASTER(T, _<T>());

  static handle cast(
      T src, return_value_policy /* policy */, handle /* parent */) {
    return pybind11::make_tuple(
               src.lkball_iso, src.lkball, src.lkbridge, src.lkbridge_uncpl)
        .release();
  }
};

template <typename Real>
struct type_caster<tmol::score::lk_ball::potentials::lk_ball_dV_dReal3<Real>> {
  typedef tmol::score::lk_ball::potentials::lk_ball_dV_dReal3<Real> T;
  PYBIND11_TYPE_CASTER(T, _<T>());

  static handle cast(
      T src, return_value_policy /* policy */, handle /* parent */) {
    return pybind11::make_tuple(
               src.d_lkball_iso,
               src.d_lkball,
               src.d_lkbridge,
               src.d_lkbridge_uncpl)
        .release();
  }
};

template <typename Real, int MAX_WATER>
struct type_caster<
    tmol::score::lk_ball::potentials::lk_ball_dV_dWater<Real, MAX_WATER>> {
  typedef tmol::score::lk_ball::potentials::lk_ball_dV_dWater<Real, MAX_WATER>
      T;
  PYBIND11_TYPE_CASTER(T, _<T>());

  static handle cast(
      T src, return_value_policy /* policy */, handle /* parent */) {
    return pybind11::make_tuple(
               src.d_lkball_iso,
               src.d_lkball,
               src.d_lkbridge,
               src.d_lkbridge_uncpl)
        .release();
  }
};

template <typename Real, int MAX_WATER>
struct type_caster<
    tmol::score::lk_ball::potentials::lk_ball_dVt<Real, MAX_WATER>> {
  typedef tmol::score::lk_ball::potentials::lk_ball_dVt<Real, MAX_WATER> T;
  PYBIND11_TYPE_CASTER(T, _<T>());

  static handle cast(
      T src, return_value_policy /* policy */, handle /* parent */) {
    return pybind11::make_tuple(src.dI, src.dJ, src.dWI, src.dWJ).release();
  }
};

}  // namespace detail
}  // namespace pybind11
