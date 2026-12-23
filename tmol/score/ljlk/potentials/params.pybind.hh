#pragma once

#include <tmol/utility/portable/math.hh>
#include <pybind11/pybind11.h>
#include <tmol/utility/tensor/pybind.h>

#include <tmol/utility/tensor/TensorUtil.h>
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
struct type_caster<tmol::score::ljlk::potentials::LJLKTypeParams<Real>> {
 public:
  typedef tmol::score::ljlk::potentials::LJLKTypeParams<Real> T;

  PYBIND11_TYPE_CASTER(T, _<T>());

  bool load(handle src, bool convert) {
    nvtx_range_function();

    CAST_ATTR(src, value, lj_radius);
    try {
      value.lj_sqrt_wdepth = tmol::portable::math::sqrt(
          src.attr("lj_wdepth").cast<decltype(value.lj_sqrt_wdepth)>());
    } catch (pybind11::cast_error) {
      pybind11::print("Error casting: lj_wdepth");
      return false;
    }
    Real const lk_dgfree = src.attr("lk_dgfree").cast<Real>();
    Real const lk_lambda = src.attr("lk_lambda").cast<Real>();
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
    if (src.attr("is_hydrogen").cast<Real>() != Real(0))
      bits |= tmol::score::ljlk::potentials::LJLK_FLAG_IS_HYDROGEN;
    value.flags = Real(bits);
    value.lk_coeff = -lk_dgfree / (Real(2) * Real(5.56832799683) * lk_lambda);
    value.lk_inv_lambda2 = Real(1) / (lk_lambda * lk_lambda);

    return true;
  }
};

template <typename Real>
struct type_caster<tmol::score::ljlk::potentials::LJGlobalParams<Real>> {
 public:
  typedef tmol::score::ljlk::potentials::LJGlobalParams<Real> T;

  PYBIND11_TYPE_CASTER(T, _<T>());

  bool load(handle src, bool convert) {
    nvtx_range_function();

    CAST_ATTR(src, value, max_dis);
    CAST_ATTR(src, value, lj_dlin_sigma_factor);
    CAST_ATTR(src, value, lj_hbond_dis);
    CAST_ATTR(src, value, lj_hbond_OH_donor_dis);
    CAST_ATTR(src, value, lj_hbond_hdis);

    return true;
  }
};

#undef CAST_ATTR

}  // namespace detail
}  // namespace pybind11
