#pragma once

#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

enum LJLKTypeFlagBits : unsigned int {
  LJLK_FLAG_IS_DONOR = 1u << 0,
  LJLK_FLAG_IS_HYDROXYL = 1u << 1,
  LJLK_FLAG_IS_POLARH = 1u << 2,
  LJLK_FLAG_IS_ACCEPTOR = 1u << 3,
  LJLK_FLAG_IS_CARBON_LK = 1u << 4,
  LJLK_FLAG_IS_HYDROGEN = 1u << 5,
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC unsigned int ljlk_flag_bits(Real flags) {
  return static_cast<unsigned int>(flags);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool ljlk_flag_set(Real flags, unsigned int bit) {
  return (static_cast<unsigned int>(flags) & bit) != 0u;
}

template <typename Real>
struct LJLKTypeParams {
  Real lj_radius;
  Real lj_sqrt_wdepth;
  Real lk_volume;
  Real lk_coeff;
  Real lk_inv_lambda2;
  Real flags;
};
template <typename Real>
Real tensor_lane(LJLKTypeParams<Real>);

template <typename Real>
struct LJGlobalParams {
  Real max_dis;
  Real lj_dlin_sigma_factor;
  Real lj_hbond_dis;
  Real lj_hbond_OH_donor_dis;
  Real lj_hbond_hdis;
};
template <typename Real>
Real tensor_lane(LJGlobalParams<Real>);

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
