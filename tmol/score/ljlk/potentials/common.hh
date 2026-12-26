#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/metal_view.hh>
#include "params_types.hh"

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

#define def auto TMOL_HOST_DEVICE_FUNC

template <typename Real, typename Int>
def connectivity_weight(Int bonded_path_length) -> Real {
  if (bonded_path_length > 4) {
    return Real(1);
  } else if (bonded_path_length == 4) {
    return Real(0.2);
  } else {
    return Real(0);
  }
}

template <typename Real, typename TypeParams, typename GlobalParams>
def lj_sigma(TypeParams i, TypeParams j, GlobalParams global) -> Real {
  // mirror Rosetta Etable.cc hbond-radii logic
  //    1) decide whether this is a donor/acceptor pair
  //    2) determine if either partner is a hydroxyl _donor_
  unsigned int const fi = ljlk_flag_bits(i.flags);
  unsigned int const fj = ljlk_flag_bits(j.flags);
  bool const i_don = (fi & LJLK_FLAG_IS_DONOR) != 0u;
  bool const j_don = (fj & LJLK_FLAG_IS_DONOR) != 0u;
  bool const i_acc = (fi & LJLK_FLAG_IS_ACCEPTOR) != 0u;
  bool const j_acc = (fj & LJLK_FLAG_IS_ACCEPTOR) != 0u;
  if ((i_don && j_acc) || (j_don && i_acc)) {
    if ((i_don && ((fi & LJLK_FLAG_IS_HYDROXYL) != 0u))
        || (j_don && ((fj & LJLK_FLAG_IS_HYDROXYL) != 0u))) {
      // hydroxyl donor/acceptor pair
      return global.lj_hbond_OH_donor_dis;
    } else {
      // standard donor/acceptor pair
      return global.lj_hbond_dis;
    }
  } else if (
      (((fi & LJLK_FLAG_IS_POLARH) != 0u) && j_acc)
      || (((fj & LJLK_FLAG_IS_POLARH) != 0u) && i_acc)) {
    // hydrogen/acceptor pair
    return global.lj_hbond_hdis;
  } else {
    // standard lj
    return i.lj_radius + j.lj_radius;
  }
}

#undef def

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
