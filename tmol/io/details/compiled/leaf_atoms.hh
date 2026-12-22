#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/score/common/uaid_util.hh>

namespace tmol {
namespace io {
namespace details {
namespace compiled {

using tmol::portable::Vec;

template <typename Int, typename Real, tmol::Device Dev>
struct select_leaf_ancestors {
  struct anc_and_geom {
    Int anc0;
    Int anc1;
    Int anc2;
    Real D;
    Real theta;
    Real phi;
    // built from the primary (rather than the backup) ancestors
    bool primary;

    static anc_and_geom TMOL_HOST_DEVICE_FUNC empty() {
      return {Int(-1), Int(-1), Int(-1), Real(0), Real(0), Real(0), false};
    }
  };

  template <typename Context>
  static auto TMOL_HOST_DEVICE_FUNC find_ancestors(
      int pose_ind,
      int block_ind,
      int atom_ind,
      int block_type,
      Context const& c) -> anc_and_geom {
    // A frame is usable only if all three ancestors are already placed.
    for (int backup = 0; backup < 2; ++backup) {
      auto const& frames = backup ? c.block_type_atom_ancestors_backup
                                  : c.block_type_atom_ancestors;
      Int anc[3];
      bool ready = true;
      for (int i = 0; i < 3; ++i) {
        anc[i] = score::common::resolve_atom_from_uaid<Int, Dev>(
            frames[block_type][atom_ind][i],
            block_ind,
            pose_ind,
            c.pose_stack_block_coord_offset,
            c.pose_stack_block_type,
            c.pose_stack_inter_block_connections,
            c.block_type_atom_downstream_of_conn);
        if (anc[i] == -1 || c.missing(pose_ind, anc[i])) {
          ready = false;
          break;
        }
      }
      if (ready) {
        auto const& icoors =
            backup ? c.block_type_atom_icoors_backup : c.block_type_atom_icoors;
        auto geom = icoors[block_type][atom_ind];
        return {anc[0], anc[1], anc[2], geom[2], geom[1], geom[0], !backup};
      }
    }
    return anc_and_geom::empty();
  }
};

}  // namespace compiled
}  // namespace details
}  // namespace io
}  // namespace tmol
