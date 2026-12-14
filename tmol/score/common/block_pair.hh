#pragma once

#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace common {

enum class PairEvaluationMode { Energy, EnergyAndDerivatives, Backward };

// One workgroup evaluates either a sparse [pose, rotamer, rotamer] column
// or an upper-triangle block pair (including the diagonal) within a pose.
struct BlockPair {
  int pose, block1, block2, rot1, rot2, type1, type2;

  // Negative rotamer indices and block types denote padding. Reject them
  // before looking up any dependent metadata. Backward reads each upstream
  // weight once per pair and skips unweighted pose pairs.
  template <PairEvaluationMode Mode, typename Ctx, typename Real, int Terms>
  TMOL_HOST_DEVICE_FUNC bool load(
      TMOL_THREAD Ctx const& ctx,
      int cta,
      TMOL_THREAD tmol::portable::array<Real, Terms>& weights) {
    if constexpr (Ctx::is_rotamer) {
      pose = ctx.dispatch_indices[0][cta];
      rot1 = ctx.dispatch_indices[1][cta];
      rot2 = ctx.dispatch_indices[2][cta];
      if (rot1 < 0 || rot2 < 0) return false;
      block1 = ctx.block_ind_for_rot[rot1];
      block2 = ctx.block_ind_for_rot[rot2];
      if constexpr (Mode == PairEvaluationMode::Backward) {
        for (int term = 0; term < Terms; ++term)
          weights[term] = ctx.dTdV[term][cta];
      }
    } else {
      pose = cta / ctx.max_n_upper_triangle_inds;
      auto indices = upper_triangle_inds_from_linear_index(
          cta % ctx.max_n_upper_triangle_inds, ctx.max_n_blocks + 1);
      block1 = get<0>(indices);
      block2 = get<1>(indices) - 1;
      if constexpr (Mode == PairEvaluationMode::Backward) {
        bool active = false;
        for (int term = 0; term < Terms; ++term) {
          weights[term] = ctx.dTdV[term][pose][block1][block2];
          active |= weights[term] != 0;
        }
        if (!active) return false;
      }
      rot1 = ctx.rot_offset_for_block[pose][block1];
      rot2 = ctx.rot_offset_for_block[pose][block2];
      if (rot1 < 0 || rot2 < 0) return false;
    }
    type1 = ctx.block_type_ind_for_rot[rot1];
    type2 = ctx.block_type_ind_for_rot[rot2];
    return type1 >= 0 && type2 >= 0;
  }
};

}  // namespace common
}  // namespace score
}  // namespace tmol
