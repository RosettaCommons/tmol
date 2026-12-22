#pragma once

#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace common {

enum { atom_pair_tile_size = 32, atom_pair_max_connections = 12 };

enum class PairEvaluationMode { Energy, EnergyAndDerivatives, Backward };

// One workgroup evaluates either a sparse [pose, rotamer, rotamer] column
// or an upper-triangle block pair (including the diagonal) within a pose.
struct BlockPair {
  int pose, block1, block2, rot1, rot2, type1, type2;

  // Negative rotamer indices and block types denote padding. Check each
  // index before accessing the corresponding metadata.
  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC bool load_sparse(TMOL_THREAD Ctx const& ctx, int cta) {
    pose = ctx.dispatch_indices[0][cta];
    rot1 = ctx.dispatch_indices[1][cta];
    rot2 = ctx.dispatch_indices[2][cta];
    if (rot1 < 0 || rot2 < 0) return false;
    block1 = ctx.block_ind_for_rot[rot1];
    block2 = ctx.block_ind_for_rot[rot2];
    return load_types(ctx);
  }

  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC bool load_pose(
      TMOL_THREAD Ctx const& ctx, int p, int b1, int b2) {
    pose = p;
    block1 = b1;
    block2 = b2;
    rot1 = ctx.rot_offset_for_block[p][b1];
    rot2 = ctx.rot_offset_for_block[p][b2];
    if (rot1 < 0 || rot2 < 0) return false;
    return load_types(ctx);
  }

  // This flag is constant across every tile and atom pair in the workgroup.
  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC bool crossover_3full(TMOL_THREAD Ctx const& ctx) const {
    return block1 != block2 && ctx.block_type_all_atoms_ligand_typed[type1]
           && ctx.block_type_all_atoms_ligand_typed[type2];
  }

  // Whole-pose and sparse scoring share the same per-pair weights.
  // Backward skips zero-weight pose pairs before reading rotamer metadata.
  template <PairEvaluationMode Mode, typename Ctx, typename Real, int Terms>
  TMOL_HOST_DEVICE_FUNC bool load(
      TMOL_THREAD Ctx const& ctx,
      int cta,
      TMOL_THREAD tmol::portable::array<Real, Terms>& weights) {
    if constexpr (Ctx::is_rotamer) {
      if (!load_sparse(ctx, cta)) return false;
      if constexpr (Mode == PairEvaluationMode::Backward) {
        for (int term = 0; term < Terms; ++term)
          weights[term] = ctx.dTdV[term][cta];
      }
      return true;
    } else {
      int const p = cta / ctx.max_n_upper_triangle_inds;
      auto indices = upper_triangle_inds_from_linear_index(
          cta % ctx.max_n_upper_triangle_inds, ctx.max_n_blocks + 1);
      int const b1 = get<0>(indices);
      int const b2 = get<1>(indices) - 1;
      if constexpr (Mode == PairEvaluationMode::Backward) {
        bool active = false;
        for (int term = 0; term < Terms; ++term) {
          weights[term] = ctx.dTdV[term][p][b1][b2];
          active |= weights[term] != 0;
        }
        if (!active) return false;
      }
      return load_pose(ctx, p, b1, b2);
    }
  }

 private:
  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC bool load_types(TMOL_THREAD Ctx const& ctx) {
    type1 = ctx.block_type_ind_for_rot[rot1];
    type2 = ctx.block_type_ind_for_rot[rot2];
    return type1 >= 0 && type2 >= 0;
  }
};

}  // namespace common
}  // namespace score
}  // namespace tmol
