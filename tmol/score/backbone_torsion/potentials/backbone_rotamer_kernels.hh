#pragma once

#include <tmol/score/backbone_torsion/potentials/backbone_pair.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/rotamer_correlation.hh>

namespace tmol::score::backbone_torsion::potentials {
// Caller-owned native sparse preparation and science. Count buffers and score/
// derivative outputs start at zero. Exclusive scan and allocation remain with
// the caller; count offsets are int64, preserving the mature sparse traversal.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int>
void backbone_rotamer_count_native(
    ContextManager& mgr,
    TView<Int, 2, Dev> n_rots_for_block,
    TView<Int, 2, Dev> pose_stack_block_type,
    TView<Vec<Int, 2>, 3, Dev> pose_stack_inter_block_connections,
    TView<Int, 1, Dev> block_type_upper_conn_ind,
    TView<int64_t, 2, Dev> n_energies_for_block,
    TView<Int, 2, Dev> lockstep_group_for_block = {}) {
  LAUNCH_BOX_32;
  int const n_poses = pose_stack_block_type.size(0);
  int const max_n_blocks = pose_stack_block_type.size(1);
  int const n_pose_block_cells = common::checked_dispatch_product(
      n_poses, max_n_blocks, "backbone-torsion count dispatch");
  auto count_n_rotamer_energies = ([=] TMOL_DEVICE_FUNC(int index) {
    // The upper bond can score omega even when phi is undefined.
    int const pose_ind = index / max_n_blocks;
    int const block_ind = index % max_n_blocks;

    int const pose_block_type = pose_stack_block_type[pose_ind][block_ind];
    if (pose_block_type == -1) {
      return;
    }
    int const n_rots = n_rots_for_block[pose_ind][block_ind];

    int const upper_conn = block_type_upper_conn_ind[pose_block_type];
    if (upper_conn < 0) {
      return;
    }
    int const upper_nbr_block_ind =
        pose_stack_inter_block_connections[pose_ind][block_ind][upper_conn][0];
    if (upper_nbr_block_ind < 0) {
      return;
    }
    // A two-residue cycle has two directed peptide bonds but only one
    // unordered conformer pair. Its scoring entry evaluates both directions.
    int const other_type = pose_stack_block_type[pose_ind][upper_nbr_block_ind];
    if (other_type < 0) return;
    if (block_ind > upper_nbr_block_ind) {
      int const other_upper = block_type_upper_conn_ind[other_type];
      if (other_upper >= 0
          && pose_stack_inter_block_connections[pose_ind][upper_nbr_block_ind]
                                               [other_upper][0]
                 == block_ind) {
        return;
      }
    }
    int const upper_n_rots = n_rots_for_block[pose_ind][upper_nbr_block_ind];

    bool const coupled = common::same_rotamer_group(
        lockstep_group_for_block, pose_ind, block_ind, upper_nbr_block_ind);
    n_energies_for_block[pose_ind][block_ind] =
        int64_t(n_rots) * (coupled && upper_n_rots > 0 ? 1 : upper_n_rots);
  });
  DeviceDispatch<Dev>::template forall<launch_t>(
      mgr, n_pose_block_cells, count_n_rotamer_energies);
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int>
void backbone_rotamer_fill_native(
    ContextManager& mgr,
    TView<Int, 2, Dev> first_rot_for_block,
    TView<Int, 2, Dev> n_rots_for_block,
    TView<Int, 2, Dev> pose_stack_block_type,
    TView<Vec<Int, 2>, 3, Dev> pose_stack_inter_block_connections,
    TView<Int, 1, Dev> block_type_upper_conn_ind,
    TView<int64_t, 2, Dev> n_energies_for_block_offset,
    TView<Int, 1, Dev> block_for_dispatch,
    TView<Int, 2, Dev> dispatch_indices,
    TView<Int, 2, Dev> lockstep_group_for_block = {}) {
  LAUNCH_BOX_32;
  int const max_n_blocks = first_rot_for_block.size(1);
  auto mark_dispatch_indices = ([=] TMOL_DEVICE_FUNC(int index) {
    int const pose_and_block = block_for_dispatch[index];
    int const pose_ind = pose_and_block / max_n_blocks;
    int const block1_ind = pose_and_block % max_n_blocks;

    int const pose_block_type = pose_stack_block_type[pose_ind][block1_ind];
    int const upper_conn = block_type_upper_conn_ind[pose_block_type];
    int const upper_nbr_block_ind =
        pose_stack_inter_block_connections[pose_ind][block1_ind][upper_conn][0];
    int const upper_n_rots = n_rots_for_block[pose_ind][upper_nbr_block_ind];

    // invert the sparse index this block's pairs were counted into
    int const within =
        index - n_energies_for_block_offset[pose_ind][block1_ind];
    bool const coupled = common::same_rotamer_group(
        lockstep_group_for_block, pose_ind, block1_ind, upper_nbr_block_ind);
    int const local_rot1_ind = coupled ? within : within / upper_n_rots;
    int const local_rot2_ind =
        coupled ? within : within - local_rot1_ind * upper_n_rots;

    int const rot1_ind =
        first_rot_for_block[pose_ind][block1_ind] + local_rot1_ind;
    int const rot2_ind =
        first_rot_for_block[pose_ind][upper_nbr_block_ind] + local_rot2_ind;

    dispatch_indices[0][index] = pose_ind;
    // Sparse graph entries stay upper triangular, including closure bonds.
    dispatch_indices[1][index] = min(rot1_ind, rot2_ind);
    dispatch_indices[2][index] = max(rot1_ind, rot2_ind);
  });
  DeviceDispatch<Dev>::template forall<launch_t>(
      mgr, dispatch_indices.size(1), mark_dispatch_indices);
}

template <
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename GradReal = Real>
void backbone_rotamer_score_native(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, Dev> rot_coords,
    TView<Int, 1, Dev> rot_coord_offset,
    TView<Int, 2, Dev> first_rot_for_block,
    TView<Int, 2, Dev> first_rot_block_type,
    TView<Int, 1, Dev> block_ind_for_rot,
    TView<Int, 1, Dev> block_type_ind_for_rot,
    TView<Vec<Int, 2>, 3, Dev> pose_stack_inter_block_connections,
    BackboneTables<Real, Int, Dev> tables,
    TView<Int, 2, Dev> dispatch_indices,
    TView<Real, 2, Dev> V,
    TView<Vec<GradReal, 3>, 2, Dev> dV_dxyz,
    TView<Real, 2, Dev> dTdV,
    bool output_block_pair_energies,
    bool accumulate_derivs,
    TView<Int, 2, Dev> lockstep_group_for_block = {},
    TView<Int, 2, Dev> movable = {}) {
  using Output = detail::Term<Real, Real, GradReal, Dev>;
  detail::BackboneInputs<Real, Int, Dev> in{
      rot_coords,
      rot_coord_offset,
      first_rot_for_block,
      first_rot_block_type,
      pose_stack_inter_block_connections,
      tables,
      lockstep_group_for_block,
      block_type_ind_for_rot};
  auto score = [=] TMOL_DEVICE_FUNC(int ind) {
    int const pose = dispatch_indices[0][ind];
    int const i = dispatch_indices[1][ind], j = dispatch_indices[2][ind];
    detail::Block a{block_ind_for_rot[i], i, in.rotamer_types[i]};
    detail::Block b{block_ind_for_rot[j], j, in.rotamer_types[j]};
    int const slot = output_block_pair_energies ? ind : pose;
    Output rama{
        Backward ? nullptr : &V[0][slot],
        Backward ? dTdV[0][ind] : Real(1),
        {}};
    Output omega{
        Backward ? nullptr : &V[1][slot],
        Backward ? dTdV[1][ind] : Real(1),
        {}};
    if (Backward || accumulate_derivs) {
      rama.gradient = dV_dxyz[0];
      omega.gradient = dV_dxyz[1];
    }

    // Sparse pairs are sorted by rotamer, not by bond direction. A two-block
    // cycle has two directed bonds in the same output slot.
    auto direction = [&](detail::Block from, detail::Block to) {
      if (in.neighbor(pose, from.index, in.tables.upper[from.type]) != to.index)
        return;
      if (in.frozen(movable, pose, from.index, to.index, from.type)) return;
      if (Backward || accumulate_derivs)
        in.template score<true>(pose, from, to, rama, omega);
      else
        in.template score<false>(pose, from, to, rama, omega);
    };
    direction(a, b);
    if (a.index != b.index) direction(b, a);
  };
  LAUNCH_BOX_32;
  if (!Backward && output_block_pair_energies && !accumulate_derivs)
    DeviceDispatch<Dev>::template forall_independent<launch_t>(
        mgr, dispatch_indices.size(1), score);
  else
    DeviceDispatch<Dev>::template forall<launch_t>(
        mgr, dispatch_indices.size(1), score);
}

}  // namespace tmol::score::backbone_torsion::potentials
