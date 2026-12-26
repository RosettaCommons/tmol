#pragma once

#include <tmol/score/backbone_torsion/potentials/backbone_pair.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/rotamer_correlation.hh>
#include <tmol/utility/tensor/context_manager.hh>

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
  LAUNCH_BOX_128;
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
  LAUNCH_BOX_128;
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

namespace detail {

template <
    bool Backward,
    bool Derivatives,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename GradReal,
    typename Launch>
void launch_backbone_rotamer_score(
    ContextManager& mgr,
    BackboneInputs<Real, Int, Dev, true> in,
    TView<Int, 1, Dev> block_ind_for_rot,
    TView<Int, 2, Dev> dispatch_indices,
    TView<Real, 2, Dev> V,
    TView<Vec<GradReal, 3>, 2, Dev> dV_dxyz,
    TView<Real, 2, Dev> dTdV,
    bool output_block_pair_energies,
    TView<Int, 2, Dev> movable) {
  constexpr bool kDerivs = Backward || Derivatives;
  int const n_pairs = dispatch_indices.size(1);
  using Output = Term<Real, GradReal, Dev>;
  auto score = [=] TMOL_DEVICE_FUNC(int ind) {
    Real const w0 = Backward ? dTdV[0][ind] : Real(1);
    Real const w1 = Backward ? dTdV[1][ind] : Real(1);
    bool const pair_active = !Backward || w0 != Real(0) || w1 != Real(0);

    int const pose = dispatch_indices[0][ind];
    int const i = dispatch_indices[1][ind], j = dispatch_indices[2][ind];
    Block a{block_ind_for_rot[i], i, in.rotamer_types[i]};
    Block b{block_ind_for_rot[j], j, in.rotamer_types[j]};
    Output rama{w0, kDerivs ? dV_dxyz[0] : TView<Vec<GradReal, 3>, 1, Dev>{}};
    Output omega{w1, kDerivs ? dV_dxyz[1] : TView<Vec<GradReal, 3>, 1, Dev>{}};
    Real e0 = Real(0), e1 = Real(0);

    int const lane = ind & 31;
    int const warp_n = min(32, n_pairs - (ind - lane));
    unsigned const warp_mask =
        warp_n == 32 ? 0xffffffffu : ((1u << warp_n) - 1u);

    // Sparse pairs are sorted by rotamer, not by bond direction. A two-block
    // cycle has two directed bonds in the same output slot.
#pragma unroll 1
    for (int dir = 0; dir < 2; ++dir) {
      Block const from = dir == 0 ? a : b;
      Block const to = dir == 0 ? b : a;
      bool const dir_active =
          pair_active && !(dir == 1 && a.index == b.index)
          && (in.neighbor(pose, from.index, in.tables.upper[from.type])
              == to.index)
          && !in.frozen(movable, pose, from.index, to.index, from.type);
      if constexpr (kDerivs) {
#ifdef __CUDA_ARCH__
        static_assert(Launch::sm_ptx::nt % 32 == 0);
        if (!__any_sync(warp_mask, dir_active)) continue;
#else
        if (!dir_active) continue;
#endif
        in.template score<Backward, true, true>(
            pose,
            from,
            to,
            rama,
            omega,
            e0,
            e1,
            dir_active,
            lane,
            warp_n,
            warp_mask);
      } else {
        if (!dir_active) continue;
        in.template score<Backward, false, false>(
            pose, from, to, rama, omega, e0, e1);
      }
    }

    if (!Backward) {
      if (output_block_pair_energies) {
        if (e0 != Real(0)) V[0][ind] += e0;
        if (e1 != Real(0)) V[1][ind] += e1;
      } else {
#ifdef __CUDA_ARCH__
        static_assert(Launch::sm_ptx::nt % 32 == 0);
        int const prev_pose = __shfl_up_sync(warp_mask, pose, 1);
        bool const is_head = (lane == 0) || (pose != prev_pose);
        unsigned const heads = __ballot_sync(warp_mask, is_head);
        unsigned const above = (heads >> lane) >> 1;
        int const run_rem = above ? __ffs(above) : (warp_n - lane);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          Real const other_e0 = __shfl_down_sync(warp_mask, e0, offset);
          Real const other_e1 = __shfl_down_sync(warp_mask, e1, offset);
          if (offset < run_rem) {
            e0 += other_e0;
            e1 += other_e1;
          }
        }
        if (is_head) {
          if (e0 != Real(0)) common::accumulate<Dev, Real>::add(V[0][pose], e0);
          if (e1 != Real(0)) common::accumulate<Dev, Real>::add(V[1][pose], e1);
        }
#else
        if (e0 != Real(0)) common::accumulate<Dev, Real>::add(V[0][pose], e0);
        if (e1 != Real(0)) common::accumulate<Dev, Real>::add(V[1][pose], e1);
#endif
      }
    }
  };
  if (!Backward && !Derivatives && output_block_pair_energies)
    DeviceDispatch<Dev>::template forall_independent<Launch>(
        mgr, n_pairs, score);
  else
    DeviceDispatch<Dev>::template forall<Launch>(mgr, n_pairs, score);
}

}  // namespace detail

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
  detail::BackboneInputs<Real, Int, Dev, true> in{
      {lockstep_group_for_block, block_type_ind_for_rot},
      rot_coords,
      rot_coord_offset,
      first_rot_for_block,
      first_rot_block_type,
      pose_stack_inter_block_connections,
      tables};
  LAUNCH_BOX_128_OCC_AS(deriv_launch_t, sizeof(Real) == 8 ? 4 : 5);
  LAUNCH_BOX_128_OCC_AS(score_launch_t, 6);
  if constexpr (Backward) {
    detail::launch_backbone_rotamer_score<
        true,
        true,
        DeviceDispatch,
        Dev,
        Real,
        Int,
        GradReal,
        deriv_launch_t>(
        mgr,
        in,
        block_ind_for_rot,
        dispatch_indices,
        V,
        dV_dxyz,
        dTdV,
        output_block_pair_energies,
        movable);
  } else if (accumulate_derivs) {
    detail::launch_backbone_rotamer_score<
        false,
        true,
        DeviceDispatch,
        Dev,
        Real,
        Int,
        GradReal,
        deriv_launch_t>(
        mgr,
        in,
        block_ind_for_rot,
        dispatch_indices,
        V,
        dV_dxyz,
        dTdV,
        output_block_pair_energies,
        movable);
  } else {
    detail::launch_backbone_rotamer_score<
        false,
        false,
        DeviceDispatch,
        Dev,
        Real,
        Int,
        GradReal,
        score_launch_t>(
        mgr,
        in,
        block_ind_for_rot,
        dispatch_indices,
        V,
        dV_dxyz,
        dTdV,
        output_block_pair_energies,
        movable);
  }
}

}  // namespace tmol::score::backbone_torsion::potentials
