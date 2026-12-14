#pragma once

#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/native.hh>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/sphere_overlap_ctx.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/common/sphere_overlap_preparation.hh>
#include <tmol/score/common/sphere_overlap_kernels.hh>
#include <tmol/score/common/rotamer_dispatch.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/score/common/sphere_overlap_mps_kernels_source.h>
#endif
#include <tmol/score/common/upper_triangle_indices.hh>

#include <tmol/utility/tensor/context_manager.hh>

namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {

using tmol::portable::Vec;

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct compute_rot_spheres {
  // Templated on the coordinate view so terms can move from Eigen to
  // tmol::portable::Vec independently; both spell a 3-vector of Real.
  template <typename CoordTView>
  static void f(
      ContextManager& mgr,
      CoordTView rot_coords,
      TView<Int, 1, D> rot_coord_offset,
      TView<Int, 1, D> block_type_ind_for_rot,
      TView<Int, 1, D> block_type_n_atoms,
      TView<Real, 2, D> rot_spheres) {
    // One context, three backends: the generic launch captures it in a device
    // lambda, the Metal launch binds its views as buffers, and both reach the
    // same body in sphere_overlap_kernels.hh.
    RotSpheresCtxT<
        tmol::score::common::TViewBinder<D>::template View,
        Real,
        Int>
        ctx;
    ctx.rot_coords = rot_coords;
    ctx.rot_coord_offset = rot_coord_offset;
    ctx.block_type_ind_for_rot = block_type_ind_for_rot;
    ctx.block_type_n_atoms = block_type_n_atoms;
    ctx.rot_spheres = rot_spheres;

    if (D == tmol::Device::MPS) {
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "compute_rot_spheres_f32",
          ctx,
          rot_coord_offset.size(0),
          true);
    } else {
      launch_rotamer_spheres<DeviceDispatch, D, Real, Int>(mgr, ctx);
    }
  }
};

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int,
    bool ResetCount = false>
struct compute_block_spheres {
  // Templated on the coordinate view so terms can move from Eigen to
  // tmol::portable::Vec independently; both spell a 3-vector of Real.
  template <typename CoordTView>
  static void f(
      ContextManager& mgr,
      CoordTView rot_coords,
      TView<Int, 1, D> rot_coord_offset,
      TView<Int, 1, D> block_ind_for_rot,
      TView<Int, 1, D> pose_ind_for_rot,
      TView<Int, 1, D> block_type_ind_for_rot,
      TView<Int, 1, D> block_type_n_atoms,
      TView<Real, 3, D> block_spheres,
      Int* count_to_reset = nullptr) {
    if (D == tmol::Device::MPS) {
      // Metal cannot launch a device lambda, so the same body is reached
      // through a named entry point instead of through compute_spheres.
      BlockSpheresCtxT<
          tmol::score::common::TViewBinder<D>::template View,
          Real,
          Int>
          ctx;
      ctx.rot_coords = rot_coords;
      ctx.rot_coord_offset = rot_coord_offset;
      ctx.block_ind_for_rot = block_ind_for_rot;
      ctx.pose_ind_for_rot = pose_ind_for_rot;
      ctx.block_type_ind_for_rot = block_type_ind_for_rot;
      ctx.block_type_n_atoms = block_type_n_atoms;
      ctx.block_spheres = block_spheres;
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "compute_block_spheres_f32",
          ctx,
          block_ind_for_rot.size(0),
          true);
    } else {
      compute_block_spheres_native<DeviceDispatch, D, Real, Int, ResetCount>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          block_type_n_atoms,
          block_spheres,
          count_to_reset);
    }
  }
};

// Metal counterpart of launch_precomputed_block_neighbors: one threadgroup per
// slot of the list. The count lives on the device, so the grid covers the
// list's capacity and the entry drops slots at or past neighbor_indices[0];
// see TMOL_MPS_BLOCK_NEIGHBOR_CANDIDATE.
template <tmol::Device D, typename Int, typename Ctx>
void mps_launch_block_neighbors(
    char const* source,
    char const* kernel,
    Ctx& ctx,
    TView<Int, 1, D> neighbor_indices) {
  tmol::score::common::mps_launch_if<D>(
      source, kernel, ctx, int64_t(neighbor_indices.size(0)) - 1, true);
}

// Compute block-level bounding spheres that enclose all rotamers for each
// block, using pre-computed per-rotamer spheres.  One thread per block; serial
// loop over n_rots_for_block[pose][block] rotamers.  Safe for packing (no
// write races) unlike compute_block_spheres which launches per rotamer.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct compute_block_spheres_from_rot_spheres {
  static void f(
      ContextManager& mgr,
      TView<Real, 2, D> rot_spheres,          // [n_rots_global, 4]
      TView<Int, 2, D> n_rots_for_block,      // [n_poses, max_n_blocks]
      TView<Int, 2, D> rot_offset_for_block,  // [n_poses, max_n_blocks] global
      TView<Real, 3, D> block_spheres         // [n_poses, max_n_blocks, 4] out
  ) {
    int const n_poses = n_rots_for_block.size(0);
    int const max_n_blocks = n_rots_for_block.size(1);
    int const n_pose_blocks = common::checked_dispatch_product(
        n_poses, max_n_blocks, "rotamer block-sphere dispatch");

    BlockSpheresFromRotCtxT<
        tmol::score::common::TViewBinder<D>::template View,
        Real,
        Int>
        ctx;
    ctx.rot_spheres = rot_spheres;
    ctx.n_rots_for_block = n_rots_for_block;
    ctx.rot_offset_for_block = rot_offset_for_block;
    ctx.block_spheres = block_spheres;
    ctx.max_n_blocks = max_n_blocks;

    if (D == tmol::Device::MPS) {
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "compute_block_spheres_from_rot_f32",
          ctx,
          n_pose_blocks,
          false);
    } else {
      launch_blocks_from_rotamer_spheres<DeviceDispatch, D, Real, Int>(
          mgr, ctx);
    }
  }
};

// Convert block and rotamer bounding spheres into rotamer-pair dispatch indices
// (the same [3, n_pairs] format as rot_neighbor_indices). Canonical packed
// upper-triangle block pairs avoid all square block-pair scratch while
// retaining the original pose-major, b1-major, b2-major ordering.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct rot_neighbor_indices_from_block_neighbors {
  // Exclusive scan of the per-candidate counts.
  //
  // DeviceDispatch::scan takes raw pointers, which Metal cannot honour: an
  // MPS tensor's data pointer is an MTLBuffer handle, not an address a kernel
  // can be handed, and the stable ABI exposes no cumsum. The scan runs on the
  // host there instead -- which costs no extra synchronization, because the
  // caller has already blocked on the overflow flag and the count sum
  // immediately above.
  static auto exclusive_scan_counts(
      ContextManager& mgr, TPack<Int, 1, D>& counts_t, int n_candidates)
      -> TPack<Int, 1, D> {
    if (D == tmol::Device::MPS) {
      auto host_counts =
          counts_t.tensor.to(tmol::native::Device(tmol::native::kCPU));
      auto host_offsets_t =
          TPack<Int, 1, tmol::Device::CPU>::empty({int64_t(n_candidates)});
      Int const* counts = host_counts.template data_ptr<Int>();
      Int* offsets = host_offsets_t.tensor.template data_ptr<Int>();
      Int running = 0;
      for (int i = 0; i < n_candidates; ++i) {
        offsets[i] = running;
        running += counts[i];
      }
      return TPack<Int, 1, D>(
          host_offsets_t.tensor.to(counts_t.tensor.device()));
    }
    auto offsets_t = TPack<Int, 1, D>::zeros({n_candidates});
    DeviceDispatch<D>::template scan<tmol::portable::scan_type::exclusive>(
        mgr,
        counts_t.view.data(),
        offsets_t.view.data(),
        n_candidates,
        tmol::portable::plus_t<Int>());
    return offsets_t;
  }

  static auto f(
      ContextManager& mgr,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Real, 3, D> block_spheres,
      TView<Int, 2, D> n_rots_for_block,      // [n_poses, max_n_blocks]
      TView<Int, 2, D> rot_offset_for_block,  // [n_poses, max_n_blocks] global
      TView<Real, 2, D> rot_spheres,          // [n_rots_global, 4]
      TView<Int, 2, D> lockstep_group_for_block,
      Real reach,
      int64_t candidate_begin = 0,
      int64_t candidate_count = -1) -> TPack<Int, 2, D> {
    int const n_poses = pose_stack_block_type.size(0);
    int const max_n_blocks = pose_stack_block_type.size(1);
    auto const window = rotamer_pair_window(
        n_poses, max_n_blocks, candidate_begin, candidate_count);
    int const block_pairs_per_pose = window.block_pairs_per_pose;
    int const n_candidates = window.n_candidates;
    if (n_candidates == 0) {
      return TPack<Int, 2, D>::empty({3, 0});
    }

    // Step 1: per-block-pair rotamer pair counts.
    // For diagonal (b1==b2): only self-pairs (r,r), count = n_rots[b1].
    // For off-diagonal (b1<b2): count the overlapping rotamer spheres.
    auto pair_counts_t = TPack<Int, 1, D>::zeros({n_candidates});
    auto pair_count_overflow_t = TPack<int64_t, 1, D>::zeros({1});

    RotPairListCtxT<
        tmol::score::common::TViewBinder<D>::template View,
        Real,
        Int>
        ctx;
    ctx.pose_stack_block_type = pose_stack_block_type;
    ctx.block_spheres = block_spheres;
    ctx.n_rots_for_block = n_rots_for_block;
    ctx.rot_offset_for_block = rot_offset_for_block;
    ctx.rot_spheres = rot_spheres;
    ctx.lockstep_group_for_block = lockstep_group_for_block;
    ctx.pair_counts = pair_counts_t.view;
    ctx.pair_count_overflow = pair_count_overflow_t.view;
    ctx.max_n_blocks = max_n_blocks;
    ctx.block_pairs_per_pose = block_pairs_per_pose;
    ctx.candidate_begin = int(candidate_begin);
    ctx.reach = reach;
    // The fill pass reuses this context; its two remaining views are bound
    // once the scan and the output allocation exist. They are bound to the
    // counts for now so the Metal collector never sees an undefined view.
    ctx.pair_offsets = pair_counts_t.view;
    auto indices_placeholder_t = TPack<Int, 2, D>::empty({3, 1});
    ctx.indices = indices_placeholder_t.view;

    if (D == tmol::Device::MPS) {
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "rot_pair_counts_f32",
          ctx,
          n_candidates,
          false);
    } else {
      launch_rotamer_pair_counts<DeviceDispatch, D, Real, Int>(mgr, ctx);
    }

    // Step 2: check an int64 reduction before scanning int32 offsets. This
    // preserves the signed-32-bit dispatch limit without two int64 pair arrays.
    if (pair_count_overflow_t.tensor.template item<int64_t>() != 0) {
      throw std::overflow_error(
          "rotamer block-pair dispatch exceeds the signed 32-bit native "
          "dispatch limit (2147483647)");
    }
    int64_t const total_64 =
        pair_counts_t.tensor.sum(tmol::native::ScalarType::Long)
            .template item<int64_t>();
    int const total =
        common::checked_dispatch_size(total_64, "rotamer block-pair dispatch");

    auto pair_offsets_t =
        exclusive_scan_counts(mgr, pair_counts_t, n_candidates);

    // Step 3: allocate output [3, total] (every slot is written by pair fill)
    auto indices_t = TPack<Int, 2, D>::empty({3, total});
    ctx.pair_offsets = pair_offsets_t.view;
    ctx.indices = indices_t.view;

    // Step 4: fill -- one thread per block pair, serial loop over rot pairs.
    // Diagonal (b1==b2): only (r,r) self-pairs (intrares scoring).
    // Same lockstep group: matching states; otherwise overlapping spheres.
    if (D == tmol::Device::MPS) {
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "rot_pair_fill_f32",
          ctx,
          n_candidates,
          false);
    } else {
      launch_rotamer_pair_fill<DeviceDispatch, D, Real, Int>(mgr, ctx);
    }

    return indices_t;
  }
};

// Candidate (pose, block pair) indices whose bounding spheres lie within
// `reach`, skipping pairs of two frozen blocks. Element 0 is the live count.
template <
    template <tmol::Device> class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
struct build_block_neighbor_indices {
  static auto f(
      ContextManager& mgr,
      TView<Vec<Real, 3>, 1, D> rot_coords,
      TView<Int, 1, D> rot_coord_offset,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Int, 1, D> block_ind_for_rot,
      TView<Int, 1, D> pose_ind_for_rot,
      TView<Int, 1, D> block_type_ind_for_rot,
      TView<Int, 1, D> block_type_n_atoms,
      TView<Int, 2, D> movable_blocks,
      Real reach) -> TPack<Int, 1, D> {
    int const n_poses = pose_stack_block_type.size(0);
    int const max_n_blocks = pose_stack_block_type.size(1);
    int const n_pairs = score::common::checked_triangular_size(
        max_n_blocks, true, "block-neighbor candidates");
    int const n_candidates = score::common::checked_dispatch_product(
        n_poses, n_pairs, "block-neighbor candidates");
    auto block_spheres_t =
        D == Device::CPU ? TPack<Real, 3, D>::zeros({n_poses, max_n_blocks, 4})
                         : TPack<Real, 3, D>::empty({n_poses, max_n_blocks, 4});
    if constexpr (D == Device::CUDA) {
      auto neighbor_indices_t =
          rot_coord_offset.size(0) == 0
              ? TPack<Int, 1, D>::zeros({int64_t(n_candidates) + 1})
              : TPack<Int, 1, D>::empty({int64_t(n_candidates) + 1});
      score::common::sphere_overlap::
          compute_block_spheres<DeviceOperations, D, Real, Int, true>::f(
              mgr,
              rot_coords,
              rot_coord_offset,
              block_ind_for_rot,
              pose_ind_for_rot,
              block_type_ind_for_rot,
              block_type_n_atoms,
              block_spheres_t.view,
              neighbor_indices_t.view.data());
      score::common::sphere_overlap::
          detect_compact_block_neighbors<DeviceOperations, D, Real, Int>::f(
              mgr,
              pose_stack_block_type,
              block_spheres_t.view,
              neighbor_indices_t.view,
              movable_blocks,
              reach);
      return neighbor_indices_t;
    } else if constexpr (D == Device::MPS) {
      // The CPU branch below cannot be instantiated here: its spatial-sweep
      // helper reads host memory, and an MPS tensor's data pointer is an
      // MTLBuffer. Metal builds the list as CUDA does, by atomic append.
      auto neighbor_indices_t =
          TPack<Int, 1, D>::zeros({int64_t(n_candidates) + 1});
      score::common::sphere_overlap::
          compute_block_spheres<DeviceOperations, D, Real, Int>::f(
              mgr,
              rot_coords,
              rot_coord_offset,
              block_ind_for_rot,
              pose_ind_for_rot,
              block_type_ind_for_rot,
              block_type_n_atoms,
              block_spheres_t.view);
      BlockNeighborListCtxT<
          tmol::score::common::TViewBinder<D>::template View,
          Real,
          Int>
          ctx;
      ctx.pose_stack_block_type = pose_stack_block_type;
      ctx.block_spheres = block_spheres_t.view;
      ctx.movable_blocks = movable_blocks;
      ctx.neighbor_indices = neighbor_indices_t.view;
      ctx.max_n_blocks = max_n_blocks;
      ctx.n_pairs = n_pairs;
      ctx.n_candidates = n_candidates;
      ctx.reach = reach;
      tmol::score::common::mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "detect_block_neighbor_list_f32",
          ctx,
          n_candidates,
          false);
      return neighbor_indices_t;
    } else {
      score::common::sphere_overlap::
          compute_block_spheres<DeviceOperations, D, Real, Int>::f(
              mgr,
              rot_coords,
              rot_coord_offset,
              block_ind_for_rot,
              pose_ind_for_rot,
              block_type_ind_for_rot,
              block_type_n_atoms,
              block_spheres_t.view);
      std::vector<Int> retained;
      if (score::common::sphere_overlap::
              try_cpu_spatial_compact_block_neighbors(
                  pose_stack_block_type,
                  block_spheres_t.view,
                  movable_blocks,
                  reach,
                  retained)) {
        auto neighbor_indices_t =
            TPack<Int, 1, D>::empty({int64_t(retained.size()) + 1});
        neighbor_indices_t.view[0] = static_cast<Int>(retained.size());
        if (!retained.empty()) {
          std::memcpy(
              neighbor_indices_t.view.data() + 1,
              retained.data(),
              retained.size() * sizeof(Int));
        }
        return neighbor_indices_t;
      }
      auto neighbor_indices_t =
          TPack<Int, 1, D>::zeros({int64_t(n_candidates) + 1});
      score::common::sphere_overlap::
          detect_compact_block_neighbors<DeviceOperations, D, Real, Int>::f(
              mgr,
              pose_stack_block_type,
              block_spheres_t.view,
              neighbor_indices_t.view,
              movable_blocks,
              reach);
      return neighbor_indices_t;
    }
  }
};

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
