#pragma once

#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/native.hh>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/score/common/counting.hh>

#include <tmol/score/common/sphere_overlap_ctx.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/common/sphere_overlap_preparation.hh>
#include <tmol/score/common/rotamer_dispatch.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/score/common/sphere_overlap_mps_kernels_source.h>
#endif

#include <tmol/utility/tensor/context_manager.hh>

namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {

using tmol::portable::Vec;

namespace detail {

template <tmol::Device D, typename Ctx, typename Generic>
void dispatch_sphere_overlap(
    char const* shader, Ctx& ctx, int64_t count, bool wg, Generic&& launch) {
  if constexpr (D == tmol::Device::MPS) {
    tmol::score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
        shader,
        ctx,
        count,
        wg);
  } else {
    (void)shader;
    (void)ctx;
    (void)count;
    (void)wg;
    launch();
  }
}

}  // namespace detail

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
    RotSpheresCtxT<TViewBinder<D>::template View, Real, Int> ctx{
        rot_coords,
        rot_coord_offset,
        block_type_ind_for_rot,
        block_type_n_atoms,
        rot_spheres};
    detail::dispatch_sphere_overlap<D>(
        "compute_rot_spheres_f32", ctx, rot_coord_offset.size(0), true, [&] {
          launch_rotamer_spheres<DeviceDispatch, D, Real, Int>(mgr, ctx);
        });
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

// Compute block-level bounding spheres enclosing all rotamers for each block.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct compute_block_spheres_from_rot_spheres {
  static void f(
      ContextManager& mgr,
      TView<Real, 2, D> rot_spheres,
      TView<Int, 2, D> n_rots_for_block,
      TView<Int, 2, D> rot_offset_for_block,
      TView<Real, 3, D> block_spheres) {
    int const n_poses = common::checked_dispatch_size(
        n_rots_for_block.size(0), "rotamer block-sphere dispatch");
    int const max_n_blocks = common::checked_dispatch_size(
        n_rots_for_block.size(1), "rotamer block-sphere dispatch");
    int const n_pose_blocks = common::checked_dispatch_product(
        n_poses, max_n_blocks, "rotamer block-sphere dispatch");
    BlockSpheresFromRotCtxT<TViewBinder<D>::template View, Real, Int> ctx{
        rot_spheres,
        n_rots_for_block,
        rot_offset_for_block,
        block_spheres,
        max_n_blocks};
    detail::dispatch_sphere_overlap<D>(
        "compute_block_spheres_from_rot_f32", ctx, n_pose_blocks, false, [&] {
          launch_blocks_from_rotamer_spheres<DeviceDispatch, D, Real, Int>(
              mgr, ctx);
        });
  }
};

// Convert block and rotamer bounding spheres into rotamer-pair dispatch indices
// ([3, n_pairs]), retaining pose-major, b1-major, b2-major ordering.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct rot_neighbor_indices_from_block_neighbors {
  // Exclusive scan of per-candidate counts. Metal runs the scan on host
  // because MPS tensors cannot hand raw pointers to DeviceDispatch::scan.
  static auto exclusive_scan_counts(
      ContextManager& mgr, TPack<Int, 1, D>& counts_t, int n_candidates)
      -> TPack<Int, 1, D> {
    if constexpr (D == tmol::Device::MPS) {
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
    auto offsets_t = TPack<Int, 1, D>::empty({n_candidates});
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
      TView<Int, 2, D> n_rots_for_block,
      TView<Int, 2, D> rot_offset_for_block,
      TView<Real, 2, D> rot_spheres,
      TView<Int, 2, D> lockstep_group_for_block,
      Real reach,
      int64_t candidate_begin = 0,
      int64_t candidate_count = -1) -> TPack<Int, 2, D> {
    int const n_poses = common::checked_dispatch_size(
        pose_stack_block_type.size(0),
        "rotamer block-pair dispatch candidates");
    int const max_n_blocks = common::checked_dispatch_size(
        pose_stack_block_type.size(1),
        "rotamer block-pair dispatch candidates per pose");
    auto const window = rotamer_pair_window(
        n_poses, max_n_blocks, candidate_begin, candidate_count);
    int const n_candidates = window.n_candidates;
    if (n_candidates == 0) return TPack<Int, 2, D>::empty({3, 0});

    auto pair_counts_t = TPack<Int, 1, D>::zeros({n_candidates});
    auto pair_count_overflow_t = TPack<int64_t, 1, D>::zeros({1});
    // Bind fill-only views to valid placeholders for the Metal collector.
    auto indices_placeholder_t =
        TPack<Int, 2, D>::empty({3, D == tmol::Device::MPS ? 1 : 0});

    RotPairListCtxT<TViewBinder<D>::template View, Real, Int> ctx{
        pose_stack_block_type,
        block_spheres,
        n_rots_for_block,
        rot_offset_for_block,
        rot_spheres,
        lockstep_group_for_block,
        pair_counts_t.view,
        pair_counts_t.view,
        indices_placeholder_t.view,
        pair_count_overflow_t.view,
        max_n_blocks,
        window.block_pairs_per_pose,
        int(candidate_begin),
        reach};

    detail::dispatch_sphere_overlap<D>(
        "rot_pair_counts_f32", ctx, n_candidates, false, [&] {
          launch_rotamer_pairs<false, DeviceDispatch, D, Real, Int>(mgr, ctx);
        });
    indices_placeholder_t = TPack<Int, 2, D>{};

    // Check an int64 reduction before scanning int32 offsets.
    auto const n_rotamers = rot_spheres.size(0);
    auto total_t = pair_counts_t.tensor.sum(tmol::native::ScalarType::Long);
    bool candidate_overflow = false;
    if (n_rotamers != 0
        && n_rotamers > std::numeric_limits<Int>::max() / n_rotamers) {
      if constexpr (D == tmol::Device::CUDA) {
        LAUNCH_BOX_32;
        auto total_ptr = total_t.template data_ptr<int64_t>();
        auto overflow = ctx.pair_count_overflow;
        DeviceDispatch<D>::template forall_independent<launch_t>(
            mgr, 1, [=] TMOL_DEVICE_FUNC(int) {
              if (overflow[0]) *total_ptr = -1;
            });
      } else {
        candidate_overflow =
            pair_count_overflow_t.tensor.template item<int64_t>() != 0;
      }
    }
    int64_t const total_64 = total_t.template item<int64_t>();
    if constexpr (D != tmol::Device::MPS) {
      pair_count_overflow_t = TPack<int64_t, 1, D>{};
      ctx.pair_count_overflow = {};
    }
    if (candidate_overflow || total_64 < 0) {
      throw std::overflow_error(
          "rotamer block-pair dispatch exceeds the signed 32-bit native "
          "dispatch limit (2147483647)");
    }
    int const total =
        common::checked_dispatch_size(total_64, "rotamer block-pair dispatch");

    auto pair_offsets_t =
        exclusive_scan_counts(mgr, pair_counts_t, n_candidates);
    auto indices_t = TPack<Int, 2, D>::empty({3, total});
    ctx.pair_offsets = pair_offsets_t.view;
    ctx.indices = indices_t.view;

    detail::dispatch_sphere_overlap<D>(
        "rot_pair_fill_f32", ctx, n_candidates, false, [&] {
          launch_rotamer_pairs<true, DeviceDispatch, D, Real, Int>(mgr, ctx);
        });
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
    int const n_poses = score::common::checked_dispatch_size(
        pose_stack_block_type.size(0), "block-neighbor candidates");
    int const max_n_blocks = score::common::checked_dispatch_size(
        pose_stack_block_type.size(1), "block-neighbor candidates");
    int const n_pairs = score::common::checked_triangular_size(
        max_n_blocks, true, "block-neighbor candidates");
    int const n_candidates = score::common::checked_dispatch_product(
        n_poses, n_pairs, "block-neighbor candidates");
    auto block_spheres_t =
        D == Device::CPU ? TPack<Real, 3, D>::zeros({n_poses, max_n_blocks, 4})
                         : TPack<Real, 3, D>::empty({n_poses, max_n_blocks, 4});
    BlockSpheresCtx<D, Real, Int> spheres{
        rot_coords,
        rot_coord_offset,
        block_ind_for_rot,
        pose_ind_for_rot,
        block_type_ind_for_rot,
        block_type_n_atoms,
        block_spheres_t.view};
    using Neighbors = TPack<Int, 1, D>;
    int64_t const capacity = int64_t(n_candidates) + 1;
    if constexpr (D == Device::MPS) {
      mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "compute_block_spheres_f32",
          spheres,
          block_ind_for_rot.size(0),
          true);
      auto neighbors = Neighbors::zeros({capacity});
      BlockNeighborListCtxT<TViewBinder<D>::template View, Real, Int> ctx{
          pose_stack_block_type,
          spheres.block_spheres,
          movable_blocks,
          neighbors.view,
          max_n_blocks,
          n_pairs,
          n_candidates,
          reach};
      mps_launch_if<D>(
          TMOL_MPS_SOURCE(kSphereOverlapMetalShaderSource),
          "detect_block_neighbor_list_f32",
          ctx,
          n_candidates,
          false);
      return neighbors;
    } else {
      if constexpr (D == Device::CPU) {
        launch_block_spheres<DeviceOperations, D, Real, Int>(mgr, spheres);
        // A successful spatial sweep only needs storage for retained pairs.
        std::vector<Int> retained;
        if (try_cpu_spatial_compact_block_neighbors(
                pose_stack_block_type,
                spheres.block_spheres,
                movable_blocks,
                reach,
                retained)) {
          auto neighbors = Neighbors::empty({int64_t(retained.size()) + 1});
          neighbors.view[0] = static_cast<Int>(retained.size());
          if (!retained.empty()) {
            std::memcpy(
                neighbors.view.data() + 1,
                retained.data(),
                retained.size() * sizeof(Int));
          }
          return neighbors;
        }
      }
      // A nonempty CUDA launch resets the live count in its first lane.
      auto neighbors = D == Device::CUDA && rot_coord_offset.size(0) != 0
                           ? Neighbors::empty({capacity})
                           : Neighbors::zeros({capacity});
      if constexpr (D == Device::CUDA) {
        launch_block_spheres<DeviceOperations, D, Real, Int, true>(
            mgr, spheres, neighbors.view.data());
      }
      detect_compact_block_neighbors<DeviceOperations, D, Real, Int>::f(
          mgr,
          pose_stack_block_type,
          spheres.block_spheres,
          neighbors.view,
          movable_blocks,
          reach);
      return neighbors;
    }
  }
};

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
