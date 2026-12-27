#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/sphere_overlap_ctx.hh>
#include <tmol/score/common/sphere_overlap_kernels.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/upper_triangle_indices.hh>

// Recompute from current coordinates; callers own sphere and neighbor buffers.
// Neighbors have capacity 1 + poses * blocks * (blocks + 1) / 2. Entry zero
// is the active count, followed by canonical triangular candidate indices.
namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {
using tmol::portable::Vec;

template <Device D, typename Real, typename Int>
using BlockSpheresCtx =
    BlockSpheresCtxT<TViewBinder<D>::template View, Real, Int>;

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    bool ResetCount = false>
void launch_block_spheres(
    ContextManager& mgr,
    BlockSpheresCtx<D, Real, Int> const& ctx,
    Int* count_to_reset = nullptr) {
  LAUNCH_BOX_128_OCC(4);
  using WG = WarpGroupConfig<D, launch_t>;
  int const n =
      checked_dispatch_size(ctx.block_ind_for_rot.size(0), "block spheres");
  auto compute_spheres = ([=] TMOL_DEVICE_FUNC(int cta) {
    LAUNCH_BOX_32;
    CTA_LAUNCH_T_PARAMS;
    auto const lane = WG::lane();
    // Define this outside the constexpr branch so NVCC captures the pointer
    // in an ordinary extended-lambda context.
    auto reset_count = ([=] TMOL_DEVICE_FUNC(int tid) {
      if (cta == 0 && tid == 0) count_to_reset[0] = 0;
    });
    if constexpr (ResetCount) {
      Ops<D>::template for_each_in_workgroup<nt>(reset_count, lane);
    }
    compute_sphere_body<Ops, D, Real, launch_t>(ctx, cta, lane);
  });
  Ops<D>::template foreach_warp_workgroup<launch_t>(mgr, n, compute_spheres);
}

template <typename Real, typename Int>
bool try_cpu_spatial_compact_block_neighbors(
    TView<Int, 2, tmol::Device::CPU> pose_stack_block_type,
    TView<Real, 3, tmol::Device::CPU> block_spheres,
    TView<Int, 2, tmol::Device::CPU> movable_blocks,
    Real reach,
    std::vector<Int>& retained) {
  retained.clear();
  // An empty movable view means every block moves, so no pair is filtered.
  bool const filter_frozen = movable_blocks.size(0) != 0;
  int const n_poses = pose_stack_block_type.size(0);
  int const max_n_blocks = pose_stack_block_type.size(1);
  bool const use_aabb = block_spheres.size(2) >= 10 && reach > Real(0);
  constexpr int min_spatial_sweep_blocks = 150;
  if (n_poses != 1 || max_n_blocks < min_spatial_sweep_blocks) {
    return false;
  }

  std::vector<Int> ordered_blocks;
  ordered_blocks.reserve(max_n_blocks);
  Real min_center[3] = {
      std::numeric_limits<Real>::infinity(),
      std::numeric_limits<Real>::infinity(),
      std::numeric_limits<Real>::infinity()};
  Real max_center[3] = {
      -std::numeric_limits<Real>::infinity(),
      -std::numeric_limits<Real>::infinity(),
      -std::numeric_limits<Real>::infinity()};
  bool finite_spheres = true;
  for (int block = 0; block < max_n_blocks; ++block) {
    if (pose_stack_block_type[0][block] < 0) continue;
    ordered_blocks.push_back(block);
    for (int axis = 0; axis < 3; ++axis) {
      Real const center = block_spheres[0][block][axis];
      finite_spheres = finite_spheres && std::isfinite(center);
      min_center[axis] = std::min(min_center[axis], center);
      max_center[axis] = std::max(max_center[axis], center);
    }
    finite_spheres =
        finite_spheres && std::isfinite(block_spheres[0][block][3]);
  }

  // NaN/Inf coordinates follow the established quadratic comparison behavior
  // rather than entering a comparator without a strict order.
  if (!finite_spheres || ordered_blocks.size() < min_spatial_sweep_blocks) {
    return false;
  }

  int sweep_axis = 0;
  for (int axis = 1; axis < 3; ++axis) {
    if (max_center[axis] - min_center[axis]
        > max_center[sweep_axis] - min_center[sweep_axis]) {
      sweep_axis = axis;
    }
  }
  std::sort(
      ordered_blocks.begin(), ordered_blocks.end(), [=](Int left, Int right) {
        Real const left_center = block_spheres[0][left][sweep_axis];
        Real const right_center = block_spheres[0][right][sweep_axis];
        return left_center < right_center
               || (left_center == right_center && left < right);
      });

  int const n_valid_blocks = static_cast<int>(ordered_blocks.size());
  std::vector<Real> suffix_max_radius(n_valid_blocks);
  Real suffix_radius = 0;
  for (int position = n_valid_blocks - 1; position >= 0; --position) {
    suffix_radius =
        std::max(suffix_radius, block_spheres[0][ordered_blocks[position]][3]);
    suffix_max_radius[position] = suffix_radius;
  }

  int64_t const n_pairs =
      (int64_t(max_n_blocks) * (int64_t(max_n_blocks) + 1)) / 2;
  retained.reserve(
      std::min<int64_t>(
          n_pairs, std::max<int64_t>(16, int64_t(n_valid_blocks) * 32)));
  int const triangle_dimension = max_n_blocks + 1;
  for (int left_position = 0; left_position < n_valid_blocks; ++left_position) {
    Int const left = ordered_blocks[left_position];
    Real const left_axis_center = block_spheres[0][left][sweep_axis];
    Real const left_radius = block_spheres[0][left][3];
    for (int right_position = left_position; right_position < n_valid_blocks;
         ++right_position) {
      Int const right = ordered_blocks[right_position];
      Real const axis_separation =
          block_spheres[0][right][sweep_axis] - left_axis_center;
      if (right_position != left_position
          && axis_separation
                 >= left_radius + suffix_max_radius[right_position] + reach) {
        break;
      }

      Real const dx = block_spheres[0][left][0] - block_spheres[0][right][0];
      Real const dy = block_spheres[0][left][1] - block_spheres[0][right][1];
      Real const dz = block_spheres[0][left][2] - block_spheres[0][right][2];
      Real const d2 = dx * dx + dy * dy + dz * dz;
      Real const threshold = left_radius + block_spheres[0][right][3] + reach;
      if (d2 >= threshold * threshold) continue;

      if (use_aabb
          && !aabb_gap_within_reach(
              block_spheres[0][left][4],
              block_spheres[0][left][5],
              block_spheres[0][left][6],
              block_spheres[0][left][7],
              block_spheres[0][left][8],
              block_spheres[0][left][9],
              block_spheres[0][right][4],
              block_spheres[0][right][5],
              block_spheres[0][right][6],
              block_spheres[0][right][7],
              block_spheres[0][right][8],
              block_spheres[0][right][9],
              reach)) {
        continue;
      }

      if (filter_frozen && movable_blocks[0][left] == 0
          && movable_blocks[0][right] == 0) {
        continue;
      }

      Int const block1 = std::min(left, right);
      Int const block2 = std::max(left, right);
      int64_t const candidate =
          int64_t(block1) * (2 * int64_t(triangle_dimension) - block1 - 1) / 2
          + block2 - block1;
      retained.push_back(static_cast<Int>(candidate));
    }
  }
  std::sort(retained.begin(), retained.end());
  return true;
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int>
struct detect_compact_block_neighbors {
  static void f(
      ContextManager& mgr,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Real, 3, D> block_spheres,
      TView<Int, 1, D> neighbor_indices,
      TView<Int, 2, D> movable_blocks,
      Real reach) {
    LAUNCH_BOX_32;
    bool const filter_frozen = movable_blocks.size(0) != 0;

    int const n_poses = pose_stack_block_type.size(0);
    int const max_n_blocks = pose_stack_block_type.size(1);
    bool const use_aabb = block_spheres.size(2) >= 10 && reach > Real(0);
    int const n_pairs = common::checked_triangular_size(
        max_n_blocks, true, "compact block-neighbor candidates per pose");
    int const n_candidates = common::checked_dispatch_product(
        n_poses, n_pairs, "compact block-neighbor candidates");
    if constexpr (D == tmol::Device::CPU) {
      // Sorting retained candidate IDs restores the exact canonical order used
      // by the quadratic path, so downstream accumulation is unchanged.
      std::vector<Int> retained;
      if (try_cpu_spatial_compact_block_neighbors(
              pose_stack_block_type,
              block_spheres,
              movable_blocks,
              reach,
              retained)) {
        neighbor_indices[0] = static_cast<Int>(retained.size());
        if (!retained.empty()) {
          std::memcpy(
              neighbor_indices.data() + 1,
              retained.data(),
              retained.size() * sizeof(Int));
        }
        return;
      }

      auto detect_neighbors =
          ([=] TMOL_DEVICE_FUNC(
               int candidate, int pose_ind, int block_ind1, int block_ind2) {
            // CPU candidates run concurrently. Classify into disjoint slots;
            // compact them deterministically after the parallel loop instead of
            // racing on the intentionally non-atomic CPU accumulator.
            neighbor_indices[candidate + 1] = -1;
            int const block_type1 = pose_stack_block_type[pose_ind][block_ind1];
            if (block_type1 < 0) return;
            int const block_type2 = pose_stack_block_type[pose_ind][block_ind2];
            if (block_type2 < 0) return;
            if (filter_frozen && movable_blocks[pose_ind][block_ind1] == 0
                && movable_blocks[pose_ind][block_ind2] == 0) {
              return;
            }

            Vec<Real, 4> sphere1{0, 0, 0, 0};
            Vec<Real, 4> sphere2{0, 0, 0, 0};
            for (int i = 0; i < 4; ++i) {
              sphere1[i] = block_spheres[pose_ind][block_ind1][i];
              sphere2[i] = block_spheres[pose_ind][block_ind2][i];
            }
            Real const d2 =
                ((sphere1[0] - sphere2[0]) * (sphere1[0] - sphere2[0])
                 + (sphere1[1] - sphere2[1]) * (sphere1[1] - sphere2[1])
                 + (sphere1[2] - sphere2[2]) * (sphere1[2] - sphere2[2]));
            Real const threshold = sphere1[3] + sphere2[3] + reach;
            if (d2 >= threshold * threshold) return;
            if (use_aabb
                && !aabb_gap_within_reach(
                    block_spheres[pose_ind][block_ind1][4],
                    block_spheres[pose_ind][block_ind1][5],
                    block_spheres[pose_ind][block_ind1][6],
                    block_spheres[pose_ind][block_ind1][7],
                    block_spheres[pose_ind][block_ind1][8],
                    block_spheres[pose_ind][block_ind1][9],
                    block_spheres[pose_ind][block_ind2][4],
                    block_spheres[pose_ind][block_ind2][5],
                    block_spheres[pose_ind][block_ind2][6],
                    block_spheres[pose_ind][block_ind2][7],
                    block_spheres[pose_ind][block_ind2][8],
                    block_spheres[pose_ind][block_ind2][9],
                    reach)) {
              return;
            }

            neighbor_indices[candidate + 1] = candidate;
          });
      // Decode one triangular index per chunk, then advance through adjacent
      // pairs. Chunks own disjoint output slots and retain canonical ordering.
      constexpr int chunk_size = 128;
      int const n_chunks =
          int((int64_t(n_candidates) + chunk_size - 1) / chunk_size);
      auto detect_chunk = ([=] TMOL_DEVICE_FUNC(int chunk) {
        int const first = chunk * chunk_size;
        int const end = first + min(chunk_size, n_candidates - first);
        int pose = first / n_pairs;
        auto pair = common::upper_triangle_inds_from_linear_index(
            first % n_pairs, max_n_blocks + 1);
        int block1 = common::get<0>(pair);
        int block2 = common::get<1>(pair) - 1;
        for (int candidate = first; candidate < end; ++candidate) {
          detect_neighbors(candidate, pose, block1, block2);
          if (++block2 == max_n_blocks) {
            if (++block1 == max_n_blocks) {
              ++pose;
              block1 = 0;
            }
            block2 = block1;
          }
        }
      });
      DeviceDispatch<D>::template foreach_independent_workgroup<launch_t>(
          mgr, n_chunks, detect_chunk);
      Int n_neighbors = 0;
      for (int candidate = 0; candidate < n_candidates; ++candidate) {
        Int const value = neighbor_indices[candidate + 1];
        if (value >= 0) neighbor_indices[++n_neighbors] = value;
      }
      neighbor_indices[0] = n_neighbors;
    } else {
      // One workgroup per (pose, block1): loads sphere1 once into registers,
      // avoids sqrt(upper_triangle_inds_from_linear_index), and skips entire
      // frozen rows in 1 cycle when movable_blocks is active.
      LAUNCH_BOX_128;
      int const n_rows = score::common::checked_dispatch_product(
          n_poses, max_n_blocks, "block-neighbor rows");
      auto detect_row = ([=] TMOL_DEVICE_FUNC(int cta) {
        CTA_LAUNCH_T_PARAMS;
        int const pose_ind = cta / max_n_blocks;
        int const block_ind1 = cta % max_n_blocks;
        if (pose_stack_block_type[pose_ind][block_ind1] < 0) return;
        if (filter_frozen && movable_blocks[pose_ind][block_ind1] == 0) {
          return;
        }
        Real const x1 = block_spheres[pose_ind][block_ind1][0];
        Real const y1 = block_spheres[pose_ind][block_ind1][1];
        Real const z1 = block_spheres[pose_ind][block_ind1][2];
        Real const r1 = block_spheres[pose_ind][block_ind1][3];
        Real const min1x =
            use_aabb ? block_spheres[pose_ind][block_ind1][4] : Real(0);
        Real const min1y =
            use_aabb ? block_spheres[pose_ind][block_ind1][5] : Real(0);
        Real const min1z =
            use_aabb ? block_spheres[pose_ind][block_ind1][6] : Real(0);
        Real const max1x =
            use_aabb ? block_spheres[pose_ind][block_ind1][7] : Real(0);
        Real const max1y =
            use_aabb ? block_spheres[pose_ind][block_ind1][8] : Real(0);
        Real const max1z =
            use_aabb ? block_spheres[pose_ind][block_ind1][9] : Real(0);
        int64_t const pose_base = int64_t(pose_ind) * n_pairs;
        int const b2_start = filter_frozen ? 0 : block_ind1;
        auto scan_b2 = ([&] TMOL_DEVICE_FUNC(int tid) {
          for (int block_ind2 = b2_start + tid; block_ind2 < max_n_blocks;
               block_ind2 += nt) {
            if (pose_stack_block_type[pose_ind][block_ind2] < 0) continue;
            if (filter_frozen && block_ind2 < block_ind1
                && movable_blocks[pose_ind][block_ind2] != 0) {
              continue;
            }
            Real const dx = x1 - block_spheres[pose_ind][block_ind2][0];
            Real const dy = y1 - block_spheres[pose_ind][block_ind2][1];
            Real const dz = z1 - block_spheres[pose_ind][block_ind2][2];
            Real const d2 = dx * dx + dy * dy + dz * dz;
            Real const threshold =
                r1 + block_spheres[pose_ind][block_ind2][3] + reach;
            if (d2 >= threshold * threshold) continue;
            if (use_aabb
                && !aabb_gap_within_reach(
                    min1x,
                    min1y,
                    min1z,
                    max1x,
                    max1y,
                    max1z,
                    block_spheres[pose_ind][block_ind2][4],
                    block_spheres[pose_ind][block_ind2][5],
                    block_spheres[pose_ind][block_ind2][6],
                    block_spheres[pose_ind][block_ind2][7],
                    block_spheres[pose_ind][block_ind2][8],
                    block_spheres[pose_ind][block_ind2][9],
                    reach)) {
              continue;
            }
            int const lo = block_ind1 < block_ind2 ? block_ind1 : block_ind2;
            int const hi = block_ind1 < block_ind2 ? block_ind2 : block_ind1;
            Int const candidate =
                Int(pose_base
                    + int64_t(lo) * (2 * int64_t(max_n_blocks) + 1 - lo) / 2
                    + (hi - lo));
#ifdef __CUDA_ARCH__
            unsigned const mask = __activemask();
            unsigned const lane = threadIdx.x & 31u;
            int const count = __popc(mask);
            int const leader = __ffs(mask) - 1;
            Int base = 0;
            if (int(lane) == leader) {
              base = accumulate<D, Int>::add(neighbor_indices[0], Int(count));
            }
            base = __shfl_sync(mask, base, leader);
            int const offset = __popc(mask & ((1u << lane) - 1u));
            neighbor_indices[base + offset + 1] = candidate;
#else
            Int const output =
                accumulate<D, Int>::add(neighbor_indices[0], Int(1));
            neighbor_indices[output + 1] = candidate;
#endif
          }
        });
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(scan_b2);
      });
      DeviceDispatch<D>::template foreach_workgroup<launch_t>(
          mgr, n_rows, detect_row);
    }
  }
};

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
