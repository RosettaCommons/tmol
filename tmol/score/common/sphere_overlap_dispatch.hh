#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>

namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {
inline int small_pair_partitions(int candidates, int max_n_atoms) {
  if (candidates <= 0) return 1;
  if (candidates == 1 && max_n_atoms >= 32) return 32;
  return candidates <= 64 ? 16 : candidates <= 1024 ? 4 : 1;
}

template <typename Int, tmol::Device D, typename Eval>
struct PartitionedNeighborEvaluator {
  TView<Int, 1, D> neighbors;
  Eval evaluate;
  int tasks, workgroups, partitions;
  bool implicit_self;
  TMOL_DEVICE_FUNC void operator()(int group) const {
    for (int64_t task = group; task < int64_t(tasks); task += workgroups) {
      int const index = int(task / partitions);
      int candidate = index;
      if (!implicit_self) {
        if (index >= neighbors[0]) return;
        candidate = neighbors[int64_t(index) + 1];
      }
      evaluate(candidate, int(task % partitions), partitions);
    }
  }
};

// Partition atom-pair lanes while retaining one canonical candidate list.
// An empty view denotes implicit self pairs only for a single-block layout;
// an explicit list with count zero continues to mean no interactions.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Launch,
    typename Int,
    typename Eval>
bool launch_partitioned_block_neighbors(
    ContextManager& mgr,
    TView<Int, 1, D> neighbors,
    int n_poses,
    int max_n_blocks,
    int partitions,
    Eval evaluate) {
  bool implicit = max_n_blocks == 1 && neighbors.size(0) == 0;
  if (!implicit && neighbors.size(0) == 0) return false;
  int capacity = implicit ? n_poses
                          : checked_dispatch_size(
                                int64_t(neighbors.size(0)) - 1,
                                "partitioned atom-pair dispatch");
  if (capacity <= 0) return true;
  int tasks = checked_dispatch_product(
      capacity, partitions, "partitioned atom-pair dispatch");
  int groups = tasks < (1 << 14) ? tasks : (1 << 14);
  PartitionedNeighborEvaluator<Int, D, Eval> work{
      neighbors, evaluate, tasks, groups, partitions, implicit};
#ifdef __NVCC__
  // The warp launcher also handles a one-warp CTA. A separate fallback
  // after a compile-time return still instantiates an unused CUDA kernel.
  Ops<D>::template foreach_warp_workgroup<Launch>(mgr, groups, work);
#else
  Ops<D>::template foreach_workgroup<Launch>(mgr, groups, work);
#endif
  return true;
}

// A single-pose CPU worker visits a contiguous part of the same compact
// list. The first remainder workers take one extra pair, in list order.
struct CpuNeighborShard {
  int index = 0;
  int count = 1;
};

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Launch,
    typename Int,
    typename Eval>
void launch_precomputed_block_neighbors(
    ContextManager& mgr,
    TView<Int, 1, D> neighbor_indices,
    int n_poses,
    int max_n_blocks,
    Eval eval,
    CpuNeighborShard shard = {}) {
  if constexpr (D == tmol::Device::MPS) {
    // Metal cannot launch a device lambda. Terms with a Metal path launch a
    // named entry through mps_launch_block_neighbors instead of calling this.
    throw std::runtime_error(
        "tmol: this block-neighbor kernel has no Metal entry point");
  }
  if (neighbor_indices.size(0) <= 0) return;
  int64_t const n_candidates = int64_t(neighbor_indices.size(0)) - 1;
#ifdef __NVCC__
  if (n_candidates <= 0) return;
  constexpr int normal_workgroups = 1 << 13;
  int const n_workgroups =
      n_candidates < normal_workgroups ? int(n_candidates) : normal_workgroups;
  auto eval_compact = ([=] TMOL_DEVICE_FUNC(int cta) {
    int const n_neighbors = neighbor_indices[0];
    int64_t const limit = n_neighbors <= 0 ? 0
                          : int64_t(n_neighbors) < n_candidates
                              ? int64_t(n_neighbors)
                              : n_candidates;
    for (int64_t index = cta; index < limit; index += n_workgroups) {
      eval(neighbor_indices[index + 1]);
    }
  });
  if constexpr (Launch::sm_ptx::nt > 32) {
    DeviceDispatch<D>::template foreach_warp_workgroup<Launch>(
        mgr, n_workgroups, eval_compact);
  } else {
    DeviceDispatch<D>::template foreach_workgroup<Launch>(
        mgr, n_workgroups, eval_compact);
  }
#else
  int const n_neighbors = neighbor_indices[0];
  if (n_neighbors < 0 || int64_t(n_neighbors) > n_candidates)
    throw std::runtime_error(
        "compact block-neighbor count exceeds buffer capacity");
  if (n_neighbors == 0) return;
  int const pairs_per_pose = common::checked_triangular_size(
      max_n_blocks, true, "compact CPU block-pair dispatch");
  int64_t const total_candidates = common::checked_dispatch_product(
      n_poses, pairs_per_pose, "compact CPU block-pair dispatch");
  bool ordered = n_poses > 1;
  for (int64_t index = 1; index <= int64_t(n_neighbors); ++index) {
    int64_t const id = int64_t(neighbor_indices[index]);
    if (id < 0 || id >= total_candidates)
      throw std::runtime_error(
          "compact block-neighbor candidate index out of range");
    if (ordered && index > 1 && int64_t(neighbor_indices[index - 1]) > id)
      ordered = false;
  }
  if (ordered) {
    // CPU neighbor construction retains ascending candidate IDs. Partition
    // this list by pose: coordinate/energy outputs are disjoint across poses,
    // while each pose keeps the original pair accumulation order. Explicit
    // caller-provided lists with another order retain the serial fallback.
    auto lower_bound = ([=](int64_t candidate) {
      int64_t first = 1, last = int64_t(n_neighbors) + 1;
      while (first < last) {
        int64_t const mid = first + (last - first) / 2;
        if (int64_t(neighbor_indices[mid]) < candidate)
          first = mid + 1;
        else
          last = mid;
      }
      return first;
    });
    auto eval_pose = ([=](int pose) {
      int64_t const first = lower_bound(int64_t(pose) * pairs_per_pose),
                    last = lower_bound(int64_t(pose + 1) * pairs_per_pose);
      for (int64_t index = first; index < last; ++index)
        eval(neighbor_indices[index]);
    });
    DeviceDispatch<D>::template foreach_pose_workgroup<Launch>(
        mgr, n_poses, 1, eval_pose);
  } else {
    int const width = n_neighbors / shard.count;
    int const extra = n_neighbors % shard.count;
    int const first = shard.index * width + std::min(shard.index, extra);
    auto eval_compact = [=](int index) {
      eval(neighbor_indices[first + index + 1]);
    };
    DeviceDispatch<D>::template foreach_workgroup<Launch>(
        mgr, width + (shard.index < extra), eval_compact);
  }
#endif
}

// Forward scoring can split a whole-pose sum across workgroups. Block-pair
// output needs a single writer per pair. Use the caller's launch bounds for
// partitioned work and its high-occupancy bounds for compact or large grids.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Launch,
    typename HighOccupancy,
    typename Int,
    typename Eval>
void launch_pose_pairs(
    ContextManager& mgr,
    TView<Int, 1, D> neighbors,
    int n_poses,
    int max_n_atoms,
    Eval const& evaluate) {
  auto const& ctx = evaluate.ctx;
  if constexpr (D == tmol::Device::CUDA) {
    if (!ctx.output_block_pair_energies) {
      bool const implicit = ctx.max_n_blocks == 1 && neighbors.size(0) == 0;
      int const capacity = implicit ? n_poses : neighbors.size(0) - 1;
      int const partitions = small_pair_partitions(capacity, max_n_atoms);
      if ((partitions > 1 || implicit)
          && launch_partitioned_block_neighbors<Ops, D, Launch>(
              mgr, neighbors, n_poses, ctx.max_n_blocks, partitions, evaluate))
        return;
    }
  }
  if (neighbors.size(0) > 0) {
    launch_precomputed_block_neighbors<Ops, D, HighOccupancy>(
        mgr, neighbors, n_poses, ctx.max_n_blocks, evaluate);
    return;
  }
  int const pairs = ctx.max_n_upper_triangle_inds;
  int const candidates =
      checked_dispatch_product(n_poses, pairs, "pose block-pair dispatch");
  auto dispatch_pose = [&](auto tag) {
    using L = decltype(tag);
#ifdef __NVCC__
    Ops<D>::template foreach_pose_warp_workgroup<L>(
        mgr, n_poses, pairs, evaluate);
#else
    Ops<D>::template foreach_pose_workgroup<L>(mgr, n_poses, pairs, evaluate);
#endif
  };
  if (!ctx.output_block_pair_energies && candidates >= (1 << 14))
    dispatch_pose(HighOccupancy{});
  else
    dispatch_pose(Launch{});
}

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
