#pragma once

// Retained-rotamer topology, independent of tensor allocation or registration.
// Keep masks are zero-initialized for bump checks (keep_rot is all ones
// without bump checking); fixed-block assignments start at -1. Prefix maps
// are exclusive scans performed by the adapter between stages. Counts and
// offsets start at zero, including padding and leading/trailing empty poses.
// Reject a clash only when its block has a strictly favorable alternative.
#include <tmol/pack/compiled/interaction_graph_topology.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <cstdint>

namespace tmol::pack::compiled {

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Int,
    class Real>
void launch_ig_keep_rotamers(
    Ctx& mgr,
    TView<Int, 1, D> poses,
    TView<int32_t, 1, D> blocks,
    TView<Real, 1, D> energies,
    TView<Real, 2, D> minima,
    TView<int64_t, 1, D> keep_rot) {
  ig_detail::each<Ops, D>(
      mgr, keep_rot, "retained rotamers", [=] TMOL_DEVICE_FUNC(int rot) {
        int const block = blocks[rot], pose = poses[rot];
        if (energies[rot] <= 5.0 || !(minima[pose][block] < 5.0))
          keep_rot[rot] = 1;
      });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_keep_blocks(
    Ctx& mgr,
    TView<Int, 2, D> sizes,
    TView<Int, 2, D> starts,
    TView<int64_t, 1, D> keep_rot,
    TView<int64_t, 2, D> keep_blk,
    TView<int64_t, 2, D> fixed) {
  LAUNCH_BOX_32;
  constexpr int nt = launch_t::sm_ptx::nt;
  int const width = sizes.size(1);
  int const cells = score::common::checked_dispatch_product(
      sizes.size(0), width, "retained blocks");
  auto decide_keep_blocks = ([=] TMOL_DEVICE_FUNC(int cta) {
    int const pose = cta / width, block = cta % width;
    int const size = sizes[pose][block];
    if (!size) return;
    int const start = starts[pose][block];
    auto count_kept = ([&] TMOL_DEVICE_FUNC(int tid) {
      int count = 0, last = -1;
      for (int i = tid; i < size; i += nt) {
        int const rot = start + i;
        if (keep_rot[rot]) {
          ++count;
          last = rot;
        }
      }
      count = Ops<D>::template shuffle_reduce_in_workgroup<nt>(
          count, portable::plus_t<int>());
      last = Ops<D>::template shuffle_reduce_in_workgroup<nt>(
          last, portable::maximum_t<int>());
      if (tid != 0) return;
      if (count > 1) {
        keep_blk[pose][block] = 1;
      } else if (count == 1) {
        // A singleton becomes a fixed assignment outside the molten graph.
        keep_rot[last] = 0;
        fixed[pose][block] = last;
      }
    });
    Ops<D>::template for_each_in_workgroup<nt>(count_kept);
  });
  Ops<D>::template foreach_workgroup<launch_t>(mgr, cells, decide_keep_blocks);
}

template <template <Device> class Ops, Device D, class Ctx>
void launch_ig_invert_rotamers(
    Ctx& mgr,
    TView<int64_t, 1, D> keep_rot,
    TView<int64_t, 1, D> rot_scan,
    TView<int64_t, 1, D> original) {
  ig_detail::each<Ops, D>(
      mgr, keep_rot, "retained rotamers", [=] TMOL_DEVICE_FUNC(int rot) {
        if (keep_rot[rot]) original[rot_scan[rot]] = rot;
      });
}

template <template <Device> class Ops, Device D, class Ctx>
void launch_ig_invert_blocks(
    Ctx& mgr,
    TView<int64_t, 2, D> keep_blk,
    TView<int64_t, 1, D> block_scan,
    TView<int64_t, 1, D> source_blocks) {
  LAUNCH_BOX_32;
  int const width = keep_blk.size(1);
  int const cells = score::common::checked_dispatch_product(
      keep_blk.size(0), width, "retained blocks");
  Ops<D>::template forall<launch_t>(mgr, cells, [=] TMOL_DEVICE_FUNC(int i) {
    if (keep_blk[i / width][i % width]) source_blocks[block_scan[i]] = i;
  });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_pose_block_offsets(
    Ctx& mgr,
    TView<int64_t, 2, D> keep_blk,
    TView<int64_t, 1, D> block_scan,
    TView<Int, 1, D> block_offsets) {
  LAUNCH_BOX_32;
  int const n_poses = keep_blk.size(0);
  int const width = keep_blk.size(1);
  if (n_poses < 2 || width == 0) return;
  // Offset zero is initialized by the caller.
  Ops<D>::template forall<launch_t>(
      mgr, n_poses - 1, [=] TMOL_DEVICE_FUNC(int pose) {
        int const last = pose * width + (width - 1);
        block_offsets[pose + 1] =
            int(block_scan[last]) + int(keep_blk[pose][width - 1]);
      });
}

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class View,
    class Total>
void launch_ig_pose_counts(Ctx& mgr, View offsets, View counts, Total total) {
  LAUNCH_BOX_32;
  int const poses = counts.size(0);
  Ops<D>::template forall<launch_t>(mgr, poses, [=] TMOL_DEVICE_FUNC(int pose) {
    if (pose < poses - 1)
      counts[pose] = offsets[pose + 1] - offsets[pose];
    else
      counts[pose] = total - offsets[pose];
  });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_pose_block_counts(
    Ctx& mgr, TView<Int, 1, D> offsets, TView<Int, 1, D> counts, int total) {
  launch_ig_pose_counts<Ops, D>(mgr, offsets, counts, total);
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_pose_rotamer_offsets(
    Ctx& mgr,
    TView<Int, 1, D> pose_starts,
    TView<int64_t, 1, D> rot_scan,
    TView<Int, 1, D> rot_offsets,
    int64_t total) {
  LAUNCH_BOX_32;
  int const n_poses = pose_starts.size(0);
  int const n_rots = score::common::checked_dispatch_size(
      rot_scan.size(0), "retained rotamers");
  Ops<D>::template forall<launch_t>(
      mgr, n_poses, [=] TMOL_DEVICE_FUNC(int pose) {
        // The exclusive scan also covers a discarded first rotamer. Trailing
        // empty poses start one past the scan.
        int const first = pose_starts[pose];
        rot_offsets[pose] = int(first < n_rots ? rot_scan[first] : total);
      });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_pose_rotamer_counts(
    Ctx& mgr,
    TView<Int, 1, D> offsets,
    TView<Int, 1, D> counts,
    int64_t total) {
  launch_ig_pose_counts<Ops, D>(mgr, offsets, counts, total);
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_block_rotamer_offsets(
    Ctx& mgr,
    TView<int64_t, 1, D> source_blocks,
    TView<Int, 1, D> block_offsets,
    TView<Int, 2, D> starts,
    TView<int64_t, 1, D> rot_scan,
    TView<Int, 2, D> offsets) {
  int const width = starts.size(1);
  ig_detail::each<Ops, D>(
      mgr, source_blocks, "retained blocks", [=] TMOL_DEVICE_FUNC(int i) {
        int const cell = source_blocks[i], pose = cell / width;
        int const local = i - block_offsets[pose],
                  first = starts[pose][cell % width];
        offsets[pose][local] = int(rot_scan[first]);
      });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_block_rotamer_counts(
    Ctx& mgr,
    TView<int64_t, 1, D> source_blocks,
    TView<Int, 1, D> block_offsets,
    TView<Int, 1, D> block_counts,
    TView<Int, 2, D> block_starts,
    TView<Int, 1, D> rot_offsets,
    TView<Int, 2, D> counts_out,
    int width,
    int64_t total) {
  int const n_poses = block_counts.size(0);
  ig_detail::each<Ops, D>(
      mgr, source_blocks, "retained blocks", [=] TMOL_DEVICE_FUNC(int index) {
        int const pose = source_blocks[index] / width;
        int const local = index - block_offsets[pose];
        auto offsets = block_starts[pose];
        int const start = offsets[local];
        auto counts = counts_out[pose];
        if (local < block_counts[pose] - 1) {
          counts[local] = offsets[local + 1] - start;
        } else {
          counts[local] = pose < n_poses - 1 ? rot_offsets[pose + 1] - start
                                             : total - start;
        }
      });
}

template <template <Device> class Ops, Device D, class Ctx, class Int>
void launch_ig_rotamer_blocks(
    Ctx& mgr,
    TView<int64_t, 1, D> original,
    TView<int32_t, 1, D> blocks,
    TView<Int, 1, D> poses,
    TView<int64_t, 1, D> block_scan,
    TView<Int, 1, D> block_offsets,
    TView<Int, 1, D> local_blocks,
    int width) {
  ig_detail::each<Ops, D>(
      mgr, original, "retained rotamers", [=] TMOL_DEVICE_FUNC(int i) {
        int const rot = original[i], pose = poses[rot], block = blocks[rot];
        local_blocks[i] =
            int(block_scan[pose * width + block]) - block_offsets[pose];
      });
}

}  // namespace tmol::pack::compiled
