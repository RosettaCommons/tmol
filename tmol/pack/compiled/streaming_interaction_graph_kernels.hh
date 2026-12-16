#pragma once

// Per-entry bodies of the streaming interaction-graph builder.
//
// Each pass of the builder walks a table of rotamer-pair energies, one entry
// per thread: noting which blocks interact, noting which rotamer chunks
// inside those block pairs do, and accumulating the energies into the
// one-body and chunked two-body tables. The bodies live here, against an
// explicit context, so the CPU and CUDA lambdas in
// streaming_interaction_graph.impl.hh and the Metal entry points in
// streaming_interaction_graph_mps_kernels.metal.in run the same source.
//
// Templated on the view so the field list is declared exactly once: the host
// instantiates the context with TView, and a Metal translation unit -- which
// cannot include the torch tensor layer -- with tmol::portable::MetalView.

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace pack {
namespace compiled {

template <
    template <typename, int> class View,
    typename Real,
    typename Int,
    typename Accum = Real>
struct InteractionGraphEntryCtxT {
  using Accumulator = Accum;
  // The table being walked: [3, n] (pose, rot1, rot2) and [n] energies
  View<int32_t, 2> sparse_inds;
  View<Real, 1> sparse_energies;

  // Rotamer and block numbering
  View<int32_t, 1> block_ind_for_rot;
  View<int64_t, 2> orig_block_to_molten;
  View<Int, 2> rot_offset_for_block;
  View<int64_t, 2> rotamer_for_nonmolten_block;
  View<Int, 2> n_bc_rots_for_molten_block;
  View<Int, 2> bc_rot_offset_for_molten_block;

  // Graph topology: block-neighbor CSR and per-edge chunk layout
  View<int64_t, 1> neighbor_row_offsets;
  View<int32_t, 1> neighbor_blocks;
  View<int64_t, 1> neighbor_chunk_offset_offsets;
  View<int64_t, 1> neighbor_chunk_bitset_offsets;
  View<int64_t, 1> chunk_offsets;

  // Outputs: adjacency bitsets, then the energy tables
  View<int32_t, 3> block_adjacency;
  View<int32_t, 1> chunk_adjacency;
  View<Accum, 1> bg_bg_energies;
  View<Accum, 1> energy1b;
  View<Accum, 1> energy2b;

  int chunk_size = {};
  int max_n_molten_blocks = {};

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    f(sparse_inds);
    f(sparse_energies);
    f(block_ind_for_rot);
    f(orig_block_to_molten);
    f(rot_offset_for_block);
    f(rotamer_for_nonmolten_block);
    f(n_bc_rots_for_molten_block);
    f(bc_rot_offset_for_molten_block);
    f(neighbor_row_offsets);
    f(neighbor_blocks);
    f(neighbor_chunk_offset_offsets);
    f(neighbor_chunk_bitset_offsets);
    f(chunk_offsets);
    f(block_adjacency);
    f(chunk_adjacency);
    f(bg_bg_energies);
    f(energy1b);
    f(energy2b);
  }

  enum { n_views = 18 };
  // Launch scalars in the order the host writes and the shader reads.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F f) {
    f(chunk_size);
    f(max_n_molten_blocks);
  }
};

// A block's last chunk may be shorter. Edges and their transposes
// use the same chunk numbering and row-major cell layout.
struct IgChunk {
  int index, count, offset, size;

  TMOL_HOST_DEVICE_FUNC int64_t pair(IgChunk other) const {
    return int64_t(index) * other.count + other.index;
  }
  TMOL_HOST_DEVICE_FUNC int64_t entry(IgChunk other) const {
    return int64_t(offset) * other.size + other.offset;
  }
};

TMOL_HOST_DEVICE_FUNC IgChunk ig_chunk(int local, int count, int width) {
  int const index = local / width;
  int const start = index * width;
  int const remaining = count - start;
  return {
      index,
      (count - 1) / width + 1,
      local - start,
      remaining < width ? remaining : width};
}

// The CSR position of the edge block -> neighbor; the edge must exist.
template <typename Ctx>
TMOL_HOST_DEVICE_FUNC int64_t ig_find_neighbor_edge(
    TMOL_THREAD Ctx const& ctx, int pose, int block, int neighbor) {
  int const row = pose * ctx.max_n_molten_blocks + block;
  int64_t lower = ctx.neighbor_row_offsets[row];
  int64_t upper = ctx.neighbor_row_offsets[row + 1];
  while (lower < upper) {
    int64_t const middle = lower + (upper - lower) / 2;
    if (ctx.neighbor_blocks[middle] < neighbor) {
      lower = middle + 1;
    } else {
      upper = middle;
    }
  }
  return lower;
}

// Pass one: mark the two molten blocks of this entry adjacent.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC void ig_note_block_pair(
    TMOL_THREAD Ctx const& ctx, int index) {
  int const pose = ctx.sparse_inds[0][index];
  int const rot1 = ctx.sparse_inds[1][index];
  int const rot2 = ctx.sparse_inds[2][index];
  int const block1 = ctx.block_ind_for_rot[rot1];
  int const block2 = ctx.block_ind_for_rot[rot2];
  int64_t const molten1 = ctx.orig_block_to_molten[pose][block1];
  int64_t const molten2 = ctx.orig_block_to_molten[pose][block2];
  if (molten1 < 0 || molten2 < 0 || molten1 == molten2) {
    return;
  }
  int const word2 = int(molten2 / 32);
  int const word1 = int(molten1 / 32);
  int32_t const mask2 = int32_t(uint32_t(1) << int(molten2 % 32));
  int32_t const mask1 = int32_t(uint32_t(1) << int(molten1 % 32));
  DeviceDispatch<D>::bitwise_or(
      ctx.block_adjacency[pose][molten1][word2], mask2);
  DeviceDispatch<D>::bitwise_or(
      ctx.block_adjacency[pose][molten2][word1], mask1);
}

// Pass two: mark the rotamer-chunk pair of this entry occupied, in both
// directions of its block edge.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC void ig_note_chunk_pair(
    TMOL_THREAD Ctx const& ctx, int index) {
  int const pose = ctx.sparse_inds[0][index];
  int const rot1 = ctx.sparse_inds[1][index];
  int const rot2 = ctx.sparse_inds[2][index];
  int const block1 = ctx.block_ind_for_rot[rot1];
  int const block2 = ctx.block_ind_for_rot[rot2];
  int64_t const molten1 = ctx.orig_block_to_molten[pose][block1];
  int64_t const molten2 = ctx.orig_block_to_molten[pose][block2];
  if (molten1 < 0 || molten2 < 0 || molten1 == molten2) {
    return;
  }
  auto const a = ig_chunk(
      int(rot1 - ctx.rot_offset_for_block[pose][block1]),
      int(ctx.n_bc_rots_for_molten_block[pose][molten1]),
      ctx.chunk_size);
  auto const b = ig_chunk(
      int(rot2 - ctx.rot_offset_for_block[pose][block2]),
      int(ctx.n_bc_rots_for_molten_block[pose][molten2]),
      ctx.chunk_size);
  int64_t const edge12 =
      ig_find_neighbor_edge(ctx, pose, int(molten1), int(molten2));
  int64_t const edge21 =
      ig_find_neighbor_edge(ctx, pose, int(molten2), int(molten1));
  int64_t const bit12 = a.pair(b);
  int64_t const bit21 = b.pair(a);
  int32_t const mask12 = int32_t(uint32_t(1) << int(bit12 % 32));
  int32_t const mask21 = int32_t(uint32_t(1) << int(bit21 % 32));
  DeviceDispatch<D>::bitwise_or(
      ctx.chunk_adjacency
          [ctx.neighbor_chunk_bitset_offsets[edge12] + bit12 / 32],
      mask12);
  DeviceDispatch<D>::bitwise_or(
      ctx.chunk_adjacency
          [ctx.neighbor_chunk_bitset_offsets[edge21] + bit21 / 32],
      mask21);
}

// Pass three: add this entry's energy where it belongs -- the background
// constant, a one-body energy, or both directions of a two-body energy.
template <tmol::Device D, typename Real, typename Ctx>
TMOL_HOST_DEVICE_FUNC void ig_accumulate_entry(
    TMOL_THREAD Ctx const& ctx, int index) {
  using score::common::accumulate;
  int const pose = ctx.sparse_inds[0][index];
  int const rot1 = ctx.sparse_inds[1][index];
  int const rot2 = ctx.sparse_inds[2][index];
  int const block1 = ctx.block_ind_for_rot[rot1];
  int const block2 = ctx.block_ind_for_rot[rot2];
  int64_t const molten1 = ctx.orig_block_to_molten[pose][block1];
  int64_t const molten2 = ctx.orig_block_to_molten[pose][block2];
  bool const kept_block1 = molten1 >= 0;
  bool const kept_block2 = molten2 >= 0;
  using Accum = typename Ctx::Accumulator;
  Accum const energy = Accum(ctx.sparse_energies[index]);

  if (!kept_block1 && !kept_block2) {
    if (rot1 == ctx.rotamer_for_nonmolten_block[pose][block1]
        && rot2 == ctx.rotamer_for_nonmolten_block[pose][block2]) {
      accumulate<D, Accum>::add(ctx.bg_bg_energies[pose], energy);
    }
    return;
  }

  int64_t bc_rot1 = -1;
  int64_t bc_rot2 = -1;
  if (kept_block1) {
    bc_rot1 = ctx.bc_rot_offset_for_molten_block[pose][molten1] + rot1
              - ctx.rot_offset_for_block[pose][block1];
  }
  if (kept_block2) {
    bc_rot2 = ctx.bc_rot_offset_for_molten_block[pose][molten2] + rot2
              - ctx.rot_offset_for_block[pose][block2];
  }
  if (!kept_block1) {
    if (rot1 == ctx.rotamer_for_nonmolten_block[pose][block1]) {
      accumulate<D, Accum>::add(ctx.energy1b[bc_rot2], energy);
    }
    return;
  }
  if (!kept_block2) {
    if (rot2 == ctx.rotamer_for_nonmolten_block[pose][block2]) {
      accumulate<D, Accum>::add(ctx.energy1b[bc_rot1], energy);
    }
    return;
  }
  if (block1 == block2) {
    accumulate<D, Accum>::add(ctx.energy1b[bc_rot1], energy);
    return;
  }

  auto const a = ig_chunk(
      int(rot1 - ctx.rot_offset_for_block[pose][block1]),
      int(ctx.n_bc_rots_for_molten_block[pose][molten1]),
      ctx.chunk_size);
  auto const b = ig_chunk(
      int(rot2 - ctx.rot_offset_for_block[pose][block2]),
      int(ctx.n_bc_rots_for_molten_block[pose][molten2]),
      ctx.chunk_size);
  int64_t const edge12 =
      ig_find_neighbor_edge(ctx, pose, int(molten1), int(molten2));
  int64_t const edge21 =
      ig_find_neighbor_edge(ctx, pose, int(molten2), int(molten1));
  int64_t const offset12 =
      ctx.chunk_offsets[ctx.neighbor_chunk_offset_offsets[edge12] + a.pair(b)];
  int64_t const offset21 =
      ctx.chunk_offsets[ctx.neighbor_chunk_offset_offsets[edge21] + b.pair(a)];
  accumulate<D, Accum>::add(ctx.energy2b[offset12 + a.entry(b)], energy);
  accumulate<D, Accum>::add(ctx.energy2b[offset21 + b.entry(a)], energy);
}

}  // namespace compiled
}  // namespace pack
}  // namespace tmol
