#pragma once

// Per-entry bodies of the streaming interaction-graph builder.
//
// CPU, CUDA and Metal visit one sparse rotamer pair per thread. The three
// passes record block adjacency, mark occupied chunks and accumulate energies.
// The host binds TView and the Metal shader binds MetalView.

#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol::pack::compiled {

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
    ig_visit_fields(
        f,
        sparse_inds,
        sparse_energies,
        block_ind_for_rot,
        orig_block_to_molten,
        rot_offset_for_block,
        rotamer_for_nonmolten_block,
        n_bc_rots_for_molten_block,
        bc_rot_offset_for_molten_block,
        neighbor_row_offsets,
        neighbor_blocks,
        neighbor_chunk_offset_offsets,
        neighbor_chunk_bitset_offsets,
        chunk_offsets,
        block_adjacency,
        chunk_adjacency,
        bg_bg_energies,
        energy1b,
        energy2b);
  }

  enum { n_views = 18 };
  // Launch scalars in the order the host writes and the shader reads.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F f) {
    ig_visit_fields(f, chunk_size, max_n_molten_blocks);
  }
};

template <typename Ctx>
TMOL_HOST_DEVICE_FUNC int64_t ig_find_neighbor_edge(
    TMOL_THREAD Ctx const& ctx, int pose, int block, int neighbor) {
  return ig_find_edge(
      ctx.neighbor_row_offsets,
      ctx.neighbor_blocks,
      pose * ctx.max_n_molten_blocks + block,
      neighbor);
}

// Resolve one endpoint identically in all three passes. Background blocks
// have no chunk or compact index, so defer those lookups until needed.
struct IgEndpoint {
  int rot, block;
  int64_t molten;
  TMOL_HOST_DEVICE_FUNC bool distinct_molten(IgEndpoint y) const {
    return molten >= 0 && y.molten >= 0 && molten != y.molten;
  }
  template <class Ctx>
  TMOL_HOST_DEVICE_FUNC bool active(TMOL_THREAD Ctx const& c, int pose) const {
    return molten >= 0 || rot == c.rotamer_for_nonmolten_block[pose][block];
  }
  template <class Ctx>
  TMOL_HOST_DEVICE_FUNC int64_t
  edge(TMOL_THREAD Ctx const& c, int pose, IgEndpoint y) const {
    return ig_find_neighbor_edge(c, pose, int(molten), int(y.molten));
  }

  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC IgChunk
  chunk(TMOL_THREAD Ctx const& c, int pose) const {
    return ig_chunk(
        int(rot - c.rot_offset_for_block[pose][block]),
        int(c.n_bc_rots_for_molten_block[pose][molten]),
        c.chunk_size);
  }
  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC int64_t
  compact(TMOL_THREAD Ctx const& c, int pose) const {
    return c.bc_rot_offset_for_molten_block[pose][molten] + rot
           - c.rot_offset_for_block[pose][block];
  }
};

template <typename Ctx>
TMOL_HOST_DEVICE_FUNC IgEndpoint
ig_endpoint(TMOL_THREAD Ctx const& c, int pose, int index, int row) {
  int const rot = c.sparse_inds[row][index], block = c.block_ind_for_rot[rot];
  return {rot, block, c.orig_block_to_molten[pose][block]};
}

template <class Ops, class Words>
TMOL_HOST_DEVICE_FUNC void ig_set_bit(Words words, int64_t start, int64_t bit) {
  Ops::bitwise_or(
      words[start + bit / 32], int32_t(uint32_t(1) << int(bit % 32)));
}

// Pass one: mark the two molten blocks of this entry adjacent.
template <template <Device> class Ops, Device D, class Ctx>
TMOL_HOST_DEVICE_FUNC void ig_note_block_pair(
    TMOL_THREAD Ctx const& ctx, int index) {
  int const pose = ctx.sparse_inds[0][index];
  auto const x = ig_endpoint(ctx, pose, index, 1);
  auto const y = ig_endpoint(ctx, pose, index, 2);
  if (!x.distinct_molten(y)) return;
  ig_set_bit<Ops<D>>(ctx.block_adjacency[pose][x.molten], 0, y.molten);
  ig_set_bit<Ops<D>>(ctx.block_adjacency[pose][y.molten], 0, x.molten);
}

// Pass two: mark the rotamer-chunk pair of this entry occupied, in both
// directions of its block edge.
template <template <Device> class Ops, Device D, class Ctx>
TMOL_HOST_DEVICE_FUNC void ig_note_chunk_pair(
    TMOL_THREAD Ctx const& ctx, int index) {
  int const pose = ctx.sparse_inds[0][index];
  auto const x = ig_endpoint(ctx, pose, index, 1);
  auto const y = ig_endpoint(ctx, pose, index, 2);
  if (!x.distinct_molten(y)) return;
  auto const a = x.chunk(ctx, pose), b = y.chunk(ctx, pose);
  auto const edge12 = x.edge(ctx, pose, y), edge21 = y.edge(ctx, pose, x);
  ig_set_bit<Ops<D>>(
      ctx.chunk_adjacency,
      ctx.neighbor_chunk_bitset_offsets[edge12],
      a.pair(b));
  ig_set_bit<Ops<D>>(
      ctx.chunk_adjacency,
      ctx.neighbor_chunk_bitset_offsets[edge21],
      b.pair(a));
}

// Pass three: add this entry's energy where it belongs -- the background
// constant, a one-body energy, or both directions of a two-body energy.
template <tmol::Device D, typename Ctx>
TMOL_HOST_DEVICE_FUNC void ig_accumulate_entry(
    TMOL_THREAD Ctx const& ctx, int index) {
  using score::common::accumulate;
  using Accum = typename Ctx::Accumulator;
  Accum const energy = Accum(ctx.sparse_energies[index]);
  if (energy == 0) return;
  int const pose = ctx.sparse_inds[0][index];
  auto const x = ig_endpoint(ctx, pose, index, 1);
  auto const y = ig_endpoint(ctx, pose, index, 2);
  if (!x.active(ctx, pose) || !y.active(ctx, pose)) return;
  if (x.molten < 0 && y.molten < 0) {
    accumulate<D, Accum>::add(ctx.bg_bg_energies[pose], energy);
    return;
  }
  if (x.molten < 0 || y.molten < 0 || x.block == y.block) {
    auto const rot =
        x.molten >= 0 ? x.compact(ctx, pose) : y.compact(ctx, pose);
    accumulate<D, Accum>::add(ctx.energy1b[rot], energy);
    return;
  }
  auto const a = x.chunk(ctx, pose), b = y.chunk(ctx, pose);
  auto const edge12 = x.edge(ctx, pose, y), edge21 = y.edge(ctx, pose, x);
  int64_t const offset12 =
      ctx.chunk_offsets[ctx.neighbor_chunk_offset_offsets[edge12] + a.pair(b)];
  int64_t const offset21 =
      ctx.chunk_offsets[ctx.neighbor_chunk_offset_offsets[edge21] + b.pair(a)];
  accumulate<D, Accum>::add(ctx.energy2b[offset12 + a.entry(b)], energy);
  accumulate<D, Accum>::add(ctx.energy2b[offset21 + b.entry(a)], energy);
}

}  // namespace tmol::pack::compiled
