// Shared Pack-templated interaction-graph & annealer core for Torch and JAX.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/pack/compiled/annealer_policy.hh>
#include <tmol/pack/compiled/interaction_graph_bounds.hh>
#include <tmol/pack/compiled/interaction_graph_retention.hh>
#include <tmol/pack/compiled/interaction_graph_topology.hh>
#include <tmol/pack/compiled/streaming_interaction_graph_kernels.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tview_binder.hh>

#ifdef __CUDACC__
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

namespace tmol::kernels {

// Streaming pages use one operand order on CPU, CUDA and Metal. The bridge
// supplies strided Torch views or checked DLPack views of these same fields.
template <Device D, typename Int, typename Real = float, typename Accum = Real>
using IgEntryContext = pack::compiled::InteractionGraphEntryCtxT<
    score::common::TViewBinder<D>::template View,
    Real,
    Int,
    Accum>;

template <Device D, typename Int, typename Inputs>
auto bind_ig_blocks(Inputs const& in) {
  IgEntryContext<D, Int> c{};
  c.block_ind_for_rot = in.template v<int32_t, 1>(0, {-1});
  c.orig_block_to_molten = in.template v<int64_t, 2>(1, {-1, -1});
  c.block_adjacency =
      in.template v<int32_t, 3>(2, {c.orig_block_to_molten.size(0), -1, -1});
  int64_t const blocks = score::common::checked_dispatch_size(
      c.block_adjacency.size(1), "IG molten blocks");
  if (c.block_adjacency.size(2) != (blocks + 31) / 32)
    throw std::invalid_argument("invalid IG block adjacency width");
  c.sparse_inds = in.template v<int32_t, 2>(3, {3, -1});
  return c;
}

template <Device D, typename Int, typename Inputs>
auto bind_ig_chunks(Inputs const& in, int chunk_size) {
  IgEntryContext<D, Int> c{};
  c.rot_offset_for_block = in.template v<Int, 2>(0, {-1, -1});
  auto const poses = c.rot_offset_for_block.size(0);
  c.block_ind_for_rot = in.template v<int32_t, 1>(1, {-1});
  c.orig_block_to_molten =
      in.template v<int64_t, 2>(2, {poses, c.rot_offset_for_block.size(1)});
  c.n_bc_rots_for_molten_block = in.template v<Int, 2>(3, {poses, -1});
  int64_t const rows = score::common::checked_dispatch_product(
      poses, c.n_bc_rots_for_molten_block.size(1), "IG neighbor rows");
  c.neighbor_row_offsets = in.template v<int64_t, 1>(4, {rows + 1});
  c.neighbor_blocks = in.template v<int32_t, 1>(5, {-1});
  c.neighbor_chunk_bitset_offsets =
      in.template v<int64_t, 1>(6, {c.neighbor_blocks.size(0)});
  c.chunk_adjacency = in.template v<int32_t, 1>(7, {-1});
  c.sparse_inds = in.template v<int32_t, 2>(8, {3, -1});
  c.chunk_size = chunk_size;
  c.max_n_molten_blocks = int(c.n_bc_rots_for_molten_block.size(1));
  return c;
}

template <
    Device D,
    typename Int,
    typename Real,
    typename Accum = Real,
    typename Inputs>
auto bind_ig_energies(Inputs const& in, int chunk_size) {
  IgEntryContext<D, Int, Real, Accum> c{};
  c.sparse_inds = in.template v<int32_t, 2>(0, {3, -1});
  c.sparse_energies = in.template v<Real, 1>(1, {c.sparse_inds.size(1)});
  c.block_ind_for_rot = in.template v<int32_t, 1>(2, {-1});
  c.orig_block_to_molten = in.template v<int64_t, 2>(3, {-1, -1});
  auto const poses = c.orig_block_to_molten.size(0);
  auto const blocks = c.orig_block_to_molten.size(1);
  c.rot_offset_for_block = in.template v<Int, 2>(4, {poses, blocks});
  c.rotamer_for_nonmolten_block = in.template v<int64_t, 2>(5, {poses, blocks});
  c.n_bc_rots_for_molten_block = in.template v<Int, 2>(6, {poses, -1});
  c.bc_rot_offset_for_molten_block =
      in.template v<Int, 2>(7, {poses, c.n_bc_rots_for_molten_block.size(1)});
  int64_t const rows = score::common::checked_dispatch_product(
      poses, c.n_bc_rots_for_molten_block.size(1), "IG neighbor rows");
  c.neighbor_row_offsets = in.template v<int64_t, 1>(8, {rows + 1});
  c.neighbor_blocks = in.template v<int32_t, 1>(9, {-1});
  c.neighbor_chunk_offset_offsets =
      in.template v<int64_t, 1>(10, {c.neighbor_blocks.size(0)});
  c.chunk_offsets = in.template v<int64_t, 1>(11, {-1});
  c.chunk_size = chunk_size;
  c.max_n_molten_blocks = int(c.n_bc_rots_for_molten_block.size(1));
  if constexpr (std::is_same_v<Real, Accum>) {
    c.bg_bg_energies = in.template v<Real, 1>(12, {poses});
    c.energy1b = in.template v<Real, 1>(13, {-1});
    c.energy2b = in.template v<Real, 1>(14, {-1});
  }
  return c;
}

template <Device D, typename Launch, bool Chunks, typename Ctx>
void run_ig_note(ContextManager& mgr, Ctx c) {
  int n = score::common::checked_dispatch_size(
      c.sparse_inds.size(1), "IG topology");
  if (n == 0) return;
  KernelOps<D>::template forall_independent<Launch>(
      mgr, n, [c] TMOL_DEVICE_FUNC(int i) {
        // Adjacent entries in a page often share a left rotamer and a
        // contiguous run on the right. Only the first entry needs to mark
        // identical support. Energy accumulation still visits every entry.
        if constexpr (D == Device::CUDA) {
          if (i && c.sparse_inds[1][i] == c.sparse_inds[1][i - 1]) {
            int const right = c.sparse_inds[2][i];
            if (right > 0 && c.sparse_inds[2][i - 1] == right - 1) {
              int const block = c.block_ind_for_rot[right];
              if (block == c.block_ind_for_rot[right - 1]) {
                if constexpr (!Chunks) return;
                auto local =
                    right - c.rot_offset_for_block[c.sparse_inds[0][i]][block];
                if (local % c.chunk_size != 0) return;
              }
            }
          }
        }
        if constexpr (Chunks)
          pack::compiled::ig_note_chunk_pair<KernelOps, D>(c, i);
        else
          pack::compiled::ig_note_block_pair<KernelOps, D>(c, i);
      });
}

template <Device D, typename Ctx>
void run_ig_accumulate(ContextManager& mgr, Ctx c) {
  int n = score::common::checked_dispatch_size(
      c.sparse_inds.size(1), "IG accumulate entries");
  if (n == 0) return;
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(
      mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
        pack::compiled::ig_accumulate_entry<D>(c, idx);
      });
}

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
struct RetainedTopology {
  Pack<Int, 1, D> block_pose_counts;
  Pack<Int, 1, D> rotamer_pose_counts;
  Pack<Int, 1, D> rotamer_pose_offsets;
  Pack<Int, 2, D> block_rotamer_counts;
  Pack<Int, 2, D> block_rotamer_offsets;
  Pack<Int, 1, D> block_for_rotamer;
  Pack<int64_t, 2, D> fixed;
  Pack<int64_t, 1, D> inverse_rotamers;
  Pack<int64_t, 1, D> old_to_new_rot;
  Pack<int64_t, 2, D> keep_block;
  int64_t max_molten_blocks = 0;
  int64_t n_kept_rotamers = 0;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
RetainedTopology<D, Int, Pack> compute_retained_topology(
    ContextManager& mgr,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    TView<Int, 1, D> rot_offset_for_pose,
    TView<Int, 1, D> pose_for_rot,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int64_t, 1, D> keep_rotamer) {
  using namespace pack::compiled;
  int64_t poses = n_rots_for_block.size(0);
  int64_t blocks = n_rots_for_block.size(1);
  int64_t rots = pose_for_rot.size(0);
  int const rots_d =
      score::common::checked_dispatch_size(rots, "retained rotamers");
  int64_t cells = score::common::checked_dispatch_product(
      poses, blocks, "retained block cells");

  auto keep_block = Pack<int64_t, 2, D>::zeros({poses, blocks});
  auto fixed = Pack<int64_t, 2, D>::full({poses, blocks}, int64_t(-1));
  launch_ig_keep_blocks<KernelOps, D>(
      mgr,
      n_rots_for_block,
      rot_offset_for_block,
      keep_rotamer,
      keep_block.view,
      fixed.view);

  auto old_to_new_rot = Pack<int64_t, 1, D>::empty({rots});
  auto block_to_molten = Pack<int64_t, 1, D>::empty({cells});
  constexpr auto exclusive = tmol::portable::scan_type::exclusive;
  tmol::portable::plus_t<int64_t> plus;
  int64_t n_kept = 0, n_molten_64 = 0;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    // If both scans are empty, their totals are known and capture needs no
    // readback. Otherwise read both sizes once on the caller's stream.
    if (rots || cells) {
      auto stream = detail::tu_cuda_stream();
      detail::require_not_capturing(stream, "retained IG allocation sizes");
      KernelOps<D>::template scan<exclusive>(
          mgr, keep_rotamer.data(), old_to_new_rot.view.data(), rots_d, plus);
      KernelOps<D>::template scan<exclusive>(
          mgr,
          keep_block.view.data(),
          block_to_molten.view.data(),
          int(cells),
          plus);
      auto& scratch = KernelOps<D>::scalar_scratch();
      using Totals = int64_t[2];
      auto totals = *scratch.template device_slot<Totals>();
      auto host = *scratch.template host_slot<Totals>();
      auto rot_scan = old_to_new_rot.view.data(),
           block_scan = block_to_molten.view.data();
      auto flags = keep_block.view.data();
      LAUNCH_BOX_32;
      KernelOps<D>::template forall<launch_t>(
          mgr, 1, [=] TMOL_DEVICE_FUNC(int) {
            totals[0] = rots ? rot_scan[rots - 1] + keep_rotamer[rots - 1] : 0;
            totals[1] = cells ? block_scan[cells - 1] + flags[cells - 1] : 0;
          });
      detail::check_cuda(cudaMemcpyAsync(
          host, totals, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      n_kept = host[0];
      n_molten_64 = host[1];
    }
  } else
#endif
  {
    n_kept = KernelOps<D>::template scan_and_return_total<exclusive>(
        mgr, keep_rotamer.data(), old_to_new_rot.view.data(), rots_d, plus);
    n_molten_64 = KernelOps<D>::template scan_and_return_total<exclusive>(
        mgr,
        keep_block.view.data(),
        block_to_molten.view.data(),
        int(cells),
        plus);
  }
  auto inv_rot = Pack<int64_t, 1, D>::empty({n_kept});
  launch_ig_invert_rotamers<KernelOps, D>(
      mgr, keep_rotamer, old_to_new_rot.view, inv_rot.view);
  int n_molten = score::common::checked_dispatch_size(
      n_molten_64, "retained molten blocks");
  auto inv_blk = Pack<int64_t, 1, D>::empty({n_molten});
  launch_ig_invert_blocks<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, inv_blk.view);

  auto blk_pose_off = Pack<Int, 1, D>::zeros({poses});
  launch_ig_pose_block_offsets<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, blk_pose_off.view);
  auto blk_pose_cnt = Pack<Int, 1, D>::empty({poses});
  launch_ig_pose_block_counts<KernelOps, D>(
      mgr, blk_pose_off.view, blk_pose_cnt.view, n_molten);

  int64_t max_m = poses == 1 ? n_molten
                             : int64_t(
                                   KernelOps<D>::reduce(
                                       mgr,
                                       blk_pose_cnt.view.data(),
                                       int(poses),
                                       tmol::portable::maximum_t<Int>()));

  auto rot_pose_off = Pack<Int, 1, D>::empty({poses});
  auto rot_pose_cnt = Pack<Int, 1, D>::empty({poses});
  launch_ig_pose_rotamer_offsets<KernelOps, D>(
      mgr,
      rot_offset_for_pose,
      old_to_new_rot.view,
      rot_pose_off.view,
      int(n_kept));
  launch_ig_pose_rotamer_counts<KernelOps, D>(
      mgr, rot_pose_off.view, rot_pose_cnt.view, int(n_kept));

  auto blk_rot_off = Pack<Int, 2, D>::zeros({poses, max_m});
  auto blk_rot_cnt = Pack<Int, 2, D>::zeros({poses, max_m});
  auto blk_for_rot = Pack<Int, 1, D>::empty({n_kept});
  launch_ig_block_rotamer_offsets<KernelOps, D>(
      mgr,
      inv_blk.view,
      blk_pose_off.view,
      rot_offset_for_block,
      old_to_new_rot.view,
      blk_rot_off.view);
  launch_ig_block_rotamer_counts<KernelOps, D>(
      mgr,
      inv_blk.view,
      blk_pose_off.view,
      blk_pose_cnt.view,
      blk_rot_off.view,
      rot_pose_off.view,
      blk_rot_cnt.view,
      int(blocks),
      int(n_kept));
  launch_ig_rotamer_blocks<KernelOps, D>(
      mgr,
      inv_rot.view,
      block_ind_for_rot,
      pose_for_rot,
      block_to_molten.view,
      blk_pose_off.view,
      blk_for_rot.view,
      int(blocks));

  return {
      std::move(blk_pose_cnt),
      std::move(rot_pose_cnt),
      std::move(rot_pose_off),
      std::move(blk_rot_cnt),
      std::move(blk_rot_off),
      std::move(blk_for_rot),
      std::move(fixed),
      std::move(inv_rot),
      std::move(old_to_new_rot),
      std::move(keep_block),
      max_m,
      n_kept};
}

namespace detail {

inline int ig_host_threads() {
  if (tu_host_parallel().fn) return host_parallel_threads();
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// Both complete and streamed graphs store sorted, directed neighbor rows.
template <Device D, template <typename, size_t, Device> class Pack>
struct IgNeighbors {
  Pack<int64_t, 1, D> rows;
  Pack<int32_t, 1, D> blocks;
  Pack<int64_t, 1, D> chunk_offsets;
  Pack<int64_t, 1, D> chunk_counts;
  int64_t total_chunks;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
IgNeighbors<D, Pack> ig_neighbors(
    ContextManager& mgr,
    int cs,
    TView<Int, 2, D> nrm,
    TView<int32_t, 3, D> adj,
    bool need_chunk_total = true) {
  using namespace pack::compiled;
  int rows = score::common::checked_dispatch_product(
      nrm.size(0), nrm.size(1), "interaction-graph block dispatch");
  auto nb_cnt = Pack<int64_t, 1, D>::zeros({int64_t(rows) + 1});
  launch_ig_count_neighbors<KernelOps, D>(mgr, adj, nb_cnt.view);
  auto nb_row = Pack<int64_t, 1, D>::empty({int64_t(rows) + 1});
  int edges = score::common::checked_dispatch_size(
      KernelOps<D>::template scan_and_return_total<
          tmol::portable::scan_type::exclusive>(
          mgr,
          nb_cnt.view.data(),
          nb_row.view.data(),
          rows + 1,
          tmol::portable::plus_t<int64_t>()),
      "interaction-graph edge dispatch");
  auto nb_blk = Pack<int32_t, 1, D>::empty({edges});
  auto n_ch = Pack<int64_t, 1, D>::empty({edges});
  launch_ig_fill_neighbors<KernelOps, D>(
      mgr, cs, nrm, adj, nb_row.view, nb_blk.view, n_ch.view);
  auto nb_ch_off = Pack<int64_t, 1, D>::empty({edges});
  constexpr auto exclusive = tmol::portable::scan_type::exclusive;
  int64_t chunks = 0;
  if (need_chunk_total) {
    chunks = KernelOps<D>::template scan_and_return_total<exclusive>(
        mgr,
        n_ch.view.data(),
        nb_ch_off.view.data(),
        edges,
        tmol::portable::plus_t<int64_t>());
  } else {
    KernelOps<D>::template scan<exclusive>(
        mgr,
        n_ch.view.data(),
        nb_ch_off.view.data(),
        edges,
        tmol::portable::plus_t<int64_t>());
  }
  return {
      std::move(nb_row),
      std::move(nb_blk),
      std::move(nb_ch_off),
      std::move(n_ch),
      chunks};
}

template <Device D>
struct IgEdges {
  TView<int64_t, 1, D> neighbor_row_offsets;
  TView<int32_t, 1, D> neighbor_blocks;
  TView<int64_t, 1, D> chunk_offsets;
  TView<int32_t, 3, D> adjacency;
  int max_n_molten_blocks;

  TMOL_HOST_DEVICE_FUNC int64_t
  chunk_start(int pose, int block, int neighbor) const {
    // Neighbors are emitted in bit order. Ranking a few words avoids
    // a binary search per directed edge in both passes on the CPU.
    if constexpr (D == Device::CPU) {
      int const word = neighbor / 32;
      if (word < 4) {
        auto bits = adjacency[pose][block];
        int64_t edge = neighbor_row_offsets[pose * max_n_molten_blocks + block];
        for (int i = 0; i < word; ++i)
          edge += pack::compiled::ig_popcount32(bits[i]);
        uint32_t mask = (uint32_t(1) << (neighbor % 32)) - 1;
        edge += pack::compiled::ig_popcount32(bits[word] & mask);
        return chunk_offsets[edge];
      }
    }
    return chunk_offsets[pack::compiled::ig_find_neighbor_edge(
        *this, pose, block, neighbor)];
  }
};

}  // namespace detail

template <Device D, template <typename, size_t, Device> class Pack>
struct IgChunkGraph {
  Pack<int64_t, 1, D> nb_row_off;
  Pack<int32_t, 1, D> nb_blks;
  Pack<int64_t, 1, D> nb_ch_off;
  Pack<int64_t, 1, D> ch_off;
  int64_t n_2b = 0;
  Pack<int32_t, 3, D> adjacency;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
IgChunkGraph<D, Pack> build_ig_chunk_graph(
    ContextManager& mgr,
    int chunk_size,
    TView<int32_t, 2, D> sparse_inds,
    TView<int64_t, 1, D> keep_rot,
    RetainedTopology<D, Int, Pack> const& ret) {
  using namespace pack::compiled;
  auto const old_to_new_rot = ret.old_to_new_rot.view;
  auto const block_for_rot = ret.block_for_rotamer.view;
  auto const block_rot_counts = ret.block_rotamer_counts.view;
  auto const block_rot_offsets = ret.block_rotamer_offsets.view;
  int64_t const poses = block_rot_counts.size(0);
  int64_t const max_m = ret.max_molten_blocks;
  // An empty first page establishes the streaming graph's retained numbering.
  // Its CSR contains zero row offsets and no edges or chunks.
  if (!sparse_inds.size(1)) {
    return {
        Pack<int64_t, 1, D>::zeros({poses * max_m + 1}),
        Pack<int32_t, 1, D>::empty({0}),
        Pack<int64_t, 1, D>::empty({0}),
        Pack<int64_t, 1, D>::empty({0}),
        0,
        {}};
  }
  auto adj = Pack<int32_t, 3, D>::zeros({poses, max_m, (max_m + 31) / 32});
  auto adj_v = adj.view;
  int n_entries = score::common::checked_dispatch_size(
      sparse_inds.size(1), "build_ig sparse entries");
  LAUNCH_BOX_128;
  // Both passes need only one mark per run within a retained chunk.
  // Unordered entries can repeat a mark. Energy accumulation visits them all.
  auto visit = [=] TMOL_DEVICE_FUNC(int idx, auto mark) {
    int const p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
              r2 = sparse_inds[2][idx];
    if (!keep_rot[r1] || !keep_rot[r2]) return;
    int const br1 = old_to_new_rot[r1], br2 = old_to_new_rot[r2];
    int const mb1 = block_for_rot[br1], mb2 = block_for_rot[br2];
    if (mb1 == mb2) return;
    auto const b = ig_chunk(
        br2 - block_rot_offsets[p][mb2], block_rot_counts[p][mb2], chunk_size);
    if (b.offset && idx && sparse_inds[1][idx - 1] == r1
        && sparse_inds[2][idx - 1] == r2 - 1 && keep_rot[r2 - 1])
      return;
    auto const a = ig_chunk(
        br1 - block_rot_offsets[p][mb1], block_rot_counts[p][mb1], chunk_size);
    mark(p, mb1, mb2, a, b);
  };
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        visit(idx, [&](int p, int mb1, int mb2, IgChunk, IgChunk) {
          KernelOps<D>::bitwise_or(
              adj_v[p][mb1][mb2 / 32], int32_t(uint32_t(1) << (mb2 % 32)));
          KernelOps<D>::bitwise_or(
              adj_v[p][mb2][mb1 / 32], int32_t(uint32_t(1) << (mb1 % 32)));
        });
      });

  auto [nb_row_off, nb_blks, nb_ch_off, counts, chunks] =
      detail::ig_neighbors<D, Int, Pack>(
          mgr, chunk_size, block_rot_counts, adj_v);
  int const n_ch_tot =
      score::common::checked_dispatch_size(chunks, "build_ig chunk pairs");
  auto ch_adj = Pack<int64_t, 1, D>::zeros({n_ch_tot});
  auto ch_adj_v = ch_adj.view;
  detail::IgEdges<D> const edges{
      nb_row_off.view, nb_blks.view, nb_ch_off.view, adj_v, int(max_m)};
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        visit(idx, [&](int p, int mb1, int mb2, IgChunk a, IgChunk b) {
          int64_t const size = int64_t(a.size) * b.size;
          KernelOps<D>::store_idempotent(
              ch_adj_v[edges.chunk_start(p, mb1, mb2) + a.pair(b)], size);
          KernelOps<D>::store_idempotent(
              ch_adj_v[edges.chunk_start(p, mb2, mb1) + b.pair(a)], size);
        });
      });

  auto ch_off = Pack<int64_t, 1, D>::empty({n_ch_tot});
  int64_t n_2b = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      ch_adj.view.data(),
      ch_off.view.data(),
      n_ch_tot,
      tmol::portable::plus_t<int64_t>());
  launch_ig_sentinel_empty_chunks<KernelOps, D>(mgr, ch_adj.view, ch_off.view);

  if constexpr (D != Device::CPU) adj = {};
  return {
      std::move(nb_row_off),
      std::move(nb_blks),
      std::move(nb_ch_off),
      std::move(ch_off),
      n_2b,
      std::move(adj)};
}

template <
    Device D,
    typename Real,
    typename AccReal,
    typename Int,
    template <typename, size_t, Device> class Pack>
void accumulate_build_ig_entries(
    ContextManager& mgr,
    int chunk_size,
    TView<int32_t, 2, D> sparse_inds,
    TView<Real, 1, D> sparse_e,
    TView<int32_t, 1, D> blk_for_rot,
    TView<int64_t, 1, D> keep_rot,
    RetainedTopology<D, Int, Pack> const& ret,
    IgChunkGraph<D, Pack> const& graph,
    TView<AccReal, 1, D> bg,
    TView<AccReal, 1, D> e1b,
    TView<AccReal, 1, D> e2b) {
  int n_entries = score::common::checked_dispatch_size(
      sparse_inds.size(1), "build_ig accumulate entries");
  if (n_entries == 0) return;
  auto const keep_blk = ret.keep_block.view;
  auto const fixed = ret.fixed.view;
  auto const o2n = ret.old_to_new_rot.view;
  auto const block = ret.block_for_rotamer.view;
  auto const counts = ret.block_rotamer_counts.view;
  auto const offsets = ret.block_rotamer_offsets.view;
  auto const ch_off = graph.ch_off.view;
  detail::IgEdges<D> const edges{
      graph.nb_row_off.view,
      graph.nb_blks.view,
      graph.nb_ch_off.view,
      graph.adjacency.view,
      int(ret.max_molten_blocks)};
  auto accum_entry = [=] TMOL_DEVICE_FUNC(int idx) {
    AccReal const val = AccReal(sparse_e[idx]);
    if (val == 0) return;
    int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
        r2 = sparse_inds[2][idx];
    int b1 = blk_for_rot[r1], b2 = blk_for_rot[r2];
    bool kb1 = keep_blk[p][b1] != 0, kb2 = keep_blk[p][b2] != 0;
    if (!kb1 && !kb2) {
      if (r1 == fixed[p][b1] && r2 == fixed[p][b2])
        score::common::accumulate<D, AccReal>::add(bg[p], val);
      return;
    }
    if (kb1 && !kb2) {
      if (keep_rot[r1] && r2 == fixed[p][b2])
        score::common::accumulate<D, AccReal>::add(e1b[o2n[r1]], val);
      return;
    }
    if (!kb1 && kb2) {
      if (keep_rot[r2] && r1 == fixed[p][b1])
        score::common::accumulate<D, AccReal>::add(e1b[o2n[r2]], val);
      return;
    }
    if (!keep_rot[r1] || !keep_rot[r2]) return;
    int br1 = int(o2n[r1]), br2 = int(o2n[r2]);
    if (b1 == b2) {
      score::common::accumulate<D, AccReal>::add(e1b[br1], val);
      return;
    }
    int const mb1 = int(block[br1]), mb2 = int(block[br2]);
    auto const a = pack::compiled::ig_chunk(
        br1 - int(offsets[p][mb1]), int(counts[p][mb1]), chunk_size);
    auto const b = pack::compiled::ig_chunk(
        br2 - int(offsets[p][mb2]), int(counts[p][mb2]), chunk_size);
    int64_t const ij = ch_off[edges.chunk_start(p, mb1, mb2) + a.pair(b)];
    int64_t const ji = ch_off[edges.chunk_start(p, mb2, mb1) + b.pair(a)];
    score::common::accumulate<D, AccReal>::add(e2b[ij + a.entry(b)], val);
    score::common::accumulate<D, AccReal>::add(e2b[ji + b.entry(a)], val);
  };
  if constexpr (D == Device::CPU) {
    int const n_poses = int(counts.size(0));
    if (n_poses == 1 && n_entries >= 32768 && detail::ig_host_threads() > 1) {
      // Each directed two-body cell and its transpose have one owner, even
      // for reversed/duplicate entries. Fixed interactions belong to the
      // molten endpoint (or bucket zero for background). Group contiguous
      // runs, preserving the original addition order within each bucket.
      constexpr int buckets = 64;
      std::vector<std::pair<int, int>> runs[buckets];
      int previous = -1, start = 0;
      for (int i = 0; i < n_entries; ++i) {
        int const a = blk_for_rot[sparse_inds[1][i]],
                  b = blk_for_rot[sparse_inds[2][i]];
        bool const ka = keep_blk[0][a], kb = keep_blk[0][b];
        int const owner =
            (ka ? (kb ? std::min(a, b) : a) : (kb ? b : 0)) % buckets;
        if (owner != previous) {
          if (previous >= 0) runs[previous].emplace_back(start, i);
          start = i;
          previous = owner;
        }
      }
      runs[previous].emplace_back(start, n_entries);
      KernelOps<D>::foreach_pose_range(buckets, [&](int begin, int end) {
        for (int b = begin; b < end; ++b)
          for (auto [first, last] : runs[b])
            for (int i = first; i < last; ++i) accum_entry(i);
      });
      return;
    }
    if (n_poses >= 2 && n_entries >= 4096) {
      // Disjoint poses own disjoint bg, e1b, and e2b slices; scanning in entry
      // order per pose preserves exact serial floating-point accumulation.
      KernelOps<D>::foreach_pose_range(n_poses, [&](int p_begin, int p_end) {
        for (int idx = 0; idx < n_entries; ++idx) {
          int const p = sparse_inds[0][idx];
          if (p >= p_begin && p < p_end) accum_entry(idx);
        }
      });
      return;
    }
  }
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(mgr, n_entries, accum_entry);
}

template <
    Device D,
    typename Real,
    typename I,
    template <typename, size_t, Device> class Pack>
struct CompleteInteractionGraph {
  RetainedTopology<D, I, Pack> retained;
  IgChunkGraph<D, Pack> graph;
  Pack<Real, 1, D> background, energy1b, energy2b;
};

// Both adapters use the same pruning, topology, accumulation and rounding.
template <
    Device D,
    typename Real,
    typename I,
    template <typename, size_t, Device> class Pack,
    typename Inputs>
CompleteInteractionGraph<D, Real, I, Pack> build_complete_ig(
    ContextManager& mgr,
    Inputs const& in,
    int chunk_size,
    bool bump_check,
    int64_t n_unique,
    bool wide_cuda,
    bool validate_entries) {
  using namespace pack::compiled;
  auto n_rots_pose = in.template v<I, 1>(0, {-1});
  int64_t poses = n_rots_pose.size(0);
  auto rot_off_pose = in.template v<I, 1>(1, {poses});
  auto n_rots_blk = in.template v<I, 2>(2, {poses, -1});
  int64_t blocks = n_rots_blk.size(1);
  auto rot_off_blk = in.template v<I, 2>(3, {poses, blocks});
  auto pose_for_rot = in.template v<I, 1>(4, {-1});
  int64_t rots = pose_for_rot.size(0);
  auto blk_for_rot = in.template v<int32_t, 1>(5, {rots});
  auto sparse_inds = in.template v<int32_t, 2>(6, {3, -1});
  int64_t n_entries = sparse_inds.size(1);
  auto sparse_e = in.template v<Real, 1>(7, {n_entries});
  int n_entries_d = score::common::checked_dispatch_size(
      n_entries, "build_ig sparse entries");

  if (validate_entries && n_entries_d > 0) {
    auto flags = Pack<int32_t, 1, D>::zeros({1});
    auto fl_v = flags.view;
    int64_t np_i = poses, nr_i = rots;
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
          int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
              r2 = sparse_inds[2][idx];
          Real v = sparse_e[idx];
          if (!(v == v) || v - v != Real(0) || p < 0 || p >= np_i || r1 < 0
              || r1 >= nr_i || r2 < 0 || r2 >= nr_i) {
            KernelOps<D>::bitwise_or(fl_v[0], 1);
            return;
          }
          if (pose_for_rot[r1] != p || pose_for_rot[r2] != p)
            KernelOps<D>::bitwise_or(fl_v[0], 2);
          if (r1 != r2 && blk_for_rot[r1] == blk_for_rot[r2])
            KernelOps<D>::bitwise_or(fl_v[0], 4);
        });
    int32_t f = KernelOps<D>::reduce(
        mgr, flags.view.data(), 1, tmol::portable::plus_t<int32_t>());
    if (f & 1)
      throw std::invalid_argument("invalid energy or sparse conformer index");
    if (f & 2)
      throw std::invalid_argument("sparse entries cannot join different poses");
    if (f & 4)
      throw std::invalid_argument(
          "sparse entries cannot join distinct alternatives of one block");
  }

  auto keep_rot =
      Pack<int64_t, 1, D>::full({rots}, bump_check ? int64_t(0) : int64_t(1));
  if (bump_check) {
    auto bounds = prepare_ig_bump_bounds<KernelOps, D, Real, I, Pack>(
        mgr,
        chunk_size,
        n_rots_blk,
        rot_off_blk,
        pose_for_rot,
        blk_for_rot,
        sparse_inds,
        sparse_e,
        n_unique);
    launch_ig_keep_rotamers<KernelOps, D>(
        mgr,
        pose_for_rot,
        blk_for_rot,
        std::get<0>(bounds).view,
        std::get<1>(bounds).view,
        keep_rot.view);
  }

  auto ret = compute_retained_topology<D, I, Pack>(
      mgr,
      n_rots_blk,
      rot_off_blk,
      rot_off_pose,
      pose_for_rot,
      blk_for_rot,
      keep_rot.view);
  auto graph = build_ig_chunk_graph<D, I, Pack>(
      mgr, chunk_size, sparse_inds, keep_rot.view, ret);

  int64_t const n_kept = ret.n_kept_rotamers;
  int64_t const n_2b = graph.n_2b;
  bool const wide =
      wide_cuda && D == Device::CUDA && std::is_same_v<Real, float>;
  auto output = [=](int64_t n) {
    using Buffer = Pack<Real, 1, D>;
    return wide ? Buffer::empty({n}) : Buffer::zeros({n});
  };
  auto bg = output(poses), e1b = output(n_kept), e2b = output(n_2b);
  auto accumulate = [&](auto& background, auto& one_body, auto& two_body) {
    accumulate_build_ig_entries(
        mgr,
        chunk_size,
        sparse_inds,
        sparse_e,
        blk_for_rot,
        keep_rot.view,
        ret,
        graph,
        background.view,
        one_body.view,
        two_body.view);
  };
  if (wide) {
    auto w_bg = Pack<double, 1, D>::zeros({poses});
    auto w_1b = Pack<double, 1, D>::zeros({n_kept});
    auto w_2b = Pack<double, 1, D>::zeros({n_2b});
    accumulate(w_bg, w_1b, w_2b);
    Real *db = bg.view.data(), *d1 = e1b.view.data(), *d2 = e2b.view.data();
    const double *sb = w_bg.view.data(), *s1 = w_1b.view.data(),
                 *s2 = w_2b.view.data();
    int n_tot_d = score::common::checked_dispatch_size(
        poses + n_kept + n_2b, "build_ig wide cast");
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n_tot_d, [=] TMOL_DEVICE_FUNC(int i) {
          int64_t idx = i;
          if (idx < poses)
            db[idx] = float(sb[idx]);
          else if (idx < poses + n_kept)
            d1[idx - poses] = float(s1[idx - poses]);
          else
            d2[idx - poses - n_kept] = float(s2[idx - poses - n_kept]);
        });
  } else {
    accumulate(bg, e1b, e2b);
  }

  return {
      std::move(ret),
      std::move(graph),
      std::move(bg),
      std::move(e1b),
      std::move(e2b)};
}

template <Device D, template <typename, size_t, Device> class Pack>
struct StreamNeighborsResult {
  Pack<int64_t, 1, D> nb_row;
  Pack<int32_t, 1, D> nb_blk;
  Pack<int64_t, 1, D> nb_ch_off;
  Pack<int64_t, 1, D> nb_bs_off;
  Pack<int32_t, 1, D> ch_adj;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
StreamNeighborsResult<D, Pack> stream_ig_finalize_neighbors(
    ContextManager& mgr,
    int cs,
    TView<Int, 2, D> nrm,
    TView<int32_t, 3, D> adj) {
  using namespace pack::compiled;
  auto [nb_row, nb_blk, nb_ch_off, n_ch, chunks] =
      detail::ig_neighbors<D, Int, Pack>(mgr, cs, nrm, adj, false);
  int const edges = int(nb_blk.view.size(0));
  auto n_cw = Pack<int64_t, 1, D>::empty({edges});
  launch_ig_count_chunk_words<KernelOps, D>(mgr, n_ch.view, n_cw.view);
  auto nb_bs_off = Pack<int64_t, 1, D>::empty({edges});
  int64_t n_words = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      n_cw.view.data(),
      nb_bs_off.view.data(),
      edges,
      tmol::portable::plus_t<int64_t>());
  auto ch_adj = Pack<int32_t, 1, D>::zeros({n_words});
  return {
      std::move(nb_row),
      std::move(nb_blk),
      std::move(nb_ch_off),
      std::move(nb_bs_off),
      std::move(ch_adj)};
}

template <Device D, template <typename, size_t, Device> class Pack>
struct StreamChunksResult {
  Pack<int64_t, 1, D> ch_off;
  int64_t n_2b = 0;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
StreamChunksResult<D, Pack> stream_ig_finalize_chunks(
    ContextManager& mgr,
    int cs,
    TView<Int, 2, D> nrm,
    TView<int64_t, 1, D> nb_row,
    TView<int32_t, 1, D> nb_blk,
    TView<int64_t, 1, D> nb_ch_off,
    TView<int64_t, 1, D> nb_bs_off,
    TView<int32_t, 1, D> ch_adj,
    bool overwrite_nb_ch_off) {
  using namespace pack::compiled;
  int edges = score::common::checked_dispatch_size(
      nb_blk.size(0), "streaming interaction-graph edge dispatch");
  auto n_ch = Pack<int64_t, 1, D>::empty({edges});
  launch_ig_count_chunk_pairs<KernelOps, D>(
      mgr, cs, nrm, nb_row, nb_blk, n_ch.view);
  int64_t n_cp = overwrite_nb_ch_off
                     ? KernelOps<D>::template scan_and_return_total<
                           tmol::portable::scan_type::exclusive>(
                           mgr,
                           n_ch.view.data(),
                           nb_ch_off.data(),
                           edges,
                           tmol::portable::plus_t<int64_t>())
                     : KernelOps<D>::reduce(
                           mgr,
                           n_ch.view.data(),
                           edges,
                           tmol::portable::plus_t<int64_t>());
  int n_cp_d = score::common::checked_dispatch_size(n_cp, "stream chunk pairs");
  auto cp_sz = Pack<int64_t, 1, D>::zeros({n_cp});
  launch_ig_fill_chunk_pair_sizes<KernelOps, D>(
      mgr, cs, nrm, nb_row, nb_blk, nb_ch_off, nb_bs_off, ch_adj, cp_sz.view);
  auto ch_off = Pack<int64_t, 1, D>::empty({n_cp});
  int64_t n_2b = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      cp_sz.view.data(),
      ch_off.view.data(),
      n_cp_d,
      tmol::portable::plus_t<int64_t>());
  launch_ig_sentinel_empty_chunks<KernelOps, D>(mgr, cp_sz.view, ch_off.view);
  return {std::move(ch_off), n_2b};
}

template <
    Device D,
    template <typename, size_t, Device> class Pack,
    typename Inputs,
    typename ParallelFor>
std::pair<Pack<float, 2, D>, Pack<int32_t, 3, D>> run_anneal_core(
    int64_t max_rotamers,
    int64_t chunk_size,
    int64_t n_trajectories,
    Inputs const& in,
    TensorRef const& seeds,
    int64_t cpu_threads,
    ParallelFor&& parallel_for) {
  using namespace pack::compiled;
  using I = int32_t;
  auto pose_n = in.template v<I, 1>(0, {-1});
  int64_t poses = pose_n.size(0);
  auto n_rot_p = in.template v<I, 1>(1, {poses});
  auto off_p = in.template v<I, 1>(2, {poses});
  auto n_rot_r = in.template v<I, 2>(3, {poses, -1});
  int64_t res = n_rot_r.size(1);
  auto oneb = in.template v<I, 2>(4, {poses, res});
  auto res_rot = in.template v<I, 1>(5, {-1});
  int64_t rots = res_rot.size(0);
  int64_t const pose_res = int64_t(
      score::common::checked_dispatch_product(poses, res, "anneal poses*res"));
  auto nb_row = in.template v<int64_t, 1>(6, {pose_res + 1});
  auto nb_blk = in.template v<I, 1>(7, {-1});
  auto nb_coff = in.template v<int64_t, 1>(8, {nb_blk.size(0)});
  auto coff = in.template v<int64_t, 1>(9, {-1});
  auto e1b = in.template v<float, 1>(10, {rots});
  auto e2b = in.template v<float, 1>(11, {-1});

  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    (void)rots;
    constexpr size_t phases = 3 * sizeof(uint64_t);
    size_t const bytes = seeds.size_bytes();
    bool const per_pose = poses > 1 && bytes == size_t(poses) * phases;
    check(
        seeds.data && (per_pose || bytes == phases)
            && reinterpret_cast<uintptr_t>(seeds.data) % alignof(uint64_t) == 0,
        "anneal CUDA requires three aligned phase seeds, shared or per pose");
    auto cuda_seeds = static_cast<uint64_t const*>(seeds.data);
    (void)cpu_threads;
    (void)parallel_for;
    AnnealerTrajectoryCounts counts{int(n_trajectories)};
    auto scores = Pack<float, 2, D>::empty({poses, counts.final});
    auto assign = Pack<int32_t, 3, D>::zeros({poses, counts.final, res});
    size_t ws_bytes = size_t(
        CudaAnnealerWorkspace(
            poses, res, max_rotamers, nb_blk.size(0), nullptr, -1, counts.high)
            .bytes);
    auto ws_buf = Pack<uint8_t, 1, D>::empty({int64_t(ws_bytes)});
    CudaAnnealerWorkspace ws(
        poses,
        res,
        max_rotamers,
        nb_blk.size(0),
        ws_buf.view.data(),
        ws_bytes,
        counts.high);
    CudaInteractionGraph<D, int, float> graph{
        pose_n,
        n_rot_p,
        off_p,
        n_rot_r,
        oneb,
        res_rot,
        int32_t(chunk_size),
        nb_row,
        nb_blk,
        nb_coff,
        ws.reverse_offsets,
        coff,
        e1b,
        e2b};
    auto run = [&](auto width) {
      run_cuda_annealer<decltype(width)::value>(
          detail::tu_cuda_stream(),
          graph,
          cuda_seeds,
          ws,
          scores.view,
          assign.view,
          per_pose);
    };
    if (chunk_size == 16)
      run(std::integral_constant<int, 16>{});
    else if (chunk_size == 32)
      run(std::integral_constant<int, 32>{});
    else
      run(std::integral_constant<int, 0>{});
    return {std::move(scores), std::move(assign)};
#else
    throw std::runtime_error(
        "CUDA run_anneal_core called without CUDA support");
#endif
  } else {
#ifndef __CUDACC__
    (void)max_rotamers;
    uint64_t cpu_seed;
    check(
        seeds.data && seeds.size_bytes() == sizeof(cpu_seed),
        "anneal CPU requires an 8-byte seed");
    std::memcpy(&cpu_seed, seeds.data, sizeof(cpu_seed));
    AnnealerTrajectoryCounts counts(int(n_trajectories), true);
    bool const cpu_funnel = cpu_threads >= FunnelSchedule::min_cpu_threads;
    int final_n = cpu_funnel ? counts.final : 1;
    auto scores = Pack<float, 2, D>::zeros({poses, final_n});
    auto assign = Pack<int32_t, 3, D>::zeros({poses, final_n, res});
    auto cur_assign =
        Pack<int32_t, 3, D>::zeros({cpu_funnel ? 0 : poses, 1, res});
    auto rot_scr = Pack<int32_t, 1, D>::zeros({cpu_funnel ? 0 : rots});
    CpuAnnealerContext c{};
    c.pose_n_res = pose_n;
    c.n_rotamers_for_pose = n_rot_p;
    c.rotamer_offset_for_pose = off_p;
    c.res_for_rot = res_rot;
    c.quench_order = rot_scr.view;
    c.neighbor_blocks = nb_blk;
    c.n_rotamers_for_res = n_rot_r;
    c.oneb_offsets = oneb;
    c.neighbor_row_offsets = nb_row;
    c.neighbor_chunk_offset_offsets = nb_coff;
    c.chunk_offsets = coff;
    c.energy1b = e1b;
    c.energy2b = e2b;
    c.scores = scores.view;
    c.current_rotamer_assignments = cur_assign.view;
    c.best_rotamer_assignments = assign.view;
    c.chunk_size = int(chunk_size);
    if (cpu_funnel) {
      size_t ws_bytes =
          size_t(CpuFunnelWorkspace(poses, res, counts.high).bytes);
      auto ws_buf = Pack<uint8_t, 1, D>::empty({int64_t(ws_bytes)});
      CpuFunnelWorkspace ws(
          poses, res, counts.high, ws_buf.view.data(), ws_bytes);
      run_cpu_funnel(c, ws, cpu_seed, parallel_for);
    } else {
      run_cpu_annealer(c, cpu_seed);
    }
    return {std::move(scores), std::move(assign)};
#else
    throw std::runtime_error("CPU run_anneal_core called from CUDA TU");
#endif
  }
}

}  // namespace tmol::kernels
