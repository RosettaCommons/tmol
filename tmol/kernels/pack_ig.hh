// Shared Pack-templated interaction-graph & annealer core for Torch and JAX.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <tmol/kernels/ops.hh>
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

template <Device D, typename Real, typename Value, typename Int>
void run_ig_accumulate(
    ContextManager& mgr,
    int chunk_size,
    TView<int32_t, 2, D> sparse_inds,
    TView<Real, 1, D> sparse_energies,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int64_t, 2, D> orig_block_to_molten,
    TView<Int, 2, D> rot_offset_for_block,
    TView<int64_t, 2, D> rotamer_for_nonmolten_block,
    TView<Int, 2, D> n_bc_rots_for_molten_block,
    TView<Int, 2, D> bc_rot_offset_for_molten_block,
    TView<int64_t, 1, D> neighbor_row_offsets,
    TView<int32_t, 1, D> neighbor_blocks,
    TView<int64_t, 1, D> neighbor_chunk_offset_offsets,
    TView<int64_t, 1, D> chunk_offsets,
    TView<Value, 1, D> bg,
    TView<Value, 1, D> e1b,
    TView<Value, 1, D> e2b) {
  int n = score::common::checked_dispatch_size(
      sparse_inds.size(1), "IG accumulate entries");
  if (n == 0) return;
  pack::compiled::InteractionGraphEntryCtxT<
      score::common::TViewBinder<D>::template View,
      Real,
      Int,
      Value>
      c{};
  c.sparse_inds = sparse_inds;
  c.sparse_energies = sparse_energies;
  c.block_ind_for_rot = block_ind_for_rot;
  c.orig_block_to_molten = orig_block_to_molten;
  c.rot_offset_for_block = rot_offset_for_block;
  c.rotamer_for_nonmolten_block = rotamer_for_nonmolten_block;
  c.n_bc_rots_for_molten_block = n_bc_rots_for_molten_block;
  c.bc_rot_offset_for_molten_block = bc_rot_offset_for_molten_block;
  c.neighbor_row_offsets = neighbor_row_offsets;
  c.neighbor_blocks = neighbor_blocks;
  c.neighbor_chunk_offset_offsets = neighbor_chunk_offset_offsets;
  c.chunk_offsets = chunk_offsets;
  c.bg_bg_energies = bg;
  c.energy1b = e1b;
  c.energy2b = e2b;
  c.chunk_size = chunk_size;
  c.max_n_molten_blocks = int(n_bc_rots_for_molten_block.size(1));
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(
      mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
        pack::compiled::ig_accumulate_entry<D, Real>(c, idx);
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

  auto old_to_new_rot = Pack<int64_t, 1, D>::zeros({rots});
  int64_t n_kept = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      keep_rotamer.data(),
      old_to_new_rot.view.data(),
      int(rots),
      tmol::portable::plus_t<int64_t>());
  auto inv_rot = Pack<int64_t, 1, D>::zeros({n_kept});
  launch_ig_invert_rotamers<KernelOps, D>(
      mgr, keep_rotamer, old_to_new_rot.view, inv_rot.view);

  auto block_to_molten = Pack<int64_t, 1, D>::zeros({cells});
  int64_t n_molten_64 = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      keep_block.view.data(),
      block_to_molten.view.data(),
      int(cells),
      tmol::portable::plus_t<int64_t>());
  int n_molten = score::common::checked_dispatch_size(
      n_molten_64, "retained molten blocks");
  auto inv_blk = Pack<int64_t, 1, D>::zeros({n_molten});
  launch_ig_invert_blocks<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, inv_blk.view);

  auto blk_pose_off = Pack<Int, 1, D>::zeros({poses});
  launch_ig_pose_block_offsets<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, blk_pose_off.view);
  auto blk_pose_cnt = Pack<Int, 1, D>::zeros({poses});
  launch_ig_pose_block_counts<KernelOps, D>(
      mgr, blk_pose_off.view, blk_pose_cnt.view, n_molten);

  int64_t max_m = int64_t(
      KernelOps<D>::reduce(
          mgr,
          blk_pose_cnt.view.data(),
          int(poses),
          tmol::portable::maximum_t<Int>()));

  auto rot_pose_off = Pack<Int, 1, D>::zeros({poses});
  auto rot_pose_cnt = Pack<Int, 1, D>::zeros({poses});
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
  auto blk_for_rot = Pack<Int, 1, D>::zeros({n_kept});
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

template <Device D, template <typename, size_t, Device> class Pack>
struct IgChunkGraph {
  Pack<int64_t, 1, D> nb_row_off;
  Pack<int32_t, 1, D> nb_blks;
  Pack<int64_t, 1, D> nb_ch_off;
  Pack<int64_t, 1, D> ch_off;
  int64_t n_2b = 0;
};

template <
    Device D,
    typename Int,
    template <typename, size_t, Device> class Pack>
IgChunkGraph<D, Pack> build_ig_chunk_graph(
    ContextManager& mgr,
    int chunk_size,
    int64_t poses,
    int64_t max_m,
    TView<int32_t, 2, D> sparse_inds,
    TView<int64_t, 1, D> keep_rot,
    TView<int64_t, 1, D> old_to_new_rot,
    TView<Int, 1, D> block_for_rot,
    TView<Int, 2, D> block_rot_counts,
    TView<Int, 2, D> block_rot_offsets) {
  using namespace pack::compiled;
  int n_entries = score::common::checked_dispatch_size(
      sparse_inds.size(1), "build_ig sparse entries");
  int64_t cells_m = score::common::checked_dispatch_product(
      poses, max_m, "build_ig molten cells");
  auto adj = Pack<int32_t, 3, D>::zeros({poses, max_m, (max_m + 31) / 32});
  auto adj_v = adj.view;
  LAUNCH_BOX_128;
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!keep_rot[r1] || !keep_rot[r2]) return;
        int mb1 = int(block_for_rot[old_to_new_rot[r1]]);
        int mb2 = int(block_for_rot[old_to_new_rot[r2]]);
        if (mb1 == mb2) return;
        KernelOps<D>::bitwise_or(
            adj_v[p][mb1][mb2 / 32], int32_t(uint32_t(1) << (mb2 % 32)));
        KernelOps<D>::bitwise_or(
            adj_v[p][mb2][mb1 / 32], int32_t(uint32_t(1) << (mb1 % 32)));
      });

  auto nb_cnt = Pack<int64_t, 1, D>::zeros({cells_m + 1});
  launch_ig_count_neighbors<KernelOps, D>(mgr, adj.view, nb_cnt.view);
  auto nb_row_off = Pack<int64_t, 1, D>::zeros({cells_m + 1});
  int n_edges = score::common::checked_dispatch_size(
      KernelOps<D>::template scan_and_return_total<
          tmol::portable::scan_type::exclusive>(
          mgr,
          nb_cnt.view.data(),
          nb_row_off.view.data(),
          int(cells_m + 1),
          tmol::portable::plus_t<int64_t>()),
      "build_ig edges");

  auto nb_blks = Pack<int32_t, 1, D>::zeros({n_edges});
  auto n_ch_pair = Pack<int64_t, 1, D>::zeros({n_edges});
  launch_ig_fill_neighbors<KernelOps, D>(
      mgr,
      chunk_size,
      block_rot_counts,
      adj.view,
      nb_row_off.view,
      nb_blks.view,
      n_ch_pair.view);

  auto nb_ch_off = Pack<int64_t, 1, D>::zeros({n_edges});
  int n_ch_tot = score::common::checked_dispatch_size(
      KernelOps<D>::template scan_and_return_total<
          tmol::portable::scan_type::exclusive>(
          mgr,
          n_ch_pair.view.data(),
          nb_ch_off.view.data(),
          n_edges,
          tmol::portable::plus_t<int64_t>()),
      "build_ig chunk pairs");

  auto ch_adj = Pack<int64_t, 1, D>::zeros({n_ch_tot});
  auto ch_adj_v = ch_adj.view;
  auto nb_row_v = nb_row_off.view;
  auto nb_blk_v = nb_blks.view;
  auto nb_ch_v = nb_ch_off.view;
  int mm = int(max_m);
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!keep_rot[r1] || !keep_rot[r2]) return;
        int br1 = int(old_to_new_rot[r1]), br2 = int(old_to_new_rot[r2]);
        int mb1 = int(block_for_rot[br1]), mb2 = int(block_for_rot[br2]);
        if (mb1 == mb2) return;
        int lr1 = br1 - int(block_rot_offsets[p][mb1]);
        int lr2 = br2 - int(block_rot_offsets[p][mb2]);
        int c1 = lr1 / chunk_size, c2 = lr2 / chunk_size;
        int nr1 = int(block_rot_counts[p][mb1]);
        int nr2 = int(block_rot_counts[p][mb2]);
        int nc1 = (nr1 - 1) / chunk_size + 1;
        int nc2 = (nr2 - 1) / chunk_size + 1;
        int cs1 = nr1 - c1 * chunk_size > chunk_size ? chunk_size
                                                     : nr1 - c1 * chunk_size;
        int cs2 = nr2 - c2 * chunk_size > chunk_size ? chunk_size
                                                     : nr2 - c2 * chunk_size;
        auto find_nb = [&](int b, int nb) {
          int64_t lo = nb_row_v[p * mm + b], hi = nb_row_v[p * mm + b + 1];
          while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (nb_blk_v[mid] < nb)
              lo = mid + 1;
            else
              hi = mid;
          }
          return lo;
        };
        int64_t np = int64_t(cs1) * cs2;
        KernelOps<D>::store_idempotent(
            ch_adj_v[nb_ch_v[find_nb(mb1, mb2)] + c1 * nc2 + c2], np);
        KernelOps<D>::store_idempotent(
            ch_adj_v[nb_ch_v[find_nb(mb2, mb1)] + c2 * nc1 + c1], np);
      });

  auto ch_off = Pack<int64_t, 1, D>::zeros({n_ch_tot});
  int64_t n_2b = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      ch_adj.view.data(),
      ch_off.view.data(),
      n_ch_tot,
      tmol::portable::plus_t<int64_t>());
  launch_ig_sentinel_empty_chunks<KernelOps, D>(mgr, ch_adj.view, ch_off.view);

  return {
      std::move(nb_row_off),
      std::move(nb_blks),
      std::move(nb_ch_off),
      std::move(ch_off),
      n_2b};
}

template <Device D, typename Real, typename AccReal, typename Int>
void accumulate_build_ig_entries(
    ContextManager& mgr,
    int chunk_size,
    int64_t max_m,
    TView<int32_t, 2, D> sparse_inds,
    TView<Real, 1, D> sparse_e,
    TView<int32_t, 1, D> blk_for_rot,
    TView<int64_t, 1, D> keep_rot,
    TView<int64_t, 1, D> o2n,
    TView<int64_t, 2, D> keep_blk,
    TView<Int, 1, D> block_for_rotamer,
    TView<int64_t, 2, D> fixed,
    TView<Int, 2, D> brc,
    TView<Int, 2, D> bro,
    TView<int64_t, 1, D> nb_row,
    TView<int32_t, 1, D> nb_blk,
    TView<int64_t, 1, D> nb_ch,
    TView<int64_t, 1, D> ch_off,
    TView<AccReal, 1, D> bg,
    TView<AccReal, 1, D> e1b,
    TView<AccReal, 1, D> e2b) {
  int n_entries = score::common::checked_dispatch_size(
      sparse_inds.size(1), "build_ig accumulate entries");
  if (n_entries == 0) return;
  int mm = int(max_m);
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        int b1 = blk_for_rot[r1], b2 = blk_for_rot[r2];
        bool kb1 = keep_blk[p][b1] != 0, kb2 = keep_blk[p][b2] != 0;
        AccReal val = AccReal(sparse_e[idx]);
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
        int mb1 = int(block_for_rotamer[br1]);
        int mb2 = int(block_for_rotamer[br2]);
        int lr1 = br1 - int(bro[p][mb1]), lr2 = br2 - int(bro[p][mb2]);
        int c1 = lr1 / chunk_size, c2 = lr2 / chunk_size;
        int nr1 = int(brc[p][mb1]), nr2 = int(brc[p][mb2]);
        int nc1 = (nr1 - 1) / chunk_size + 1;
        int nc2 = (nr2 - 1) / chunk_size + 1;
        int cs1 = nr1 - c1 * chunk_size > chunk_size ? chunk_size
                                                     : nr1 - c1 * chunk_size;
        int cs2 = nr2 - c2 * chunk_size > chunk_size ? chunk_size
                                                     : nr2 - c2 * chunk_size;
        auto find_nb = [&](int b, int nb) {
          int64_t lo = nb_row[p * mm + b], hi = nb_row[p * mm + b + 1];
          while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (nb_blk[mid] < nb)
              lo = mid + 1;
            else
              hi = mid;
          }
          return lo;
        };
        int64_t o_ij = ch_off[nb_ch[find_nb(mb1, mb2)] + c1 * nc2 + c2];
        int64_t o_ji = ch_off[nb_ch[find_nb(mb2, mb1)] + c2 * nc1 + c1];
        score::common::accumulate<D, AccReal>::add(
            e2b[o_ij + (lr1 - c1 * chunk_size) * cs2 + (lr2 - c2 * chunk_size)],
            val);
        score::common::accumulate<D, AccReal>::add(
            e2b[o_ji + (lr2 - c2 * chunk_size) * cs1 + (lr1 - c1 * chunk_size)],
            val);
      });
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
  int rows = score::common::checked_dispatch_product(
      nrm.size(0), nrm.size(1), "streaming interaction-graph block dispatch");
  auto nb_cnt = Pack<int64_t, 1, D>::zeros({int64_t(rows) + 1});
  launch_ig_count_neighbors<KernelOps, D>(mgr, adj, nb_cnt.view);
  auto nb_row = Pack<int64_t, 1, D>::zeros({int64_t(rows) + 1});
  int edges = score::common::checked_dispatch_size(
      KernelOps<D>::template scan_and_return_total<
          tmol::portable::scan_type::exclusive>(
          mgr,
          nb_cnt.view.data(),
          nb_row.view.data(),
          rows + 1,
          tmol::portable::plus_t<int64_t>()),
      "streaming interaction-graph edge dispatch");
  auto nb_blk = Pack<int32_t, 1, D>::zeros({edges});
  auto n_ch = Pack<int64_t, 1, D>::zeros({edges});
  launch_ig_fill_neighbors<KernelOps, D>(
      mgr, cs, nrm, adj, nb_row.view, nb_blk.view, n_ch.view);
  auto nb_ch_off = Pack<int64_t, 1, D>::zeros({edges});
  KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      n_ch.view.data(),
      nb_ch_off.view.data(),
      edges,
      tmol::portable::plus_t<int64_t>());
  auto n_cw = Pack<int64_t, 1, D>::zeros({edges});
  launch_ig_count_chunk_words<KernelOps, D>(mgr, n_ch.view, n_cw.view);
  auto nb_bs_off = Pack<int64_t, 1, D>::zeros({edges});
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
  auto n_ch = Pack<int64_t, 1, D>::zeros({edges});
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
  auto ch_off = Pack<int64_t, 1, D>::zeros({n_cp});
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
    typename ParallelFor>
std::pair<Pack<float, 2, D>, Pack<int32_t, 3, D>> run_anneal_core(
    int64_t max_rotamers,
    int64_t chunk_size,
    int64_t n_trajectories,
    TView<int32_t, 1, D> pose_n,
    TView<int32_t, 1, D> n_rot_p,
    TView<int32_t, 1, D> off_p,
    TView<int32_t, 2, D> n_rot_r,
    TView<int32_t, 2, D> oneb,
    TView<int32_t, 1, D> res_rot,
    TView<int64_t, 1, D> nb_row,
    TView<int32_t, 1, D> nb_blk,
    TView<int64_t, 1, D> nb_coff,
    TView<int64_t, 1, D> coff,
    TView<float, 1, D> e1b,
    TView<float, 1, D> e2b,
    const uint64_t* cuda_seeds,
    bool independent_pose_seeds,
    uint64_t cpu_seed,
    bool cpu_funnel,
    ParallelFor&& parallel_for) {
  using namespace pack::compiled;
  int64_t poses = pose_n.size(0);
  int64_t res = n_rot_r.size(1);
  int64_t rots = res_rot.size(0);
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    (void)rots;
    (void)cpu_seed;
    (void)cpu_funnel;
    (void)parallel_for;
    AnnealerTrajectoryCounts counts{int(n_trajectories)};
    auto scores = Pack<float, 2, D>::zeros({poses, counts.final});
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
        int(max_rotamers),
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
    detail::KernelMgpuContext ctx(detail::tu_cuda_stream());
    if (chunk_size == 16)
      run_cuda_annealer<16>(
          ctx,
          graph,
          cuda_seeds,
          ws,
          scores.view,
          assign.view,
          independent_pose_seeds);
    else if (chunk_size == 32)
      run_cuda_annealer<32>(
          ctx,
          graph,
          cuda_seeds,
          ws,
          scores.view,
          assign.view,
          independent_pose_seeds);
    else
      run_cuda_annealer<0>(
          ctx,
          graph,
          cuda_seeds,
          ws,
          scores.view,
          assign.view,
          independent_pose_seeds);
    return {std::move(scores), std::move(assign)};
#else
    throw std::runtime_error(
        "CUDA run_anneal_core called without CUDA support");
#endif
  } else {
#ifndef __CUDACC__
    (void)max_rotamers;
    (void)cuda_seeds;
    AnnealerTrajectoryCounts counts(int(n_trajectories), true);
    int final_n = cpu_funnel ? counts.final : 1;
    auto scores = Pack<float, 2, D>::zeros({poses, final_n});
    auto assign = Pack<int32_t, 3, D>::zeros({poses, final_n, res});
    auto cur_assign =
        Pack<int32_t, 3, D>::zeros({cpu_funnel ? 0 : poses, 1, res});
    auto rot_scr = Pack<int32_t, 1, D>::zeros({cpu_funnel ? 0 : rots});
    CpuAnnealerContext<score::common::TViewBinder<D>::template View> c{};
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
