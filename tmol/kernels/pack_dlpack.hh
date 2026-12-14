// Zero-compile DLPack eager packing runners (CPU & CUDA, framework-free).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/pack/compiled/interaction_graph_bounds.hh>
#include <tmol/pack/compiled/interaction_graph_retention.hh>
#include <tmol/pack/compiled/interaction_graph_topology.hh>
#include <tmol/pack/compiled/streaming_interaction_graph_kernels.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_rotamer_kernels.hh>
#include <tmol/score/common/connected_rotamer_dispatch.hh>
#include <tmol/score/common/rotamer_dispatch.hh>
#include <tmol/score/constraint/potentials/constraint_topology.hh>

#ifdef __CUDACC__
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

namespace tmol::kernels {

namespace detail {
inline void sync_dlpack_cuda() {
#ifdef __CUDACC__
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  err = cudaStreamSynchronize(nullptr);
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#endif
}

template <Device D, typename Real, typename Value>
void run_ig_accumulate(
    ContextManager& mgr,
    int chunk_size,
    TView<int32_t, 2, D> sparse_inds,
    TView<Real, 1, D> sparse_energies,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int64_t, 2, D> orig_block_to_molten,
    TView<int32_t, 2, D> rot_offset_for_block,
    TView<int64_t, 2, D> rotamer_for_nonmolten_block,
    TView<int32_t, 2, D> n_bc_rots_for_molten_block,
    TView<int32_t, 2, D> bc_rot_offset_for_molten_block,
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
      int32_t,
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

template <Device D>
struct RetainedResult {
  OwnedPack<int32_t, 1, D> block_pose_counts;
  OwnedPack<int32_t, 1, D> rotamer_pose_counts;
  OwnedPack<int32_t, 1, D> rotamer_pose_offsets;
  OwnedPack<int32_t, 2, D> block_rotamer_counts;
  OwnedPack<int32_t, 2, D> block_rotamer_offsets;
  OwnedPack<int32_t, 1, D> block_for_rotamer;
  OwnedPack<int64_t, 2, D> fixed;
  OwnedPack<int64_t, 1, D> inverse_rotamers;
  OwnedPack<int64_t, 1, D> old_to_new_rot;
  OwnedPack<int64_t, 2, D> keep_block;
  OwnedPack<int64_t, 1, D> block_to_molten;
  OwnedPack<int32_t, 1, D> molten_block_offset_for_pose;
  int64_t max_molten_blocks = 0;
  int64_t n_kept_rotamers = 0;
};

template <Device D>
RetainedResult<D> compute_retained_topology(
    ContextManager& mgr,
    TView<int32_t, 2, D> n_rots_for_block,
    TView<int32_t, 2, D> rot_offset_for_block,
    TView<int32_t, 1, D> rot_offset_for_pose,
    TView<int32_t, 1, D> pose_for_rot,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int64_t, 1, D> keep_rotamer) {
  using namespace pack::compiled;
  int64_t poses = n_rots_for_block.size(0);
  int64_t blocks = n_rots_for_block.size(1);
  int64_t rots = pose_for_rot.size(0);
  int64_t cells = score::common::checked_dispatch_product(
      poses, blocks, "retained block cells");

  auto keep_block = OwnedPack<int64_t, 2, D>::zeros({poses, blocks});
  auto fixed = OwnedPack<int64_t, 2, D>::full({poses, blocks}, int64_t(-1));
  launch_ig_keep_blocks<KernelOps, D>(
      mgr,
      n_rots_for_block,
      rot_offset_for_block,
      keep_rotamer,
      keep_block.view,
      fixed.view);

  auto old_to_new_rot = OwnedPack<int64_t, 1, D>::zeros({rots});
  int64_t n_kept = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      keep_rotamer.data(),
      old_to_new_rot.view.data(),
      int(rots),
      tmol::portable::plus_t<int64_t>());
  auto inv_rot = OwnedPack<int64_t, 1, D>::zeros({n_kept});
  launch_ig_invert_rotamers<KernelOps, D>(
      mgr, keep_rotamer, old_to_new_rot.view, inv_rot.view);

  auto block_to_molten = OwnedPack<int64_t, 1, D>::zeros({cells});
  int64_t n_molten_64 = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      keep_block.view.data(),
      block_to_molten.view.data(),
      int(cells),
      tmol::portable::plus_t<int64_t>());
  int n_molten = score::common::checked_dispatch_size(
      n_molten_64, "retained molten blocks");
  auto inv_blk = OwnedPack<int64_t, 1, D>::zeros({n_molten});
  launch_ig_invert_blocks<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, inv_blk.view);

  auto blk_pose_off = OwnedPack<int32_t, 1, D>::zeros({poses});
  launch_ig_pose_block_offsets<KernelOps, D>(
      mgr, keep_block.view, block_to_molten.view, blk_pose_off.view);
  auto blk_pose_cnt = OwnedPack<int32_t, 1, D>::zeros({poses});
  launch_ig_pose_block_counts<KernelOps, D>(
      mgr, blk_pose_off.view, blk_pose_cnt.view, n_molten);

  int32_t max_m = KernelOps<D>::reduce(
      mgr,
      blk_pose_cnt.view.data(),
      int(poses),
      tmol::portable::maximum_t<int32_t>());

  auto rot_pose_off = OwnedPack<int32_t, 1, D>::zeros({poses});
  auto rot_pose_cnt = OwnedPack<int32_t, 1, D>::zeros({poses});
  launch_ig_pose_rotamer_offsets<KernelOps, D>(
      mgr,
      rot_offset_for_pose,
      old_to_new_rot.view,
      rot_pose_off.view,
      int(n_kept));
  launch_ig_pose_rotamer_counts<KernelOps, D>(
      mgr, rot_pose_off.view, rot_pose_cnt.view, int(n_kept));

  auto blk_rot_off = OwnedPack<int32_t, 2, D>::zeros({poses, int64_t(max_m)});
  auto blk_rot_cnt = OwnedPack<int32_t, 2, D>::zeros({poses, int64_t(max_m)});
  auto blk_for_rot = OwnedPack<int32_t, 1, D>::zeros({n_kept});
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
      std::move(block_to_molten),
      std::move(blk_pose_off),
      int64_t(max_m),
      n_kept};
}

}  // namespace detail

template <Device D, typename Real>
void execute_dlpack_build_ig_typed(
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int64_t bump_check,
    int64_t chunk_size,
    bool i64_as_u8) {
  using namespace pack::compiled;
  using I = int32_t;
  Views<D> in{in_span};
  auto n_rots_pose = in.template v<I, 1>(0, {-1});
  int64_t poses = n_rots_pose.size(0);
  auto rot_off_pose = in.template v<I, 1>(1, {poses});
  auto n_rots_blk = in.template v<I, 2>(2, {poses, -1});
  int64_t blocks = n_rots_blk.size(1);
  auto rot_off_blk = in.template v<I, 2>(3, {poses, blocks});
  auto pose_for_rot = in.template v<I, 1>(4, {-1});
  int64_t rots = pose_for_rot.size(0);
  auto blk_for_rot = in.template v<I, 1>(5, {rots});
  auto sparse_inds = in.template v<I, 2>(6, {3, -1});
  int64_t n_entries = sparse_inds.size(1);
  auto sparse_e = in.template v<Real, 1>(7, {n_entries});
  int n_entries_d = score::common::checked_dispatch_size(
      n_entries, "build_ig sparse entries");

  ContextManager mgr;
  bool const static_ret = (!bump_check && in_span.size() == 15);
  OwnedPack<int64_t, 1, D> keep_rot;
  OwnedPack<int64_t, 2, D> orig_to_m;
  detail::RetainedResult<D> ret{};
  TView<I, 2, D> brc_v, bro_v;
  TView<I, 1, D> mb_rot_v;
  TView<int64_t, 2, D> fix_v, o2m_v;
  TView<int64_t, 1, D> o2n_v, kr_v;
  int64_t max_m = 0, n_kept = 0;

  if (static_ret) {
    brc_v = in.template v<I, 2>(8, {poses, -1});
    max_m = brc_v.size(1);
    bro_v = in.template v<I, 2>(9, {poses, max_m});
    mb_rot_v = in.template v<I, 1>(10, {-1});
    n_kept = mb_rot_v.size(0);
    fix_v = in.template i64_v<2>(11, {poses, blocks});
    o2n_v = in.template i64_v<1>(12, {rots});
    kr_v = in.template i64_v<1>(13, {rots});
    o2m_v = in.template i64_v<2>(14, {poses, blocks});
  } else {
    if (n_entries_d > 0) {
      auto flags = OwnedPack<int32_t, 1, D>::zeros({1});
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
        throw std::invalid_argument(
            "sparse entries cannot join different poses");
      if (f & 4)
        throw std::invalid_argument(
            "sparse entries cannot join distinct alternatives of one block");
    }
    keep_rot = OwnedPack<int64_t, 1, D>::full(
        {rots}, bump_check ? int64_t(0) : int64_t(1));
    if (bump_check) {
      auto canon_inds = OwnedPack<I, 2, D>::empty({3, n_entries});
      auto ci_v = canon_inds.view;
      LAUNCH_BOX_128;
      KernelOps<D>::template forall_independent<launch_t>(
          mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
            int p = sparse_inds[0][idx];
            int r1 = sparse_inds[1][idx], r2 = sparse_inds[2][idx];
            bool swap = blk_for_rot[r1] > blk_for_rot[r2];
            ci_v[0][idx] = p;
            ci_v[1][idx] = swap ? r2 : r1;
            ci_v[2][idx] = swap ? r1 : r2;
          });
      auto bounds = prepare_ig_bump_bounds<KernelOps, D, Real, I, OwnedPack>(
          mgr,
          int(chunk_size),
          n_rots_blk,
          rot_off_blk,
          pose_for_rot,
          blk_for_rot,
          canon_inds.view,
          sparse_e,
          int64_t(0));
      launch_ig_keep_rotamers<KernelOps, D>(
          mgr,
          pose_for_rot,
          blk_for_rot,
          std::get<0>(bounds).view,
          std::get<1>(bounds).view,
          keep_rot.view);
    }

    ret = detail::compute_retained_topology<D>(
        mgr,
        n_rots_blk,
        rot_off_blk,
        rot_off_pose,
        pose_for_rot,
        blk_for_rot,
        keep_rot.view);
    max_m = ret.max_molten_blocks;
    n_kept = ret.n_kept_rotamers;
    brc_v = ret.block_rotamer_counts.view;
    bro_v = ret.block_rotamer_offsets.view;
    mb_rot_v = ret.block_for_rotamer.view;
    fix_v = ret.fixed.view;
    o2n_v = ret.old_to_new_rot.view;
    kr_v = keep_rot.view;
    orig_to_m = OwnedPack<int64_t, 2, D>::full({poses, blocks}, int64_t(-1));
    o2m_v = orig_to_m.view;
    auto kb_v = ret.keep_block.view;
    auto b2m_v = ret.block_to_molten.view;
    auto mbo_v = ret.molten_block_offset_for_pose.view;
    int blk_i = int(blocks);
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, int(poses * blocks), [=] TMOL_DEVICE_FUNC(int idx) {
          int p = idx / blk_i, b = idx % blk_i;
          if (kb_v[p][b] != 0) o2m_v[p][b] = b2m_v[idx] - mbo_v[p];
        });
  }

  int64_t cells_m = score::common::checked_dispatch_product(
      poses, max_m, "build_ig molten cells");
  int64_t adj_words = (max_m + 31) / 32;
  auto adj = OwnedPack<int32_t, 3, D>::zeros({poses, max_m, adj_words});

  // Note adjacent block pairs.
  auto adj_v = adj.view;
  LAUNCH_BOX_128;
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!kr_v[r1] || !kr_v[r2]) return;
        int mb1 = mb_rot_v[o2n_v[r1]], mb2 = mb_rot_v[o2n_v[r2]];
        if (mb1 == mb2) return;
        KernelOps<D>::bitwise_or(
            adj_v[p][mb1][mb2 / 32], int32_t(uint32_t(1) << (mb2 % 32)));
        KernelOps<D>::bitwise_or(
            adj_v[p][mb2][mb1 / 32], int32_t(uint32_t(1) << (mb1 % 32)));
      });

  auto nb_cnt = OwnedPack<int64_t, 1, D>::zeros({cells_m + 1});
  launch_ig_count_neighbors<KernelOps, D>(mgr, adj.view, nb_cnt.view);
  auto nb_row_off = OwnedPack<int64_t, 1, D>::zeros({cells_m + 1});
  int64_t n_edges_64 = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      nb_cnt.view.data(),
      nb_row_off.view.data(),
      int(cells_m + 1),
      tmol::portable::plus_t<int64_t>());
  int n_edges =
      score::common::checked_dispatch_size(n_edges_64, "build_ig edges");

  auto nb_blks = OwnedPack<int32_t, 1, D>::zeros({n_edges});
  auto n_ch_pair = OwnedPack<int64_t, 1, D>::zeros({n_edges});
  launch_ig_fill_neighbors<KernelOps, D>(
      mgr,
      int(chunk_size),
      brc_v,
      adj.view,
      nb_row_off.view,
      nb_blks.view,
      n_ch_pair.view);

  auto nb_ch_off = OwnedPack<int64_t, 1, D>::zeros({n_edges});
  int64_t n_ch_tot_64 = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      n_ch_pair.view.data(),
      nb_ch_off.view.data(),
      n_edges,
      tmol::portable::plus_t<int64_t>());
  int n_ch_tot =
      score::common::checked_dispatch_size(n_ch_tot_64, "build_ig chunk pairs");

  auto ch_adj = OwnedPack<int64_t, 1, D>::zeros({n_ch_tot});
  auto ch_adj_v = ch_adj.view;
  auto nb_row_v = nb_row_off.view;
  auto nb_blk_v = nb_blks.view;
  auto nb_ch_v = nb_ch_off.view;
  int cs = int(chunk_size);
  int mm = int(max_m);
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!kr_v[r1] || !kr_v[r2]) return;
        int br1 = int(o2n_v[r1]), br2 = int(o2n_v[r2]);
        int mb1 = mb_rot_v[br1], mb2 = mb_rot_v[br2];
        if (mb1 == mb2) return;
        int lr1 = br1 - bro_v[p][mb1], lr2 = br2 - bro_v[p][mb2];
        int c1 = lr1 / cs, c2 = lr2 / cs;
        int nr1 = brc_v[p][mb1], nr2 = brc_v[p][mb2];
        int nc1 = (nr1 - 1) / cs + 1, nc2 = (nr2 - 1) / cs + 1;
        int cs1 = nr1 - c1 * cs > cs ? cs : nr1 - c1 * cs;
        int cs2 = nr2 - c2 * cs > cs ? cs : nr2 - c2 * cs;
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

  auto ch_off = OwnedPack<int64_t, 1, D>::zeros({n_ch_tot});
  int64_t n_2b = KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr,
      ch_adj.view.data(),
      ch_off.view.data(),
      n_ch_tot,
      tmol::portable::plus_t<int64_t>());
  launch_ig_sentinel_empty_chunks<KernelOps, D>(mgr, ch_adj.view, ch_off.view);

  // Accumulate energies (using FP64 wide buffer on CUDA float32).
  auto bg = OwnedPack<Real, 1, D>::zeros({poses});
  auto e1b = OwnedPack<Real, 1, D>::zeros({n_kept});
  auto e2b = OwnedPack<Real, 1, D>::zeros({n_2b});
  constexpr bool use_wide = (D == Device::CUDA && std::is_same_v<Real, float>);
  if constexpr (use_wide) {
    auto w_bg = OwnedPack<double, 1, D>::zeros({poses});
    auto w_1b = OwnedPack<double, 1, D>::zeros({n_kept});
    auto w_2b = OwnedPack<double, 1, D>::zeros({n_2b});
    // Map entries via keep_rotamer / old_to_new_rotamer_index!
    auto wb = w_bg.view, w1 = w_1b.view, w2 = w_2b.view;
    auto co_v = ch_off.view;
    KernelOps<D>::template forall<launch_t>(
        mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
          int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
              r2 = sparse_inds[2][idx];
          int b1 = blk_for_rot[r1], b2 = blk_for_rot[r2];
          int64_t mb1 = o2m_v[p][b1], mb2 = o2m_v[p][b2];
          double val = double(sparse_e[idx]);
          if (mb1 < 0 && mb2 < 0) {
            if (r1 == fix_v[p][b1] && r2 == fix_v[p][b2])
              score::common::accumulate<D, double>::add(wb[p], val);
            return;
          }
          if (mb1 >= 0 && mb2 < 0) {
            if (kr_v[r1] && r2 == fix_v[p][b2])
              score::common::accumulate<D, double>::add(w1[o2n_v[r1]], val);
            return;
          }
          if (mb1 < 0 && mb2 >= 0) {
            if (kr_v[r2] && r1 == fix_v[p][b1])
              score::common::accumulate<D, double>::add(w1[o2n_v[r2]], val);
            return;
          }
          if (!kr_v[r1] || !kr_v[r2]) return;
          int br1 = int(o2n_v[r1]), br2 = int(o2n_v[r2]);
          if (b1 == b2) {
            score::common::accumulate<D, double>::add(w1[br1], val);
            return;
          }
          int lr1 = br1 - bro_v[p][mb1], lr2 = br2 - bro_v[p][mb2];
          int c1 = lr1 / cs, c2 = lr2 / cs;
          int nr1 = brc_v[p][mb1], nr2 = brc_v[p][mb2];
          int nc1 = (nr1 - 1) / cs + 1, nc2 = (nr2 - 1) / cs + 1;
          int cs1 = nr1 - c1 * cs > cs ? cs : nr1 - c1 * cs;
          int cs2 = nr2 - c2 * cs > cs ? cs : nr2 - c2 * cs;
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
          int64_t off_ij =
              co_v[nb_ch_v[find_nb(int(mb1), int(mb2))] + c1 * nc2 + c2];
          int64_t off_ji =
              co_v[nb_ch_v[find_nb(int(mb2), int(mb1))] + c2 * nc1 + c1];
          score::common::accumulate<D, double>::add(
              w2[off_ij + (lr1 % cs) * cs2 + (lr2 % cs)], val);
          score::common::accumulate<D, double>::add(
              w2[off_ji + (lr2 % cs) * cs1 + (lr1 % cs)], val);
        });
    float* db = bg.view.data();
    float* d1 = e1b.view.data();
    float* d2 = e2b.view.data();
    const double* sb = wb.data();
    const double* s1 = w1.data();
    const double* s2 = w2.data();
    int n_tot_d = score::common::checked_dispatch_size(
        poses + n_kept + n_2b, "build_ig wide cast");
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
    auto bg_v = bg.view, e1_v = e1b.view, e2_v = e2b.view;
    auto co_v = ch_off.view;
    KernelOps<D>::template forall<launch_t>(
        mgr, n_entries_d, [=] TMOL_DEVICE_FUNC(int idx) {
          int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
              r2 = sparse_inds[2][idx];
          int b1 = blk_for_rot[r1], b2 = blk_for_rot[r2];
          int64_t mb1 = o2m_v[p][b1], mb2 = o2m_v[p][b2];
          Real val = sparse_e[idx];
          if (mb1 < 0 && mb2 < 0) {
            if (r1 == fix_v[p][b1] && r2 == fix_v[p][b2])
              score::common::accumulate<D, Real>::add(bg_v[p], val);
            return;
          }
          if (mb1 >= 0 && mb2 < 0) {
            if (kr_v[r1] && r2 == fix_v[p][b2])
              score::common::accumulate<D, Real>::add(e1_v[o2n_v[r1]], val);
            return;
          }
          if (mb1 < 0 && mb2 >= 0) {
            if (kr_v[r2] && r1 == fix_v[p][b1])
              score::common::accumulate<D, Real>::add(e1_v[o2n_v[r2]], val);
            return;
          }
          if (!kr_v[r1] || !kr_v[r2]) return;
          int br1 = int(o2n_v[r1]), br2 = int(o2n_v[r2]);
          if (b1 == b2) {
            score::common::accumulate<D, Real>::add(e1_v[br1], val);
            return;
          }
          int lr1 = br1 - bro_v[p][mb1], lr2 = br2 - bro_v[p][mb2];
          int c1 = lr1 / cs, c2 = lr2 / cs;
          int nr1 = brc_v[p][mb1], nr2 = brc_v[p][mb2];
          int nc1 = (nr1 - 1) / cs + 1, nc2 = (nr2 - 1) / cs + 1;
          int cs1 = nr1 - c1 * cs > cs ? cs : nr1 - c1 * cs;
          int cs2 = nr2 - c2 * cs > cs ? cs : nr2 - c2 * cs;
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
          int64_t off_ij =
              co_v[nb_ch_v[find_nb(int(mb1), int(mb2))] + c1 * nc2 + c2];
          int64_t off_ji =
              co_v[nb_ch_v[find_nb(int(mb2), int(mb1))] + c2 * nc1 + c1];
          score::common::accumulate<D, Real>::add(
              e2_v[off_ij + (lr1 % cs) * cs2 + (lr2 % cs)], val);
          score::common::accumulate<D, Real>::add(
              e2_v[off_ji + (lr2 % cs) * cs1 + (lr1 % cs)], val);
        });
  }

  detail::sync_dlpack_cuda();
  size_t out_base = 0;
  if (!static_ret) {
    out_ptrs[0] = std::move(ret.block_pose_counts).release_dlpack(i64_as_u8);
    out_ptrs[1] = std::move(ret.rotamer_pose_counts).release_dlpack(i64_as_u8);
    out_ptrs[2] = std::move(ret.rotamer_pose_offsets).release_dlpack(i64_as_u8);
    out_ptrs[3] = std::move(ret.block_rotamer_counts).release_dlpack(i64_as_u8);
    out_ptrs[4] =
        std::move(ret.block_rotamer_offsets).release_dlpack(i64_as_u8);
    out_ptrs[5] = std::move(ret.block_for_rotamer).release_dlpack(i64_as_u8);
    out_ptrs[6] = std::move(ret.fixed).release_dlpack(i64_as_u8);
    out_ptrs[7] = std::move(ret.inverse_rotamers).release_dlpack(i64_as_u8);
    out_base = 8;
  }
  out_ptrs[out_base + 0] = std::move(bg).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 1] = std::move(e1b).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 2] = std::move(nb_row_off).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 3] = std::move(nb_blks).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 4] = std::move(nb_ch_off).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 5] = std::move(ch_off).release_dlpack(i64_as_u8);
  out_ptrs[out_base + 6] = std::move(e2b).release_dlpack(i64_as_u8);
}

template <Device D>
void execute_dlpack_build_ig(
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int64_t bump_check,
    int64_t chunk_size,
    bool i64_as_u8) {
  check(
      (in_span.size() == 8 || (!bump_check && in_span.size() == 15))
          && chunk_size >= 1 && chunk_size <= INT32_MAX,
      "build_ig expects 8 (or 15 static-retained) inputs and positive "
      "chunk_size");
  dispatch_real(in_span[7].dtype, [&](auto real_tag) {
    execute_dlpack_build_ig_typed<D, decltype(real_tag)>(
        in_span, out_ptrs, bump_check, chunk_size, i64_as_u8);
  });
}

template <Device D>
void execute_dlpack_stream_ig(
    int64_t op,
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    bool i64_as_u8) {
  using namespace pack::compiled;
  using I = int32_t;
  Views<D> in{in_span};
  ContextManager mgr;
  if (op == 0) {
    // retained_topology: 5 inputs -> 8 outputs
    check(in_span.size() == 5, "stream_ig op=0 expects 5 inputs");
    auto nr_blk = in.template v<I, 2>(0, {-1, -1});
    int64_t p = nr_blk.size(0), b = nr_blk.size(1);
    auto ro_blk = in.template v<I, 2>(1, {p, b});
    auto ro_pose = in.template v<I, 1>(2, {p});
    auto p_rot = in.template v<I, 1>(3, {-1});
    auto b_rot = in.template v<I, 1>(4, {p_rot.size(0)});
    auto keep = OwnedPack<int64_t, 1, D>::full({p_rot.size(0)}, int64_t(1));
    auto ret = detail::compute_retained_topology<D>(
        mgr, nr_blk, ro_blk, ro_pose, p_rot, b_rot, keep.view);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(ret.block_pose_counts).release_dlpack(i64_as_u8);
    out_ptrs[1] = std::move(ret.rotamer_pose_counts).release_dlpack(i64_as_u8);
    out_ptrs[2] = std::move(ret.rotamer_pose_offsets).release_dlpack(i64_as_u8);
    out_ptrs[3] = std::move(ret.block_rotamer_counts).release_dlpack(i64_as_u8);
    out_ptrs[4] =
        std::move(ret.block_rotamer_offsets).release_dlpack(i64_as_u8);
    out_ptrs[5] = std::move(ret.block_for_rotamer).release_dlpack(i64_as_u8);
    out_ptrs[6] = std::move(ret.fixed).release_dlpack(i64_as_u8);
    out_ptrs[7] = std::move(ret.inverse_rotamers).release_dlpack(i64_as_u8);
  } else if (op == 1) {
    // init: (n_rots_for_block, n_bc_rots_for_molten_block) -> (adj,
    // orig_to_molten)
    check(in_span.size() == 2, "stream_ig op=1 expects 2 inputs");
    auto nr_blk = in.template v<I, 2>(0, {-1, -1});
    int64_t p = nr_blk.size(0), b = nr_blk.size(1);
    auto nr_m = in.template v<I, 2>(1, {p, -1});
    int64_t m = nr_m.size(1);
    auto adj = OwnedPack<I, 3, D>::zeros({p, m, (m + 31) / 32});
    auto o2m = OwnedPack<int64_t, 2, D>::full({p, b}, int64_t(-1));
    launch_ig_initialize_pose<KernelOps, D>(mgr, nr_blk, o2m.view);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(adj).release_dlpack(i64_as_u8);
    out_ptrs[1] = std::move(o2m).release_dlpack(i64_as_u8);
  } else if (op == 2) {
    // note (in-place): (blk_for_rot, orig_to_molten, adj, sparse_inds)
    check(in_span.size() == 4, "stream_ig op=2 expects 4 inputs");
    InteractionGraphEntryCtxT<
        score::common::TViewBinder<D>::template View,
        float,
        I,
        float>
        c{};
    c.block_ind_for_rot = in.template v<I, 1>(0, {-1});
    c.orig_block_to_molten = in.template i64_v<2>(1, {-1, -1});
    c.block_adjacency = in.template v<I, 3>(2, {-1, -1, -1});
    c.sparse_inds = in.template v<I, 2>(3, {3, -1});
    c.max_n_molten_blocks = int(c.block_adjacency.size(1));
    int n = score::common::checked_dispatch_size(c.sparse_inds.size(1), "note");
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int i) {
          ig_note_block_pair<KernelOps, D>(c, i);
        });
    detail::sync_dlpack_cuda();
  } else if (op == 3) {
    // finalize: (n_bc_rots_m, adj), chunk_size -> 5 outputs
    check(
        in_span.size() == 2 && iattrs != nullptr && iattrs[0] >= 1
            && iattrs[0] <= INT32_MAX,
        "stream_ig op=3 expects 2 inputs and positive chunk_size");
    int cs = int(iattrs[0]);
    auto nr_m = in.template v<I, 2>(0, {-1, -1});
    int64_t p = nr_m.size(0), m = nr_m.size(1);
    auto adj = in.template v<I, 3>(1, {p, m, (m + 31) / 32});
    int64_t rows = score::common::checked_dispatch_product(p, m, "stream rows");
    auto nb_cnt = OwnedPack<int64_t, 1, D>::zeros({rows + 1});
    launch_ig_count_neighbors<KernelOps, D>(mgr, adj, nb_cnt.view);
    auto nb_row = OwnedPack<int64_t, 1, D>::zeros({rows + 1});
    int64_t n_edges_64 = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        nb_cnt.view.data(),
        nb_row.view.data(),
        int(rows + 1),
        tmol::portable::plus_t<int64_t>());
    int n_edges = score::common::checked_dispatch_size(n_edges_64, "edges");
    auto nb_blk = OwnedPack<I, 1, D>::zeros({n_edges});
    auto n_ch = OwnedPack<int64_t, 1, D>::zeros({n_edges});
    launch_ig_fill_neighbors<KernelOps, D>(
        mgr, cs, nr_m, adj, nb_row.view, nb_blk.view, n_ch.view);
    auto nb_ch_off = OwnedPack<int64_t, 1, D>::zeros({n_edges});
    KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        n_ch.view.data(),
        nb_ch_off.view.data(),
        n_edges,
        tmol::portable::plus_t<int64_t>());
    auto n_cw = OwnedPack<int64_t, 1, D>::zeros({n_edges});
    launch_ig_count_chunk_words<KernelOps, D>(mgr, n_ch.view, n_cw.view);
    auto nb_bs_off = OwnedPack<int64_t, 1, D>::zeros({n_edges});
    int64_t n_words = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        n_cw.view.data(),
        nb_bs_off.view.data(),
        n_edges,
        tmol::portable::plus_t<int64_t>());
    auto ch_adj = OwnedPack<I, 1, D>::zeros({n_words});
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(nb_row).release_dlpack(i64_as_u8);
    out_ptrs[1] = std::move(nb_blk).release_dlpack(i64_as_u8);
    out_ptrs[2] = std::move(nb_ch_off).release_dlpack(i64_as_u8);
    out_ptrs[3] = std::move(nb_bs_off).release_dlpack(i64_as_u8);
    out_ptrs[4] = std::move(ch_adj).release_dlpack(i64_as_u8);
  } else if (op == 4) {
    // note_chunks (in-place): 9 inputs, chunk_size
    check(
        in_span.size() == 9 && iattrs != nullptr && iattrs[0] >= 1
            && iattrs[0] <= INT32_MAX,
        "stream_ig op=4 expects 9 inputs and positive chunk_size");
    InteractionGraphEntryCtxT<
        score::common::TViewBinder<D>::template View,
        float,
        I,
        float>
        c{};
    c.rot_offset_for_block = in.template v<I, 2>(0, {-1, -1});
    c.block_ind_for_rot = in.template v<I, 1>(1, {-1});
    c.orig_block_to_molten = in.template i64_v<2>(2, {-1, -1});
    c.n_bc_rots_for_molten_block = in.template v<I, 2>(3, {-1, -1});
    c.neighbor_row_offsets = in.template i64_v<1>(4, {-1});
    c.neighbor_blocks = in.template v<I, 1>(5, {-1});
    c.neighbor_chunk_bitset_offsets = in.template i64_v<1>(6, {-1});
    c.chunk_adjacency = in.template v<I, 1>(7, {-1});
    c.sparse_inds = in.template v<I, 2>(8, {3, -1});
    c.chunk_size = int(iattrs[0]);
    c.max_n_molten_blocks = int(c.n_bc_rots_for_molten_block.size(1));
    int n = score::common::checked_dispatch_size(c.sparse_inds.size(1), "nc");
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int i) {
          ig_note_chunk_pair<KernelOps, D>(c, i);
        });
    detail::sync_dlpack_cuda();
  } else if (op == 5) {
    // finalize_chunks: 6 inputs, (chunk_size, bits, n_kept, wide_f64)
    // outputs: (chunk_offsets, bg, e1b, e2b) OR (chunk_offsets, wide_buf)
    check(
        in_span.size() == 6 && iattrs != nullptr && iattrs[0] >= 1
            && iattrs[0] <= INT32_MAX && (iattrs[1] == 32 || iattrs[1] == 64)
            && iattrs[2] >= 0,
        "stream_ig op=5 expects 6 inputs and valid attrs");
    int cs = int(iattrs[0]), bits = int(iattrs[1]);
    int64_t n_kept = iattrs[2];
    bool wide_f64 = iattrs[3] != 0;
    auto nr_m = in.template v<I, 2>(0, {-1, -1});
    int64_t p = nr_m.size(0);
    auto nb_row = in.template i64_v<1>(1, {-1});
    auto nb_blk = in.template v<I, 1>(2, {-1});
    int n_edges = int(nb_blk.size(0));
    auto nb_ch_off = in.template i64_v<1>(3, {n_edges});
    auto nb_bs_off = in.template i64_v<1>(4, {n_edges});
    auto ch_adj = in.template v<I, 1>(5, {-1});
    auto n_ch = OwnedPack<int64_t, 1, D>::zeros({n_edges});
    launch_ig_count_chunk_pairs<KernelOps, D>(
        mgr, cs, nr_m, nb_row, nb_blk, n_ch.view);
    int64_t n_ch_pairs = KernelOps<D>::reduce(
        mgr, n_ch.view.data(), n_edges, tmol::portable::plus_t<int64_t>());
    int n_ch_pairs_d =
        score::common::checked_dispatch_size(n_ch_pairs, "stream chunk pairs");
    auto ch_sizes = OwnedPack<int64_t, 1, D>::zeros({n_ch_pairs});
    launch_ig_fill_chunk_pair_sizes<KernelOps, D>(
        mgr,
        cs,
        nr_m,
        nb_row,
        nb_blk,
        nb_ch_off,
        nb_bs_off,
        ch_adj,
        ch_sizes.view);
    auto ch_off = OwnedPack<int64_t, 1, D>::zeros({n_ch_pairs});
    int64_t n_2b = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        ch_sizes.view.data(),
        ch_off.view.data(),
        n_ch_pairs_d,
        tmol::portable::plus_t<int64_t>());
    launch_ig_sentinel_empty_chunks<KernelOps, D>(
        mgr, ch_sizes.view, ch_off.view);
    if (wide_f64) {
      if (n_2b < 0 || n_kept > INT32_MAX - p || n_2b > INT32_MAX - p - n_kept)
        throw std::overflow_error("graph energy table exceeds int32 dispatch");
      auto wide = OwnedPack<uint8_t, 1, D>::zeros({(p + n_kept + n_2b) * 8});
      detail::sync_dlpack_cuda();
      out_ptrs[0] = std::move(ch_off).release_dlpack(i64_as_u8);
      out_ptrs[1] = std::move(wide).release_dlpack(false);
    } else if (bits == 64) {
      auto e2 = OwnedPack<double, 1, D>::zeros({n_2b});
      detail::sync_dlpack_cuda();
      out_ptrs[0] = std::move(ch_off).release_dlpack(i64_as_u8);
      out_ptrs[1] = std::move(e2).release_dlpack(false);
    } else {
      auto e2 = OwnedPack<float, 1, D>::zeros({n_2b});
      detail::sync_dlpack_cuda();
      out_ptrs[0] = std::move(ch_off).release_dlpack(i64_as_u8);
      out_ptrs[1] = std::move(e2).release_dlpack(false);
    }
  } else if (op == 6) {
    // accumulate (in-place): 13 (wide) or 15 (direct) inputs, (chunk_size,
    // wide_f64, n_poses, n_kept, n_2b)
    check(
        iattrs != nullptr && iattrs[0] >= 1 && iattrs[0] <= INT32_MAX,
        "stream_ig op=6 requires positive chunk_size");
    int cs = int(iattrs[0]);
    bool wide_f64 = iattrs[1] != 0;
    auto sp_i = in.template v<I, 2>(0, {3, -1});
    auto blk_r = in.template v<I, 1>(2, {-1});
    auto o2m = in.template i64_v<2>(3, {-1, -1});
    auto ro_b = in.template v<I, 2>(4, {-1, -1});
    auto fix = in.template i64_v<2>(5, {-1, -1});
    auto nr_m = in.template v<I, 2>(6, {-1, -1});
    auto ro_m = in.template v<I, 2>(7, {-1, -1});
    auto nb_r = in.template i64_v<1>(8, {-1});
    auto nb_b = in.template v<I, 1>(9, {-1});
    auto nb_c = in.template i64_v<1>(10, {-1});
    auto ch_o = in.template i64_v<1>(11, {-1});
    if (wide_f64) {
      check(in_span.size() == 13, "stream_ig wide accum expects 13 inputs");
      int64_t np = iattrs[2], nk = iattrs[3], n2 = iattrs[4];
      check(
          np >= 0 && nk >= 0 && n2 >= 0 && nk <= INT32_MAX - np
              && n2 <= INT32_MAX - np - nk,
          "stream_ig op=6 invalid wide dimensions");
      auto sp_e = in.template v<float, 1>(1, {sp_i.size(1)});
      auto wbytes = in.template v<uint8_t, 1>(12, {(np + nk + n2) * 8});
      check(
          wbytes.data() == nullptr
              || reinterpret_cast<uintptr_t>(wbytes.data()) % alignof(double)
                     == 0,
          "stream_ig wide buffer misaligned for double");
      double* wptr = reinterpret_cast<double*>(wbytes.data());
      auto w_bg = contiguous_view<double, 1, D>(wptr, {np});
      auto w_1b = contiguous_view<double, 1, D>(wptr + np, {nk});
      auto w_2b = contiguous_view<double, 1, D>(wptr + np + nk, {n2});
      detail::run_ig_accumulate<D, float, double>(
          mgr,
          cs,
          sp_i,
          sp_e,
          blk_r,
          o2m,
          ro_b,
          fix,
          nr_m,
          ro_m,
          nb_r,
          nb_b,
          nb_c,
          ch_o,
          w_bg,
          w_1b,
          w_2b);
    } else {
      check(in_span.size() == 15, "stream_ig direct accum expects 15 inputs");
      dispatch_real(in_span[1].dtype, [&](auto real_tag) {
        using Real = decltype(real_tag);
        auto sp_e = in.template v<Real, 1>(1, {sp_i.size(1)});
        auto bg = in.template v<Real, 1>(12, {-1});
        auto e1 = in.template v<Real, 1>(13, {-1});
        auto e2 = in.template v<Real, 1>(14, {-1});
        detail::run_ig_accumulate<D, Real, Real>(
            mgr,
            cs,
            sp_i,
            sp_e,
            blk_r,
            o2m,
            ro_b,
            fix,
            nr_m,
            ro_m,
            nb_r,
            nb_b,
            nb_c,
            ch_o,
            bg,
            e1,
            e2);
      });
    }
    detail::sync_dlpack_cuda();
  } else if (op == 7) {
    // finish_wide: (wide_u8), (np, nk, n2) -> (bg f32, e1b f32, e2b f32)
    check(
        in_span.size() == 1 && iattrs != nullptr,
        "stream_ig op=7 expects 1 input and attrs");
    int64_t np = iattrs[0], nk = iattrs[1], n2 = iattrs[2];
    check(
        np >= 0 && nk >= 0 && n2 >= 0 && nk <= INT32_MAX - np
            && n2 <= INT32_MAX - np - nk,
        "stream_ig op=7 invalid wide dimensions");
    auto wbytes = in.template v<uint8_t, 1>(0, {(np + nk + n2) * 8});
    check(
        wbytes.data() == nullptr
            || reinterpret_cast<uintptr_t>(wbytes.data()) % alignof(double)
                   == 0,
        "stream_ig wide buffer misaligned for double");
    auto bg = OwnedPack<float, 1, D>::empty({np});
    auto e1 = OwnedPack<float, 1, D>::empty({nk});
    auto e2 = OwnedPack<float, 1, D>::empty({n2});
    const double* src = reinterpret_cast<const double*>(wbytes.data());
    float *db = bg.view.data(), *d1 = e1.view.data(), *d2 = e2.view.data();
    int n_tot_d =
        score::common::checked_dispatch_size(np + nk + n2, "stream wide cast");
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n_tot_d, [=] TMOL_DEVICE_FUNC(int i) {
          int64_t idx = i;
          if (idx < np)
            db[idx] = float(src[idx]);
          else if (idx < np + nk)
            d1[idx - np] = float(src[idx]);
          else
            d2[idx - np - nk] = float(src[idx]);
        });
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(bg).release_dlpack(i64_as_u8);
    out_ptrs[1] = std::move(e1).release_dlpack(i64_as_u8);
    out_ptrs[2] = std::move(e2).release_dlpack(i64_as_u8);
  } else {
    throw std::invalid_argument("unknown stream_ig op");
  }
}

template <Device D>
void execute_dlpack_anneal(
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int64_t chunk_size,
    int64_t max_rotamers,
    int64_t n_trajectories,
    int64_t threads) {
  using namespace pack::compiled;
  using I = int32_t;
  check(
      in_span.size() == 13 && chunk_size >= 1 && chunk_size <= INT32_MAX
          && max_rotamers >= 0 && max_rotamers <= INT32_MAX
          && n_trajectories >= 4 && n_trajectories <= INT32_MAX,
      "anneal expects 13 inputs and valid positive parameters");
  Views<D> in{in_span};
  auto pose_n = in.template v<I, 1>(0, {-1});
  int64_t poses = pose_n.size(0);
  auto n_rot_p = in.template v<I, 1>(1, {poses});
  auto off_p = in.template v<I, 1>(2, {poses});
  auto n_rot_r = in.template v<I, 2>(3, {poses, -1});
  int64_t res = n_rot_r.size(1);
  auto oneb = in.template v<I, 2>(4, {poses, res});
  auto res_rot = in.template v<I, 1>(5, {-1});
  int64_t rots = res_rot.size(0);
  auto nb_row = in.template i64_v<1>(6, {poses * res + 1});
  auto nb_blk = in.template v<I, 1>(7, {-1});
  auto nb_coff = in.template i64_v<1>(8, {nb_blk.size(0)});
  auto coff = in.template i64_v<1>(9, {-1});
  auto e1b = in.template v<float, 1>(10, {rots});
  auto e2b = in.template v<float, 1>(11, {-1});

#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    (void)threads;
    check(
        in_span[12].data != nullptr
            && in_span[12].size_bytes() >= 3 * sizeof(uint64_t)
            && reinterpret_cast<uintptr_t>(in_span[12].data) % alignof(uint64_t)
                   == 0,
        "anneal CUDA requires aligned 24-byte phase seeds");
    AnnealerTrajectoryCounts counts{int(n_trajectories)};
    auto scores = OwnedPack<float, 2, D>::zeros({poses, counts.final});
    auto assign = OwnedPack<I, 3, D>::zeros({poses, counts.final, res});
    size_t ws_bytes = size_t(
        CudaAnnealerWorkspace(
            poses, res, max_rotamers, nb_blk.size(0), nullptr, -1, counts.high)
            .bytes);
    auto ws_buf = OwnedPack<uint8_t, 1, D>::empty({int64_t(ws_bytes)});
    CudaAnnealerWorkspace ws(
        poses,
        res,
        max_rotamers,
        nb_blk.size(0),
        ws_buf.storage,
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
    auto* seeds = reinterpret_cast<const uint64_t*>(in_span[12].data);
    bool const indep =
        (poses > 1
         && in_span[12].size_bytes() == size_t(poses) * 3 * sizeof(uint64_t));
    detail::KernelMgpuContext ctx(detail::tu_cuda_stream());
    if (chunk_size == 16)
      run_cuda_annealer<16>(
          ctx, graph, seeds, ws, scores.view, assign.view, indep);
    else if (chunk_size == 32)
      run_cuda_annealer<32>(
          ctx, graph, seeds, ws, scores.view, assign.view, indep);
    else
      run_cuda_annealer<0>(
          ctx, graph, seeds, ws, scores.view, assign.view, indep);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(scores).release_dlpack(false);
    out_ptrs[1] = std::move(assign).release_dlpack(false);
    return;
  }
#else
  (void)max_rotamers;
  check(
      in_span[12].data != nullptr
          && in_span[12].size_bytes() >= sizeof(uint64_t),
      "anneal CPU requires 8-byte seed buffer");
  AnnealerTrajectoryCounts counts(int(n_trajectories), true);
  bool funnel = threads >= AnnealerTrajectoryCounts::min_cpu_threads;
  int final_n = funnel ? counts.final : 1;
  uint64_t seed = 0;
  std::memcpy(&seed, in_span[12].data, sizeof(seed));
  auto scores = OwnedPack<float, 2, D>::zeros({poses, final_n});
  auto assign = OwnedPack<I, 3, D>::zeros({poses, final_n, res});
  auto cur_assign = OwnedPack<I, 3, D>::zeros({poses, 1, res});
  auto rot_scr = OwnedPack<I, 1, D>::zeros({rots});
  CpuAnnealerContext<score::common::TViewBinder<D>::template View> c{
      pose_n,
      n_rot_p,
      off_p,
      res_rot,
      rot_scr.view,
      nb_blk,
      n_rot_r,
      oneb,
      nb_row,
      nb_coff,
      coff,
      e1b,
      e2b,
      scores.view,
      cur_assign.view,
      assign.view,
      int(chunk_size)};
  if (funnel) {
    size_t ws_bytes = size_t(CpuFunnelWorkspace(poses, res, counts.high).bytes);
    auto ws_buf = OwnedPack<uint8_t, 1, D>::zeros({int64_t(ws_bytes)});
    CpuFunnelWorkspace ws(poses, res, counts.high, ws_buf.storage, ws_bytes);
    auto parallel_for =
        [threads](int64_t begin, int64_t end, int64_t grain, auto fn) {
          if (end <= begin) return;
          int chunks = int(
              std::min<int64_t>(threads, (end - begin + grain - 1) / grain));
          if (chunks <= 1) {
            fn(begin, end);
            return;
          }
          int64_t sz = (end - begin + chunks - 1) / chunks;
          std::vector<std::thread> workers;
          workers.reserve(chunks - 1);
          for (int t = 1; t < chunks; ++t) {
            int64_t b = begin + t * sz;
            if (b < end) workers.emplace_back(fn, b, std::min(end, b + sz));
          }
          fn(begin, std::min(end, begin + sz));
          for (auto& w : workers) w.join();
        };
    run_cpu_funnel(c, ws, seed, parallel_for);
  } else {
    run_cpu_annealer(c, seed);
  }
  out_ptrs[0] = std::move(scores).release_dlpack(false);
  out_ptrs[1] = std::move(assign).release_dlpack(false);
#endif
}

template <Device D, typename Real>
void execute_dlpack_nb_candidates_typed(
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int64_t begin,
    int64_t count,
    int64_t k_reaches,
    const double* fattrs) {
  using I = int32_t;
  using namespace score::common::sphere_overlap;
  check(
      k_reaches >= 0 && (k_reaches == 0 || fattrs != nullptr),
      "rot_cand op=1 invalid reaches");
  Views<D> in{in_span};
  ContextManager mgr;
  auto bsph = in.template v<Real, 3>(0, {-1, -1, 4});
  int64_t p = bsph.size(0), m = bsph.size(1);
  auto fbt = in.template v<I, 2>(1, {p, m});
  auto nrb = in.template v<I, 2>(2, {p, m});
  auto rob = in.template v<I, 2>(3, {p, m});
  auto rsph = in.template v<Real, 2>(4, {-1, 4});
  auto grp = in.template v<I, 2>(5, {p, m});
  auto w = rotamer_pair_window(p, m, begin, count);
  auto counts = OwnedPack<I, 1, D>::empty({w.n_candidates});
  auto counts64 = OwnedPack<int64_t, 1, D>::empty({w.n_candidates});
  auto offsets64 = OwnedPack<int64_t, 1, D>::empty({w.n_candidates});
  auto offsets32 = OwnedPack<I, 1, D>::empty({w.n_candidates});
  auto overflow = OwnedPack<int64_t, 1, D>::empty({1});
  std::vector<OwnedPack<I, 2, D>> results;
  results.reserve(size_t(k_reaches));
  for (int64_t r = 0; r < k_reaches; ++r) {
    zero_owned_bytes<D>(counts.storage, size_t(w.n_candidates) * sizeof(I));
    zero_owned_bytes<D>(overflow.storage, sizeof(int64_t));
    RotPairListCtxT<score::common::TViewBinder<D>::template View, Real, I> c{};
    c.block_spheres = bsph;
    c.pose_stack_block_type = fbt;
    c.n_rots_for_block = nrb;
    c.rot_offset_for_block = rob;
    c.rot_spheres = rsph;
    c.lockstep_group_for_block = grp;
    c.max_n_blocks = w.max_n_blocks;
    c.block_pairs_per_pose = w.block_pairs_per_pose;
    c.candidate_begin = w.candidate_begin;
    c.reach = Real(fattrs[r]);
    c.pair_counts = counts.view;
    c.pair_count_overflow = overflow.view;
    launch_rotamer_pair_counts<KernelOps, D, Real, I>(mgr, c);
    int64_t ov = KernelOps<D>::reduce(
        mgr, overflow.view.data(), 1, tmol::portable::plus_t<int64_t>());
    if (ov != 0)
      throw std::overflow_error("conformer pair count exceeds int32");
    const I* src_c = counts.view.data();
    int64_t* dst_c64 = counts64.view.data();
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, w.n_candidates, [=] TMOL_DEVICE_FUNC(int i) {
          dst_c64[i] = int64_t(src_c[i]);
        });
    int64_t total = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        counts64.view.data(),
        offsets64.view.data(),
        w.n_candidates,
        tmol::portable::plus_t<int64_t>());
    if (total > INT32_MAX)
      throw std::overflow_error("conformer pair indices exceed int32");
    const int64_t* src_o64 = offsets64.view.data();
    I* dst_o32 = offsets32.view.data();
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, w.n_candidates, [=] TMOL_DEVICE_FUNC(int i) {
          dst_o32[i] = I(src_o64[i]);
        });
    auto indices = OwnedPack<I, 2, D>::zeros({3, total});
    c.pair_offsets = offsets32.view;
    c.indices = indices.view;
    launch_rotamer_pair_fill<KernelOps, D, Real, I>(mgr, c);
    results.push_back(std::move(indices));
  }
  detail::sync_dlpack_cuda();
  for (int64_t r = 0; r < k_reaches; ++r)
    out_ptrs[r] = std::move(results[size_t(r)]).release_dlpack(false);
}

template <Device D>
void execute_dlpack_rotamer_candidates(
    int64_t op,
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    const double* fattrs) {
  using I = int32_t;
  Views<D> in{in_span};
  ContextManager mgr;
  if (op == 0) {
    // spheres + sites: (coords, rot_coord_off, bti_rot, type_n_atoms, nr_blk,
    // ro_blk)
    check(in_span.size() == 6, "rot_cand op=0 expects 6 inputs");
    dispatch_real(in_span[0].dtype, [&](auto real_tag) {
      using Real = decltype(real_tag);
      using namespace score::common::sphere_overlap;
      auto coords = in.template v<Vec<Real, 3>, 1>(0, {-1});
      auto rco = in.template v<I, 1>(1, {-1});
      int64_t n = rco.size(0);
      auto bti = in.template v<I, 1>(2, {n});
      auto tn = in.template v<I, 1>(3, {-1});
      auto nrb = in.template v<I, 2>(4, {-1, -1});
      int64_t p = nrb.size(0), m = nrb.size(1);
      auto rob = in.template v<I, 2>(5, {p, m});
      auto rsph = OwnedPack<Real, 2, D>::zeros({n, 4});
      auto bsph = OwnedPack<Real, 3, D>::zeros({p, m, 4});
      RotSpheresCtxT<score::common::TViewBinder<D>::template View, Real, I>
          rc{};
      rc.rot_coords = coords;
      rc.rot_coord_offset = rco;
      rc.block_type_ind_for_rot = bti;
      rc.block_type_n_atoms = tn;
      rc.rot_spheres = rsph.view;
      launch_rotamer_spheres<KernelOps, D, Real, I>(mgr, rc);
      BlockSpheresFromRotCtxT<
          score::common::TViewBinder<D>::template View,
          Real,
          I>
          bc{};
      bc.rot_spheres = rsph.view;
      bc.n_rots_for_block = nrb;
      bc.rot_offset_for_block = rob;
      bc.block_spheres = bsph.view;
      bc.max_n_blocks = int(m);
      launch_blocks_from_rotamer_spheres<KernelOps, D, Real, I>(mgr, bc);
      detail::sync_dlpack_cuda();
      out_ptrs[0] = std::move(rsph).release_dlpack(false);
      out_ptrs[1] = std::move(bsph).release_dlpack(false);
    });
  } else if (op == 1) {
    // nonbonded_candidates for K reaches in 1 shot:
    // (bsph, first_bt, nr_blk, ro_blk, rsph, group_blk), iattrs=(begin, count,
    // K), fattrs=reaches[0..K-1]
    check(
        in_span.size() == 6 && iattrs != nullptr,
        "rot_cand op=1 expects 6 inputs and iattrs");
    int64_t begin = iattrs[0], count = iattrs[1], k_reaches = iattrs[2];
    dispatch_real(in_span[0].dtype, [&](auto real_tag) {
      execute_dlpack_nb_candidates_typed<D, decltype(real_tag)>(
          in_span, out_ptrs, begin, count, k_reaches, fattrs);
    });
  } else if (op == 2) {
    // connected_candidates: (blk_r, pose_r, bti_r, nr_b, grp_b, conns, ro_b) ->
    // (owners, indices)
    check(in_span.size() == 7, "rot_cand op=2 expects 7 inputs");
    auto blk_r = in.template v<I, 1>(0, {-1});
    int64_t rots = blk_r.size(0);
    auto pose_r = in.template v<I, 1>(1, {rots});
    auto bti_r = in.template v<I, 1>(2, {rots});
    auto nr_b = in.template v<I, 2>(3, {-1, -1});
    int64_t p = nr_b.size(0), b = nr_b.size(1);
    auto grp_b = in.template v<I, 2>(4, {p, b});
    auto conns = in.template v<Vec<I, 2>, 3>(5, {p, b, -1});
    auto ro_b = in.template v<I, 2>(6, {p, b});
    int cnt = score::common::checked_dispatch_product(
        rots, conns.size(2) + 1, "connected cand count");
    auto counts = OwnedPack<int64_t, 1, D>::zeros({cnt});
    score::common::connected_rotamer_count_native<KernelOps, D, float, I>(
        mgr, blk_r, pose_r, bti_r, nr_b, grp_b, conns, counts.view);
    auto offs = OwnedPack<int64_t, 1, D>::zeros({cnt});
    int64_t total_64 = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        counts.view.data(),
        offs.view.data(),
        cnt,
        tmol::portable::plus_t<int64_t>());
    int total = score::common::checked_dispatch_size(total_64, "conn total");
    auto owners = OwnedPack<I, 1, D>::zeros({total});
    KernelOps<D>::load_balance_into(
        mgr, total, offs.view.data(), cnt, owners.view.data());
    auto indices = OwnedPack<I, 2, D>::zeros({3, total});
    score::common::connected_rotamer_fill_native<KernelOps, D, float, I>(
        mgr,
        ro_b,
        blk_r,
        pose_r,
        grp_b,
        conns,
        offs.view,
        owners.view,
        indices.view);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(owners).release_dlpack(false);
    out_ptrs[1] = std::move(indices).release_dlpack(false);
  } else if (op == 3) {
    // backbone_candidates: (nr_b, fbt, conns, upper_conn, ro_b, grp_b) ->
    // (owners, indices)
    check(in_span.size() == 6, "rot_cand op=3 expects 6 inputs");
    using namespace score::backbone_torsion::potentials;
    auto nr_b = in.template v<I, 2>(0, {-1, -1});
    int64_t p = nr_b.size(0), b = nr_b.size(1);
    int cells = score::common::checked_dispatch_product(p, b, "bb cells");
    auto fbt = in.template v<I, 2>(1, {p, b});
    auto conns = in.template v<Vec<I, 2>, 3>(2, {p, b, -1});
    auto upper = in.template v<I, 1>(3, {-1});
    auto ro_b = in.template v<I, 2>(4, {p, b});
    auto grp_b = in.template v<I, 2>(5, {p, b});
    auto counts = OwnedPack<int64_t, 2, D>::zeros({p, b});
    backbone_rotamer_count_native<KernelOps, D, float, I>(
        mgr, nr_b, fbt, conns, upper, counts.view, grp_b);
    auto offs = OwnedPack<int64_t, 2, D>::zeros({p, b});
    int64_t total_64 = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        counts.view.data(),
        offs.view.data(),
        cells,
        tmol::portable::plus_t<int64_t>());
    int total = score::common::checked_dispatch_size(total_64, "bb total");
    auto owners = OwnedPack<I, 1, D>::zeros({total});
    KernelOps<D>::load_balance_into(
        mgr, total, offs.view.data(), cells, owners.view.data());
    auto indices = OwnedPack<I, 2, D>::zeros({3, total});
    backbone_rotamer_fill_native<KernelOps, D, float, I>(
        mgr,
        ro_b,
        nr_b,
        fbt,
        conns,
        upper,
        offs.view,
        owners.view,
        indices.view,
        grp_b);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(owners).release_dlpack(false);
    out_ptrs[1] = std::move(indices).release_dlpack(false);
  } else if (op == 4) {
    // constraint_candidates: 7 inputs -> (owners, c_idx, c_atoms, indices)
    check(in_span.size() == 7, "rot_cand op=4 expects 7 inputs");
    using namespace score::constraint::potentials;
    auto a0 = in.template v<Vec<I, 3>, 2>(0, {-1, 4});
    int64_t n = a0.size(0);
    auto a1 = in.template v<I, 1>(1, {n});
    auto a2 = in.template v<Vec<I, 3>, 1>(2, {n});
    auto a3 = in.template v<I, 1>(3, {-1});
    auto a4 = in.template v<I, 2>(4, {-1, -1});
    int64_t p = a4.size(0), b = a4.size(1);
    auto a5 = in.template v<I, 2>(5, {p, b});
    auto a6 = in.template v<I, 2>(6, {p, b});
    ConstraintCandidateTopology<I, D> ctx{a0, a1, a3, a2, a4, a5, a6};
    int rows = score::common::checked_dispatch_product(n, 2, "cnst rows");
    auto counts = OwnedPack<int64_t, 1, D>::zeros({rows});
    constraint_candidate_count_native<KernelOps, D>(mgr, ctx, counts.view);
    auto offs = OwnedPack<int64_t, 1, D>::zeros({rows});
    int64_t total_64 = KernelOps<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        counts.view.data(),
        offs.view.data(),
        rows,
        tmol::portable::plus_t<int64_t>());
    int total = score::common::checked_dispatch_size(total_64, "cnst total");
    auto owners = OwnedPack<I, 1, D>::zeros({total});
    KernelOps<D>::load_balance_into(
        mgr, total, offs.view.data(), rows, owners.view.data());
    auto c_idx = OwnedPack<I, 1, D>::zeros({total});
    auto c_atoms = OwnedPack<Vec<I, 4>, 1, D>::zeros({total});
    auto indices = OwnedPack<Vec<I, 3>, 1, D>::zeros({total});
    constraint_candidate_fill_native<KernelOps, D>(
        mgr,
        ctx,
        true,
        offs.view,
        owners.view,
        c_idx.view,
        c_atoms.view,
        indices.view);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(owners).release_dlpack(false);
    out_ptrs[1] = std::move(c_idx).release_dlpack(false);
    out_ptrs[2] = std::move(c_atoms).release_dlpack(false);
    out_ptrs[3] = std::move(indices).release_dlpack(false);
  } else {
    throw std::invalid_argument("unknown rotamer_candidates op");
  }
}

template <Device D>
struct DlpackExecGuard {
#ifdef __CUDACC__
  int prev_dev = -1;
  bool switched = false;
  detail::StreamScope stream_scope;
  DlpackExecGuard(const DLManagedTensor* const* in_ptrs, int32_t n_in)
      : stream_scope(nullptr) {
    if constexpr (D == Device::CUDA) {
      check(n_in >= 0, "DLPack negative input count");
      int target_dev = -1;
      for (int32_t i = 0; i < n_in; ++i) {
        check(in_ptrs && in_ptrs[i] != nullptr, "null DLManagedTensor");
        const auto& dev = in_ptrs[i]->dl_tensor.device;
        check(
            dev.device_type == kDLCUDA,
            "CUDA DLPack op received non-CUDA tensor");
        if (target_dev < 0)
          target_dev = dev.device_id;
        else
          check(
              dev.device_id == target_dev,
              "CUDA DLPack op received tensors on different CUDA devices");
      }
      if (target_dev >= 0) {
        cudaError_t err = cudaGetDevice(&prev_dev);
        if (err != cudaSuccess)
          throw std::runtime_error(cudaGetErrorString(err));
        if (prev_dev != target_dev) {
          err = cudaSetDevice(target_dev);
          if (err != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(err));
          switched = true;
        }
      }
    }
  }
  ~DlpackExecGuard() {
    if constexpr (D == Device::CUDA) {
      if (switched && prev_dev >= 0) cudaSetDevice(prev_dev);
    }
  }
#else
  DlpackExecGuard(const DLManagedTensor* const* in_ptrs, int32_t n_in) {
    check(n_in >= 0, "DLPack negative input count");
    for (int32_t i = 0; i < n_in; ++i) {
      check(in_ptrs && in_ptrs[i] != nullptr, "null DLManagedTensor");
      check(
          in_ptrs[i]->dl_tensor.device.device_type == kDLCPU,
          "CPU DLPack op received non-CPU tensor");
    }
  }
#endif
};

template <Device D>
inline int dlpack_bind_inputs(
    const DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    std::array<TensorRef, 32>& refs) {
  if (n_in < 0 || size_t(n_in) > refs.size())
    throw std::invalid_argument("DLPack input count out of range");
  constexpr int32_t expected_dev = (D == Device::CUDA) ? kDLCUDA : kDLCPU;
  for (int32_t i = 0; i < n_in; ++i) {
    check(in_ptrs && in_ptrs[i] != nullptr, "null DLManagedTensor");
    check(
        in_ptrs[i]->dl_tensor.device.device_type == expected_dev,
        "DLPack input device mismatch");
    refs[i] = dlpack_to_ref(in_ptrs[i]);
  }
  return n_in;
}

}  // namespace tmol::kernels

#ifdef __CUDACC__
#define TMOL_DLPACK_DEV tmol::Device::CUDA
#else
#define TMOL_DLPACK_DEV tmol::Device::CPU
#endif

#pragma GCC visibility push(default)
extern "C" {

int tmol_dlpack_build_ig(
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int64_t bump_check,
    int64_t chunk_size,
    int64_t i64_as_u8,
    char* err_buf,
    size_t err_cap) {
  try {
    tmol::kernels::DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<tmol::kernels::TensorRef, 32> refs{};
    tmol::kernels::dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    tmol::kernels::execute_dlpack_build_ig<TMOL_DLPACK_DEV>(
        {refs.data(), size_t(n_in)},
        out_ptrs,
        bump_check,
        chunk_size,
        i64_as_u8 != 0);
    return 0;
  } catch (const std::exception& e) {
    return tmol::kernels::write_dlpack_error(e.what(), err_buf, err_cap);
  }
}

int tmol_dlpack_stream_ig(
    int64_t op,
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    int64_t i64_as_u8,
    char* err_buf,
    size_t err_cap) {
  try {
    tmol::kernels::DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<tmol::kernels::TensorRef, 32> refs{};
    tmol::kernels::dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    tmol::kernels::execute_dlpack_stream_ig<TMOL_DLPACK_DEV>(
        op, {refs.data(), size_t(n_in)}, out_ptrs, iattrs, i64_as_u8 != 0);
    return 0;
  } catch (const std::exception& e) {
    return tmol::kernels::write_dlpack_error(e.what(), err_buf, err_cap);
  }
}

int tmol_dlpack_anneal(
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int64_t chunk_size,
    int64_t max_rotamers,
    int64_t n_trajectories,
    int64_t threads,
    char* err_buf,
    size_t err_cap) {
  try {
    tmol::kernels::DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<tmol::kernels::TensorRef, 32> refs{};
    tmol::kernels::dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    tmol::kernels::execute_dlpack_anneal<TMOL_DLPACK_DEV>(
        {refs.data(), size_t(n_in)},
        out_ptrs,
        chunk_size,
        max_rotamers,
        n_trajectories,
        threads);
    return 0;
  } catch (const std::exception& e) {
    return tmol::kernels::write_dlpack_error(e.what(), err_buf, err_cap);
  }
}

int tmol_dlpack_rotamer_candidates(
    int64_t op,
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    const double* fattrs,
    char* err_buf,
    size_t err_cap) {
  try {
    tmol::kernels::DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<tmol::kernels::TensorRef, 32> refs{};
    tmol::kernels::dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    tmol::kernels::execute_dlpack_rotamer_candidates<TMOL_DLPACK_DEV>(
        op, {refs.data(), size_t(n_in)}, out_ptrs, iattrs, fattrs);
    return 0;
  } catch (const std::exception& e) {
    return tmol::kernels::write_dlpack_error(e.what(), err_buf, err_cap);
  }
}

}  // extern "C"
#pragma GCC visibility pop
