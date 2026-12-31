#pragma once
// Shared Pack-templated interaction-graph & annealer core for Torch and JAX.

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

namespace detail {
inline int ig_size(int64_t n, const char* what) {
  return score::common::checked_dispatch_size(n, what);
}
inline int ig_prod(int64_t a, int64_t b, const char* what) {
  return score::common::checked_dispatch_product(a, b, what);
}

template <Device D, class T>
T ig_read1(ContextManager& mgr, const T* ptr) {
  return KernelOps<D>::reduce(mgr, ptr, 1, tmol::portable::plus_t<T>());
}

template <Device D>
void ig_scan(ContextManager& mgr, const int64_t* src, int64_t* dst, int n) {
  KernelOps<D>::template scan<tmol::portable::scan_type::exclusive>(
      mgr, src, dst, n, tmol::portable::plus_t<int64_t>());
}

template <Device D>
int64_t ig_offsets(
    ContextManager& mgr, const int64_t* src, int64_t* dst, int n) {
  return KernelOps<D>::template scan_and_return_total<
      tmol::portable::scan_type::exclusive>(
      mgr, src, dst, n, tmol::portable::plus_t<int64_t>());
}

template <Device D>
int64_t ig_chunk_offsets(
    ContextManager& mgr,
    TView<int64_t, 1, D> sizes,
    TView<int64_t, 1, D> offsets,
    int count) {
  auto total = ig_offsets<D>(mgr, sizes.data(), offsets.data(), count);
  pack::compiled::launch_ig_sentinel_empty_chunks<KernelOps, D>(
      mgr, sizes, offsets);
  return total;
}

template <class Ctx, class Inputs>
void bind_ig_csr(
    Ctx& c, Inputs const& in, int row_slot, int64_t poses, int chunk_size) {
  int64_t const max_m = c.n_bc_rots_for_molten_block.size(1);
  int64_t const rows = ig_prod(poses, max_m, "IG neighbor rows");
  c.neighbor_row_offsets = in.template v<int64_t, 1>(row_slot, {rows + 1});
  c.neighbor_blocks = in.template v<int32_t, 1>(row_slot + 1, {-1});
  c.chunk_size = chunk_size;
  c.max_n_molten_blocks = int(max_m);
}
}  // namespace detail

template <Device D, class Int, class Inputs>
auto bind_ig_blocks(Inputs const& in) {
  IgEntryContext<D, Int> c{};
  c.block_ind_for_rot = in.template v<int32_t, 1>(0, {-1});
  c.orig_block_to_molten = in.template v<int64_t, 2>(1, {-1, -1});
  auto p = c.orig_block_to_molten.size(0);
  c.block_adjacency = in.template v<int32_t, 3>(2, {p, -1, -1});
  int64_t const blocks =
      detail::ig_size(c.block_adjacency.size(1), "IG molten blocks");
  if (c.block_adjacency.size(2) != (blocks + 31) / 32)
    throw std::invalid_argument("invalid IG block adjacency width");
  c.sparse_inds = in.template v<int32_t, 2>(3, {3, -1});
  return c;
}

template <Device D, class Int, class Inputs>
auto bind_ig_chunks(Inputs const& in, int chunk_size) {
  IgEntryContext<D, Int> c{};
  c.rot_offset_for_block = in.template v<Int, 2>(0, {-1, -1});
  auto p = c.rot_offset_for_block.size(0), b = c.rot_offset_for_block.size(1);
  c.block_ind_for_rot = in.template v<int32_t, 1>(1, {-1});
  c.orig_block_to_molten = in.template v<int64_t, 2>(2, {p, b});
  c.n_bc_rots_for_molten_block = in.template v<Int, 2>(3, {p, -1});
  detail::bind_ig_csr(c, in, 4, p, chunk_size);
  auto ne = c.neighbor_blocks.size(0);
  c.neighbor_chunk_bitset_offsets = in.template v<int64_t, 1>(6, {ne});
  c.chunk_adjacency = in.template v<int32_t, 1>(7, {-1});
  c.sparse_inds = in.template v<int32_t, 2>(8, {3, -1});
  return c;
}

template <Device D, class Int, class Real, class Accum = Real, class Inputs>
auto bind_ig_energies(Inputs const& in, int chunk_size) {
  IgEntryContext<D, Int, Real, Accum> c{};
  c.sparse_inds = in.template v<int32_t, 2>(0, {3, -1});
  c.sparse_energies = in.template v<Real, 1>(1, {c.sparse_inds.size(1)});
  c.block_ind_for_rot = in.template v<int32_t, 1>(2, {-1});
  c.orig_block_to_molten = in.template v<int64_t, 2>(3, {-1, -1});
  auto p = c.orig_block_to_molten.size(0), b = c.orig_block_to_molten.size(1);
  c.rot_offset_for_block = in.template v<Int, 2>(4, {p, b});
  c.rotamer_for_nonmolten_block = in.template v<int64_t, 2>(5, {p, b});
  c.n_bc_rots_for_molten_block = in.template v<Int, 2>(6, {p, -1});
  auto mm = c.n_bc_rots_for_molten_block.size(1);
  c.bc_rot_offset_for_molten_block = in.template v<Int, 2>(7, {p, mm});
  detail::bind_ig_csr(c, in, 8, p, chunk_size);
  auto ne = c.neighbor_blocks.size(0);
  c.neighbor_chunk_offset_offsets = in.template v<int64_t, 1>(10, {ne});
  c.chunk_offsets = in.template v<int64_t, 1>(11, {-1});
  if constexpr (std::is_same_v<Real, Accum>) {
    c.bg_bg_energies = in.template v<Real, 1>(12, {p});
    c.energy1b = in.template v<Real, 1>(13, {-1});
    c.energy2b = in.template v<Real, 1>(14, {-1});
  }
  return c;
}

template <Device D, class Launch, bool Chunks, class Ctx>
void run_ig_note(ContextManager& mgr, Ctx c) {
  int n = detail::ig_size(c.sparse_inds.size(1), "IG topology");
  if (!n) return;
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

template <Device D, class Ctx>
void run_ig_accumulate(ContextManager& mgr, Ctx c) {
  int n = detail::ig_size(c.sparse_inds.size(1), "IG accumulate entries");
  if (!n) return;
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(
      mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
        pack::compiled::ig_accumulate_entry<D>(c, idx);
      });
}

template <Device D, class I, template <class, size_t, Device> class Pack>
struct RetainedTopology {
  Pack<I, 1, D> block_pose_counts, rotamer_pose_counts, rotamer_pose_offsets;
  Pack<I, 2, D> block_rotamer_counts, block_rotamer_offsets;
  Pack<I, 1, D> block_for_rotamer;
  Pack<int64_t, 2, D> fixed;
  Pack<int64_t, 1, D> inverse_rotamers, old_to_new_rot;
  Pack<int64_t, 2, D> keep_block;
  int64_t max_molten_blocks = 0, n_kept_rotamers = 0;
};

template <Device D, class I, template <class, size_t, Device> class Pack>
RetainedTopology<D, I, Pack> compute_retained_topology(
    ContextManager& mgr,
    TView<I, 2, D> n_rb,
    TView<I, 2, D> r_off_b,
    TView<I, 1, D> r_off_p,
    TView<I, 1, D> p_for_r,
    TView<int32_t, 1, D> b_for_r,
    TView<int64_t, 1, D> keep_r) {
  using namespace pack::compiled;
  using P1 = Pack<I, 1, D>;
  using P2 = Pack<I, 2, D>;
  using I1 = Pack<int64_t, 1, D>;
  using I2 = Pack<int64_t, 2, D>;
  int64_t P = n_rb.size(0), B = n_rb.size(1), R = p_for_r.size(0);
  int const Rd = detail::ig_size(R, "retained rotamers");
  int64_t cells = detail::ig_prod(P, B, "retained block cells");

  auto keep_block = I2::zeros({P, B});
  auto fixed = I2::full({P, B}, int64_t(-1));
  auto& kbv = keep_block.view;
  launch_ig_keep_blocks<KernelOps, D>(
      mgr, n_rb, r_off_b, keep_r, kbv, fixed.view);

  auto old_to_new_rot = I1::empty({R});
  auto b2m = I1::empty({cells});
  auto& o2nv = old_to_new_rot.view;
  auto& b2mv = b2m.view;
  int64_t nk = 0, nm64 = 0;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    // Empty scans need no readback; otherwise read both totals once.
    if (R || cells) {
      auto stream = detail::tu_cuda_stream();
      detail::require_not_capturing(stream, "retained IG allocation sizes");
      detail::ig_scan<D>(mgr, keep_r.data(), o2nv.data(), Rd);
      detail::ig_scan<D>(mgr, kbv.data(), b2mv.data(), int(cells));
      auto& sc = KernelOps<D>::scalar_scratch();
      using Totals = int64_t[2];
      auto tot = *sc.template device_slot<Totals>();
      auto host = *sc.template host_slot<Totals>();
      auto *rs = o2nv.data(), *bs = b2mv.data();
      auto* fl = kbv.data();
      LAUNCH_BOX_32;
      KernelOps<D>::template forall<launch_t>(
          mgr, 1, [=] TMOL_DEVICE_FUNC(int) {
            tot[0] = R ? rs[R - 1] + keep_r[R - 1] : 0;
            tot[1] = cells ? bs[cells - 1] + fl[cells - 1] : 0;
          });
      detail::check_cuda(cudaMemcpyAsync(
          host, tot, sizeof(Totals), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      nk = host[0];
      nm64 = host[1];
    }
  } else
#endif
  {
    nk = detail::ig_offsets<D>(mgr, keep_r.data(), o2nv.data(), Rd);
    nm64 = detail::ig_offsets<D>(mgr, kbv.data(), b2mv.data(), int(cells));
  }
  auto inverse_rotamers = I1::empty({nk});
  launch_ig_invert_rotamers<KernelOps, D>(
      mgr, keep_r, o2nv, inverse_rotamers.view);
  int nm = detail::ig_size(nm64, "retained molten blocks");
  auto ib = I1::empty({nm});
  launch_ig_invert_blocks<KernelOps, D>(mgr, kbv, b2mv, ib.view);

  auto bpo = P1::zeros({P});
  auto block_pose_counts = P1::empty({P});
  auto& bpcv = block_pose_counts.view;
  auto& bpov = bpo.view;
  launch_ig_pose_block_offsets<KernelOps, D>(mgr, kbv, b2mv, bpov);
  launch_ig_pose_block_counts<KernelOps, D>(mgr, bpov, bpcv, nm);
  int64_t mm =
      P == 1
          ? nm
          : int64_t(
                KernelOps<D>::reduce(
                    mgr, bpcv.data(), int(P), tmol::portable::maximum_t<I>()));

  auto rotamer_pose_offsets = P1::empty({P});
  auto rotamer_pose_counts = P1::empty({P});
  auto& rpov = rotamer_pose_offsets.view;
  int const Bi = int(B), nki = int(nk);
  launch_ig_pose_rotamer_offsets<KernelOps, D>(mgr, r_off_p, o2nv, rpov, nki);
  launch_ig_pose_rotamer_counts<KernelOps, D>(
      mgr, rpov, rotamer_pose_counts.view, nki);

  auto block_rotamer_offsets = P2::zeros({P, mm});
  auto block_rotamer_counts = P2::zeros({P, mm});
  auto block_for_rotamer = P1::empty({nk});
  auto& brov = block_rotamer_offsets.view;
  auto& brcv = block_rotamer_counts.view;
  auto& bfrv = block_for_rotamer.view;
  auto& irv = inverse_rotamers.view;
  auto& ibv = ib.view;
  launch_ig_block_rotamer_offsets<KernelOps, D>(
      mgr, ibv, bpov, r_off_b, o2nv, brov);
  launch_ig_block_rotamer_counts<KernelOps, D>(
      mgr, ibv, bpov, bpcv, brov, rpov, brcv, Bi, nki);
  launch_ig_rotamer_blocks<KernelOps, D>(
      mgr, irv, b_for_r, p_for_r, b2mv, bpov, bfrv, Bi);
  return {
      std::move(block_pose_counts),
      std::move(rotamer_pose_counts),
      std::move(rotamer_pose_offsets),
      std::move(block_rotamer_counts),
      std::move(block_rotamer_offsets),
      std::move(block_for_rotamer),
      std::move(fixed),
      std::move(inverse_rotamers),
      std::move(old_to_new_rot),
      std::move(keep_block),
      mm,
      nk};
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
template <Device D, template <class, size_t, Device> class Pack>
struct IgNeighbors {
  Pack<int64_t, 1, D> rows;
  Pack<int32_t, 1, D> blocks;
  Pack<int64_t, 1, D> chunk_offsets, chunk_counts;
  int64_t total_chunks;
};

template <Device D, class I, template <class, size_t, Device> class Pack>
IgNeighbors<D, Pack> ig_neighbors(
    ContextManager& mgr,
    int cs,
    TView<I, 2, D> nrm,
    TView<int32_t, 3, D> adj,
    bool need_total = true) {
  using namespace pack::compiled;
  using I64 = Pack<int64_t, 1, D>;
  int const rows =
      ig_prod(nrm.size(0), nrm.size(1), "interaction-graph block dispatch");
  int const ro = ig_size(int64_t(rows) + 1, "interaction-graph row offsets");
  auto cnt = I64::zeros({int64_t(ro)});
  auto row = I64::empty({int64_t(ro)});
  launch_ig_count_neighbors<KernelOps, D>(mgr, adj, cnt.view);
  int edges = ig_size(
      ig_offsets<D>(mgr, cnt.view.data(), row.view.data(), ro),
      "interaction-graph edge dispatch");
  auto blk = Pack<int32_t, 1, D>::empty({edges});
  auto nch = I64::empty({int64_t(edges)});
  auto off = I64::empty({int64_t(edges)});
  launch_ig_fill_neighbors<KernelOps, D>(
      mgr, cs, nrm, adj, row.view, blk.view, nch.view);
  int64_t ch = 0;
  if (need_total)
    ch = ig_offsets<D>(mgr, nch.view.data(), off.view.data(), edges);
  else
    ig_scan<D>(mgr, nch.view.data(), off.view.data(), edges);
  return {std::move(row), std::move(blk), std::move(off), std::move(nch), ch};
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
      if (word < 4 && adjacency.size(0)) {
        auto bits = adjacency[pose][block];
        int64_t edge = neighbor_row_offsets[pose * max_n_molten_blocks + block];
        for (int i = 0; i < word; ++i)
          edge += pack::compiled::ig_popcount32(bits[i]);
        edge += pack::compiled::ig_popcount32(
            bits[word] & ((uint32_t(1) << (neighbor % 32)) - 1));
        return chunk_offsets[edge];
      }
    }
    return chunk_offsets[pack::compiled::ig_find_neighbor_edge(
        *this, pose, block, neighbor)];
  }
};

}  // namespace detail

template <Device D, template <class, size_t, Device> class Pack>
struct IgChunkGraph {
  Pack<int64_t, 1, D> nb_row_off;
  Pack<int32_t, 1, D> nb_blks;
  Pack<int64_t, 1, D> nb_ch_off, ch_off;
  int64_t n_2b = 0;
  Pack<int32_t, 3, D> adjacency;
};

namespace detail {
template <class T, class = void>
struct empty_adj_pack {
  static T make() { return T::zeros({0, 0, 0}); }
};
template <class T>
struct empty_adj_pack<T, std::void_t<decltype(T{})>> {
  static T make() { return T{}; }
};
}  // namespace detail

template <Device D, class I, template <class, size_t, Device> class Pack>
IgChunkGraph<D, Pack> build_ig_chunk_graph(
    ContextManager& mgr,
    int cs,
    TView<int32_t, 2, D> inds,
    TView<int64_t, 1, D> keep_r,
    RetainedTopology<D, I, Pack> const& ret) {
  using namespace pack::compiled;
  using I64 = Pack<int64_t, 1, D>;
  using Adj = Pack<int32_t, 3, D>;
  TView<int64_t, 1, D> const o2n = ret.old_to_new_rot.view;
  TView<I, 1, D> const blk = ret.block_for_rotamer.view;
  TView<I, 2, D> const cnts = ret.block_rotamer_counts.view;
  TView<I, 2, D> const offs = ret.block_rotamer_offsets.view;
  int64_t const P = cnts.size(0), mm = ret.max_molten_blocks;
  int const rows = detail::ig_prod(P, mm, "retained IG neighbor rows");
  // An empty first page establishes retained numbering with zero CSR edges.
  if (!inds.size(1)) {
    return {
        I64::zeros({int64_t(rows) + 1}),
        Pack<int32_t, 1, D>::empty({0}),
        I64::empty({0}),
        I64::empty({0}),
        0,
        detail::empty_adj_pack<Adj>::make()};
  }
  int64_t const words = (mm + 31) / 32;
  bool const dense = mm <= 1024 && int64_t(rows) * words <= (1 << 20);
  auto adj =
      dense ? Adj::zeros({P, mm, words}) : detail::empty_adj_pack<Adj>::make();
  TView<int32_t, 3, D> const adj_v = adj.view;
  int ne = detail::ig_size(inds.size(1), "build_ig sparse entries");
  LAUNCH_BOX_128;
  // Both passes need only one mark per run within a retained chunk.
  auto visit = [=] TMOL_DEVICE_FUNC(int idx, auto mark) {
    int const p = inds[0][idx], r1 = inds[1][idx], r2 = inds[2][idx];
    if (!keep_r[r1] || !keep_r[r2]) return;
    int const br1 = o2n[r1], br2 = o2n[r2], mb1 = blk[br1], mb2 = blk[br2];
    if (mb1 == mb2) return;
    auto const b = ig_chunk(br2 - offs[p][mb2], cnts[p][mb2], cs);
    if (b.offset && idx && inds[1][idx - 1] == r1 && inds[2][idx - 1] == r2 - 1
        && keep_r[r2 - 1])
      return;
    auto const a = ig_chunk(br1 - offs[p][mb1], cnts[p][mb1], cs);
    mark(p, mb1, mb2, a, b);
  };
  auto nb = [&]() -> detail::IgNeighbors<D, Pack> {
    if (dense) {
      KernelOps<D>::template forall_independent<launch_t>(
          mgr, ne, [=] TMOL_DEVICE_FUNC(int idx) {
            visit(idx, [&](int p, int mb1, int mb2, IgChunk, IgChunk) {
              KernelOps<D>::bitwise_or(
                  adj_v[p][mb1][mb2 / 32], int32_t(uint32_t(1) << (mb2 % 32)));
              KernelOps<D>::bitwise_or(
                  adj_v[p][mb2][mb1 / 32], int32_t(uint32_t(1) << (mb1 % 32)));
            });
          });

      return detail::ig_neighbors<D, I, Pack>(mgr, cs, cnts, adj_v);
    }
    auto pair_at = [=] TMOL_DEVICE_FUNC(int idx) {
      auto const a = inds[1][idx], b = inds[2][idx];
      if (!keep_r[a] || !keep_r[b]) return IgPair{0, 0};
      int const first = int(inds[0][idx] * mm);
      return IgPair{first + int(blk[o2n[a]]), first + int(blk[o2n[b]])};
    };
    auto [row, blocks] = ig_observed_neighbors<KernelOps, D, Pack>(
        mgr, rows, int(mm), ne, pair_at);
    int const edges = blocks.view.size(0);
    auto nch = I64::empty({edges}), off = I64::empty({edges});
    launch_ig_count_chunk_pairs<KernelOps, D>(
        mgr, cs, cnts, row.view, blocks.view, nch.view);
    int64_t const total =
        detail::ig_offsets<D>(mgr, nch.view.data(), off.view.data(), edges);
    return {
        std::move(row),
        std::move(blocks),
        std::move(off),
        std::move(nch),
        total};
  }();
  int const nct = detail::ig_size(nb.total_chunks, "build_ig chunk pairs");
  auto ch_adj = I64::zeros({nct});
  auto ch_off = I64::empty({nct});
  TView<int64_t, 1, D> const ch_adj_v = ch_adj.view;
  detail::IgEdges<D> const edges{
      nb.rows.view, nb.blocks.view, nb.chunk_offsets.view, adj_v, int(mm)};
  KernelOps<D>::template forall_independent<launch_t>(
      mgr, ne, [=] TMOL_DEVICE_FUNC(int idx) {
        visit(idx, [&](int p, int mb1, int mb2, IgChunk a, IgChunk b) {
          int64_t const size = int64_t(a.size) * b.size;
          KernelOps<D>::store_idempotent(
              ch_adj_v[edges.chunk_start(p, mb1, mb2) + a.pair(b)], size);
          KernelOps<D>::store_idempotent(
              ch_adj_v[edges.chunk_start(p, mb2, mb1) + b.pair(a)], size);
        });
      });

  int64_t const n_2b =
      detail::ig_chunk_offsets<D>(mgr, ch_adj.view, ch_off.view, nct);
  if constexpr (D == Device::CPU) {
    return {
        std::move(nb.rows),
        std::move(nb.blocks),
        std::move(nb.chunk_offsets),
        std::move(ch_off),
        n_2b,
        std::move(adj)};
  } else {
    return {
        std::move(nb.rows),
        std::move(nb.blocks),
        std::move(nb.chunk_offsets),
        std::move(ch_off),
        n_2b,
        detail::empty_adj_pack<Adj>::make()};
  }
}

template <
    Device D,
    class Real,
    class AccReal,
    class I,
    template <class, size_t, Device> class Pack>
void accumulate_build_ig_entries(
    ContextManager& mgr,
    int cs,
    TView<int32_t, 2, D> inds,
    TView<Real, 1, D> vals,
    TView<int32_t, 1, D> b_for_r,
    TView<int64_t, 1, D> keep_r,
    RetainedTopology<D, I, Pack> const& ret,
    IgChunkGraph<D, Pack> const& g,
    TView<AccReal, 1, D> bg,
    TView<AccReal, 1, D> e1b,
    TView<AccReal, 1, D> e2b) {
  int ne = detail::ig_size(inds.size(1), "build_ig accumulate entries");
  if (!ne) return;
  using Acc = score::common::accumulate<D, AccReal>;
  TView<int64_t, 2, D> const kb = ret.keep_block.view;
  TView<int64_t, 2, D> const fix = ret.fixed.view;
  TView<int64_t, 1, D> const o2n = ret.old_to_new_rot.view;
  TView<I, 1, D> const blk = ret.block_for_rotamer.view;
  TView<I, 2, D> const cnts = ret.block_rotamer_counts.view;
  TView<I, 2, D> const offs = ret.block_rotamer_offsets.view;
  TView<int64_t, 1, D> const ch_off = g.ch_off.view;
  TView<int64_t, 1, D> const ro = g.nb_row_off.view;
  TView<int64_t, 1, D> const co = g.nb_ch_off.view;
  detail::IgEdges<D> const edges{
      ro, g.nb_blks.view, co, g.adjacency.view, int(ret.max_molten_blocks)};
  auto accum = [=] TMOL_DEVICE_FUNC(int idx) {
    AccReal const val = AccReal(vals[idx]);
    if (val == 0) return;
    int const p = inds[0][idx], r1 = inds[1][idx], r2 = inds[2][idx];
    int const b1 = b_for_r[r1], b2 = b_for_r[r2];
    bool const kb1 = kb[p][b1] != 0, kb2 = kb[p][b2] != 0;
    if (!kb1 && !kb2) {
      if (r1 == fix[p][b1] && r2 == fix[p][b2]) Acc::add(bg[p], val);
      return;
    }
    if (kb1 != kb2) {
      int const mr = kb1 ? r1 : r2, fr = kb1 ? r2 : r1, fb = kb1 ? b2 : b1;
      if (keep_r[mr] && fr == fix[p][fb]) Acc::add(e1b[o2n[mr]], val);
      return;
    }
    if (!keep_r[r1] || !keep_r[r2]) return;
    int const br1 = int(o2n[r1]), br2 = int(o2n[r2]);
    if (b1 == b2) {
      Acc::add(e1b[br1], val);
      return;
    }
    int const mb1 = int(blk[br1]), mb2 = int(blk[br2]);
    auto const a = pack::compiled::ig_chunk(
        br1 - int(offs[p][mb1]), int(cnts[p][mb1]), cs);
    auto const b = pack::compiled::ig_chunk(
        br2 - int(offs[p][mb2]), int(cnts[p][mb2]), cs);
    int64_t const ij = ch_off[edges.chunk_start(p, mb1, mb2) + a.pair(b)];
    int64_t const ji = ch_off[edges.chunk_start(p, mb2, mb1) + b.pair(a)];
    Acc::add(e2b[ij + a.entry(b)], val);
    Acc::add(e2b[ji + b.entry(a)], val);
  };
  if constexpr (D == Device::CPU) {
    int const np = int(cnts.size(0));
    if (np == 1 && ne >= 32768 && detail::ig_host_threads() > 1) {
      // Group contiguous runs by unique cell owner to preserve serial order.
      constexpr int buckets = 64;
      std::vector<std::pair<int, int>> runs[buckets];
      int prev = -1, start = 0;
      for (int i = 0; i < ne; ++i) {
        int const a = b_for_r[inds[1][i]], b = b_for_r[inds[2][i]];
        bool const ka = kb[0][a], kbb = kb[0][b];
        int const own =
            (ka ? (kbb ? std::min(a, b) : a) : (kbb ? b : 0)) % buckets;
        if (own != prev) {
          if (prev >= 0) runs[prev].emplace_back(start, i);
          start = i;
          prev = own;
        }
      }
      runs[prev].emplace_back(start, ne);
      KernelOps<D>::foreach_pose_range(buckets, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b)
          for (auto [first, last] : runs[b])
            for (int i = first; i < last; ++i) accum(i);
      });
      return;
    }
    if (np >= 2 && ne >= 4096) {
      KernelOps<D>::foreach_pose_range(np, [&](int p0, int p1) {
        for (int i = 0; i < ne; ++i) {
          int const p = inds[0][i];
          if (p >= p0 && p < p1) accum(i);
        }
      });
      return;
    }
  }
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(mgr, ne, accum);
}

template <
    Device D,
    class Real,
    class I,
    template <class, size_t, Device> class Pack>
struct CompleteInteractionGraph {
  RetainedTopology<D, I, Pack> retained;
  IgChunkGraph<D, Pack> graph;
  Pack<Real, 1, D> background, energy1b, energy2b;
};

// Both adapters use the same pruning, topology, accumulation and rounding.
template <
    Device D,
    class Real,
    class I,
    template <class, size_t, Device> class Pack,
    class Inputs>
CompleteInteractionGraph<D, Real, I, Pack> build_complete_ig(
    ContextManager& mgr,
    Inputs const& in,
    int cs,
    bool bump_check,
    int64_t n_unique,
    bool wide_cuda,
    bool validate_entries) {
  using namespace pack::compiled;
  auto nrp = in.template v<I, 1>(0, {-1});
  int64_t const P = nrp.size(0);
  auto rop = in.template v<I, 1>(1, {P});
  auto nrb = in.template v<I, 2>(2, {P, -1});
  int64_t const B = nrb.size(1);
  auto rob = in.template v<I, 2>(3, {P, B});
  auto pfr = in.template v<I, 1>(4, {-1});
  int64_t const R = pfr.size(0);
  auto bfr = in.template v<int32_t, 1>(5, {R});
  auto inds = in.template v<int32_t, 2>(6, {3, -1});
  int64_t const n_entries = inds.size(1);
  auto vals = in.template v<Real, 1>(7, {n_entries});
  int ne = detail::ig_size(n_entries, "build_ig sparse entries");

  if (validate_entries && ne > 0) {
    auto flags = Pack<int32_t, 1, D>::zeros({1});
    TView<int32_t, 1, D> const fv = flags.view;
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, ne, [=] TMOL_DEVICE_FUNC(int idx) {
          int const p = inds[0][idx], r1 = inds[1][idx], r2 = inds[2][idx];
          Real const v = vals[idx];
          if (!(v == v) || v - v != Real(0) || p < 0 || p >= P || r1 < 0
              || r1 >= R || r2 < 0 || r2 >= R) {
            KernelOps<D>::bitwise_or(fv[0], 1);
            return;
          }
          if (pfr[r1] != p || pfr[r2] != p) KernelOps<D>::bitwise_or(fv[0], 2);
          if (r1 != r2 && bfr[r1] == bfr[r2])
            KernelOps<D>::bitwise_or(fv[0], 4);
        });
    int32_t f = detail::ig_read1<D>(mgr, flags.view.data());
    static constexpr const char* kErrs[] = {
        "invalid energy or sparse conformer index",
        "sparse entries cannot join different poses",
        "sparse entries cannot join distinct alternatives of one block"};
    for (int b = 0; b < 3; ++b)
      if (f & (1 << b)) throw std::invalid_argument(kErrs[b]);
  }

  auto kr = Pack<int64_t, 1, D>::full({R}, int64_t(!bump_check));
  if (bump_check) {
    auto [lo, hi] = prepare_ig_bump_bounds<KernelOps, D, Real, I, Pack>(
        mgr, cs, nrb, rob, pfr, bfr, inds, vals, n_unique);
    launch_ig_keep_rotamers<KernelOps, D>(
        mgr, pfr, bfr, lo.view, hi.view, kr.view);
  }

  auto ret = compute_retained_topology<D, I, Pack>(
      mgr, nrb, rob, rop, pfr, bfr, kr.view);
  auto g = build_ig_chunk_graph<D, I, Pack>(mgr, cs, inds, kr.view, ret);

  int64_t const nk = ret.n_kept_rotamers, n2b = g.n_2b;
  bool const wide =
      wide_cuda && D == Device::CUDA && std::is_same_v<Real, float>;
  using Out = Pack<Real, 1, D>;
  auto mk = [=](int64_t n) { return wide ? Out::empty({n}) : Out::zeros({n}); };
  auto bg = mk(P), e1b = mk(nk), e2b = mk(n2b);
  auto run_acc = [&](auto& b, auto& s1, auto& s2) {
    accumulate_build_ig_entries(
        mgr, cs, inds, vals, bfr, kr.view, ret, g, b.view, s1.view, s2.view);
  };
  if (wide) {
    using W = Pack<double, 1, D>;
    auto wb = W::zeros({P}), w1 = W::zeros({nk}), w2 = W::zeros({n2b});
    run_acc(wb, w1, w2);
    Real *db = bg.view.data(), *d1 = e1b.view.data(), *d2 = e2b.view.data();
    const double *sb = wb.view.data(), *s1 = w1.view.data(),
                 *s2 = w2.view.data();
    int nt = detail::ig_size(P + nk + n2b, "build_ig wide cast");
    LAUNCH_BOX_128;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, nt, [=] TMOL_DEVICE_FUNC(int i) {
          int64_t idx = i;
          if (idx < P)
            db[idx] = float(sb[idx]);
          else if (idx < P + nk)
            d1[idx - P] = float(s1[idx - P]);
          else
            d2[idx - P - nk] = float(s2[idx - P - nk]);
        });
  } else {
    run_acc(bg, e1b, e2b);
  }
  return CompleteInteractionGraph<D, Real, I, Pack>{
      std::move(ret),
      std::move(g),
      std::move(bg),
      std::move(e1b),
      std::move(e2b)};
}

template <Device D, template <class, size_t, Device> class Pack>
struct StreamNeighborsResult {
  Pack<int64_t, 1, D> nb_row;
  Pack<int32_t, 1, D> nb_blk;
  Pack<int64_t, 1, D> nb_ch_off, nb_bs_off;
  Pack<int32_t, 1, D> ch_adj;
};

template <Device D, class I, template <class, size_t, Device> class Pack>
StreamNeighborsResult<D, Pack> stream_ig_finalize_neighbors(
    ContextManager& mgr, int cs, TView<I, 2, D> nrm, TView<int32_t, 3, D> adj) {
  using I64 = Pack<int64_t, 1, D>;
  auto nb = detail::ig_neighbors<D, I, Pack>(mgr, cs, nrm, adj, false);
  int const edges = int(nb.blocks.view.size(0));
  auto ncw = I64::empty({edges}), bso = I64::empty({edges});
  pack::compiled::launch_ig_count_chunk_words<KernelOps, D>(
      mgr, nb.chunk_counts.view, ncw.view);
  int64_t nw =
      detail::ig_offsets<D>(mgr, ncw.view.data(), bso.view.data(), edges);
  auto ca = Pack<int32_t, 1, D>::zeros({nw});
  return {
      std::move(nb.rows),
      std::move(nb.blocks),
      std::move(nb.chunk_offsets),
      std::move(bso),
      std::move(ca)};
}

template <Device D, template <class, size_t, Device> class Pack>
struct StreamChunksResult {
  Pack<int64_t, 1, D> ch_off;
  int64_t n_2b = 0;
};

template <Device D, class I, template <class, size_t, Device> class Pack>
StreamChunksResult<D, Pack> stream_ig_finalize_chunks(
    ContextManager& mgr,
    int cs,
    TView<I, 2, D> nrm,
    TView<int64_t, 1, D> row,
    TView<int32_t, 1, D> blk,
    TView<int64_t, 1, D> nco,
    TView<int64_t, 1, D> bso,
    TView<int32_t, 1, D> cadj,
    bool overwrite_nb_ch_off) {
  using namespace pack::compiled;
  using I64 = Pack<int64_t, 1, D>;
  int edges =
      detail::ig_size(blk.size(0), "streaming interaction-graph edge dispatch");
  int64_t n_cp = 0;
  if (overwrite_nb_ch_off) {
    // Torch callers may supply an unrelated output buffer.
    auto nch = I64::empty({edges});
    launch_ig_count_chunk_pairs<KernelOps, D>(mgr, cs, nrm, row, blk, nch.view);
    n_cp = detail::ig_offsets<D>(mgr, nch.view.data(), nco.data(), edges);
  } else if (edges) {
    // The immutable prefix already accounts for all but the last edge.
    auto term = I64::empty({1});
    TView<int64_t, 1, D> const out = term.view;
    LAUNCH_BOX_32;
    KernelOps<D>::template forall<launch_t>(mgr, 1, [=] TMOL_DEVICE_FUNC(int) {
      int const last = edges - 1, r = ig_row_for_edge(row, last);
      int const p = r / nrm.size(1);
      int64_t const l = (nrm[p][r % nrm.size(1)] - 1) / cs + 1;
      int64_t const rt = (nrm[p][blk[last]] - 1) / cs + 1;
      out[0] = nco[last] + l * rt;
    });
    n_cp = detail::ig_read1<D>(mgr, out.data());
  }
  int n_cpd = detail::ig_size(n_cp, "stream chunk pairs");
  auto sz = I64::zeros({n_cp});
  auto coff = I64::empty({n_cp});
  launch_ig_fill_chunk_pair_sizes<KernelOps, D>(
      mgr, cs, nrm, row, blk, nco, bso, cadj, sz.view);
  int64_t n2b = detail::ig_chunk_offsets<D>(mgr, sz.view, coff.view, n_cpd);
  return {std::move(coff), n2b};
}

template <
    Device D,
    template <class, size_t, Device> class Pack,
    class Inputs,
    class ParallelFor>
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
  auto pn = in.template v<I, 1>(0, {-1});
  int64_t const P = pn.size(0);
  auto np = in.template v<I, 1>(1, {P});
  auto op = in.template v<I, 1>(2, {P});
  auto nr = in.template v<I, 2>(3, {P, -1});
  int64_t const res = nr.size(1);
  auto ob = in.template v<I, 2>(4, {P, res});
  auto rr = in.template v<I, 1>(5, {-1});
  int64_t const R = rr.size(0);
  int64_t const pr = detail::ig_prod(P, res, "anneal poses*res");
  auto row = in.template v<int64_t, 1>(6, {pr + 1});
  auto nb = in.template v<I, 1>(7, {-1});
  int64_t const E = nb.size(0);
  auto nc = in.template v<int64_t, 1>(8, {E});
  auto co = in.template v<int64_t, 1>(9, {-1});
  auto e1 = in.template v<float, 1>(10, {R});
  auto e2 = in.template v<float, 1>(11, {-1});

  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    check(
        max_rotamers >= 0 && max_rotamers <= INT32_MAX / 2,
        "CUDA annealer rotamer maximum exceeds dispatch capacity");
    constexpr size_t phases = 3 * sizeof(uint64_t);
    size_t const bytes = seeds.size_bytes();
    bool const per_pose = P > 1 && bytes == size_t(P) * phases;
    check(
        seeds.data && (per_pose || bytes == phases)
            && reinterpret_cast<uintptr_t>(seeds.data) % alignof(uint64_t) == 0,
        "anneal CUDA requires three aligned phase seeds, shared or per pose");
    (void)cpu_threads;
    (void)parallel_for;
    AnnealerTrajectoryCounts cnt{int(n_trajectories)};
    auto sc = Pack<float, 2, D>::empty({P, cnt.final});
    auto asg = Pack<int32_t, 3, D>::zeros({P, cnt.final, res});
    auto mk_ws = [&](void* d, int64_t sz) {
      return CudaAnnealerWorkspace(P, res, R, nb.size(0), d, sz, cnt.high);
    };
    size_t wb = size_t(mk_ws(nullptr, -1).bytes);
    auto wbuf = Pack<uint8_t, 1, D>::empty({int64_t(wb)});
    auto ws = mk_ws(wbuf.view.data(), wb);
    auto cs32 = int32_t(chunk_size);
    auto rev = ws.reverse_offsets;
    CudaInteractionGraph<D, int, float> g{
        pn, np, op, nr, ob, rr, cs32, row, nb, nc, rev, co, e1, e2};
    auto* sd = static_cast<uint64_t const*>(seeds.data);
    auto st = detail::tu_cuda_stream();
    if (chunk_size == 16)
      run_cuda_annealer<16>(st, g, sd, ws, sc.view, asg.view, per_pose);
    else if (chunk_size == 32)
      run_cuda_annealer<32>(st, g, sd, ws, sc.view, asg.view, per_pose);
    else
      run_cuda_annealer<0>(st, g, sd, ws, sc.view, asg.view, per_pose);
    return {std::move(sc), std::move(asg)};
#else
    throw std::runtime_error(
        "CUDA run_anneal_core called without CUDA support");
#endif
  } else {
#ifndef __CUDACC__
    (void)max_rotamers;
    uint64_t seed;
    check(
        seeds.data && seeds.size_bytes() == sizeof(seed),
        "anneal CPU requires an 8-byte seed");
    std::memcpy(&seed, seeds.data, sizeof(seed));
    AnnealerTrajectoryCounts cnt(int(n_trajectories), true);
    bool const funnel = cpu_threads >= FunnelSchedule::min_cpu_threads;
    int fn = funnel ? cnt.final : 1;
    auto sc = Pack<float, 2, D>::zeros({P, fn});
    auto asg = Pack<int32_t, 3, D>::zeros({P, fn, res}),
         cur = Pack<int32_t, 3, D>::zeros({funnel ? 0 : P, 1, res});
    auto rscr = Pack<int32_t, 1, D>::zeros({funnel ? 0 : R});
    CpuInteractionGraph g0{nr, ob, row, nc, co, nb, e1, e2, int(chunk_size)};
    CpuAnnealerContext c{
        g0, pn, np, op, rr, rscr.view, sc.view, cur.view, asg.view};
    if (funnel) {
      size_t wb = size_t(CpuFunnelWorkspace(P, res, cnt.high).bytes);
      auto wbuf = Pack<uint8_t, 1, D>::empty({int64_t(wb)});
      CpuFunnelWorkspace ws(P, res, cnt.high, wbuf.view.data(), wb);
      run_cpu_funnel(c, ws, seed, parallel_for);
    } else {
      run_cpu_annealer(c, seed);
    }
    return {std::move(sc), std::move(asg)};
#else
    throw std::runtime_error("CPU run_anneal_core called from CUDA TU");
#endif
  }
}

}  // namespace tmol::kernels
