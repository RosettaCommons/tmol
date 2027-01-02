#pragma once
// Same-revision C++ entry points for packing from sparse rotamer energies.
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/pack_ig.hh>

#include <array>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace tmol::kernels {

// Host prefixes for pose-major blocks with contiguous rotamer numbering.
// Callers already holding the six layout tensors can bypass this step.
struct PackingLayout {
  std::vector<int32_t> n_pose, start_pose, n_block, start_block, pose, block;

  PackingLayout(int poses, std::vector<int32_t> counts)
      : n_block(std::move(counts)) {
    check(poses > 0 && n_block.size() % poses == 0, "invalid packing layout");
    auto width = score::common::checked_dispatch_size(
                     n_block.size(), "packing block count")
                 / poses;
    n_pose.reserve(poses);
    start_pose.reserve(poses);
    start_block.reserve(n_block.size());
    int total = 0;
    for (int p = 0; p < poses; ++p) {
      start_pose.push_back(total);
      for (int b = 0; b < width; ++b) {
        int n = n_block[p * width + b];
        check(n >= 0 && n <= INT32_MAX - total, "invalid rotamer count");
        start_block.push_back(total);
        pose.insert(pose.end(), n, p);
        block.insert(block.end(), n, b);
        total += n;
      }
      n_pose.push_back(total - start_pose.back());
    }
  }

  std::array<TensorRef, 8> inputs(TensorRef indices, TensorRef energies) {
    int64_t p = n_pose.size(), b = n_block.size() / p, r = pose.size();
    return {
        {{n_pose.data(), {p}, 1, DType::I32},
         {start_pose.data(), {p}, 1, DType::I32},
         {n_block.data(), {p, b}, 2, DType::I32},
         {start_block.data(), {p, b}, 2, DType::I32},
         {pose.data(), {r}, 1, DType::I32},
         {block.data(), {r}, 1, DType::I32},
         indices,
         energies}};
  }
};

// Build once on the selected device. The result owns its storage and can be
// reused with different seeds. Use the same stream until the build completes.
template <Device D>
class PreparedPacking {
  int width;
  using Table = CompleteInteractionGraph<D, float, int32_t, OwnedPack>;

  template <typename T, size_t N>
  static TensorRef borrow(OwnedPack<T, N, D>& p) {
    static_assert(N <= 6);
    TensorRef ref{p.storage.get(), {}, N, ElemSpec<T>::dtype};
    for (size_t i = 0; i < N; ++i) ref.shape[i] = p.view.size(i);
    return ref;
  }

  PreparedPacking(
      TensorSpan inputs, int chunk_size, bool bump_check, bool stream)
      : width(chunk_size) {
    check(
        inputs.size() == 8 && width > 0,
        "invalid packing inputs or chunk size");
    ContextManager mgr;
    table = build_complete_ig<D, float, int32_t, OwnedPack>(
        mgr, Views<D>{inputs}, width, bump_check, 0, true, true);
    if (!stream) release_scratch();
  }
  void release_scratch() {
    table.retained.old_to_new_rot = {};
    table.retained.keep_block = {};
    table.graph.adjacency = {};
  }

 public:
  Table table;
  PreparedPacking(TensorSpan inputs, int chunk_size, bool bump_check = false)
      : PreparedPacking(inputs, chunk_size, bump_check, false) {}

  // Replay the unpruned layout with the same block, chunk and energy kernels
  // as the device adapters. Only one sparse page is borrowed at a time.
  template <class Read>
  static PreparedPacking stream(TensorSpan inputs, int width, Read read) {
    static_assert(D == Device::CPU);
    check(
        inputs.size() == 8 && !inputs[6].numel(),
        "expected empty initial page");
    PreparedPacking result(inputs, width, false, true);
    auto& t = result.table;
    Views<D> in{inputs};
    auto counts = in.template v<int32_t, 2>(2, {-1, -1});
    auto p = counts.size(0);
    auto pfr = in.template v<int32_t, 1>(4, {-1});
    auto molten = t.retained.block_rotamer_counts.view;
    ContextManager mgr;
    auto [adj, mapping] =
        stream_ig_initialize<D, int32_t, OwnedPack>(mgr, counts, molten);
    IgEntryContext<D, int32_t> c{};
    c.orig_block_to_molten = mapping.view;
    c.block_ind_for_rot = in.template v<int32_t, 1>(5, {pfr.size(0)});
    c.rot_offset_for_block = in.template v<int32_t, 2>(3, {p, counts.size(1)});
    c.block_adjacency = adj.view;
    c.n_bc_rots_for_molten_block = molten;
    c.max_n_molten_blocks = int(molten.size(1));
    c.chunk_size = width;
    uint64_t expected = 0;
    auto replay = [&](int pass, auto process) {
      TensorRef page[2];
      uint64_t entries = 0;
      while (read(pass, page)) {
        Views<D> v{{page, 2}};
        c.sparse_inds = v.template v<int32_t, 2>(0, {3, -1});
        if (pass == 2)
          c.sparse_energies =
              v.template v<float, 1>(1, {c.sparse_inds.size(1)});
        validate_ig_entries<D, float, int32_t, OwnedPack>(
            mgr,
            p,
            pfr,
            c.block_ind_for_rot,
            c.sparse_inds,
            c.sparse_energies,
            pass != 2);
        if (pass) check_support(c, pass == 2);
        entries += c.sparse_inds.size(1);
        process();
      }
      if (!pass) expected = entries;
      check(entries == expected, "sparse packing replay changed entry count");
    };
    LAUNCH_BOX_128;
    replay(0, [&] { run_ig_note<D, launch_t, false>(mgr, c); });
    auto nb = stream_ig_finalize_neighbors<D, int32_t, OwnedPack>(
        mgr, width, molten, adj.view);
    c.neighbor_row_offsets = nb.nb_row.view;
    c.neighbor_blocks = nb.nb_blk.view;
    c.neighbor_chunk_bitset_offsets = nb.nb_bs_off.view;
    c.chunk_adjacency = nb.ch_adj.view;
    replay(1, [&] { run_ig_note<D, launch_t, true>(mgr, c); });
    auto chunks = stream_ig_finalize_chunks<D, int32_t, OwnedPack>(
        mgr,
        width,
        molten,
        nb.nb_row.view,
        nb.nb_blk.view,
        nb.nb_ch_off.view,
        nb.nb_bs_off.view,
        nb.ch_adj.view,
        false);
    t.graph = {
        std::move(nb.nb_row),
        std::move(nb.nb_blk),
        std::move(nb.nb_ch_off),
        std::move(chunks.ch_off),
        chunks.n_2b,
        std::move(adj)};
    nb = {};  // Release the chunk bitsets before allocating two-body energies.
    t.energy2b = OwnedPack<float, 1, D>::zeros({chunks.n_2b});
    c.neighbor_chunk_offset_offsets = t.graph.nb_ch_off.view;
    c.chunk_offsets = t.graph.ch_off.view;
    auto kept = OwnedPack<int64_t, 1, D>::full({pfr.size(0)}, 1);
    replay(2, [&] {
      accumulate_build_ig_entries(
          mgr,
          width,
          c.sparse_inds,
          c.sparse_energies,
          c.block_ind_for_rot,
          kept.view,
          t.retained,
          t.graph,
          t.background.view,
          t.energy1b.view,
          t.energy2b.view);
    });
    result.release_scratch();
    return result;
  }

  auto anneal(
      TensorRef seeds,
      int trajectories = pack::compiled::AnnealerTrajectoryCounts::default_high,
      bool allow_metal = false) {
    auto inputs = std::apply(
        [](auto&... p) { return std::array{borrow(p)...}; },
        table.annealing_inputs());
    return run_anneal_core<D, OwnedPack>(
        table.retained.n_kept_rotamers,
        width,
        trajectories,
        Views<D>{{inputs.data(), inputs.size()}},
        seeds,
        allow_metal);
  }

 private:
  // A faulty replay must not index outside the graph built by earlier passes.
  static void check_support(IgEntryContext<D, int32_t> const& c, bool chunks) {
    using namespace pack::compiled;
    for (int i = 0; i < c.sparse_inds.size(1); ++i) {
      if (repeated_ig_support(c, i, chunks)) continue;
      int p = c.sparse_inds[0][i];
      auto x = ig_endpoint(c, p, i, 1), y = ig_endpoint(c, p, i, 2);
      if (!x.distinct_molten(y)) continue;
      auto bits = c.block_adjacency[p][x.molten][y.molten / 32];
      check(bits & (uint32_t(1) << (y.molten % 32)), "missing replay block");
      if (chunks) {
        auto off = c.neighbor_chunk_offset_offsets[x.edge(c, p, y)];
        auto pair = x.chunk(c, p).pair(y.chunk(c, p));
        check(c.chunk_offsets[off + pair] >= 0, "missing replay chunk");
      }
    }
  }
};
}  // namespace tmol::kernels
