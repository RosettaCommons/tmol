#pragma once

// Caller-owned sparse topology stages. Prefix sums and dynamic storage are
// owned by the execution adapter. Count/bitset buffers start at zero; molten
// maps and absent chunks use -1. Preserve directed-edge and partial-chunk
// order.
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <cstdint>
#include <utility>

namespace tmol::pack::compiled {

// A row is a global index (pose * width + local block, or a global rotamer).
// The checked int32 row domain leaves the sign bit free for an invalid key.
struct IgPair {
  int first, second;
  TMOL_HOST_DEVICE_FUNC int64_t key() const {
    return (int64_t(first) << 32) | uint32_t(second);
  }
};

template <
    template <Device> class Ops,
    Device D,
    template <typename, size_t, Device> class Pack,
    class Ctx,
    class PairAt>
auto ig_observed_neighbors(
    Ctx& mgr, int rows, int width, int entries, PairAt pair_at)
    -> std::pair<Pack<int64_t, 1, D>, Pack<int32_t, 1, D>> {
  using Wide = Pack<int64_t, 1, D>;
  using Narrow = Pack<int32_t, 1, D>;
  auto row_offsets = Wide::zeros({int64_t(rows) + 1});
  if (!entries || !rows)
    return std::make_pair(std::move(row_offsets), Narrow::empty({0}));

  // Sort canonical edges first. Only distinct supported edges (not every
  // rotamer/term observation) need two directed slots in the final sort.
  auto start = Narrow::zeros({1});
  auto sort = [&](auto& keys, int n) {
    Ops<D>::segmented_sort(
        mgr,
        keys.view.data(),
        n,
        start.view.data(),
        1,
        portable::less_t<int64_t>());
  };
  LAUNCH_BOX_128;
  auto directed = [&]() -> Wide {
    auto keys = Wide::empty({entries});
    auto const kv = keys.view;
    Ops<D>::template forall_independent<launch_t>(
        mgr, entries, [=] TMOL_DEVICE_FUNC(int i) {
          auto const [a, b] = pair_at(i);
          kv[i] = a == b ? -1 : (a < b ? IgPair{a, b} : IgPair{b, a}).key();
        });
    sort(keys, entries);
    auto prefix = Wide::empty({entries});
    auto const pv = prefix.view;
    Ops<D>::template forall_independent<launch_t>(
        mgr, entries, [=] TMOL_DEVICE_FUNC(int i) {
          pv[i] = kv[i] >= 0 && (!i || kv[i] != kv[i - 1]);
        });
    auto const unique =
        Ops<D>::template scan_and_return_total<portable::scan_type::exclusive>(
            mgr, pv.data(), pv.data(), entries, portable::plus_t<int64_t>());
    int const edges =
        score::common::checked_dispatch_product(unique, 2, "observed IG edges");
    auto result = Wide::empty({edges});
    auto const dv = result.view;
    Ops<D>::template forall_independent<launch_t>(
        mgr, entries, [=] TMOL_DEVICE_FUNC(int i) {
          int64_t const key = kv[i];
          if (key < 0 || (i && kv[i - 1] == key)) return;
          int64_t const dest = 2 * pv[i];
          dv[dest] = key;
          dv[dest + 1] = IgPair{int(uint32_t(key)), int(key >> 32)}.key();
        });
    return result;
  }();
  int const edges = directed.view.size(0);
  auto blocks = Narrow::empty({edges});
  if (edges) {
    sort(directed, edges);
    auto const dv = directed.view;
    auto const bv = blocks.view;
    auto const rv = row_offsets.view;
    // The lower bound of each row in the sorted edges is exactly its degree
    // prefix. This also handles empty rows without a histogram or atomics.
    Ops<D>::template forall_independent<launch_t>(
        mgr, rows, [=] TMOL_DEVICE_FUNC(int r) {
          int lo = 0, hi = edges;
          while (lo < hi) {
            int const mid = lo + (hi - lo) / 2;
            if ((dv[mid] >> 32) < r)
              lo = mid + 1;
            else
              hi = mid;
          }
          rv[r] = lo;
          if (!r) rv[rows] = edges;
        });
    Ops<D>::template forall_independent<launch_t>(
        mgr, edges, [=] TMOL_DEVICE_FUNC(int i) {
          bv[i] = int(uint32_t(dv[i])) % width;
        });
  }
  return std::make_pair(std::move(row_offsets), std::move(blocks));
}

template <class View>
TMOL_HOST_DEVICE_FUNC int64_t ig_row_for_edge(View row_offsets, int edge) {
  int64_t lower = 0, upper = row_offsets.size(0) - 1;
  while (lower < upper) {
    int64_t const middle = lower + (upper - lower) / 2;
    if (row_offsets[middle + 1] <= edge)
      lower = middle + 1;
    else
      upper = middle;
  }
  return lower;
}

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Counts,
    class Map>
void launch_ig_initialize_pose(
    Ctx& mgr, Counts n_rots_for_block, Map orig_block_to_molten) {
  int const n_poses = n_rots_for_block.size(0);
  int const max_n_blocks = n_rots_for_block.size(1);
  LAUNCH_BOX_32;
  auto initialize_pose = ([=] TMOL_DEVICE_FUNC(int pose) {
    int molten = 0;
    for (int block = 0; block < max_n_blocks; ++block) {
      if (n_rots_for_block[pose][block] > 1)
        orig_block_to_molten[pose][block] = molten++;
    }
  });
  Ops<D>::template forall<launch_t>(mgr, n_poses, initialize_pose);
}

TMOL_HOST_DEVICE_FUNC int ig_popcount32(uint32_t x) {
#ifdef __CUDA_ARCH__
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}

TMOL_HOST_DEVICE_FUNC int ig_ctz32(uint32_t x) {
#ifdef __CUDA_ARCH__
  return __ffs(static_cast<int>(x)) - 1;
#else
  return __builtin_ctz(x);
#endif
}

// Ignore padding in the last adjacency word in both count and fill passes.
TMOL_HOST_DEVICE_FUNC uint32_t ig_neighbor_word(uint32_t word, int remaining) {
  if (remaining <= 0) return 0;
  return remaining >= 32 ? word : word & ((uint32_t(1) << remaining) - 1);
}

namespace ig_detail {
TMOL_HOST_DEVICE_FUNC int chunks(int n, int width) {
  return (n - 1) / width + 1;
}
TMOL_HOST_DEVICE_FUNC int chunk_length(int n, int index, int width) {
  int const remaining = n - index * width;
  return remaining < width ? remaining : width;
}

template <template <Device> class Ops, Device D, class Ctx, class View, class F>
void each(Ctx& mgr, View const& view, char const* label, F body) {
  LAUNCH_BOX_32;
  Ops<D>::template forall<launch_t>(
      mgr, score::common::checked_dispatch_size(view.size(0), label), body);
}

template <class Adjacency, class F>
TMOL_DEVICE_FUNC void each_neighbor_word(
    Adjacency adjacency, int pose, int block, int width, int n_words, F visit) {
  for (int w = 0; w < n_words; ++w) {
    int const rem = width - w * 32;
    if (rem <= 0) break;
    visit(w * 32, ig_neighbor_word(adjacency[pose][block][w], rem));
  }
}
}  // namespace ig_detail

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Adjacency,
    class Wide>
void launch_ig_count_neighbors(Ctx& mgr, Adjacency adjacency, Wide degrees) {
  int const width = adjacency.size(1);
  int const n_words = adjacency.size(2);
  int const n_rows = score::common::checked_dispatch_product(
      adjacency.size(0), width, "graph rows");
  LAUNCH_BOX_32;
  auto count_neighbors = ([=] TMOL_DEVICE_FUNC(int row) {
    int const pose = row / width;
    int const block = row % width;
    int64_t count = 0;
    ig_detail::each_neighbor_word(
        adjacency, pose, block, width, n_words, [&](int, uint32_t word) {
          count += ig_popcount32(word);
        });
    degrees[row] = count;
  });
  Ops<D>::template forall<launch_t>(mgr, n_rows, count_neighbors);
}

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Counts,
    class Adjacency,
    class Wide,
    class Indices>
void launch_ig_fill_neighbors(
    Ctx& mgr,
    int chunk_size,
    Counts rotamer_counts,
    Adjacency adjacency,
    Wide rows,
    Indices neighbors,
    Wide pair_counts) {
  int const width = rotamer_counts.size(1);
  int const n_words = adjacency.size(2);
  int const n_rows = score::common::checked_dispatch_product(
      rotamer_counts.size(0), width, "graph rows");
  LAUNCH_BOX_32;
  auto fill_neighbors = ([=] TMOL_DEVICE_FUNC(int row) {
    int const pose = row / width;
    int const block = row % width;
    int64_t output = rows[row];
    int const n_rots1 = rotamer_counts[pose][block];
    int const n_chunks1 =
        n_rots1 == 0 ? 0 : ig_detail::chunks(n_rots1, chunk_size);
    auto emit = [&](int first, uint32_t word) {
      while (word != 0) {
        int const bit = ig_ctz32(word);
        word &= word - uint32_t(1);
        int const neighbor = first + bit;
        int const n_rots2 = rotamer_counts[pose][neighbor];
        int const n_chunks2 = ig_detail::chunks(n_rots2, chunk_size);
        neighbors[output] = neighbor;
        pair_counts[output] = int64_t(n_chunks1) * n_chunks2;
        ++output;
      }
    };
    ig_detail::each_neighbor_word(adjacency, pose, block, width, n_words, emit);
  });
  Ops<D>::template forall<launch_t>(mgr, n_rows, fill_neighbors);
}

template <template <Device> class Ops, Device D, class Ctx, class Wide>
void launch_ig_count_chunk_words(Ctx& mgr, Wide pair_counts, Wide word_counts) {
  ig_detail::each<Ops, D>(
      mgr, pair_counts, "graph edges", [=] TMOL_DEVICE_FUNC(int edge) {
        word_counts[edge] = (pair_counts[edge] + 31) / 32;
      });
}

struct IgEdgeChunks {
  int n_rots1, n_rots2, n_chunks1, n_chunks2;
};

template <class Counts, class Wide, class Indices>
TMOL_HOST_DEVICE_FUNC IgEdgeChunks ig_edge_chunks(
    int edge, int chunk_size, Counts counts, Wide rows, Indices neighbors) {
  int const width = counts.size(1);
  int const row = ig_row_for_edge(rows, edge);
  auto const pose_counts = counts[row / width];
  int const a = pose_counts[row % width], b = pose_counts[neighbors[edge]];
  return {
      a, b, ig_detail::chunks(a, chunk_size), ig_detail::chunks(b, chunk_size)};
}

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Counts,
    class Wide,
    class Indices>
void launch_ig_count_chunk_pairs(
    Ctx& mgr,
    int chunk_size,
    Counts rotamer_counts,
    Wide rows,
    Indices neighbors,
    Wide pair_counts) {
  ig_detail::each<Ops, D>(
      mgr, neighbors, "graph edges", [=] TMOL_DEVICE_FUNC(int edge) {
        auto const chunks =
            ig_edge_chunks(edge, chunk_size, rotamer_counts, rows, neighbors);
        pair_counts[edge] = int64_t(chunks.n_chunks1) * chunks.n_chunks2;
      });
}

template <
    template <Device> class Ops,
    Device D,
    class Ctx,
    class Counts,
    class Wide,
    class Indices>
void launch_ig_fill_chunk_pair_sizes(
    Ctx& mgr,
    int chunk_size,
    Counts rotamer_counts,
    Wide rows,
    Indices neighbors,
    Wide pair_offsets,
    Wide word_offsets,
    Indices chunk_adjacency,
    Wide chunk_pair_sizes) {
  ig_detail::each<Ops, D>(
      mgr, neighbors, "graph edges", [=] TMOL_DEVICE_FUNC(int edge) {
        auto const [n_rots1, n_rots2, n_chunks1, n_chunks2] =
            ig_edge_chunks(edge, chunk_size, rotamer_counts, rows, neighbors);
        int64_t const output_begin = pair_offsets[edge];
        int64_t const bitset_begin = word_offsets[edge];
        for (int chunk1 = 0; chunk1 < n_chunks1; ++chunk1) {
          int const chunk1_size =
              ig_detail::chunk_length(n_rots1, chunk1, chunk_size);
          for (int chunk2 = 0; chunk2 < n_chunks2; ++chunk2) {
            int64_t const bit = int64_t(chunk1) * n_chunks2 + chunk2;
            int32_t const mask =
                int32_t(uint32_t(1) << static_cast<int>(bit % 32));
            if ((chunk_adjacency[bitset_begin + bit / 32] & mask) != 0) {
              int const chunk2_size =
                  ig_detail::chunk_length(n_rots2, chunk2, chunk_size);
              chunk_pair_sizes[output_begin + bit] =
                  int64_t(chunk1_size) * chunk2_size;
            }
          }
        }
      });
}

template <template <Device> class Ops, Device D, class Ctx, class Wide>
void launch_ig_sentinel_empty_chunks(
    Ctx& mgr, Wide chunk_pair_sizes, Wide chunk_offsets) {
  ig_detail::each<Ops, D>(
      mgr, chunk_pair_sizes, "graph chunks", [=] TMOL_DEVICE_FUNC(int index) {
        if (chunk_pair_sizes[index] == 0) chunk_offsets[index] = -1;
      });
}

}  // namespace tmol::pack::compiled
