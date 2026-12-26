#pragma once

#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/score/common/diamond_macros.hh>

#if !TMOL_PORTABLE_METAL
#include <cassert>
#include <type_traits>
#endif

namespace tmol {
namespace score {
namespace common {

enum class TilePairMode { InterAndIntra, Inter, Intra };

// CUDA keeps small, read-only parameter rows and tile descriptors in
// registers when passed by value. CPU and Metal borrow the original data.
template <typename Ref>
#ifdef __NVCC__
using PairInput = std::remove_reference_t<Ref>;
#else
using PairInput = Ref;
#endif

// Hydrogen bonds and LK-Ball visit two directed rectangles of atoms.
// The caller supplies a zero second row count on a diagonal tile.
template <int nt, typename Func>
TMOL_DEVICE_FUNC void for_each_directed_pair(
    int tid, int rows1, int cols1, int rows2, int cols2, Func visit) {
  if constexpr (nt == 1) {
    // The CPU visits each row in order without dividing per atom pair.
    for (int i = 0; i < rows1; ++i)
      for (int j = 0; j < cols2; ++j) visit(true, i, j);
    for (int i = 0; i < rows2; ++i)
      for (int j = 0; j < cols1; ++j) visit(false, i, j);
  } else {
    int const forward = rows1 * cols2;
    int const total = forward + rows2 * cols1;
    if (tid >= total) return;
    bool first = tid < forward;
    int count = first ? cols2 : cols1;
    int rows = first ? rows1 : rows2;
    int const k = first ? tid : (tid - forward);
    int row = k / count;
    int col = k - row * count;
    int step_row = nt / count;
    int step_col = nt - step_row * count;
    for (;;) {
      visit(first, row, col);
      row += step_row;
      col += step_col;
      if (col >= count) {
        col -= count;
        ++row;
      }
      if (row >= rows) {
        if (!first || rows2 == 0 || cols1 == 0) break;
        int const next_i = row * count + col;
        int const k2 = next_i - forward;
        if (k2 >= rows2 * cols1) break;
        first = false;
        count = cols1;
        rows = rows2;
        row = k2 / count;
        col = k2 - row * count;
        step_row = nt / count;
        step_col = nt - step_row * count;
      }
    }
  }
}

template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int nt,
    typename Real,
    int N,
    typename Shared>
TMOL_DEVICE_FUNC tmol::portable::array<Real, N> reduce_pair_scores(
    TMOL_THREAD tmol::portable::array<Real, N> const& scores,
    TMOL_SHARED_REF(Shared) shared,
    WorkgroupLane<D> lane) {
  tmol::portable::array<Real, N> totals{};
#pragma unroll
  for (int t = 0; t < N; ++t)
    totals[t] = Dispatch<D>::template reduce_in_workgroup<nt>(
        scores[t], shared, tmol::portable::plus_t<Real>(), lane);
  return totals;
}

// Distribute the tile's atom pairs across all lanes and optional shards.
// The block traversal already excludes the lower triangle of tiles. Only a
// diagonal tile needs an atom-level check to skip self and reversed pairs.
template <int TILE, typename Scores, typename Data, typename Score>
TMOL_DEVICE_FUNC Scores evaluate_atom_pairs(
    int tid,
    int stride,
    int start1,
    int start2,
    bool intra,
    TMOL_THREAD Data const& data,
    TMOL_THREAD Score const& score) {
  Scores total{};
  int const n1 = min(int(TILE), data.r1.n_atoms - start1);
  int const n2 = min(int(TILE), data.r2.n_atoms - start2);
  bool const diagonal = intra && start1 == start2;
  auto visit = [&](int atom1, int atom2) {
    auto const values = score(start1, start2, atom1, atom2, data);
    if constexpr (Scores::size() != 0) {
#pragma unroll
      for (int t = 0; t < Scores::size(); ++t) total[t] += values[t];
    }
  };
  if (stride == 1) {
    // A single CPU lane visits rows in the same order without dividing
    // or checking the diagonal for every pair.
    for (int i = 0; i < n1; ++i)
      for (int j = diagonal ? i + 1 : 0; j < n2; ++j) visit(i, j);
  } else if (n1 > 0 && n2 > 0) {
    int atom1 = tid / n2;
    int atom2 = tid - atom1 * n2;
    int const step_row = stride / n2;
    int const step_col = stride - step_row * n2;
    while (atom1 < n1) {
      if (!diagonal || atom1 < atom2) visit(atom1, atom2);
      atom1 += step_row;
      atom2 += step_col;
      if (atom2 >= n2) {
        atom2 -= n2;
        ++atom1;
      }
    }
  }
  return total;
}

#ifdef __CUDA_ARCH__
// Two-phase warp compaction for CUDA (TILE <= 32).
// Phase 1 screens candidate pairs cheaply (distance cutoff) and packs passing
// (atom1, atom2) indices into a small per-warp shared-memory buffer via
// __ballot_sync + __popc. Phase 2 evaluates full 32-lane batches with only
// (k, count, base) live across the heavy physics evaluator, avoiding register
// spills while eliminating lane stalls on cutoff-out pairs.
template <
    int TILE,
    int BufCap,
    typename Scores,
    typename Data,
    typename Screen,
    typename Eval>
TMOL_DEVICE_FUNC Scores evaluate_atom_pairs_warp_compact(
    int tid,
    int pair_shard,
    int pair_shards,
    int start1,
    int start2,
    bool intra,
    TMOL_THREAD Data const& data,
    unsigned short* s_pairs,
    TMOL_THREAD Screen const& screen,
    TMOL_THREAD Eval const& eval) {
  static_assert(TILE <= 32, "warp pair compaction requires TILE <= 32");
  static_assert(BufCap >= 32, "warp pair buffer must hold at least one warp");
  Scores total{};
  int const n1 = min(int(TILE), data.r1.n_atoms - start1);
  int const n2 = min(int(TILE), data.r2.n_atoms - start2);
  if (n1 <= 0 || n2 <= 0) return total;

  bool const diagonal = intra && start1 == start2;
  int const n_pairs = n1 * n2;
  int const stride = 32 * pair_shards;
  int base = pair_shard * 32;
  unsigned const lane_lt_mask = (1u << tid) - 1u;

  while (base < n_pairs) {
    int count = 0;
    {
      int const step_row = stride / n2;
      int const step_col = stride - step_row * n2;
      int const init_ind = base + tid;
      int atom1 = init_ind / n2;
      int atom2 = init_ind - atom1 * n2;
      for (; base < n_pairs && count <= BufCap - 32; base += stride) {
        bool hit = false;
        if (atom1 < n1 && (!diagonal || atom1 < atom2)) {
          hit = screen(atom1, atom2, data);
        }
        unsigned const mask = __ballot_sync(0xffffffffu, hit);
        if (mask != 0u) {
          if (hit) {
            int const slot = count + __popc(mask & lane_lt_mask);
            s_pairs[slot] =
                (unsigned short)((atom1 & 31) | ((atom2 & 31) << 5));
          }
          count += __popc(mask);
        }
        atom1 += step_row;
        atom2 += step_col;
        if (atom2 >= n2) {
          atom2 -= n2;
          ++atom1;
        }
      }
    }
    if (count > 0) {
      __syncwarp();
      for (int k = tid; k < count; k += 32) {
        unsigned short const p = s_pairs[k];
        auto const values =
            eval(start1, start2, int(p & 31u), int((p >> 5) & 31u), data);
        if constexpr (Scores::size() != 0) {
#pragma unroll
          for (int t = 0; t < Scores::size(); ++t) total[t] += values[t];
        }
      }
      if (base < n_pairs) __syncwarp();
    }
  }
  return total;
}
#endif

namespace detail {

// Load each left tile once. Inter-block pairs visit the full rectangle,
// intra-block pairs only the upper triangle, including its diagonal.
template <
    bool Intra,
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int TILE,
    typename Data,
    typename Shared,
    typename Load,
    typename Eval>
TMOL_DEVICE_FUNC void evaluate_tiles(
    TMOL_THREAD Data& data,
    TMOL_SHARED_REF(Shared) m,
    TMOL_THREAD Load const& load,
    TMOL_THREAD Eval const& eval,
    WorkgroupLane<D> lane) {
  int const n1 = data.r1.n_atoms;
  int const n2 = data.r2.n_atoms;
  for (int i = 0; i < n1; i += TILE) {
    // Finish staging connections or reading the preceding pair before reuse.
    Dispatch<D>::synchronize_workgroup(lane);
    load(i / TILE, i, min(int(TILE), n1 - i), data.r1, m.conn_ats1);

    if constexpr (Intra) {
      // Alias the complete view, including any device pointers and counts.
      // Restore the second buffer before loading an off-diagonal tile.
      Dispatch<D>::synchronize_workgroup(lane);
      auto const second = data.r2;
      data.r2 = data.r1;
      eval(data, i, i, Intra);
      data.r2 = second;
    }

    for (int j = Intra ? i + TILE : 0; j < n2; j += TILE) {
      if (j != 0) Dispatch<D>::synchronize_workgroup(lane);
      load(j / TILE, j, min(int(TILE), n2 - j), data.r2, m.conn_ats2);
      Dispatch<D>::synchronize_workgroup(lane);
      eval(data, i, j, Intra);
    }
  }
  // The reduction may reuse the tile storage.
  Dispatch<D>::synchronize_workgroup(lane);
}

}  // namespace detail

template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int TILE,
    TilePairMode Mode = TilePairMode::InterAndIntra,
    typename Data,
    typename Shared,
    typename Load,
    typename Eval>
TMOL_DEVICE_FUNC void tile_evaluate_rot_pair(
    TMOL_THREAD BlockPair const& pair,
    TMOL_THREAD Data& data,
    TMOL_SHARED_REF(Shared) m,
    TMOL_THREAD Load const& load,
    TMOL_THREAD Eval const& eval,
    WorkgroupLane<D> lane = {}) {
  assert(pair.block1 != pair.block2 || pair.rot1 == pair.rot2);
  if (Mode == TilePairMode::Intra
      || (Mode == TilePairMode::InterAndIntra && pair.block1 == pair.block2)) {
    detail::evaluate_tiles<true, Dispatch, D, TILE>(data, m, load, eval, lane);
  } else {
    detail::evaluate_tiles<false, Dispatch, D, TILE>(data, m, load, eval, lane);
  }
}

}  // namespace common
}  // namespace score
}  // namespace tmol
