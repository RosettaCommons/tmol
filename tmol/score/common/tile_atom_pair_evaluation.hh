#pragma once

#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/score/common/diamond_macros.hh>

#if !TMOL_PORTABLE_METAL
#include <cassert>
#endif

namespace tmol {
namespace score {
namespace common {

enum class TilePairMode { InterAndIntra, Inter, Intra };

// helper code for summing over portable::arrays at compile time
// https://stackoverflow.com/a/47563100
//
// `value` is an enumerator rather than a static data member: MSL requires
// program-scope variables to live in the constant address space, which rules
// out `static constexpr` data members.
template <int N>
struct num {
  enum { value = N };
};

template <class F, int... Is>
TMOL_DEVICE_FUNC void for_(F func, tmol::portable::index_sequence<Is...>) {
  using expander = int[];
  (void)expander{0, ((void)func(num<Is>{}), 0)...};
}

template <int N, typename F>
TMOL_DEVICE_FUNC void for_(F func) {
  for_(func, tmol::portable::make_index_sequence<N>());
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
    for_<Scores::size()>(
        [&](auto term) { total[term.value] += values[term.value]; });
  };
  if (stride == 1) {
    // A single CPU lane visits rows in the same order without dividing
    // or checking the diagonal for every pair.
    for (int i = 0; i < n1; ++i)
      for (int j = diagonal ? i + 1 : 0; j < n2; ++j) visit(i, j);
  } else {
    for (int i = tid; i < n1 * n2; i += stride) {
      int const atom1 = i / n2;
      int const atom2 = i % n2;
      if (!diagonal || atom1 < atom2) visit(atom1, atom2);
    }
  }
  return total;
}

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
      eval(data, i, i);
      data.r2 = second;
    }

    for (int j = Intra ? i + TILE : 0; j < n2; j += TILE) {
      if (j != 0) Dispatch<D>::synchronize_workgroup(lane);
      load(j / TILE, j, min(int(TILE), n2 - j), data.r2, m.conn_ats2);
      Dispatch<D>::synchronize_workgroup(lane);
      eval(data, i, j);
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
    typename Inter,
    typename Intra>
TMOL_DEVICE_FUNC void tile_evaluate_rot_pair(
    TMOL_THREAD BlockPair const& pair,
    TMOL_THREAD Data& data,
    TMOL_SHARED_REF(Shared) m,
    TMOL_THREAD Load const& load,
    TMOL_THREAD Inter const& inter,
    TMOL_THREAD Intra const& intra,
    WorkgroupLane<D> lane = {}) {
  assert(pair.block1 != pair.block2 || pair.rot1 == pair.rot2);
  if (Mode == TilePairMode::Intra
      || (Mode == TilePairMode::InterAndIntra && pair.block1 == pair.block2)) {
    detail::evaluate_tiles<true, Dispatch, D, TILE>(data, m, load, intra, lane);
  } else {
    detail::evaluate_tiles<false, Dispatch, D, TILE>(
        data, m, load, inter, lane);
  }
}

}  // namespace common
}  // namespace score
}  // namespace tmol
