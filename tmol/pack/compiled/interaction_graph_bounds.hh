#pragma once

// Mature preliminary graph and rotamer/block lower bounds for bump pruning.
// Block adjacency is upper triangular. Energy entries can use either
// direction because each writes both transposes. A parallel prefix must
// contain distinct unordered pairs. Its duplicate tail runs serially on CPU.
#include <tmol/pack/compiled/interaction_graph_topology.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/accumulate.hh>
#include <tuple>
#include <stdexcept>

namespace tmol::pack::compiled {
namespace ig_bounds_detail {

template <typename Real>
struct OptionalMin {
  Real value = Real(0);
  int has_val = 0;

  TMOL_HOST_DEVICE_FUNC void update(Real v) {
    if (tmol::portable::math::isnan(v)) return;
    if (!has_val || v < value) {
      value = v;
      has_val = 1;
    }
  }
};

template <int NT, typename Real>
TMOL_DEVICE_FUNC OptionalMin<Real> warp_reduce_optional_min(
    OptionalMin<Real> val) {
#ifdef __CUDA_ARCH__
  static_assert(NT == 32);
  constexpr unsigned int full_mask = 0xffffffffu;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    OptionalMin<Real> const other{
        __shfl_down_sync(full_mask, val.value, offset),
        __shfl_down_sync(full_mask, val.has_val, offset)};
    if (other.has_val && (!val.has_val || other.value < val.value)) val = other;
  }
#endif
  return val;
}

}  // namespace ig_bounds_detail

struct BumpGraphSizes {
  int poses, blocks, rotamers, entries;
  int block_cells, pair_cells;
  int64_t unique_entries;

  struct BlockPair {
    int pose, first, second;
  };
  TMOL_HOST_DEVICE_FUNC BlockPair pair_at(int index) const {
    return {
        (index / blocks) / blocks, (index / blocks) % blocks, index % blocks};
  }
};

inline BumpGraphSizes ig_bump_workspace_sizes(
    int64_t poses,
    int64_t blocks,
    int64_t rotamers,
    int64_t entries,
    int chunk_size,
    int64_t unique_entries) {
  if (chunk_size <= 0 || unique_entries > entries)
    throw std::invalid_argument(
        "Invalid bump graph chunk size or unique prefix");
  using score::common::checked_dispatch_product;
  using score::common::checked_dispatch_size;
  int const cells = checked_dispatch_product(poses, blocks, "bump block cells");
  int const width = checked_dispatch_size(blocks, "bump blocks");
  // Keep the direct-address fast path only within a 4 MiB scratch budget
  // (one int32 mark and two int64 tables per cell). Zero selects sparse.
  int64_t const pairs = int64_t(cells) * width;
  return {
      checked_dispatch_size(poses, "bump poses"),
      width,
      checked_dispatch_size(rotamers, "bump rotamers"),
      checked_dispatch_size(entries, "bump entries"),
      cells,
      pairs <= (4 << 20) / 20 ? int(pairs) : 0,
      unique_entries < 0 ? entries : unique_entries};
}

template <class Real, class Int, Device D>
struct BumpGraphContext {
  int chunk_size;
  int64_t unique_entries;
  TView<Int, 2, D> n_rots_for_block, rot_offset_for_block;
  TView<Int, 1, D> pose_for_rot;
  TView<int32_t, 1, D> block_ind_for_rot;
  TView<int32_t, 2, D> sparse_inds;
  TView<Real, 1, D> sparse_energies;
  TView<int32_t, 2, D> n_chunks_for_block{};
  TView<int32_t, 3, D> respair_is_adjacent{};
  TView<int64_t, 3, D> n_chunks_for_block_pair{},
      chunk_pair_offset_for_block_pair{};
  TView<int64_t, 1, D> chunk_pair_adjacency{}, chunk_pair_offsets{};
  TView<Real, 1, D> energy1b{}, energy2b{}, best_energy_for_rot{};
  TView<Real, 2, D> best_energy_per_block{};

  TMOL_HOST_DEVICE_FUNC IgChunk chunk(int pose, int block, int rot) const {
    return ig_chunk(
        rot - int(rot_offset_for_block[pose][block]),
        int(n_rots_for_block[pose][block]),
        chunk_size);
  }

  struct Entry {
    int pose, rot1, rot2, block1, block2;
  };
  TMOL_HOST_DEVICE_FUNC Entry entry(int64_t index) const {
    int const a = sparse_inds[1][index], b = sparse_inds[2][index];
    return {
        int(sparse_inds[0][index]),
        a,
        b,
        block_ind_for_rot[a],
        block_ind_for_rot[b]};
  }

  BumpGraphSizes sizes() const {
    return ig_bump_workspace_sizes(
        n_rots_for_block.size(0),
        n_rots_for_block.size(1),
        pose_for_rot.size(0),
        sparse_inds.size(1),
        chunk_size,
        unique_entries);
  }
};

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Context>
void launch_ig_bump_block_counts(
    Context& mgr, BumpGraphContext<Real, Int, D> data) {
  auto const sizes = data.sizes();
  LAUNCH_BOX_32;
  auto count_chunks = ([=] TMOL_DEVICE_FUNC(int index) {
    int const pose = index / sizes.blocks;
    int const block = index % sizes.blocks;
    int const n_rots = data.n_rots_for_block[pose][block];
    if (n_rots != 0) {
      int const n_chunks = ig_detail::chunks(n_rots, data.chunk_size);
      data.n_chunks_for_block[pose][block] = n_chunks;
    }
  });
  Ops<D>::template forall<launch_t>(mgr, sizes.block_cells, count_chunks);

  auto mark_pairs = ([=] TMOL_DEVICE_FUNC(int64_t index) {
    int const pose = data.sparse_inds[0][index];
    int const block1 = data.block_ind_for_rot[data.sparse_inds[1][index]];
    int const block2 = data.block_ind_for_rot[data.sparse_inds[2][index]];
    if (block1 == block2) return;
    int const lo = block1 < block2 ? block1 : block2;
    int const hi = block1 < block2 ? block2 : block1;
    Ops<D>::store_idempotent(
        data.respair_is_adjacent[pose][lo][hi], int32_t(1));
  });
  Ops<D>::template forall_independent<launch_t>(mgr, sizes.entries, mark_pairs);

  auto count_pairs = ([=] TMOL_DEVICE_FUNC(int index) {
    auto const [pose, block1, block2] = sizes.pair_at(index);

    if (data.respair_is_adjacent[pose][block1][block2]) {
      int const n1 = data.n_chunks_for_block[pose][block1];
      int const n2 = data.n_chunks_for_block[pose][block2];
      int64_t const pairs = int64_t(n1) * n2;
      data.n_chunks_for_block_pair[pose][block1][block2] = pairs;
      data.n_chunks_for_block_pair[pose][block2][block1] = pairs;
    }
  });
  Ops<D>::template forall<launch_t>(mgr, sizes.pair_cells, count_pairs);
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Context>
void launch_ig_bump_chunk_sizes(
    Context& mgr, BumpGraphContext<Real, Int, D> data) {
  auto const sizes = data.sizes();
  LAUNCH_BOX_32;
  auto mark_chunks = ([=] TMOL_DEVICE_FUNC(int64_t index) {
    auto const [pose, rot1, rot2, block1, block2] = data.entry(index);
    if (block1 == block2) return;

    auto const a = data.chunk(pose, block1, rot1);
    auto const b = data.chunk(pose, block2, rot2);
    auto const offsets = data.chunk_pair_offset_for_block_pair[pose];
    int64_t const size = int64_t(a.size) * b.size;
    Ops<D>::store_idempotent(
        data.chunk_pair_adjacency[offsets[block1][block2] + a.pair(b)], size);
    Ops<D>::store_idempotent(
        data.chunk_pair_adjacency[offsets[block2][block1] + b.pair(a)], size);
  });
  Ops<D>::template forall_independent<launch_t>(
      mgr, sizes.entries, mark_chunks);
}

template <template <Device> class Ops, Device D, class Context, class Record>
void record_bump_entries(
    Context& mgr, BumpGraphSizes sizes, Record record_energy) {
  LAUNCH_BOX_32;
  // Only the unique prefix has disjoint writes. Keep the duplicate tail
  // serial on CPU and use the original atomic additions on CUDA.
  auto record_duplicate_energies = ([=] TMOL_DEVICE_FUNC(int64_t offset) {
    record_energy(sizes.unique_entries + offset);
  });
  Ops<D>::template forall_independent<launch_t>(
      mgr, sizes.unique_entries, record_energy);
  Ops<D>::template forall<launch_t>(
      mgr, sizes.entries - sizes.unique_entries, record_duplicate_energies);
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Context>
void launch_ig_bump_bounds(Context& mgr, BumpGraphContext<Real, Int, D> data) {
  auto const sizes = data.sizes();
  LAUNCH_BOX_32;
  constexpr int nt = launch_t::sm_ptx::nt;
  auto record_energy = ([=] TMOL_DEVICE_FUNC(int64_t index) {
    auto const [pose, rot1, rot2, block1, block2] = data.entry(index);
    Real const energy = data.sparse_energies[index];
    if (block1 == block2) {
      score::common::accumulate<D, Real>::add(data.energy1b[rot1], energy);
    } else {
      auto const a = data.chunk(pose, block1, rot1);
      auto const b = data.chunk(pose, block2, rot2);
      auto const offsets = data.chunk_pair_offset_for_block_pair[pose];
      int64_t const ij =
          data.chunk_pair_offsets[offsets[block1][block2] + a.pair(b)];
      int64_t const ji =
          data.chunk_pair_offsets[offsets[block2][block1] + b.pair(a)];
      score::common::accumulate<D, Real>::add(
          data.energy2b[ij + a.entry(b)], energy);
      score::common::accumulate<D, Real>::add(
          data.energy2b[ji + b.entry(a)], energy);
    }
  });
  record_bump_entries<Ops, D>(mgr, sizes, record_energy);

  auto mark_absent_pairs = ([=] TMOL_DEVICE_FUNC(int index) {
    auto const [pose, block1, block2] = sizes.pair_at(index);

    if (block1 <= block2 && !data.respair_is_adjacent[pose][block1][block2]) {
      data.chunk_pair_offset_for_block_pair[pose][block1][block2] = -1;
      data.chunk_pair_offset_for_block_pair[pose][block2][block1] = -1;
    }
  });
  Ops<D>::template forall<launch_t>(mgr, sizes.pair_cells, mark_absent_pairs);

  launch_ig_sentinel_empty_chunks<Ops, D>(
      mgr, data.chunk_pair_adjacency, data.chunk_pair_offsets);

  // One workgroup (warp) per rotamer: scans only adjacent blocks in a tight
  // loop and writes best_energy_for_rot[rot1] once with zero atomics.
  auto rotamer_bounds = ([=] TMOL_DEVICE_FUNC(int rot1) {
    int const block1 = data.block_ind_for_rot[rot1];
    int const pose = data.pose_for_rot[rot1];
    auto const a = data.chunk(pose, block1, rot1);
    auto scan_neighbors = ([&] TMOL_DEVICE_FUNC(int tid) {
      double total = tid == 0 ? double(data.energy1b[rot1]) : 0.0;
      bool infeasible = false;
      for (int block2 = 0; block2 < sizes.blocks; ++block2) {
        if (block2 == block1) continue;
        int64_t const pair_offset =
            data.chunk_pair_offset_for_block_pair[pose][block1][block2];
        if (pair_offset == -1) continue;

        int const count = data.n_rots_for_block[pose][block2];
        if (count == 0) continue;

        ig_bounds_detail::OptionalMin<Real> minimum{};
        for (int r = tid; r < count; r += nt) {
          auto const b = ig_chunk(r, count, data.chunk_size);
          int64_t const offset =
              data.chunk_pair_offsets[pair_offset + a.pair(b)];
          Real const e2b =
              offset == -1 ? Real(0) : data.energy2b[offset + a.entry(b)];
          minimum.update(e2b);
        }

        auto const best =
            ig_bounds_detail::warp_reduce_optional_min<nt>(minimum);

        if (tid == 0) {
          if (best.has_val)
            total += double(best.value);
          else
            infeasible = true;
        }
      }
      if (tid == 0) {
        data.best_energy_for_rot[rot1] =
            infeasible ? tmol::portable::math::infinity<Real>()
                       : static_cast<Real>(total);
      }
    });
    Ops<D>::template for_each_in_workgroup<nt>(scan_neighbors);
  });
  Ops<D>::template foreach_independent_workgroup<launch_t>(
      mgr, sizes.rotamers, rotamer_bounds);
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Context>
void reduce_ig_block_bounds(Context& mgr, BumpGraphContext<Real, Int, D> data) {
  auto const sizes = data.sizes();
  LAUNCH_BOX_32;
  constexpr int nt = launch_t::sm_ptx::nt;
  // Reduce the per-rotamer bounds with one workgroup per block.
  auto block_bounds = ([=] TMOL_DEVICE_FUNC(int cta) {
    int const pose = cta / sizes.blocks;
    int const block = cta % sizes.blocks;

    int const count = data.n_rots_for_block[pose][block];
    if (!count) return;
    auto scan_rotamers = ([&] TMOL_DEVICE_FUNC(int tid) {
      ig_bounds_detail::OptionalMin<Real> minimum{};
      for (int r = tid; r < count; r += nt) {
        int const rot = data.rot_offset_for_block[pose][block] + r;
        minimum.update(data.best_energy_for_rot[rot]);
      }
      auto const best = ig_bounds_detail::warp_reduce_optional_min<nt>(minimum);
      if (tid == 0) {
        data.best_energy_per_block[pose][block] =
            best.has_val ? best.value : tmol::portable::math::infinity<Real>();
      }
    });
    Ops<D>::template for_each_in_workgroup<nt>(scan_rotamers);
  });
  Ops<D>::template foreach_workgroup<launch_t>(
      mgr, sizes.block_cells, block_bounds);
}

// Sparse bounds need only observed rotamer cells, even if a supported pair
// of blocks has a huge Cartesian product of alternatives. Global rotamers
// are numbered by pose, then block, then alternative. Thus each sorted row
// visits partner blocks in the same summation order as the dense reference.
template <
    template <Device> class Ops,
    Device D,
    template <typename, size_t, Device> class Pack,
    class Real,
    class Int,
    class Context>
void sparse_ig_bump_bounds(Context& mgr, BumpGraphContext<Real, Int, D> data) {
  auto const sizes = data.sizes();
  auto pair_at = [=] TMOL_DEVICE_FUNC(int i) {
    auto const [p, a, b, ba, bb] = data.entry(i);
    return ba == bb ? IgPair{0, 0} : IgPair{a, b};
  };
  auto [rows, partners] = ig_observed_neighbors<Ops, D, Pack>(
      mgr, sizes.rotamers, sizes.rotamers, sizes.entries, pair_at);
  auto values = Pack<Real, 1, D>::zeros({partners.view.size(0)});
  auto const rv = rows.view;
  auto const pv = partners.view;
  auto const ev = values.view;
  auto record = [=] TMOL_DEVICE_FUNC(int64_t i) {
    auto const [p, a, b, ba, bb] = data.entry(i);
    Real const val = data.sparse_energies[i];
    using Acc = score::common::accumulate<D, Real>;
    if (ba == bb) {
      Acc::add(data.energy1b[a], val);
    } else {
      Acc::add(ev[ig_find_edge(rv, pv, a, b)], val);
      Acc::add(ev[ig_find_edge(rv, pv, b, a)], val);
    }
  };
  record_bump_entries<Ops, D>(mgr, sizes, record);
  LAUNCH_BOX_32;
  Ops<D>::template forall_independent<launch_t>(
      mgr, sizes.rotamers, [=] TMOL_DEVICE_FUNC(int r) {
        int const pose = data.pose_for_rot[r];
        double total = double(data.energy1b[r]);
        int64_t i = rv[r], end = rv[r + 1];
        while (i < end) {
          int64_t const first = i;
          int const block = data.block_ind_for_rot[pv[i]];
          ig_bounds_detail::OptionalMin<Real> minimum{};
          do {
            minimum.update(ev[i++]);
          } while (i < end && data.block_ind_for_rot[pv[i]] == block);
          // Every unobserved alternative has exactly zero energy. An observed
          // NaN is a present cell but is not a feasible partner.
          if (i - first < data.n_rots_for_block[pose][block])
            minimum.update(Real(0));
          if (!minimum.has_val) {
            data.best_energy_for_rot[r] = portable::math::infinity<Real>();
            return;
          }
          total += double(minimum.value);
        }
        data.best_energy_for_rot[r] = static_cast<Real>(total);
      });
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    template <typename, size_t, Device> class Pack,
    class Context>
auto prepare_ig_bump_bounds(
    Context& mgr,
    int chunk_size,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    TView<Int, 1, D> pose_for_rot,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int32_t, 2, D> sparse_inds,
    TView<Real, 1, D> sparse_energies,
    int64_t n_unique_entries)
    -> std::tuple<Pack<Real, 1, D>, Pack<Real, 2, D>> {
  BumpGraphContext<Real, Int, D> data{
      chunk_size,
      n_unique_entries,
      n_rots_for_block,
      rot_offset_for_block,
      pose_for_rot,
      block_ind_for_rot,
      sparse_inds,
      sparse_energies};
  auto const sizes = data.sizes();
  auto energy1b = Pack<Real, 1, D>::zeros({sizes.rotamers});
  auto best_rotamer = Pack<Real, 1, D>::zeros({sizes.rotamers});
  auto best_block = Pack<Real, 2, D>::full(
      {sizes.poses, sizes.blocks}, tmol::portable::math::infinity<Real>());
  data.best_energy_for_rot = best_rotamer.view;
  data.best_energy_per_block = best_block.view;
  data.energy1b = energy1b.view;
  if (!sizes.pair_cells) {
    sparse_ig_bump_bounds<Ops, D, Pack>(mgr, data);
  } else {
    auto n_chunks = Pack<int32_t, 2, D>::zeros({sizes.poses, sizes.blocks});
    auto adjacent =
        Pack<int32_t, 3, D>::zeros({sizes.poses, sizes.blocks, sizes.blocks});
    using PairTable = Pack<int64_t, 3, D>;
    auto pair_counts =
        PairTable::zeros({sizes.poses, sizes.blocks, sizes.blocks});
    auto pair_offsets =
        PairTable::zeros({sizes.poses, sizes.blocks, sizes.blocks});
    data.n_chunks_for_block = n_chunks.view;
    data.respair_is_adjacent = adjacent.view;
    data.n_chunks_for_block_pair = pair_counts.view;
    data.chunk_pair_offset_for_block_pair = pair_offsets.view;
    launch_ig_bump_block_counts<Ops, D>(mgr, data);
    auto scan = [&](auto const& counts, auto const& offsets, int size) {
      return Ops<D>::template scan_and_return_total<
          tmol::portable::scan_type::exclusive>(
          mgr,
          counts.view.data(),
          offsets.view.data(),
          size,
          tmol::portable::plus_t<int64_t>());
    };
    int64_t const chunk_pairs =
        scan(pair_counts, pair_offsets, sizes.pair_cells);
    int const chunk_pair_dispatch =
        score::common::checked_dispatch_size(chunk_pairs, "bump chunk pairs");
    auto chunk_sizes = Pack<int64_t, 1, D>::zeros({chunk_pairs});
    auto chunk_offsets = Pack<int64_t, 1, D>::zeros({chunk_pairs});
    data.chunk_pair_adjacency = chunk_sizes.view;
    data.chunk_pair_offsets = chunk_offsets.view;
    launch_ig_bump_chunk_sizes<Ops, D>(mgr, data);
    int64_t const pair_energies =
        scan(chunk_sizes, chunk_offsets, chunk_pair_dispatch);
    auto energy2b = Pack<Real, 1, D>::zeros({pair_energies});
    data.energy2b = energy2b.view;
    launch_ig_bump_bounds<Ops, D>(mgr, data);
  }
  reduce_ig_block_bounds<Ops, D>(mgr, data);
  return std::make_tuple(std::move(best_rotamer), std::move(best_block));
}
}  // namespace tmol::pack::compiled
