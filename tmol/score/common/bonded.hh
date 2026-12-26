#pragma once

#include <cstdint>
#include <type_traits>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/connection.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::common {

using portable::Vec;

// A negative connection selects the intra-block subgraphs.
struct BondedBlock {
  int type, conn, offset;
};

namespace detail {

template <typename Tables, typename Int, Device D>
TMOL_DEVICE_FUNC bool bonded_pair_is_frozen(
    TView<Int, 2, D> movable,
    TView<Vec<Int, 2>, 3, D> connections,
    int pose,
    int i,
    int j) {
  if constexpr (Tables::include_movable_neighbors)
    return region_is_frozen(movable, connections, pose, i);
  return movable.size(0) && !movable[pose][i] && !movable[pose][j];
}

// A workgroup owns one block or connection. Forward adds to zeroed
// energies. Backward reads the same slot as an upstream weight. Fused
// scoring combines the channels only after reducing them in Real.
template <
    bool Backward,
    bool Derivatives,
    int Channels,
    Device D,
    typename Real,
    typename Energy,
    typename Grad>
struct BondedOutput {
  static constexpr bool backward = Backward;
  static constexpr bool derivatives = Backward || Derivatives;
  Energy* slot;
  int64_t stride;
  TView<Vec<Grad, 3>, 2, D> gradient;
  TView<Real, 1, D> weights;
  Vec<Real, Channels> scores{};

  TMOL_DEVICE_FUNC Real weight(int ch) const {
    if constexpr (Backward) return Real(slot[ch * stride]);
    return weights.size(0) ? weights[ch] : Real(1);
  }

  TMOL_DEVICE_FUNC void add_score(int ch, Real val) {
    if constexpr (!Backward) {
#pragma unroll
      for (int c = 0; c < Channels; ++c) {
        if (ch == c) scores[c] += val;
      }
    }
  }

  template <int N, typename Int>
  TMOL_DEVICE_FUNC void add(
      int ch,
      Real w,
      Vec<Int, N> atoms,
      common::tuple<Real, Vec<Vec<Real, 3>, N>> const& result) {
    add_score(ch, common::get<0>(result));
    if constexpr (!derivatives) return;
    auto dst = gradient[weights.size(0) ? 0 : ch];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      auto const derivative = common::get<1>(result)[i] * w;
#pragma unroll
      for (int axis = 0; axis < 3; ++axis)
        common::accumulate<D, Grad>::add(
            dst[atoms[i]][axis], Grad(derivative[axis]));
    }
  }

  template <template <Device> class Ops>
  TMOL_DEVICE_FUNC void reduce(WorkgroupLane<D> lane = {}) {
    LAUNCH_BOX_32;
    CTA_REAL_REDUCE_T_TYPEDEF;
#ifdef __NVCC__
    int shared = 0;
#else
    SHARED_MEMORY union shared_mem_union {
      shared_mem_union() {}
      int stub;
      CTA_REAL_REDUCE_T_VARIABLE;
    } shared;
#endif
    auto write = [&](int tid) {
      Vec<Real, Channels> sums;
#pragma unroll
      for (int ch = 0; ch < Channels; ++ch) {
#ifdef __CUDA_ARCH__
        if (!__any_sync(0xffffffffu, scores[ch] != Real(0))) {
          sums[ch] = Real(0);
          continue;
        }
#endif
        sums[ch] = Ops<D>::template reduce_in_workgroup<nt>(
            scores[ch], shared, portable::plus_t<Real>(), lane);
      }
      if (tid != 0) return;
      if (weights.size(0)) {
        Energy total = Energy(sums[0]) * Energy(weights[0]);
#pragma unroll
        for (int ch = 1; ch < Channels; ++ch)
          total += Energy(sums[ch]) * Energy(weights[ch]);
        if (total != 0) common::accumulate<D, Energy>::add(*slot, total);
      } else {
        // Distinct connections can write the same block pair.
#pragma unroll
        for (int ch = 0; ch < Channels; ++ch)
          if (sums[ch] != 0)
            common::accumulate<D, Energy>::add(
                slot[ch * stride], Energy(sums[ch]));
      }
    };
    Ops<D>::template for_each_in_workgroup<nt>(write, lane);
  }
};

template <
    bool Backward,
    bool Derivatives,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Tables,
    typename Energy,
    typename Grad>
TMOL_DEVICE_FUNC void score_bonded(
    Tables const& tables,
    TView<Vec<Real, 3>, 1, D> const& coords,
    BondedBlock a,
    BondedBlock b,
    Energy& slot,
    int64_t stride,
    TView<Vec<Grad, 3>, 2, D> const& gradient,
    TView<Real, 1, D> weights = {},
    WorkgroupLane<D> lane = {}) {
  BondedOutput<Backward, Derivatives, Tables::channels, D, Real, Energy, Grad>
      out{&slot, stride, gradient, weights};
  LAUNCH_BOX_32;
  CTA_LAUNCH_T_PARAMS;
  auto lane_fn = [&](int tid) {
    tables.template evaluate<nt>(tid, coords, a, b, out);
  };
  Ops<D>::template for_each_in_workgroup<nt>(lane_fn, lane);
  if constexpr (!Backward) out.template reduce<Ops>(lane);
}

template <typename T, typename = void>
struct has_cpu_connection_cache : std::false_type {};

template <typename T>
struct has_cpu_connection_cache<T, std::void_t<typename T::ConnectionCache>>
    : std::true_type {};

template <typename T, typename = void>
struct has_cuda_connection_cache : std::false_type {};

template <typename T>
struct has_cuda_connection_cache<
    T,
    std::void_t<typename T::CudaConnectionCache>> : std::true_type {};

template <
    bool Backward,
    bool Derivatives,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename Tables,
    typename Energy,
    typename Grad>
void launch_bonded_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> first_type,
    TView<Vec<Int, 2>, 3, D> connections,
    Tables tables,
    TView<Energy, 4, D> values,
    TView<Vec<Grad, 3>, 2, D> gradient,
    bool pairs,
    TView<Real, 1, D> weights,
    TView<Int, 2, D> movable) {
  int const ports = connections.size(2);
  int const n_poses = first_rot.size(0);
  int const n_blocks = first_rot.size(1);
  int const groups =
      checked_dispatch_product(n_blocks, ports + 1, "bonded pose groups");
  int const block_count =
      checked_dispatch_product(n_poses, n_blocks, "bonded pose blocks");
  LAUNCH_BOX_128_OCC_AS(pose_launch_t, 5);
  using WG = WarpGroupConfig<D, pose_launch_t>;
  constexpr bool kDerivs = Backward || Derivatives;
  auto score = [=] TMOL_DEVICE_FUNC(int cta) {
#ifdef __NVCC__
    // Order connections outermost so all warps in a multi-warp CTA share the
    // same connection slot and empty/skipped connection CTAs retire together.
    int const conn = cta / block_count;
    int const rem = cta - conn * block_count;
    int const pose = rem / n_blocks;
    int const i = rem - pose * n_blocks;
#else
    int const pose = cta / groups;
    int const i = (cta % groups) / (ports + 1);
    int const conn = (cta % groups) % (ports + 1);
#endif
    int const type = first_type[pose][i];
    if (type < 0) return;
    int const j = conn == ports ? i : connections[pose][i][conn][0];
    // The lower-indexed block owns the pair, skipping missing (-1) partners.
    if (j < i || first_type[pose][j] < 0) return;
    if (bonded_pair_is_frozen<Tables>(movable, connections, pose, i, j)) return;
    auto& value = values[0][pose][pairs ? i : 0][pairs ? j : 0];
    if (Backward && Tables::channels == 1 && value == 0) return;
    BondedBlock a{type, conn == ports ? -1 : conn, offsets[first_rot[pose][i]]};
    BondedBlock b{};
    if (conn != ports)
      b = {
          first_type[pose][j],
          connections[pose][i][conn][1],
          offsets[first_rot[pose][j]]};
    score_bonded<Backward, kDerivs, Ops>(
        tables,
        coords,
        a,
        b,
        value,
        values.stride(0),
        gradient,
        weights,
        WG::lane());
  };
  Ops<D>::template foreach_pose_warp_workgroup<pose_launch_t>(
      mgr, first_rot.size(0), groups, score);
}

template <
    bool Backward,
    bool Derivatives,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename Tables>
void launch_bonded_rotamer(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 1, D> blocks,
    TView<Int, 1, D> poses,
    TView<Int, 1, D> types,
    TView<Vec<Int, 2>, 3, D> connections,
    Tables tables,
    TView<Int, 1, D> owners,
    TView<Int, 2, D> indices,
    TView<Real, 2, D> values,
    TView<Vec<Real, 3>, 2, D> gradient,
    bool block_pairs,
    TView<Int, 2, D> movable) {
  int const ports = connections.size(2);
  LAUNCH_BOX_128_OCC(5);
  using WG = WarpGroupConfig<D, launch_t>;
  constexpr bool kDerivs = Backward || Derivatives;
  auto score = [=] TMOL_DEVICE_FUNC(int entry) {
    int const owner = owners[entry];
    int const i = owner / (ports + 1);
    int const conn = owner % (ports + 1);
    if (movable.size(0)
        && bonded_pair_is_frozen<Tables>(
            movable,
            connections,
            poses[i],
            blocks[i],
            blocks[indices[2][entry]]))
      return;
    BondedBlock a{types[i], conn == ports ? -1 : conn, offsets[i]};
    BondedBlock b{};
    if (conn != ports) {
      // Respect the selected lockstep partner from sparse dispatch.
      int const j = indices[2][entry];
      b = {types[j], connections[poses[i]][blocks[i]][conn][1], offsets[j]};
    }
    int const index = Backward || block_pairs ? entry : indices[0][entry];
    score_bonded<Backward, kDerivs, Ops>(
        tables,
        coords,
        a,
        b,
        values[0][index],
        values.stride(0),
        gradient,
        {},
        WG::lane());
  };
  if (!Backward && block_pairs)
    Ops<D>::template foreach_independent_warp_workgroup<launch_t>(
        mgr, indices.size(1), score);
  else
    Ops<D>::template foreach_warp_workgroup<launch_t>(
        mgr, indices.size(1), score);
}

}  // namespace detail

template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename Tables,
    typename Energy,
    typename Grad>
void bonded_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> first_type,
    TView<Vec<Int, 2>, 3, D> connections,
    Tables tables,
    TView<Int, 2, D> movable,
    bool block_pairs,
    bool compute_derivs,
    TView<Energy, 4, D> values,
    TView<Vec<Grad, 3>, 2, D> gradient,
    TView<Real, 1, D> weights = {}) {
  int const ports = connections.size(2);
  int const groups = checked_dispatch_product(
      first_rot.size(1), int64_t(ports) + 1, "bonded per-pose dispatch");
  if (!groups || !first_rot.size(0)) return;
  bool const pairs = Backward || block_pairs;
  if (pairs) weights = {};
  bool const deriv = compute_derivs && !pairs;
  if constexpr (Backward) {
    detail::launch_bonded_pose<true, true, Ops>(
        mgr,
        coords,
        offsets,
        first_rot,
        first_type,
        connections,
        tables,
        values,
        gradient,
        pairs,
        weights,
        movable);
  } else if (deriv) {
    detail::launch_bonded_pose<false, true, Ops>(
        mgr,
        coords,
        offsets,
        first_rot,
        first_type,
        connections,
        tables,
        values,
        gradient,
        pairs,
        weights,
        movable);
  } else {
    detail::launch_bonded_pose<false, false, Ops>(
        mgr,
        coords,
        offsets,
        first_rot,
        first_type,
        connections,
        tables,
        values,
        gradient,
        pairs,
        weights,
        movable);
  }
}

// Entries are (pose, rotamer, partner). Forward writes per-entry or
// per-pose energies. Backward reads [channel, entry] upstream weights.
// A zero channel stride on gradient merges the channels into one VJP.
template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename Tables>
void bonded_rotamer(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 1, D> blocks,
    TView<Int, 1, D> poses,
    TView<Int, 1, D> types,
    TView<Vec<Int, 2>, 3, D> connections,
    Tables tables,
    TView<Int, 1, D> owners,
    TView<Int, 2, D> indices,
    TView<Real, 2, D> values,
    TView<Vec<Real, 3>, 2, D> gradient,
    bool block_pairs,
    bool compute_derivs,
    TView<Int, 2, D> movable = {}) {
  int const ports = connections.size(2);
  if (!indices.size(1)) return;
  // One warp per entry, four warps per CTA (as in bonded_pose).
  LAUNCH_BOX_128_OCC(5);
  using WG = WarpGroupConfig<D, launch_t>;
#ifdef __NVCC__
  if constexpr (
      !Backward && D == Device::CUDA
      && detail::has_cuda_connection_cache<Tables>::value) {
    int64_t const total = indices.size(1);
    if (block_pairs && !compute_derivs && total >= 16384) {
      int64_t const chunk_size = total < 65536 ? 8 : 32;
      int const n_chunks = int((total + chunk_size - 1) / chunk_size);
      auto score_chunk = [=] __device__(int chunk) {
        __shared__ typename Tables::CudaConnectionCache caches[WG::warps];
        auto& cache = caches[WG::warp_id()];
        int const tid = int(threadIdx.x & 31u);
        if (tid == 0) {
          cache.type1 = -1;
          cache.conn1 = -1;
          cache.type2 = -1;
          cache.conn2 = -1;
          cache.count = 0;
        }
        __syncwarp();
        int64_t const begin = int64_t(chunk) * chunk_size;
        int64_t const end =
            begin + chunk_size < total ? begin + chunk_size : total;
        for (int64_t entry = begin; entry < end; ++entry) {
          int const owner = owners[entry];
          int const i = owner / (ports + 1);
          int const conn = owner % (ports + 1);
          if (movable.size(0)
              && detail::bonded_pair_is_frozen<Tables>(
                  movable,
                  connections,
                  poses[i],
                  blocks[i],
                  blocks[indices[2][entry]]))
            continue;
          BondedBlock a{types[i], conn == ports ? -1 : conn, offsets[i]};
          BondedBlock b{};
          if (conn != ports) {
            int const j = indices[2][entry];
            b = {
                types[j],
                connections[poses[i]][blocks[i]][conn][1],
                offsets[j]};
          }
          detail::
              BondedOutput<false, false, Tables::channels, D, Real, Real, Real>
                  out{&values[0][entry], values.stride(0), gradient, {}};
          tables.template evaluate_cuda_cached<32>(
              tid, coords, a, b, out, cache);
          int shared = 0;
          Vec<Real, Tables::channels> sums;
#pragma unroll
          for (int ch = 0; ch < Tables::channels; ++ch) {
            if (!__any_sync(0xffffffffu, out.scores[ch] != Real(0))) {
              sums[ch] = Real(0);
              continue;
            }
            sums[ch] = Ops<D>::template reduce_in_workgroup<32>(
                out.scores[ch], shared, portable::plus_t<Real>(), WG::lane());
          }
          if (tid == 0) {
#pragma unroll
            for (int ch = 0; ch < Tables::channels; ++ch)
              if (sums[ch] != 0) values[ch][entry] += sums[ch];
          }
        }
      };
      Ops<D>::template foreach_independent_warp_workgroup<launch_t>(
          mgr, n_chunks, score_chunk);
      return;
    }
  }
#else
  if constexpr (
      !Backward && D == Device::CPU
      && detail::has_cpu_connection_cache<Tables>::value) {
    if (block_pairs && !compute_derivs) {
      Ops<D>::foreach_independent_range(
          indices.size(1), [&](int begin, int end) {
            typename Tables::ConnectionCache cache;
            for (int entry = begin; entry < end; ++entry) {
              int const owner = owners[entry];
              int const i = owner / (ports + 1);
              int const conn = owner % (ports + 1);
              if (movable.size(0)
                  && detail::bonded_pair_is_frozen<Tables>(
                      movable,
                      connections,
                      poses[i],
                      blocks[i],
                      blocks[indices[2][entry]]))
                continue;
              BondedBlock a{types[i], conn == ports ? -1 : conn, offsets[i]};
              BondedBlock b{};
              if (conn != ports) {
                int const j = indices[2][entry];
                b = {
                    types[j],
                    connections[poses[i]][blocks[i]][conn][1],
                    offsets[j]};
              }
              detail::BondedOutput<
                  false,
                  false,
                  Tables::channels,
                  D,
                  Real,
                  Real,
                  Real>
                  out{&values[0][entry], values.stride(0), gradient, {}};
              tables.evaluate_cpu_cached(coords, a, b, out, cache);
              for (int ch = 0; ch < Tables::channels; ++ch) {
                if (out.scores[ch] != 0) values[ch][entry] += out.scores[ch];
              }
            }
          });
      return;
    }
  }
#endif
  if constexpr (Backward) {
    detail::launch_bonded_rotamer<true, true, Ops>(
        mgr,
        coords,
        offsets,
        blocks,
        poses,
        types,
        connections,
        tables,
        owners,
        indices,
        values,
        gradient,
        block_pairs,
        movable);
  } else if (compute_derivs) {
    detail::launch_bonded_rotamer<false, true, Ops>(
        mgr,
        coords,
        offsets,
        blocks,
        poses,
        types,
        connections,
        tables,
        owners,
        indices,
        values,
        gradient,
        block_pairs,
        movable);
  } else {
    detail::launch_bonded_rotamer<false, false, Ops>(
        mgr,
        coords,
        offsets,
        blocks,
        poses,
        types,
        connections,
        tables,
        owners,
        indices,
        values,
        gradient,
        block_pairs,
        movable);
  }
}

}  // namespace tmol::score::common
