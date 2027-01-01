#pragma once

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/rotamer_reuse.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_kernels.hh>
#include <cstring>
#include <type_traits>
#if !defined(__NVCC__) && !TMOL_PORTABLE_METAL
#include <vector>
#endif

// Complete pose execution of the common LK-ball physics. Bindings supply
// current-coordinate neighbors, zeroed outputs and coordinate/water gradients.
namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {
template <
    typename Real,
    typename Int,
    tmol::Device D,
    int OutRank = 4,
    typename GradReal = Real,
    typename EnergyReal = Real>
using LKBallCtx = LKBallCtxT<
    tmol::score::common::TViewBinder<D>::template View,
    Real,
    Int,
    OutRank,
    GradReal,
    EnergyReal>;

using tmol::portable::Vec;

template <common::TilePairMode Mode, common::TilePairMode IndexMode = Mode>
struct TilePairModeTag : std::integral_constant<common::TilePairMode, Mode> {
  static constexpr auto index_mode = IndexMode;
};

#ifdef __NVCC__
// Named functor deduplicates Intra and InterAndIntra kernels across dense and
// compact launch paths in .nv_fatbin.
template <
    typename Eval,
    common::TilePairMode Mode,
    common::TilePairMode IndexMode = Mode>
struct LKBallModeFunctor {
  Eval eval;
  TMOL_DEVICE_FUNC void operator()(int cta) const {
    eval(cta, TilePairModeTag<Mode, IndexMode>{});
  }
};
#endif

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Launch,
    typename Eval>
void launch_lk_ball_pose_pair_workgroups(
    ContextManager& mgr, int n_poses, int max_n_blocks, Eval eval) {
  int const n_pairs = common::checked_triangular_size(
      max_n_blocks, true, "LK-ball block-pair dispatch");
  int const n_candidates = common::checked_dispatch_product(
      n_poses, n_pairs, "LK-ball block-pair dispatch");
#ifdef __NVCC__
  using common::TilePairMode;
  auto launch = [&](int per_pose, auto mode_tag) {
    DeviceDispatch<Dev>::template foreach_pose_warp_workgroup<Launch>(
        mgr,
        n_poses,
        per_pose,
        LKBallModeFunctor<Eval, decltype(mode_tag)::value>{eval});
  };
  if (max_n_blocks > 1 && n_candidates >= (1 << 15)) {
    launch(n_pairs - max_n_blocks, TilePairModeTag<TilePairMode::Inter>{});
    launch(max_n_blocks, TilePairModeTag<TilePairMode::Intra>{});
    return;
  }
  launch(n_pairs, TilePairModeTag<TilePairMode::InterAndIntra>{});
#else
  (void)n_candidates;
  DeviceDispatch<Dev>::template foreach_pose_workgroup<Launch>(
      mgr, n_poses, n_pairs, eval);
#endif
}

#ifdef __NVCC__
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Launch,
    typename Int,
    typename Eval>
void launch_lk_ball_compact_pose_pair_workgroups(
    ContextManager& mgr,
    TView<Int, 1, Dev> neighbors,
    int n_poses,
    int max_n_blocks,
    Eval eval,
    bool split_pairs) {
  using common::TilePairMode;
  auto launch = [&](auto functor) {
    common::sphere_overlap::
        launch_precomputed_block_neighbors<DeviceDispatch, Dev, Launch, Int>(
            mgr, neighbors, n_poses, max_n_blocks, functor);
  };
  if (split_pairs && max_n_blocks > 1) {
    launch(
        LKBallModeFunctor<
            Eval,
            TilePairMode::Inter,
            TilePairMode::InterAndIntra>{eval});
    DeviceDispatch<Dev>::template foreach_pose_warp_workgroup<Launch>(
        mgr,
        n_poses,
        max_n_blocks,
        LKBallModeFunctor<Eval, TilePairMode::Intra>{eval});
  } else {
    launch(LKBallModeFunctor<Eval, TilePairMode::InterAndIntra>{eval});
  }
}
#endif

template <
    class Potential,
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Launch,
    bool AccumulateEnergy,
    class Ctx>
struct LKBallPoseEvaluator {
  Ctx ctx;
  using WG = common::WarpGroupConfig<Dev, Launch>;
  LAUNCH_BOX_32_OCC_AS(warp_launch_t, 16);
  using Shared = LKBallSharedMem<typename Ctx::Scalar, warp_launch_t>;
#ifdef __NVCC__
  template <typename ModeTag>
  TMOL_DEVICE_FUNC void operator()(int cta, ModeTag pair_mode_tag) const {
    constexpr auto pair_mode = decltype(pair_mode_tag)::value;
    constexpr auto index_mode = decltype(pair_mode_tag)::index_mode;
    SHARED_MEMORY Shared shared[WG::warps];
    evaluate_lk_ball_block<
        Potential,
        Backward,
        DeviceDispatch,
        Dev,
        AccumulateEnergy,
        pair_mode,
        index_mode>(ctx, shared[WG::warp_id()], cta, WG::lane());
  }
  TMOL_DEVICE_FUNC void operator()(int cta) const {
    (*this)(cta, TilePairModeTag<common::TilePairMode::InterAndIntra>{});
  }
#else
  void operator()(int cta) const {
    SHARED_MEMORY Shared shared[WG::warps];
    evaluate_lk_ball_block<
        Potential,
        Backward,
        DeviceDispatch,
        Dev,
        AccumulateEnergy>(ctx, shared[WG::warp_id()], cta, WG::lane());
  }
#endif
};

template <
    class Potential,
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    bool AccumulateEnergy = false,
    tmol::Device Dev,
    typename Int,
    class Ctx>
void lk_ball_pose_native(
    ContextManager& mgr,
    Ctx ctx,
    TView<Int, 1, Dev> compact_neighbors,
    int n_poses,
    bool allow_split_pairs = true,
    common::sphere_overlap::CpuNeighborShard shard = {}) {
  ctx.n_block_pairs = common::checked_triangular_size(
      ctx.max_n_blocks, true, "LK-ball block-pair dispatch");
  int const max_n_blocks = static_cast<int>(ctx.max_n_blocks);
  // 6 resident CTAs/SM (80 regs/thread) keeps FP32 forward spill-free;
  // FP32 backward uses 5 CTAs/SM (96 regs/thread) to stay spill-free with
  // stride-aware water views; FP64 uses 4 CTAs/SM (128 regs/thread).
  LAUNCH_BOX_128_OCC_AS(f32_fwd_launch_t, 6);
  LAUNCH_BOX_128_OCC_AS(f32_bwd_launch_t, 5);
  LAUNCH_BOX_128_OCC_AS(f64_launch_t, 4);
  using f32_launch_t =
      std::conditional_t<Backward, f32_bwd_launch_t, f32_fwd_launch_t>;
  using launch_t = std::conditional_t<
      (sizeof(typename Ctx::Scalar) > 4),
      f64_launch_t,
      f32_launch_t>;
  using Eval = LKBallPoseEvaluator<
      Potential,
      Backward,
      DeviceDispatch,
      Dev,
      launch_t,
      AccumulateEnergy,
      Ctx>;
  Eval eval{ctx};
  bool const use_compact = compact_neighbors.size(0) > 0;
#ifdef __NVCC__
  if (use_compact) {
    // Use a fixed pair traversal for wider minimizer forces. Switching
    // specialization with batch size changes the order of float arithmetic.
    constexpr bool precise =
        AccumulateEnergy
        && !std::is_same_v<typename Ctx::Gradient, typename Ctx::Scalar>;
    bool const split =
        allow_split_pairs && (Backward || !ctx.output_block_pair_energies)
        && (precise || compact_neighbors.size(0) - 1 >= (1 << 15));
    launch_lk_ball_compact_pose_pair_workgroups<
        DeviceDispatch,
        Dev,
        launch_t,
        Int>(mgr, compact_neighbors, n_poses, max_n_blocks, eval, split);
  } else if constexpr (Backward) {
    int const n_candidates = common::checked_dispatch_product(
        n_poses, ctx.n_block_pairs, "LK-ball block-pair dispatch");
    constexpr int max_workgroups = 1 << 14;
    int const n_workgroups =
        n_candidates < max_workgroups ? n_candidates : max_workgroups;
    auto strided = [=] TMOL_DEVICE_FUNC(int cta) {
      for (int i = cta; i < n_candidates;) {
        eval(i, TilePairModeTag<common::TilePairMode::InterAndIntra>{});
        if (n_candidates - i <= n_workgroups) break;
        i += n_workgroups;
      }
    };
    DeviceDispatch<Dev>::template foreach_warp_workgroup<launch_t>(
        mgr, n_workgroups, strided);
  } else {
    launch_lk_ball_pose_pair_workgroups<DeviceDispatch, Dev, launch_t>(
        mgr, n_poses, max_n_blocks, eval);
  }
#else
  if (use_compact) {
    common::sphere_overlap::
        launch_precomputed_block_neighbors<DeviceDispatch, Dev, launch_t, Int>(
            mgr, compact_neighbors, n_poses, max_n_blocks, eval, shard);
  } else {
    launch_lk_ball_pose_pair_workgroups<DeviceDispatch, Dev, launch_t>(
        mgr, n_poses, max_n_blocks, eval);
  }
#endif
}

namespace lk_ball_detail {

// Polar atoms are a prefix of the occluders. Only they and bridging
// occluders read attached waters. An absent site has a NaN x coordinate.
template <typename Ctx>
TMOL_DEVICE_FUNC int changed_occluder(
    Ctx const& c, int type, int old, int now, int index) {
  int const tile = index / lk_tile_size, occ = index % lk_tile_size;
  if (occ >= c.block_type_tile_n_occluder_atoms[type][tile]) return -1;
  int const j =
      tile * lk_tile_size + c.block_type_tile_pol_occ_inds[type][tile][occ];
  if (!common::detail::same_xyz(c.rot_coords[old + j], c.rot_coords[now + j]))
    return j;
  auto const& p = c.block_type_tile_lk_ball_params[type][tile][occ];
  if (occ < c.block_type_tile_n_polar_atoms[type][tile]
      || (tmol::score::ljlk::potentials::ljlk_flag_bits(p.flags)
          & (tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR
             | tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
             != 0u) {
    for (int w = 0; w < lk_max_n_water; ++w) {
      auto const& a = c.water_coords[old + j][w];
      auto const& b = c.water_coords[now + j][w];
      if (!common::detail::same_xyz(a, b)
          && !(
              tmol::portable::math::isnan(a[0])
              && tmol::portable::math::isnan(b[0])))
        return j;
    }
  }
  return -1;
}

#if !defined(__NVCC__) && !TMOL_PORTABLE_METAL
// Per scoring call: an exclusion bound for each direction and the mask for
// the common consecutive-rotamer transition. No state survives a call.
template <typename Real>
struct RotamerBounds {
  struct Box {
    Vec<Real, 3> lo{}, hi{};
    bool empty = true;

    void include(Vec<Real, 3> xyz) {
      if (empty) {
        lo = hi = xyz;
        empty = false;
      } else {
        for (int k = 0; k < 3; ++k) {
          if (xyz[k] < lo[k]) lo[k] = xyz[k];
          if (xyz[k] > hi[k]) hi[k] = xyz[k];
        }
      }
    }

    bool outside(Box const& other, Real cutoff2) const {
      if (empty || other.empty) return true;
      Vec<Real, 3> gap;
      for (int k = 0; k < 3; ++k)
        gap[k] = lo[k] > other.hi[k]   ? lo[k] - other.hi[k]
                 : other.lo[k] > hi[k] ? other.lo[k] - hi[k]
                                       : Real(0);
      return gap.squaredNorm() >= cutoff2;
    }
  } polar, occ;
  bool finite = true;
  unsigned adjacent = 0;
};

template <typename Ctx>
auto rotamer_bounds(Ctx const& c, int count) {
  using Real = typename Ctx::Scalar;
  std::vector<RotamerBounds<Real>> result;
  int const n = c.rot_coord_offset.size(0);
  if (!c.output_block_pair_energies || n == 0 || count / n < 2) return result;
  result.resize(n);
  for (int r = 0; r < n; ++r) {
    int const t = c.block_type_ind_for_rot[r];
    if (t < 0 || c.block_type_n_atoms[t] > lk_tile_size
        || c.rot_coord_offset[r] < 0)
      continue;
    auto& b = result[r];
    bool const same = r && t == c.block_type_ind_for_rot[r - 1]
                      && c.block_ind_for_rot[r] == c.block_ind_for_rot[r - 1]
                      && c.rot_coord_offset[r - 1] >= 0;
    for (int j = 0; j < c.block_type_tile_n_occluder_atoms[t][0]; ++j) {
      if (same
          && changed_occluder(
                 c, t, c.rot_coord_offset[r - 1], c.rot_coord_offset[r], j)
                 < 0)
        b.adjacent |= 1u << j;
      int const atom =
          c.rot_coord_offset[r] + c.block_type_tile_pol_occ_inds[t][0][j];
      auto xyz = c.rot_coords[atom];
      for (int k = 0; k < 3; ++k)
        b.finite &= tmol::portable::math::isfinite(xyz[k]);
      b.occ.include(xyz);
      if (j < c.block_type_tile_n_polar_atoms[t][0]) {
        for (int w = 0; w < lk_max_n_water; ++w)
          if (!tmol::portable::math::isnan(c.water_coords[atom][w][0])) {
            b.polar.include(xyz);
            break;
          }
      }
    }
  }
  return result;
}

// Consecutive rotamer candidates on CPU often share the first rotamer and the
// backbone atoms (plus their attached waters) of the second. Keep one
// single-tile cache per worker thread and reuse unchanged polar/occluder
// pair energies in the exact same accumulation order.
template <typename Real, typename Shared>
struct LKBallRotamerTileCache {
  common::BlockPair previous{-1};
  int previous_offset2 = 0;
  bool r2_occ_reuse[lk_tile_size];
  lk_ball_Vt<Real> r1_pol_r2_occ[lk_tile_size][lk_tile_size];
  lk_ball_Vt<Real> r2_pol_r1_occ[lk_tile_size][lk_tile_size];
  Shared shared;
  LKBallScoringData<Real> data{};
};

template <
    class Potential,
    template <tmol::Device> class Ops,
    typename Real,
    typename launch_t,
    class Ctx,
    class Cache>
void lk_ball_eval_rotamer_pair_cpu_cached(
    Ctx const& ctx, int cta, Cache& cache, RotamerBounds<Real> const* bounds) {
  common::BlockPair pair;
  if (!detail::load_lk_ball_pair<
          common::TilePairMode::InterAndIntra,
          common::TilePairMode::InterAndIntra>(ctx, cta, pair))
    return;

  if (pair.block1 == pair.block2
      || ctx.block_type_n_atoms[pair.type1] > lk_tile_size
      || ctx.block_type_n_atoms[pair.type2] > lk_tile_size) {
    using Shared = LKBallSharedMem<Real, launch_t>;
    Shared local_shared;
    evaluate_lk_ball_block<Potential, false, Ops, tmol::Device::CPU>(
        ctx, local_shared, cta);
    return;
  }

  CTA_LAUNCH_T_PARAMS;
  auto& data = cache.data;
  auto& shared = cache.shared;

  if (bounds) {
    auto const& a = bounds[pair.rot1];
    auto const& b = bounds[pair.rot2];
    Real const reach = ctx.global_params[0].distance_threshold;
    if (a.finite && b.finite && a.polar.outside(b.occ, reach * reach)
        && b.polar.outside(a.occ, reach * reach))
      return;
  }

  if (!common::detail::same_rotamer_row(cache.previous, pair)) {
    data = LKBallScoringData<Real>{};
    detail::prepare_lk_ball_pair<Ops, tmol::Device::CPU, nt>(
        ctx, pair, data, shared, {});
    detail::load_lk_ball_tile<Ops, tmol::Device::CPU, nt>(
        ctx, 0, 0, data.r1.n_atoms, data.r1, shared.m.atoms.conn_ats1, {});
    detail::load_lk_ball_tile<Ops, tmol::Device::CPU, nt>(
        ctx, 0, 0, data.r2.n_atoms, data.r2, shared.m.atoms.conn_ats2, {});
    for (int occ = 0; occ < data.r2.n_occluders; ++occ)
      cache.r2_occ_reuse[occ] = false;
  } else {
    int const offset2 = ctx.rot_coord_offset[pair.rot2];
    data.r2.rot_coord_offset = offset2;
    data.r2.pose_coords = reinterpret_cast<Real*>(&ctx.rot_coords[offset2]);
    data.totals = {};

    if (bounds && pair.rot2 > 0 && cache.previous.rot2 == pair.rot2 - 1) {
      unsigned const mask = bounds[pair.rot2].adjacent;
      for (int occ = 0; occ < data.r2.n_occluders; ++occ)
        cache.r2_occ_reuse[occ] = (mask >> occ) & 1u;
    } else {
      for (int occ = 0; occ < data.r2.n_occluders; ++occ)
        cache.r2_occ_reuse[occ] =
            changed_occluder(
                ctx, pair.type2, cache.previous_offset2, offset2, occ)
            < 0;
    }
  }
  cache.previous = pair;
  cache.previous_offset2 = data.r2.rot_coord_offset;

  common::for_each_directed_pair<nt>(
      0,
      data.r1.n_polars,
      data.r1.n_occluders,
      data.r2.n_polars,
      data.r2.n_occluders,
      [&](bool first, int i, int j) {
        auto& value =
            first ? cache.r1_pol_r2_occ[i][j] : cache.r2_pol_r1_occ[i][j];
        if (!cache.r2_occ_reuse[first ? j : i]) {
          auto const& pol = first ? data.r1 : data.r2;
          auto const& occ = first ? data.r2 : data.r1;
          int const p = pol.pol_occ_tile_inds[i];
          int const o = occ.pol_occ_tile_inds[j];
          int const separation =
              common::count_pair::interres_separation<lk_tile_size>(
                  data, first ? p : o, first ? o : p);
          value = lk_ball_atom_pair<
              Potential,
              lk_max_n_water,
              tmol::Device::CPU,
              false>(
              ctx,
              i,
              j,
              p,
              o,
              pol,
              occ,
              data.global_params,
              separation,
              0,
              0,
              {});
        }
        data.add(value);
      });

  for (int term = 0; term < n_lk_ball_score_types; ++term) {
    if (ctx.output_block_pair_energies)
      ctx.output[term][cta] = data.totals[term];
    else
      accumulate<tmol::Device::CPU, typename Ctx::Energy>::add(
          ctx.output[term][pair.pose], data.totals[term]);
  }
}

#endif
}  // namespace lk_ball_detail

// Sparse dispatch consumes prepared candidate/water coordinates. Both outputs
// start at zero; weights view is [4,n_pairs,1,1] over rank-2 upstream storage.
// Keep the mature sparse CUDA derivative accumulation policy independent of
// the whole-pose shared-scratch optimization.
template <
    class Potential,
    bool Backward,
    template <tmol::Device> class Ops,
    tmol::Device D,
    class Ctx>
void lk_ball_rotamer_native(ContextManager& mgr, Ctx ctx) {
  using Real = typename Ctx::Scalar;
  // One warp per rotamer pair, four warps per CTA (as in the pose kernels).
  // 6 resident CTAs/SM (80 regs/thread) keeps every FP32 LK-ball kernel
  // spill-free while lifting occupancy from 5 to 6 CTAs/SM.
  LAUNCH_BOX_128_OCC_AS(f32_launch_t, 6);
  LAUNCH_BOX_128_OCC_AS(f64_launch_t, 4);
  using launch_t =
      std::conditional_t<(sizeof(Real) > 4), f64_launch_t, f32_launch_t>;
  using Eval =
      LKBallPoseEvaluator<Potential, Backward, Ops, D, launch_t, false, Ctx>;
  Eval evaluate{ctx};
  int const count = ctx.dispatch_indices.size(1);
  if constexpr (Backward) {
    Ops<D>::template foreach_warp_workgroup<launch_t>(mgr, count, evaluate);
  } else {
    bool const wide = ctx.output_block_pair_energies
                      && common::detail::multi_tile_rotamers(ctx);
    auto reuse = [=] TMOL_DEVICE_FUNC(int i) {
      auto changed = [&](int type, int old, int now, int j) {
        return lk_ball_detail::changed_occluder(ctx, type, old, now, j);
      };
      if (!common::detail::unchanged_interactions(
              ctx, i, ctx.global_params[0].distance_threshold, changed))
        return false;
      Ops<D>::template for_each_in_workgroup<lk_tile_size>([&](int tid) {
        if (!tid)
          for (int term = 0; term < n_lk_ball_score_types; ++term)
            ctx.output[term][i] = ctx.output[term][i - 1];
      });
      return true;
    };
#ifdef __NVCC__
    common::detail::launch_rotamer_pairs<Ops, D, launch_t>(
        mgr, count, wide, evaluate, reuse);
#elif !TMOL_PORTABLE_METAL
    using Cache =
        lk_ball_detail::LKBallRotamerTileCache<Real, typename Eval::Shared>;
    static_assert(D == tmol::Device::CPU);
    auto const bounds = lk_ball_detail::rotamer_bounds(ctx, count);
    Ops<D>::foreach_independent_range(count, [&](int begin, int end) {
      Cache cache;
      for (int i = begin; i < end; ++i)
        if (!wide || i == begin || !reuse(i))
          lk_ball_detail::lk_ball_eval_rotamer_pair_cpu_cached<
              Potential,
              Ops,
              Real,
              launch_t>(
              ctx, i, cache, bounds.empty() ? nullptr : bounds.data());
    });
#endif
  }
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
