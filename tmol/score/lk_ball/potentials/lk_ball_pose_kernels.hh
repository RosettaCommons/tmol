#pragma once

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_kernels.hh>
#include <cstring>
#include <type_traits>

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

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Launch,
    typename Eval>
void launch_lk_ball_pose_pair_workgroups(
    ContextManager& mgr, int n_poses, int max_n_blocks, Eval eval) {
  int const n_pairs = score::common::checked_triangular_size(
      max_n_blocks, true, "LK-ball block-pair dispatch");
  int const n_candidate_pairs = score::common::checked_dispatch_product(
      n_poses, n_pairs, "LK-ball block-pair dispatch");
#ifdef __NVCC__
  auto eval_all = ([=] TMOL_DEVICE_FUNC(int cta) {
    eval(cta, TilePairModeTag<common::TilePairMode::InterAndIntra>{});
  });
  // The specialized kernels remove the cold intra/inter instruction path.
  // Use them only once their throughput gain exceeds the extra launch cost.
  constexpr int min_split_workgroups = 1 << 15;
  if (max_n_blocks > 1 && n_candidate_pairs >= min_split_workgroups) {
    auto eval_interres = ([=] TMOL_DEVICE_FUNC(int cta) {
      eval(cta, TilePairModeTag<common::TilePairMode::Inter>{});
    });
    auto eval_intrares = ([=] TMOL_DEVICE_FUNC(int cta) {
      eval(cta, TilePairModeTag<common::TilePairMode::Intra>{});
    });
    DeviceDispatch<Dev>::template foreach_pose_workgroup<Launch>(
        mgr, n_poses, n_pairs - max_n_blocks, eval_interres);
    DeviceDispatch<Dev>::template foreach_pose_workgroup<Launch>(
        mgr, n_poses, max_n_blocks, eval_intrares);
    return;
  }
  DeviceDispatch<Dev>::template foreach_pose_workgroup<Launch>(
      mgr, n_poses, n_pairs, eval_all);
#else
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
  if (split_pairs && max_n_blocks > 1) {
    // Inter pass scans compact neighbor list; intra pass launches directly
    // over n_poses * max_n_blocks. Movable filters disable this split.
    auto eval_inter = ([=] TMOL_DEVICE_FUNC(int cta) {
      eval(
          cta,
          TilePairModeTag<TilePairMode::Inter, TilePairMode::InterAndIntra>{});
    });
    auto eval_intra = ([=] TMOL_DEVICE_FUNC(int cta) {
      eval(cta, TilePairModeTag<TilePairMode::Intra, TilePairMode::Intra>{});
    });
    common::sphere_overlap::
        launch_precomputed_block_neighbors<DeviceDispatch, Dev, Launch, Int>(
            mgr, neighbors, n_poses, max_n_blocks, eval_inter);
    DeviceDispatch<Dev>::template foreach_pose_workgroup<Launch>(
        mgr, n_poses, max_n_blocks, eval_intra);
  } else {
    auto eval_all = ([=] TMOL_DEVICE_FUNC(int cta) {
      eval(cta, TilePairModeTag<TilePairMode::InterAndIntra>{});
    });
    common::sphere_overlap::
        launch_precomputed_block_neighbors<DeviceDispatch, Dev, Launch, Int>(
            mgr, neighbors, n_poses, max_n_blocks, eval_all);
  }
}
#endif

template <
    class Potential,
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename Launch,
    bool AccumulateEnergy,
    class Ctx>
struct LKBallPoseEvaluator {
  Ctx ctx;
  using Shared = LKBallSharedMem<Real, Launch>;
#ifdef __NVCC__
  template <typename ModeTag>
  TMOL_DEVICE_FUNC void operator()(int cta, ModeTag pair_mode_tag) const {
    constexpr auto pair_mode = decltype(pair_mode_tag)::value;
    constexpr auto index_mode = decltype(pair_mode_tag)::index_mode;
#else
  void operator()(int cta) const {
    constexpr auto pair_mode = common::TilePairMode::InterAndIntra;
    constexpr auto index_mode = pair_mode;
#endif
    SHARED_MEMORY Shared shared;
    if constexpr (Backward) {
      lk_ball_eval_derivs<
          Potential,
          DeviceDispatch,
          Dev,
          Real,
          Int,
          Launch,
          decltype(ctx),
          Shared,
          pair_mode,
          index_mode,
          AccumulateEnergy>(ctx, shared, cta);
    } else {
      lk_ball_eval_energies_by_block<
          Potential,
          DeviceDispatch,
          Dev,
          Real,
          Int,
          Launch,
          decltype(ctx),
          Shared,
          pair_mode,
          index_mode>(ctx, shared, cta);
    }
  }
};

template <
    class Potential,
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    bool AccumulateEnergy = false,
    class Ctx>
void lk_ball_pose_native(
    ContextManager& mgr,
    Ctx ctx,
    TView<Int, 1, Dev> compact_neighbors,
    int n_poses,
    bool allow_split_pairs = true,
    common::sphere_overlap::CpuNeighborShard shard = {}) {
  LAUNCH_BOX_32_OCC(16);
  LKBallPoseEvaluator<
      Potential,
      Backward,
      DeviceDispatch,
      Dev,
      Real,
      Int,
      launch_t,
      AccumulateEnergy,
      Ctx>
      eval{ctx};
  bool const use_compact = compact_neighbors.size(0) > 0;
#ifdef __NVCC__
  if (use_compact) {
    // Use a fixed pair traversal for wider minimizer forces. Switching
    // specialization with batch size changes the order of float arithmetic.
    constexpr bool precise =
        AccumulateEnergy && !std::is_same_v<typename Ctx::Gradient, Real>;
    constexpr int min_split_workgroups = 1 << 15;
    bool const split =
        allow_split_pairs && (Backward || !ctx.output_block_pair_energies)
        && (precise || compact_neighbors.size(0) - 1 >= min_split_workgroups);
    launch_lk_ball_compact_pose_pair_workgroups<
        DeviceDispatch,
        Dev,
        launch_t,
        Int>(mgr, compact_neighbors, n_poses, ctx.max_n_blocks, eval, split);
  } else if constexpr (Backward) {
    int const n_candidates = common::checked_dispatch_product(
        n_poses, ctx.n_block_pairs, "LK-ball derivative block-pair dispatch");
    constexpr int max_workgroups = 1 << 14;
    int const n_workgroups =
        n_candidates < max_workgroups ? n_candidates : max_workgroups;
    auto strided = [=] TMOL_DEVICE_FUNC(int cta) {
      for (int i = cta; i < n_candidates; i += n_workgroups)
        eval(i, TilePairModeTag<common::TilePairMode::InterAndIntra>{});
    };
    DeviceDispatch<Dev>::template foreach_workgroup<launch_t>(
        mgr, n_workgroups, strided);
  } else {
    launch_lk_ball_pose_pair_workgroups<DeviceDispatch, Dev, launch_t>(
        mgr, n_poses, ctx.max_n_blocks, eval);
  }
#else
  if (use_compact) {
    common::sphere_overlap::
        launch_precomputed_block_neighbors<DeviceDispatch, Dev, launch_t, Int>(
            mgr, compact_neighbors, n_poses, ctx.max_n_blocks, eval, shard);
  } else {
    launch_lk_ball_pose_pair_workgroups<DeviceDispatch, Dev, launch_t>(
        mgr, n_poses, ctx.max_n_blocks, eval);
  }
#endif
}

#ifndef __NVCC__
namespace lk_ball_detail {

// Consecutive rotamer candidates on CPU often share the first rotamer and the
// backbone atoms (plus their attached waters) of the second. Keep one
// single-tile cache per worker thread and reuse unchanged polar/occluder
// pair energies in the exact same accumulation order.
template <typename Real, typename Shared>
struct LKBallRotamerTileCache {
  common::BlockPair previous{-1};
  int previous_offset2 = 0;
  bool r2_occ_reuse[lk_tile_size];
  bool r2_pol_reuse[lk_tile_size];
  lk_ball_Vt<Real> r1_pol_r2_occ[lk_tile_size][lk_tile_size];
  lk_ball_Vt<Real> r2_pol_r1_occ[lk_tile_size][lk_tile_size];
  Shared shared;
  LKBallScoringData<Real> data{};
};

template <
    class Potential,
    template <tmol::Device> class Ops,
    typename Real,
    typename Int,
    typename launch_t,
    class Ctx,
    class Cache>
void lk_ball_eval_rotamer_pair_cpu_cached(
    Ctx const& ctx, int cta, Cache& cache) {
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
    lk_ball_eval_energies_by_block<
        Potential,
        Ops,
        tmol::Device::CPU,
        Real,
        Int,
        launch_t>(ctx, local_shared, cta);
    return;
  }

  CTA_LAUNCH_T_PARAMS;
  auto& data = cache.data;
  auto& shared = cache.shared;

  bool const same = cache.previous.pose == pair.pose
                    && cache.previous.rot1 == pair.rot1
                    && cache.previous.block2 == pair.block2
                    && cache.previous.type2 == pair.type2;

  if (!same) {
    data = LKBallScoringData<Real>{};
    detail::prepare_lk_ball_pair<Ops, tmol::Device::CPU, nt>(
        ctx, pair, data, shared, {});
    detail::load_lk_ball_tile<Ops, tmol::Device::CPU, nt>(
        ctx, 0, 0, data.r1.n_atoms, data.r1, shared.m.atoms.conn_ats1, {});
    detail::load_lk_ball_tile<Ops, tmol::Device::CPU, nt>(
        ctx, 0, 0, data.r2.n_atoms, data.r2, shared.m.atoms.conn_ats2, {});
    for (int occ = 0; occ < data.r2.n_occluders; ++occ)
      cache.r2_occ_reuse[occ] = false;
    for (int pol = 0; pol < data.r2.n_polars; ++pol)
      cache.r2_pol_reuse[pol] = false;
  } else {
    int const offset2 = ctx.rot_coord_offset[pair.rot2];
    data.r2.rot_coord_offset = offset2;
    data.r2.pose_coords = reinterpret_cast<Real*>(&ctx.rot_coords[offset2]);
    data.r2.water_coords =
        reinterpret_cast<Real*>(&ctx.water_coords[offset2][0]);
    data.totals = {};

    int const prev_off = cache.previous_offset2;
    for (int occ = 0; occ < data.r2.n_occluders; ++occ) {
      int const tile_ind = data.r2.pol_occ_tile_inds[occ];
      auto const& a = ctx.rot_coords[prev_off + tile_ind];
      auto const& b = ctx.rot_coords[offset2 + tile_ind];
      bool unchanged = a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
      if (unchanged) {
        auto const& p = data.r2.lk_ball_params[occ];
        if (p.is_donor || p.is_acceptor) {
          unchanged = std::memcmp(
                          &ctx.water_coords[prev_off + tile_ind][0],
                          &ctx.water_coords[offset2 + tile_ind][0],
                          lk_max_n_water * 3 * sizeof(Real))
                      == 0;
        }
      }
      cache.r2_occ_reuse[occ] = unchanged;
    }
    for (int pol = 0; pol < data.r2.n_polars; ++pol) {
      int const tile_ind = data.r2.pol_occ_tile_inds[pol];
      auto const& a = ctx.rot_coords[prev_off + tile_ind];
      auto const& b = ctx.rot_coords[offset2 + tile_ind];
      bool unchanged = a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
      if (unchanged) {
        unchanged = std::memcmp(
                        &ctx.water_coords[prev_off + tile_ind][0],
                        &ctx.water_coords[offset2 + tile_ind][0],
                        lk_max_n_water * 3 * sizeof(Real))
                    == 0;
      }
      cache.r2_pol_reuse[pol] = unchanged;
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
        if (!(first ? cache.r2_occ_reuse[j] : cache.r2_pol_reuse[i])) {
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

  auto const& totals = data.totals;
  for (int term = 0; term < n_lk_ball_score_types; ++term) {
    if (ctx.output_block_pair_energies)
      ctx.output[term][cta] = totals[term];
    else
      accumulate<tmol::Device::CPU, typename Ctx::Energy>::add(
          ctx.output[term][pair.pose], totals[term]);
  }
}

}  // namespace lk_ball_detail
#endif

// Sparse dispatch consumes prepared candidate/water coordinates. Both outputs
// start at zero; weights view is [4,n_pairs,1,1] over rank-2 upstream storage.
// Keep the mature sparse CUDA derivative accumulation policy independent of
// the whole-pose shared-scratch optimization.
template <
    class Potential,
    bool Backward,
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    class Ctx>
void lk_ball_rotamer_native(ContextManager& mgr, Ctx ctx) {
  LAUNCH_BOX_32;
#ifndef __NVCC__
  if constexpr (!Backward && D == tmol::Device::CPU) {
    using Shared = LKBallSharedMem<Real, launch_t>;
    using Cache = lk_ball_detail::LKBallRotamerTileCache<Real, Shared>;
    Ops<D>::foreach_independent_range(
        ctx.dispatch_indices.size(1), [&](int begin, int end) {
          Cache cache;
          for (int cta = begin; cta < end; ++cta) {
            lk_ball_detail::lk_ball_eval_rotamer_pair_cpu_cached<
                Potential,
                Ops,
                Real,
                Int,
                launch_t>(ctx, cta, cache);
          }
        });
    return;
  }
#endif
  auto evaluate = [ctx] TMOL_DEVICE_FUNC(int cta) {
    using Shared = LKBallSharedMem<Real, launch_t>;
    SHARED_MEMORY Shared shared;
    if constexpr (Backward)
      lk_ball_eval_derivs<Potential, Ops, D, Real, Int, launch_t>(
          ctx, shared, cta);
    else
      lk_ball_eval_energies_by_block<Potential, Ops, D, Real, Int, launch_t>(
          ctx, shared, cta);
  };
  if constexpr (Backward)
    Ops<D>::template foreach_workgroup<launch_t>(
        mgr, ctx.dispatch_indices.size(1), evaluate);
  else
    Ops<D>::template foreach_independent_workgroup<launch_t>(
        mgr, ctx.dispatch_indices.size(1), evaluate);
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
