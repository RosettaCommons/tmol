#pragma once

// The pose and sparse launches share tile traversal and reductions. The
// context's output rank selects the destination at compile time.

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/lk_ball/potentials/lk_ball.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_ctx.hh>
// Scoped constants also work when all score headers share one translation unit.
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

namespace common = tmol::score::common;
using tmol::portable::Vec;
using tmol::score::common::accumulate;
using tmol::score::common::WorkgroupLane;

// Shared-memory block for one LK-ball workgroup.
//
// Hoisted to namespace scope so the kernel body can take it by reference
// rather than declare it inline. Metal permits `threadgroup` declarations
// only at kernel-entry scope, so the entry declares the storage and passes it
// down; CUDA and CPU are unaffected, since the caller declares it either way.
template <
    typename Real,
    int TILE,
    int MAX_WATER,
    int MAX_CONN,
    typename launch_t>
union LKBallSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

  // Metal forbids a constructor on a `threadgroup` variable: the compiler
  // emits a guard variable and the link fails on __cxa_guard_acquire.
#if !TMOL_PORTABLE_METAL
  LKBallSharedMem() {}
#endif
  LKBallBlockPairSharedData<Real, TILE, MAX_WATER, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

// LK-ball also supports separate diagonal and off-diagonal launches.
template <common::TilePairMode Mode>
TMOL_HOST_DEVICE_FUNC common::tuple<int, int, int> lk_ball_pose_pair_indices(
    int cta, int max_n_blocks, int n_pairs_with_diagonal) {
  if constexpr (Mode == common::TilePairMode::Inter) {
    int const n_pairs = n_pairs_with_diagonal - max_n_blocks;
    auto pair = common::upper_triangle_inds_from_linear_index(
        cta % n_pairs, max_n_blocks);
    return common::make_tuple(
        cta / n_pairs, common::get<0>(pair), common::get<1>(pair));
  } else if constexpr (Mode == common::TilePairMode::Intra) {
    int const block = cta % max_n_blocks;
    return common::make_tuple(cta / max_n_blocks, block, block);
  } else {
    int const n_pairs = n_pairs_with_diagonal;
    auto pair = common::upper_triangle_inds_from_linear_index(
        cta % n_pairs, max_n_blocks + 1);
    return common::make_tuple(
        cta / n_pairs, common::get<0>(pair), common::get<1>(pair) - 1);
  }
}

namespace detail {

template <
    common::TilePairMode PairMode,
    common::TilePairMode IndexMode,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC bool load_lk_ball_pair(
    TMOL_THREAD Ctx const& ctx, int cta, TMOL_THREAD common::BlockPair& pair) {
  if constexpr (Ctx::is_rotamer) {
    return pair.load_sparse(ctx, cta);
  } else {
    auto indices = lk_ball_pose_pair_indices<IndexMode>(
        cta, ctx.max_n_blocks, ctx.n_block_pairs);
    int const b1 = common::get<1>(indices);
    int const b2 = common::get<2>(indices);
    if constexpr (PairMode != IndexMode) {
      if constexpr (PairMode == common::TilePairMode::Inter) {
        if (b1 == b2) return false;
      } else {
        if (b1 != b2) return false;
      }
    }
    return pair.load_pose(ctx, common::get<0>(indices), b1, b2);
  }
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    common::TilePairMode PairMode,
    typename Real,
    typename Ctx,
    typename Shared,
    typename Inter,
    typename Intra>
TMOL_DEVICE_FUNC void evaluate_lk_ball_tiles(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD LKBallScoringData<Real>& data,
    TMOL_SHARED_REF(Shared) shared,
    TMOL_THREAD Inter const& score_inter,
    TMOL_THREAD Intra const& score_intra,
    WorkgroupLane<Dev> lane) {
  common::count_pair::prepare<DeviceDispatch, Dev, nt>(
      ctx, pair, data, shared.m, lane);
  data.pair_data.global_params = ctx.global_params[0];
  data.r1.pose_coords = shared.m.pose_coords1;
  data.r2.pose_coords = shared.m.pose_coords2;
  data.r1.pol_occ_tile_inds = shared.m.pol_occ_tile_inds1;
  data.r2.pol_occ_tile_inds = shared.m.pol_occ_tile_inds2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int tile,
                       int start,
                       int count,
                       TMOL_THREAD LKBallSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    res.n_polars = ctx.block_type_tile_n_polar_atoms[res.block_type][tile];
    res.n_occluders =
        ctx.block_type_tile_n_occluder_atoms[res.block_type][tile];

    // Waters and per-atom parameters are immutable and already contiguous for
    // this tile, so every backend reads them in place rather than staging a
    // copy: on Metal the threadgroup block is what bounds occupancy, and these
    // two arrays were 5376 of its 7148 bytes.
    // TMOL_DEVICE_PTR, not Real*: a discarded `if constexpr` branch is still
    // parsed on Metal, and Metal requires an address space on every pointer
    // type it parses. See metal_view.hh.
    res.water_coords = reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
        &ctx.water_coords[res.rot_coord_offset + start][0]);
    res.lk_ball_params =
        &ctx.block_type_tile_lk_ball_params[res.block_type][tile][0];

    if constexpr (Dev == tmol::Device::CPU) {
      // CPU has no workgroup-shared memory to populate; the coordinates are
      // contiguous there too.
      res.pose_coords = reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
          &ctx.rot_coords[res.rot_coord_offset + start]);
    } else {
      DeviceDispatch<Dev>::template copy_contiguous_data<nt, 3>(
          res.pose_coords,
          reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
              &ctx.rot_coords[res.rot_coord_offset + start]),
          count * 3,
          lane);
    }
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.pol_occ_tile_inds,
        &ctx.block_type_tile_pol_occ_inds[res.block_type][tile][0],
        res.n_occluders,
        lane);

    common::count_pair::load_paths<DeviceDispatch, Dev, nt, lk_tile_size>(
        ctx.block_type_path_distance, res, conn_ats, start, count, lane);
  };

  auto eval_interres_atom_pair_scores =
      [&](TMOL_THREAD LKBallScoringData<Real>& tiles, int start1, int start2) {
        eval_interres_pol_occ_pair_energies<DeviceDispatch, Dev, nt>(
            tiles, start1, start2, score_inter, lane);
      };
  auto eval_intrares_atom_pair_scores =
      [&](TMOL_THREAD LKBallScoringData<Real>& tiles, int start1, int start2) {
        eval_intrares_pol_occ_pair_energies<DeviceDispatch, Dev, nt>(
            tiles, start1, start2, score_intra, lane);
      };

  common::tile_evaluate_rot_pair<DeviceDispatch, Dev, lk_tile_size, PairMode>(
      pair,
      data,
      shared.m,
      load_tile,
      eval_interres_atom_pair_scores,
      eval_intrares_atom_pair_scores,
      lane);
}

}  // namespace detail

// Score every polar/occluder pair in one block pair.
//
// Templated on the context and shared-memory types, so the CPU and CUDA
// builds pass TView-backed state while a `.metal` entry passes MetalView-
// backed state and runs the same code.
template <
    class Potential,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename launch_t,
    typename Ctx,
    typename Shared,
    // The compact launcher splits a large neighbour list into an inter-only
    // and an intra-only pass over the same triangular candidate ids, so the
    // body has to be told which kind of pair to score. Defaulting both to
    // InterAndIntra keeps every other caller -- and the CPU and Metal front
    // ends, which never split -- unchanged.
    common::TilePairMode PairMode = common::TilePairMode::InterAndIntra,
    common::TilePairMode IndexMode = PairMode>
TMOL_HOST_DEVICE_FUNC void lk_ball_eval_energies_by_block(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  CTA_LAUNCH_T_PARAMS;
  common::BlockPair pair;
  if (!detail::load_lk_ball_pair<PairMode, IndexMode>(ctx, cta, pair)) return;
  auto score_inter_lk_ball_atom_pair = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                            int pol_start,
                                            int occ_start,
                                            int pol_ind,
                                            int occ_ind,
                                            TMOL_THREAD LKBallScoringData<Real>&
                                                inter_dat,
                                            bool polar_first) {
    int pol_tile_ind =
        (polar_first ? inter_dat.r1 : inter_dat.r2).pol_occ_tile_inds[pol_ind];
    int occ_tile_ind =
        (polar_first ? inter_dat.r2 : inter_dat.r1).pol_occ_tile_inds[occ_ind];
    int separation = common::count_pair::interres_separation<lk_tile_size>(
        inter_dat,
        (polar_first ? pol_tile_ind : occ_tile_ind),
        (polar_first ? occ_tile_ind : pol_tile_ind));
    lk_ball_Vt<Real> E = lk_ball_atom_energy_full<Potential, lk_max_n_water>(
        pol_ind,
        occ_ind,
        pol_tile_ind,
        occ_tile_ind,
        pol_start,
        occ_start,
        polar_first ? inter_dat.r1 : inter_dat.r2,
        polar_first ? inter_dat.r2 : inter_dat.r1,
        inter_dat.pair_data,
        separation);
    inter_dat.pair_data.total_lk_ball_iso += E.lkball_iso;
    inter_dat.pair_data.total_lk_ball += E.lkball;
    inter_dat.pair_data.total_lk_bridge += E.lkbridge;
    inter_dat.pair_data.total_lk_bridge_uncpl += E.lkbridge_uncpl;
  });

  auto score_intra_lk_ball_atom_pair = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                            int pol_start,
                                            int occ_start,
                                            int pol_ind,
                                            int occ_ind,
                                            TMOL_THREAD LKBallScoringData<Real>&
                                                intra_dat,
                                            bool polar_first) {
    int pol_tile_ind =
        (polar_first ? intra_dat.r1 : intra_dat.r2).pol_occ_tile_inds[pol_ind];
    int occ_tile_ind =
        (polar_first ? intra_dat.r2 : intra_dat.r1).pol_occ_tile_inds[occ_ind];
    int const pol_atom_ind = pol_start + pol_tile_ind;
    int const occ_atom_ind = occ_start + occ_tile_ind;

    int const separation =
        ctx.block_type_path_distance[intra_dat.r1.block_type][pol_atom_ind]
                                    [occ_atom_ind];
    lk_ball_Vt<Real> E = lk_ball_atom_energy_full<Potential, lk_max_n_water>(
        pol_ind,
        occ_ind,
        pol_tile_ind,
        occ_tile_ind,
        pol_start,
        occ_start,
        polar_first ? intra_dat.r1 : intra_dat.r2,
        polar_first ? intra_dat.r2 : intra_dat.r1,
        intra_dat.pair_data,
        separation);
    intra_dat.pair_data.total_lk_ball_iso += E.lkball_iso;
    intra_dat.pair_data.total_lk_ball += E.lkball;
    intra_dat.pair_data.total_lk_bridge += E.lkbridge;
    intra_dat.pair_data.total_lk_bridge_uncpl += E.lkbridge_uncpl;
  });

  LKBallScoringData<Real> data{};
  detail::evaluate_lk_ball_tiles<DeviceDispatch, Dev, nt, PairMode>(
      ctx,
      pair,
      data,
      shared,
      score_inter_lk_ball_atom_pair,
      score_intra_lk_ball_atom_pair,
      lane);

  auto reduce_energies = [&](int tid) {
    auto reduce = [&](Real value) {
      return DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          value, shared, tmol::portable::plus_t<Real>(), lane);
    };
    Real const totals[] = {
        reduce(data.pair_data.total_lk_ball_iso),
        reduce(data.pair_data.total_lk_ball),
        reduce(data.pair_data.total_lk_bridge),
        reduce(data.pair_data.total_lk_bridge_uncpl)};
    if (tid != 0) return;
    int const p = pair.pose;
    for (int term = 0; term < n_lk_ball_score_types; ++term) {
      if constexpr (Ctx::is_rotamer) {
        if (ctx.output_block_pair_energies)
          ctx.output[term][cta] = totals[term];
        else
          accumulate<Dev, typename Ctx::Energy>::add(
              ctx.output[term][p], totals[term]);
      } else if (ctx.output_block_pair_energies) {
        ctx.output[term][p][pair.block1][pair.block2] = totals[term];
      } else {
        accumulate<Dev, typename Ctx::Energy>::add(
            ctx.output[term][p][0][0], totals[term]);
      }
    }
  };
  DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
      reduce_energies, lane);
}

// Derivative evaluation, backward pass. Same tiling and the same atom-pair
// traversal as the energy kernel; each pair scatters into the two
// derivative accumulators instead of reducing into a score.
template <
    class Potential,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename launch_t,
    typename Ctx,
    typename Shared,
    // See lk_ball_eval_energies_by_block: the backward pass splits the same
    // way, so it takes the same two modes.
    common::TilePairMode PairMode = common::TilePairMode::InterAndIntra,
    common::TilePairMode IndexMode = PairMode,
    bool AccumulateEnergy = false>
TMOL_HOST_DEVICE_FUNC void lk_ball_eval_derivs(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  CTA_LAUNCH_T_PARAMS;
  common::BlockPair pair;
  if (!detail::load_lk_ball_pair<PairMode, IndexMode>(ctx, cta, pair)) return;
  int const pose_ind = pair.pose;

  // The upstream weights are invariant for every atom pair this workgroup
  // handles. Load them once rather than per pair.
  tmol::portable::Vec<Real, 4> local_dTdV;
  if constexpr (Ctx::is_rotamer) {
    // Rank-2 sparse weights are bound as [4, n_pairs, 1, 1], without copying.
    for (int i = 0; i < 4; ++i) local_dTdV[i] = ctx.dTdV[i][cta][0][0];
  } else {
    int const b1 = ctx.block_pair_scoring ? pair.block1 : 0;
    int const b2 = ctx.block_pair_scoring ? pair.block2 : 0;
    for (int i = 0; i < 4; ++i) local_dTdV[i] = ctx.dTdV[i][pose_ind][b1][b2];
    if (ctx.block_pair_scoring && local_dTdV[0] == 0 && local_dTdV[1] == 0
        && local_dTdV[2] == 0 && local_dTdV[3] == 0)
      return;
  }

  // Capture only the views used by each atom-pair closure, not the full
  // context.
  auto const dV_d_pose_coords = ctx.dV_d_pose_coords;
  auto const dV_d_water_coords = ctx.dV_d_water_coords;
  auto const block_type_path_distance = ctx.block_type_path_distance;

  auto lk_ball_atom_derivs =
      ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
           int pol_ind,
           int occ_ind,
           int pol_tile_ind,
           int occ_tile_ind,
           int pol_start,
           int occ_start,
           TMOL_THREAD LKBallSingleResData<Real> const& pol_dat,
           TMOL_THREAD LKBallSingleResData<Real> const& occ_dat,
           TMOL_THREAD LKBallResPairData<Real> const& respair_dat,
           int cp_separation) -> Real {
        return lk_ball_atom_derivs_full<
            Potential,
            lk_tile_size,
            lk_max_n_water,
            Real,
            Dev,
            (!Ctx::is_rotamer && Dev == tmol::Device::CUDA),
            typename Ctx::Gradient>(
            pol_ind,
            occ_ind,
            pol_tile_ind,
            occ_tile_ind,
            pol_start,
            occ_start,
            pol_dat,
            occ_dat,
            respair_dat,
            cp_separation,
            local_dTdV,
            dV_d_pose_coords,
            dV_d_water_coords);
      });

  auto score_inter_lk_ball_atom_pair = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                            int pol_start,
                                            int occ_start,
                                            int pol_ind,
                                            int occ_ind,
                                            TMOL_THREAD LKBallScoringData<Real>&
                                                inter_dat,
                                            bool polar_first) {
    int pol_tile_ind =
        (polar_first ? inter_dat.r1 : inter_dat.r2).pol_occ_tile_inds[pol_ind];
    int occ_tile_ind =
        (polar_first ? inter_dat.r2 : inter_dat.r1).pol_occ_tile_inds[occ_ind];
    int separation = common::count_pair::interres_separation<lk_tile_size>(
        inter_dat,
        (polar_first ? pol_tile_ind : occ_tile_ind),
        (polar_first ? occ_tile_ind : pol_tile_ind));
    Real e = lk_ball_atom_derivs(
        pol_ind,
        occ_ind,
        pol_tile_ind,
        occ_tile_ind,
        pol_start,
        occ_start,
        polar_first ? inter_dat.r1 : inter_dat.r2,
        polar_first ? inter_dat.r2 : inter_dat.r1,
        inter_dat.pair_data,
        separation);
    if constexpr (AccumulateEnergy) {
      inter_dat.pair_data.total_lk_ball += e;
    }
  });

  auto score_intra_lk_ball_atom_pair = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                            int pol_start,
                                            int occ_start,
                                            int pol_ind,
                                            int occ_ind,
                                            TMOL_THREAD LKBallScoringData<Real>&
                                                intra_dat,
                                            bool polar_first) {
    int pol_tile_ind =
        (polar_first ? intra_dat.r1 : intra_dat.r2).pol_occ_tile_inds[pol_ind];
    int occ_tile_ind =
        (polar_first ? intra_dat.r2 : intra_dat.r1).pol_occ_tile_inds[occ_ind];
    int const pol_atom_ind = pol_start + pol_tile_ind;
    int const occ_atom_ind = occ_start + occ_tile_ind;
    int const separation = block_type_path_distance[intra_dat.r1.block_type]
                                                   [pol_atom_ind][occ_atom_ind];
    Real e = lk_ball_atom_derivs(
        pol_ind,
        occ_ind,
        pol_tile_ind,
        occ_tile_ind,
        pol_start,
        occ_start,
        polar_first ? intra_dat.r1 : intra_dat.r2,
        polar_first ? intra_dat.r2 : intra_dat.r1,
        intra_dat.pair_data,
        separation);
    if constexpr (AccumulateEnergy) {
      intra_dat.pair_data.total_lk_ball += e;
    }
  });

  LKBallScoringData<Real> data{};
  detail::evaluate_lk_ball_tiles<DeviceDispatch, Dev, nt, PairMode>(
      ctx,
      pair,
      data,
      shared,
      score_inter_lk_ball_atom_pair,
      score_intra_lk_ball_atom_pair,
      lane);

  if constexpr (AccumulateEnergy) {
    auto reduce_energy = ([&](int tid) {
      Real cta_total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          data.pair_data.total_lk_ball,
          shared,
          tmol::portable::plus_t<Real>(),
          lane);
      if (tid == 0 && cta_total != Real(0)) {
        accumulate<Dev, typename Ctx::Energy>::add(
            ctx.output[0][pose_ind][0][0], typename Ctx::Energy(cta_total));
      }
    });
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
        reduce_energy, lane);
  }
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
