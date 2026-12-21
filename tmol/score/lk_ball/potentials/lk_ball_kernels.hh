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

// Reuse the two polar-first index rows across the directed pair loops.
template <typename Real>
struct LKBallTile {
  common::AtomPairTile<Real> atoms;
  unsigned char indices[2][lk_tile_size];
};

template <typename Real, class Launch>
using LKBallSharedMem =
    common::AtomPairSharedMem<Real, Launch, LKBallTile<Real>>;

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
    typename Real,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC void prepare_lk_ball_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD LKBallScoringData<Real>& data,
    TMOL_SHARED_REF(Shared) shared,
    WorkgroupLane<Dev> lane) {
  common::count_pair::prepare<DeviceDispatch, Dev, nt>(
      ctx, pair, data, shared.m.atoms, lane);
  data.global_params = ctx.global_params[0];
  data.r1.pose_coords = shared.m.atoms.coords1;
  data.r2.pose_coords = shared.m.atoms.coords2;
  data.r1.pol_occ_tile_inds = shared.m.indices[0];
  data.r2.pol_occ_tile_inds = shared.m.indices[1];
  data.r1.path_dist = shared.m.atoms.path_dist1;
  data.r2.path_dist = shared.m.atoms.path_dist2;
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Real,
    typename Ctx>
TMOL_DEVICE_FUNC void load_lk_ball_tile(
    TMOL_THREAD Ctx const& ctx,
    int tile,
    int start,
    int count,
    TMOL_THREAD LKBallSingleResData<Real>& res,
    TMOL_SHARED_PTR(int const) conn_ats,
    WorkgroupLane<Dev> lane) {
  res.n_polars = ctx.block_type_tile_n_polar_atoms[res.block_type][tile];
  res.n_occluders = ctx.block_type_tile_n_occluder_atoms[res.block_type][tile];

  // The water and parameter tables already have the tile layout.
  res.water_coords = reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
      &ctx.water_coords[res.rot_coord_offset + start][0]);
  res.lk_ball_params =
      &ctx.block_type_tile_lk_ball_params[res.block_type][tile][0];

  res.pose_coords = common::load_tile_coords<DeviceDispatch, Dev, nt>(
      res.pose_coords,
      ctx.rot_coords,
      res.rot_coord_offset + start,
      count,
      lane);
  DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      res.pol_occ_tile_inds,
      &ctx.block_type_tile_pol_occ_inds[res.block_type][tile][0],
      res.n_occluders,
      lane);
  common::count_pair::load_paths<DeviceDispatch, Dev, nt, lk_tile_size>(
      ctx.block_type_path_distance, res, conn_ats, start, count, lane);
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    common::TilePairMode PairMode,
    class Potential,
    bool Derivatives,
    bool AccumulateEnergy,
    typename Real,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC void evaluate_lk_ball_tiles(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD LKBallScoringData<Real>& data,
    TMOL_SHARED_REF(Shared) shared,
    tmol::portable::Vec<Real, 4> weights,
    WorkgroupLane<Dev> lane) {
  prepare_lk_ball_pair<DeviceDispatch, Dev, nt>(ctx, pair, data, shared, lane);
  auto load_tile = [&](int tile,
                       int start,
                       int count,
                       TMOL_THREAD LKBallSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    load_lk_ball_tile<DeviceDispatch, Dev, nt>(
        ctx, tile, start, count, res, conn_ats, lane);
  };

  auto evaluate = [&](TMOL_THREAD LKBallScoringData<Real>& tile,
                      int start1,
                      int start2,
                      bool intra) {
    bool const diagonal = intra && start1 == start2;
    auto score = [&](bool first, int i, int j) {
      if (diagonal && i == j) return;
      TMOL_THREAD auto const& pol = first ? tile.r1 : tile.r2;
      TMOL_THREAD auto const& occ = first ? tile.r2 : tile.r1;
      int const p = pol.pol_occ_tile_inds[i];
      int const o = occ.pol_occ_tile_inds[j];
      int const pol_start = first ? start1 : start2;
      int const occ_start = first ? start2 : start1;
      int const separation =
          intra ? ctx.block_type_path_distance[pol.block_type][pol_start + p]
                                              [occ_start + o]
                : common::count_pair::interres_separation<lk_tile_size>(
                      tile, first ? p : o, first ? o : p);
      auto const value =
          lk_ball_atom_pair<Potential, lk_max_n_water, Dev, Derivatives>(
              ctx,
              i,
              j,
              p,
              o,
              pol,
              occ,
              tile.global_params,
              separation,
              pol_start,
              occ_start,
              weights);
      if constexpr (!Derivatives)
        tile.add(value);
      else if constexpr (AccumulateEnergy)
        tile.totals[w_lk_ball] += value;
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
        [&](int tid) {
          common::for_each_directed_pair<nt>(
              tid,
              tile.r1.n_polars,
              tile.r1.n_occluders,
              diagonal ? 0 : tile.r2.n_polars,
              tile.r2.n_occluders,
              score);
        },
        lane);
  };
  common::tile_evaluate_rot_pair<DeviceDispatch, Dev, lk_tile_size, PairMode>(
      pair, data, shared.m.atoms, load_tile, evaluate, lane);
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
    // Split launches can visit off-diagonal pairs using the full triangle's
    // indices.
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
  LKBallScoringData<Real> data{};
  detail::evaluate_lk_ball_tiles<
      DeviceDispatch,
      Dev,
      nt,
      PairMode,
      Potential,
      false,
      true>(ctx, pair, data, shared, {}, lane);

  auto reduce_energies = [&](int tid) {
    auto const totals = common::reduce_pair_scores<DeviceDispatch, Dev, nt>(
        data.totals, shared, lane);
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
  }
  if (local_dTdV.isZero()) return;

  LKBallScoringData<Real> data{};
  detail::evaluate_lk_ball_tiles<
      DeviceDispatch,
      Dev,
      nt,
      PairMode,
      Potential,
      true,
      AccumulateEnergy>(ctx, pair, data, shared, local_dTdV, lane);

  if constexpr (AccumulateEnergy) {
    auto reduce_energy = ([&](int tid) {
      Real cta_total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          data.totals[w_lk_ball], shared, tmol::portable::plus_t<Real>(), lane);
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
