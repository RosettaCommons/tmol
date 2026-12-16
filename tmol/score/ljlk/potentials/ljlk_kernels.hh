#pragma once

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
#include <tmol/score/ljlk/potentials/ljlk_ctx.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

enum { ljlk_tile_size = 32, ljlk_max_n_conn = 12 };

using tmol::score::common::PairEvaluationMode;
using tmol::score::common::WorkgroupLane;

// Metal requires the caller to declare threadgroup storage at kernel scope.
template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union LJLKSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  LJLKSharedMem() {}
#endif
  LJLKBlockPairSharedData<Real, TILE, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx,
    typename Shared,
    typename PoseAccum>
TMOL_HOST_DEVICE_FUNC void ljlk_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    PoseAccum cpu_pose_accum,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  common::BlockPair pair;
  tmol::portable::array<Real, 3> weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;

  // Keep the per-atom closure independent of the full launch context.
  auto const type_params = ctx.type_params;
  auto const coordinate_derivatives = ctx.dV_dcoords;
  // Backward accumulates one weighted gradient lane. Resolve its subview
  // once per pair workgroup, not once for every atom pair.
  auto weighted_derivatives = decltype(ctx.dV_dcoords[0]){};
  if constexpr (Mode == PairEvaluationMode::Backward)
    weighted_derivatives = ctx.dV_dcoords[0];
  auto atom_pair_ljlk_fn =
      [=] TMOL_DEVICE_FUNC(
          int atom_tile_ind1,
          int atom_tile_ind2,
          int start_atom1,
          int start_atom2,
          TMOL_THREAD LJLKScoringData<Real> const& score_dat,
          int cp_separation) {
        (void)type_params;
        (void)coordinate_derivatives;
        (void)weights;
        (void)weighted_derivatives;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          ljlk_atom_derivs<Real, D, typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              weights[0],
              weights[1],
              weights[2],
              weighted_derivatives,
              type_params);
          return tmol::portable::array<Real, 3>{0, 0, 0};
        } else if constexpr (Mode == PairEvaluationMode::EnergyAndDerivatives) {
          return ljlk_atom_energy_and_derivs_full<
              Real,
              D,
              typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              coordinate_derivatives,
              type_params);
        } else {
          return ljlk_atom_energy<Real, D>(
              atom_tile_ind1,
              atom_tile_ind2,
              score_dat,
              cp_separation,
              type_params);
        }
      };

  bool const crossover_3full = pair.crossover_3full(ctx);
  auto score_inter_ljlk_atom_pair =
      [=] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD LJLKScoringData<Real> const& inter_dat) {
        int const separation =
            common::count_pair::interres_separation<ljlk_tile_size>(
                inter_dat, atom_tile_ind1, atom_tile_ind2, crossover_3full);
        return atom_pair_ljlk_fn(
            atom_tile_ind1,
            atom_tile_ind2,
            start_atom1,
            start_atom2,
            inter_dat,
            separation);
      };

  auto score_intra_ljlk_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD LJLKScoringData<Real> const& intra_dat) {
        int const atom_ind1 = start_atom1 + atom_tile_ind1;
        int const atom_ind2 = start_atom2 + atom_tile_ind2;
        int const separation =
            ctx.block_type_path_distance[intra_dat.r1.block_type][atom_ind1]
                                        [atom_ind2];
        return atom_pair_ljlk_fn(
            atom_tile_ind1,
            atom_tile_ind2,
            start_atom1,
            start_atom2,
            intra_dat,
            separation);
      };

  LJLKScoringData<Real> data{};
  common::count_pair::prepare<DeviceDispatch, D, nt>(
      ctx, pair, data, shared.m, lane);
  data.global_params = ctx.global_params[0];
  data.r1.coords = shared.m.coords1;
  data.r2.coords = shared.m.coords2;
  data.r1.atom_types = shared.m.atom_types1;
  data.r2.atom_types = shared.m.atom_types2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int,
                       int start,
                       int count,
                       TMOL_THREAD LJLKSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    DeviceDispatch<D>::template copy_contiguous_data<nt, 3>(
        res.coords,
        reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
            &ctx.rot_coords[res.rot_coord_offset + start]),
        count * 3,
        lane);
    auto copy_atom_types = [&](int tid) {
      for (int i = tid; i < count; i += nt) {
        res.atom_types[i] =
            short(ctx.block_type_atom_types[res.block_type][start + i]);
      }
    };
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(
        copy_atom_types, lane);

    common::count_pair::load_paths<DeviceDispatch, D, nt, ljlk_tile_size>(
        ctx.block_type_path_distance, res, conn_ats, start, count, lane);
  };

  auto eval_interres_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD LJLKScoringData<Real>& inter_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto LJLK = common::evaluate_atom_pairs<
              ljlk_tile_size,
              tmol::portable::array<Real, 3>>(
              tid + pair_shard * nt,
              nt * pair_shards,
              start_atom1,
              start_atom2,
              false,
              inter_dat,
              score_inter_ljlk_atom_pair);
          inter_dat.total_ljatr += tmol::portable::get<0>(LJLK);
          inter_dat.total_ljrep += tmol::portable::get<1>(LJLK);
          inter_dat.total_lk += tmol::portable::get<2>(LJLK);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  auto eval_intrares_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD LJLKScoringData<Real>& intra_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto LJLK = common::evaluate_atom_pairs<
              ljlk_tile_size,
              tmol::portable::array<Real, 3>>(
              tid + pair_shard * nt,
              nt * pair_shards,
              start_atom1,
              start_atom2,
              true,
              intra_dat,
              score_intra_ljlk_atom_pair);
          intra_dat.total_ljatr += tmol::portable::get<0>(LJLK);
          intra_dat.total_ljrep += tmol::portable::get<1>(LJLK);
          intra_dat.total_lk += tmol::portable::get<2>(LJLK);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  common::tile_evaluate_rot_pair<DeviceDispatch, D, ljlk_tile_size>(
      pair,
      data,
      shared.m,
      load_tile,
      eval_interres_atom_pair_scores,
      eval_intrares_atom_pair_scores,
      lane);

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce_energies = [&](int tid) {
      auto reduce = [&](Real value) {
        return DeviceDispatch<D>::template reduce_in_workgroup<nt>(
            value, shared, tmol::portable::plus_t<Real>(), lane);
      };
      Real const totals[] = {
          reduce(data.total_ljatr),
          reduce(data.total_ljrep),
          reduce(data.total_lk)};
      if (tid != 0) return;
      for (int term = 0; term < 3; ++term) {
        if constexpr (Ctx::is_rotamer) {
          ctx.output[term][cta] = totals[term];
        } else {
          int const p = pair.pose;
          if (ctx.output_block_pair_energies) {
            ctx.output[term][p][pair.block1][pair.block2] = totals[term];
          } else if constexpr (D == tmol::Device::CPU) {
            cpu_pose_accum[3 * p + term] += totals[term];
          } else {
            accumulate<D, Real>::add(ctx.output[term][p][0][0], totals[term]);
          }
        }
      }
    };
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(
        reduce_energies, lane);
  }
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
