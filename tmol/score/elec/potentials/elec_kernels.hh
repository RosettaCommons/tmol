#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/elec/potentials/elec_ctx.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace elec {
namespace potentials {
enum { elec_tile_size = 32, elec_max_n_conn = 12 };

using tmol::score::common::PairEvaluationMode;
using tmol::score::common::WorkgroupLane;

// Metal requires the caller to declare threadgroup storage at kernel scope.
template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union ElecSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  // Metal does not allow dynamic initialization of threadgroup storage.
  ElecSharedMem() {}
#endif
  ElecBlockPairSharedData<Real, TILE, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void elec_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  common::BlockPair pair;
  tmol::portable::array<Real, 1> weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;

  using Derivatives = decltype(ctx.dV_dcoords);
  auto const coordinate_derivatives = ctx.dV_dcoords;
  auto elec_atom_energy_and_derivs =
      [=] TMOL_DEVICE_FUNC(
          int atom_tile_ind1,
          int atom_tile_ind2,
          int start_atom1,
          int start_atom2,
          TMOL_THREAD ElecScoringData<Real> const& score_dat,
          int cp_separation) {
        // NVCC needs captures outside constexpr branches.
        (void)coordinate_derivatives;
        (void)weights;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          elec_atom_derivs<Real, D, Derivatives, typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              weights[0],
              coordinate_derivatives);
          return Real(0);
        } else if constexpr (Mode == PairEvaluationMode::EnergyAndDerivatives) {
          return elec_atom_energy_and_derivs_full<Real, D>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              coordinate_derivatives);
        } else {
          return elec_atom_energy(
              atom_tile_ind1, atom_tile_ind2, score_dat, cp_separation);
        }
      };

  bool const crossover_3full = pair.crossover_3full(ctx);
  auto score_inter_elec_atom_pair =
      [=] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD ElecScoringData<Real> const& inter_dat)
      -> tmol::portable::array<Real, 1> {
    int const separation =
        common::count_pair::interres_separation<elec_tile_size>(
            inter_dat, atom_tile_ind1, atom_tile_ind2, crossover_3full);
    Real elec = elec_atom_energy_and_derivs(
        atom_tile_ind1,
        atom_tile_ind2,
        start_atom1,
        start_atom2,
        inter_dat,
        separation);
    return {elec};
  };

  auto score_intra_elec_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD ElecScoringData<Real> const& intra_dat)
      -> tmol::portable::array<Real, 1> {
    int const atom_ind1 = start_atom1 + atom_tile_ind1;
    int const atom_ind2 = start_atom2 + atom_tile_ind2;
    int const separation =
        ctx.block_type_intra_repr_path_distance[intra_dat.r1.block_type]
                                               [atom_ind1][atom_ind2];
    Real elec = elec_atom_energy_and_derivs(
        atom_tile_ind1,
        atom_tile_ind2,
        start_atom1,
        start_atom2,
        intra_dat,
        separation);
    return {elec};
  };

  ElecScoringData<Real> data{};
  common::count_pair::prepare<DeviceDispatch, D, nt>(
      ctx, pair, data, shared.m, lane);
  data.global_params = ctx.global_params[0];
  data.r1.coords = shared.m.coords1;
  data.r2.coords = shared.m.coords2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int,
                       int start,
                       int count,
                       TMOL_THREAD ElecSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    DeviceDispatch<D>::template copy_contiguous_data<nt, 3>(
        res.coords,
        reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
            &ctx.rot_coords[res.rot_coord_offset + start]),
        count * 3,
        lane);
    res.charges = &ctx.block_type_partial_charge[res.block_type][start];

    common::count_pair::load_paths<DeviceDispatch, D, nt, elec_tile_size>(
        ctx.block_type_inter_repr_path_distance,
        res,
        conn_ats,
        start,
        count,
        lane);
  };

  auto eval_interres_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD ElecScoringData<Real>& inter_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto elecE = common::evaluate_atom_pairs<
              elec_tile_size,
              tmol::portable::array<Real, 1>>(
              tid + pair_shard * nt,
              nt * pair_shards,
              start_atom1,
              start_atom2,
              false,
              inter_dat,
              score_inter_elec_atom_pair);
          inter_dat.total_elec += tmol::portable::get<0>(elecE);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  auto eval_intrares_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD ElecScoringData<Real>& intra_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto elecE = common::evaluate_atom_pairs<
              elec_tile_size,
              tmol::portable::array<Real, 1>>(
              tid + pair_shard * nt,
              nt * pair_shards,
              start_atom1,
              start_atom2,
              true,
              intra_dat,
              score_intra_elec_atom_pair);
          intra_dat.total_elec += tmol::portable::get<0>(elecE);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  common::tile_evaluate_rot_pair<DeviceDispatch, D, elec_tile_size>(
      pair,
      data,
      shared.m,
      load_tile,
      eval_interres_atom_pair_scores,
      eval_intrares_atom_pair_scores,
      lane);

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce_energies = [&](int tid) {
      Real const total = DeviceDispatch<D>::template reduce_in_workgroup<nt>(
          data.total_elec, shared, tmol::portable::plus_t<Real>(), lane);
      if (tid != 0) return;
      if constexpr (Ctx::is_rotamer) {
        ctx.output[0][cta] = total;
      } else if (ctx.output_block_pair_energies) {
        ctx.output[0][pair.pose][pair.block1][pair.block2] = total;
      } else {
        accumulate<D, Real>::add(ctx.output[0][pair.pose][0][0], total);
      }
    };
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(
        reduce_energies, lane);
  }
}

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
