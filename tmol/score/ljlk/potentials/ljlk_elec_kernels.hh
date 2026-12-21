#pragma once

// Metal entry points use an explicit context for weighted pair energies.
// CPU and CUDA use ljlk_elec_pose_kernels.hh. The Metal tile stores atom
// type indices to save 3 KB of threadgroup memory per workgroup.

#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_tile.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

using tmol::score::common::WorkgroupLane;

enum {
  LJLK_ELEC_TILE = common::atom_pair_tile_size,
  LJLK_ELEC_MAX_N_CONN = common::atom_pair_max_connections
};

template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union LJLKElecSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  LJLKElecSharedMem() {}
#endif
  LJLKElecSharedData<Real, TILE, MAX_CONN, short> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int,
    typename launch_t,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void ljlk_elec_eval_weighted_rotamer_energies(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<D> lane = {}) {
  CTA_LAUNCH_T_PARAMS;
  enum { TILE = LJLK_ELEC_TILE };
  using Data = LJLKElecScoringData<Real, short>;

  auto write_zero = ([&](int tid) {
    if (tid == 0) ctx.output[0][0][0][cta] = 0;
  });

  common::BlockPair pair;
  if (!pair.load_sparse(ctx, cta)) {
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(write_zero, lane);
    return;
  }

  Data data{};
  prepare_ljlk_elec_pair<DeviceDispatch, D, nt>(
      ctx, pair, data, shared.m, lane);
  Real total_weighted = 0;
  auto const weights = ctx.score_weights;

  auto load_tile = [&](int,
                       int start,
                       int count,
                       TMOL_THREAD LJLKElecSingleResData<Real, short>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    load_ljlk_elec_tile<DeviceDispatch, D, nt, TILE>(
        ctx, res, conn_ats, start, count, lane);
  };

  // Sum the weighted energy of one tile pair into the running total.
  auto eval_tile_pair =
      ([&](TMOL_THREAD Data& data, int start1, int start2, bool intra) {
        Real const cutoff2 = ljlk_elec_cutoff2(data);
        auto pair_energy = ([&](int pair_start1,
                                int pair_start2,
                                int atom1,
                                int atom2,
                                TMOL_THREAD Data const& pair_data) {
          tmol::portable::array<Real, 1> result = {};
          tmol::portable::Vec<Real, 3> const delta =
              common::coord_from_shared<Real>(pair_data.r1.coords, atom1)
              - common::coord_from_shared<Real>(pair_data.r2.coords, atom2);
          Real const dist2 = delta.squaredNorm();
          if (dist2 >= cutoff2) return result;
          Real const dist = tmol::portable::math::sqrt(dist2);
          auto const scores = evaluate_ljlk_elec_pair<false, TILE>(
              pair_start1,
              pair_start2,
              atom1,
              atom2,
              intra,
              pair_data,
              dist2,
              dist,
              ctx);
          result[0] =
              weights[0] * scores.energy[0] + weights[1] * scores.energy[1]
              + weights[2] * scores.energy[2] + weights[3] * scores.energy[3];
          return result;
        });
        auto evaluate = ([&](int tid) {
          auto const partial =
              common::evaluate_atom_pairs<TILE, tmol::portable::array<Real, 1>>(
                  tid, nt, start1, start2, intra, data, pair_energy);
          total_weighted += partial[0];
        });
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(evaluate, lane);
      });

  common::tile_evaluate_rot_pair<DeviceDispatch, D, TILE>(
      pair, data, shared.m, load_tile, eval_tile_pair, lane);

  auto reduce = [&](int tid) {
    Real const total = DeviceDispatch<D>::template reduce_in_workgroup<nt>(
        total_weighted, shared, tmol::portable::plus_t<Real>(), lane);
    if (tid == 0) ctx.output[0][0][0][cta] = total;
  };
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(reduce, lane);
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
