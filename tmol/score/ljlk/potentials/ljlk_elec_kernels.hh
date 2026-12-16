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
#include <tmol/score/elec/potentials/potentials.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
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

enum { LJLK_ELEC_TILE = 32, LJLK_ELEC_MAX_N_CONN = 12 };

template <typename Real>
struct LJLKElecScoringData {
  LJLKElecSingleResData<Real, short> r1;
  LJLKElecSingleResData<Real, short> r2;
  int min_separation;
  bool crossover_3full;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  LJGlobalParams<Real> ljlk_global_params;
  tmol::score::elec::potentials::ElecGlobalParams<Real> elec_global_params;
  Real w_ljatr;
  Real w_ljrep;
  Real w_lk;
  Real w_elec;
  Real total_weighted;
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

// The weighted LJ/LK + elec energy of one atom pair whose squared distance
// is already known to lie inside the larger of the two cutoffs.
template <typename Real, typename TypeParamsView>
TMOL_HOST_DEVICE_FUNC Real ljlk_elec_weighted_pair_energy(
    int atom1,
    int atom2,
    TMOL_THREAD LJLKElecScoringData<Real> const& data,
    Real dist2,
    int ljlk_separation,
    int elec_separation,
    TypeParamsView type_params) {
  if (ljlk_separation < 4 && elec_separation < 4) {
    return Real(0);
  }
  Real const dist = tmol::portable::math::sqrt(dist2);
  Real total = 0;

  int const type1 = data.r1.atom_types[atom1];
  int const type2 = data.r2.atom_types[atom2];
  if (type1 >= 0 && type2 >= 0
      && dist2 < data.ljlk_global_params.max_dis
                     * data.ljlk_global_params.max_dis) {
    LJLKTypeParams<Real> const p1 = type_params[type1];
    LJLKTypeParams<Real> const p2 = type_params[type2];
    auto const lj = lj_score<Real>::V(
        dist,
        ljlk_separation,
        p1.lj_params(),
        p2.lj_params(),
        data.ljlk_global_params);
    total += data.w_ljatr * lj[0] + data.w_ljrep * lj[1];
    if (!p1.is_hydrogen && !p2.is_hydrogen) {
      total += data.w_lk
               * lk_isotropic_score<Real>::V(
                   dist,
                   ljlk_separation,
                   p1.lk_params(),
                   p2.lk_params(),
                   data.ljlk_global_params);
    }
  }

  total += data.w_elec
           * tmol::score::elec::potentials::elec(
               dist,
               data.r1.charges[atom1],
               data.r2.charges[atom2],
               Real(elec_separation),
               data.elec_global_params);
  return total;
}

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
  typedef LJLKElecScoringData<Real> Data;

  auto write_zero = ([&](int tid) {
    if (tid == 0) ctx.output[0][0][0][cta] = 0;
  });

  common::BlockPair pair;
  if (!pair.load_sparse(ctx, cta)) {
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(write_zero, lane);
    return;
  }

  Data data{};
  common::count_pair::prepare<DeviceDispatch, D, nt>(
      ctx, pair, data, shared.m, lane);
  bind_ljlk_elec_tiles(data, shared.m);
  data.crossover_3full = pair.crossover_3full(ctx);
  data.ljlk_global_params = ctx.ljlk_global_params[0];
  data.elec_global_params = ctx.elec_global_params[0];
  data.w_ljatr = ctx.score_weights[0];
  data.w_ljrep = ctx.score_weights[1];
  data.w_lk = ctx.score_weights[2];
  data.w_elec = ctx.score_weights[3];

  auto load_tile =
      [&](int,
          int start,
          int count,
          TMOL_THREAD LJLKElecSingleResData<Real, short> const& res,
          TMOL_SHARED_PTR(int const) conn_ats) {
        load_ljlk_elec_tile<DeviceDispatch, D, nt, TILE>(
            res,
            conn_ats,
            start,
            count,
            ctx.rot_coords,
            ctx.block_type_atom_types,
            ctx.block_type_partial_charge,
            ctx.block_type_ljlk_path_distance,
            ctx.block_type_elec_inter_repr_path_distance,
            lane);
      };

  // Sum the weighted energy of one tile pair into the running total.
  auto eval_tile_pair =
      ([&](TMOL_THREAD Data& data, int start1, int start2, bool intra) {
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
          Real const max_dis =
              max(pair_data.ljlk_global_params.max_dis,
                  pair_data.elec_global_params.max_dis);
          // Atom pairs in overlapping rotamer spheres can still lie beyond the
          // cutoff; reject them before reading either bond-path table.
          if (dist2 >= max_dis * max_dis) return result;
          int ljlk_sep;
          int elec_sep;
          if (intra) {
            int const global1 = pair_start1 + atom1;
            int const global2 = pair_start2 + atom2;
            ljlk_sep =
                ctx.block_type_ljlk_path_distance[pair_data.r1.block_type]
                                                 [global1][global2];
            elec_sep = ctx.block_type_elec_intra_repr_path_distance
                           [pair_data.r1.block_type][global1][global2];
          } else {
            ljlk_elec_separations<TILE>(
                pair_data,
                atom1,
                atom2,
                pair_data.crossover_3full,
                ljlk_sep,
                elec_sep);
          }
          result[0] = ljlk_elec_weighted_pair_energy<Real>(
              atom1,
              atom2,
              pair_data,
              dist2,
              ljlk_sep,
              elec_sep,
              ctx.ljlk_type_params);
          return result;
        });
        auto evaluate = ([&](int tid) {
          auto const partial =
              common::evaluate_atom_pairs<TILE, tmol::portable::array<Real, 1>>(
                  tid, nt, start1, start2, intra, data, pair_energy);
          data.total_weighted += partial[0];
        });
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(evaluate, lane);
      });

  auto eval_inter = ([&](TMOL_THREAD Data& data, int start1, int start2) {
    eval_tile_pair(data, start1, start2, false);
  });
  auto eval_intra = ([&](TMOL_THREAD Data& data, int start1, int start2) {
    eval_tile_pair(data, start1, start2, true);
  });

  common::tile_evaluate_rot_pair<DeviceDispatch, D, TILE>(
      pair, data, shared.m, load_tile, eval_inter, eval_intra, lane);

  auto reduce = [&](int tid) {
    Real const total = DeviceDispatch<D>::template reduce_in_workgroup<nt>(
        data.total_weighted, shared, tmol::portable::plus_t<Real>(), lane);
    if (tid == 0) ctx.output[0][0][0][cta] = total;
  };
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(reduce, lane);
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
