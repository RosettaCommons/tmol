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
    class Potential = LJLKPotential,
    typename Ctx,
    typename Shared,
    typename PoseAccum>
TMOL_DEVICE_FUNC inline void ljlk_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    PoseAccum cpu_pose_accum,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  LJLKScoringData<Real, Potential::channels> data{};
  data.r1.atom_types = shared.m.atom_types1;
  data.r2.atom_types = shared.m.atom_types2;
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

  common::evaluate_atom_pair_block<
      Mode,
      DeviceDispatch,
      D,
      Potential,
      ljlk_tile_size>(
      ctx,
      shared,
      data,
      ctx.type_params,
      ctx.block_type_path_distance,
      load_tile,
      cta,
      cpu_pose_accum,
      lane,
      pair_shard,
      pair_shards);
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
