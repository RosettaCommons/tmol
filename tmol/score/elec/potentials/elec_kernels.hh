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
    class Potential = ElecPotential,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC inline void elec_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  ElecScoringData<Real, Potential::channels> data{};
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

  common::evaluate_atom_pair_block<
      Mode,
      DeviceDispatch,
      D,
      Potential,
      elec_tile_size>(
      ctx,
      shared,
      data,
      0,
      ctx.block_type_intra_repr_path_distance,
      load_tile,
      cta,
      0,
      lane,
      pair_shard,
      pair_shards);
}

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
