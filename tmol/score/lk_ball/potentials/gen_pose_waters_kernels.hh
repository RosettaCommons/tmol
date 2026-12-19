#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/water.hh>
// Scoped constants also work when all score headers share one translation unit.
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

using tmol::score::common::WorkgroupLane;

// One workgroup per rotamer. Both passes visit the same donor and acceptor
// slots. Only the final coordinate write or gradient scatter differs.
template <
    template <tmol::Device> class DeviceOps,
    tmol::Device Dev,
    typename launch_t,
    typename Ctx,
    typename Real>
TMOL_HOST_DEVICE_FUNC void water_gen_for_rot(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(WaterGenSharedData<Real, lk_tile_size>) shared,
    int rot,
    WorkgroupLane<Dev> lane = {}) {
  CTA_LAUNCH_T_PARAMS;
  int const type = ctx.inputs.block_type_ind_for_rot[rot];
  if (type == -1) return;

  detail::WaterTile<Real> tile{
      rot,
      ctx.inputs.pose_ind_for_rot[rot],
      ctx.inputs.block_ind_for_rot[rot],
      type,
      ctx.inputs.rot_coord_offset[rot],
      &shared};
  int const n_atoms = ctx.inputs.block_type_n_atoms[type];
  if (n_atoms == 0) return;
  int const n_tiles = (n_atoms - 1) / lk_tile_size + 1;
  for (int t = 0; t < n_tiles; ++t) {
    int const n_donH = ctx.inputs.block_type_tile_n_donH[type][t];
    int const n_acc = ctx.inputs.block_type_tile_n_acc[type][t];
    if (n_donH == 0 && n_acc == 0) continue;

    int const start = t * lk_tile_size;
    if (t != 0) DeviceOps<Dev>::synchronize_workgroup(lane);
    detail::load_water_tile<DeviceOps, Dev, nt>(
        ctx.inputs,
        tile,
        t,
        min(int(lk_tile_size), n_atoms - start),
        n_donH,
        n_acc,
        lane);
    DeviceOps<Dev>::synchronize_workgroup(lane);

    auto evaluate = [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
      int const n_waters = n_donH + n_acc * lk_max_n_water;
      for (int i = tid; i < n_waters; i += nt) {
        if (i < n_donH) {
          detail::build_water_for_don<Dev>(ctx, tile, start, i);
        } else {
          int const slot = i - n_donH;
          detail::build_water_for_acc<Dev>(
              ctx, tile, start, slot / lk_max_n_water, slot % lk_max_n_water);
        }
      }
    };
    DeviceOps<Dev>::template for_each_in_workgroup<nt>(evaluate, lane);
  }
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
