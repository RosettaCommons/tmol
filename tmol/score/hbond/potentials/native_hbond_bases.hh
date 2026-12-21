#pragma once
#include <tmol/score/hbond/potentials/gen_hbond_bases_kernels.hh>

namespace tmol::score::hbond::potentials {
template <
    template <Device> class DeviceOps,
    Device Dev,
    typename Context,
    typename Ctx>
void launch_hbond_bases(Context& mgr, Ctx ctx) {
  LAUNCH_BOX_32;
  auto f_basesgen = ([=] TMOL_DEVICE_FUNC(int rot_ind) {
    hbond_bases_gen<DeviceOps, Dev, launch_t>(ctx, rot_ind);
  });
  DeviceOps<Dev>::template foreach_independent_workgroup<launch_t>(
      mgr, ctx.rot_coord_offset.size(0), f_basesgen);
}

}  // namespace tmol::score::hbond::potentials
