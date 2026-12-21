#pragma once
#include <tmol/score/hbond/potentials/gen_hbond_bases_kernels.hh>

namespace tmol::score::hbond::potentials {
// Caller initializes derived coordinates to NaN and source indices to -1.
// In index-only mode, an unresolved active base is -2 (zero coordinates),
// distinct from untouched -1 slots (NaN coordinates). No allocation occurs.
template <
    template <Device> class DeviceOps,
    Device Dev,
    typename Real,
    typename Int,
    bool ComputeCoordinates = true,
    typename Context,
    typename Ctx>
void launch_hbond_bases(Context& mgr, Ctx ctx) {
  LAUNCH_BOX_32;
  auto f_basesgen = ([=] TMOL_DEVICE_FUNC(int rot_ind) {
    SHARED_MEMORY HBondBasesGenSharedData<Real, HBOND_BASES_GEN_TILE_SIZE>
        shared_m;
    hbond_bases_gen<DeviceOps, Dev, Real, Int, launch_t, ComputeCoordinates>(
        ctx, shared_m, rot_ind);
  });

  DeviceOps<Dev>::template foreach_independent_workgroup<launch_t>(
      mgr, ctx.rot_coord_offset.size(0), f_basesgen);
}

}  // namespace tmol::score::hbond::potentials
