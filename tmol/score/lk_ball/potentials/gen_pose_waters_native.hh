#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_kernels.hh>

// Water coordinates and cotangents are [atom, water slot] views of xyz
// vectors in flattened rotamer order. Initialize coordinates to NaN for
// absent waters. The backward pass adds to a separate [atom] gradient.
// Lockstep rotamers and cross-residue waters use the same input topology.
namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {
template <typename Real, typename Int, tmol::Device D>
using WaterGenInputs = WaterGenInputsT<
    tmol::score::common::TViewBinder<D>::template View,
    Real,
    Int>;

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device Dev,
    typename Real,
    typename Int>
void water_gen_forward(
    ContextManager& mgr,
    WaterGenInputs<Real, Int, Dev> inputs,
    TView<Vec<Real, 3>, 2, Dev> waters) {
  WaterGenCtxT<common::TViewBinder<Dev>::template View, Real, Int> ctx{
      inputs, waters};
  LAUNCH_BOX_128_OCC(5);
  using WG = common::WarpGroupConfig<Dev, launch_t>;
  auto evaluate = [=] TMOL_DEVICE_FUNC(int rot) {
    LAUNCH_BOX_32;
    SHARED_MEMORY WaterGenSharedData<Real, lk_tile_size> shared[WG::warps];
    water_gen_for_rot<DeviceOps, Dev, launch_t>(
        ctx, shared[WG::warp_id()], rot, WG::lane());
  };
  DeviceOps<Dev>::template foreach_warp_workgroup<launch_t>(
      mgr, ctx.inputs.rot_coord_offset.size(0), evaluate);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename GradReal = Real,
    typename WaterReal = Real>
void water_gen_backward(
    ContextManager& mgr,
    WaterGenInputs<Real, Int, Dev> inputs,
    TView<Vec<WaterReal, 3>, 2, Dev> dE_dWxyz,
    TView<Vec<GradReal, 3>, 1, Dev> dE_d_pose_coords) {
  LAUNCH_BOX_128_OCC(4);
  using WG = common::WarpGroupConfig<Dev, launch_t>;
  WaterGenDerivCtxT<
      common::TViewBinder<Dev>::template View,
      Real,
      Int,
      GradReal,
      WaterReal>
      ctx{inputs, dE_dWxyz, dE_d_pose_coords};
  auto evaluate = [=] TMOL_DEVICE_FUNC(int rot) {
    LAUNCH_BOX_32;
    SHARED_MEMORY WaterGenSharedData<Real, lk_tile_size> shared[WG::warps];
    water_gen_for_rot<DeviceOps, Dev, launch_t>(
        ctx, shared[WG::warp_id()], rot, WG::lane());
  };
  DeviceOps<Dev>::template foreach_warp_workgroup<launch_t>(
      mgr, ctx.inputs.rot_coord_offset.size(0), evaluate);
}
}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
