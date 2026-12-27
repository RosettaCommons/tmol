#pragma once

#include <type_traits>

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

namespace detail {
#ifdef __NVCC__
// The water tile needs only cooperative copies, a lane index and a barrier.
// Use a separate 16-lane mask for each rotamer, including the final odd one.
template <Device>
struct WaterHalfWarp {
  template <int N, int Width, class T, class U>
  __device__ static void copy_contiguous_data_and_cast(
      T* dst, const U* src, int count, WorkgroupLane<Device::CUDA>) {
    static_assert(N == 16);
    for (int i = threadIdx.x % N; i < count; i += N)
      dst[i] = static_cast<T>(src[i]);
  }
  template <int N, int Width, class T>
  __device__ static void copy_contiguous_data(
      T* dst, const T* src, int count, WorkgroupLane<Device::CUDA> lane) {
    copy_contiguous_data_and_cast<N, Width>(dst, src, count, lane);
  }
  template <int N, class F>
  __device__ static void for_each_in_workgroup(
      F f, WorkgroupLane<Device::CUDA>) {
    static_assert(N == 16);
    f(threadIdx.x % N);
  }
  __device__ static void synchronize_workgroup(WorkgroupLane<Device::CUDA>) {
    __syncwarp(0xffffu << (threadIdx.x & 16));
  }
};

template <
    template <Device> class DeviceOps,
    Device Dev,
    typename Launch,
    typename Real,
    typename Ctx>
bool launch_half_warp_waters(ContextManager& mgr, Ctx const& ctx) {
  if constexpr (Dev == Device::CUDA && std::is_same_v<Real, float>) {
    int const count = ctx.inputs.rot_coord_offset.size(0);
    // Small grids need the parallelism of a full warp per rotamer. Dispatch
    // using host-side shape metadata so capture needs no device query.
    if (count < 1024) return false;
    using WG = common::WarpGroupConfig<Dev, Launch>;
    using TileLaunch = launch_t_cpu<16, 1>;
    auto evaluate = [=] TMOL_DEVICE_FUNC(int warp) {
      int const group = threadIdx.x / 16;
      int const rot = warp * 2 + (group & 1);
      if (rot >= count) return;
      SHARED_MEMORY WaterGenSharedData<Real, lk_tile_size>
          shared[WG::warps * 2];
      water_gen_for_rot<WaterHalfWarp, Dev, TileLaunch>(
          ctx, shared[group], rot);
    };
    DeviceOps<Dev>::template foreach_warp_workgroup<Launch>(
        mgr, count / 2 + count % 2, evaluate);
    return true;
  }
  return false;
}
#endif
}  // namespace detail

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
#ifdef __NVCC__
  if (detail::launch_half_warp_waters<DeviceOps, Dev, launch_t, Real>(mgr, ctx))
    return;
#endif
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
#ifdef __NVCC__
  if (detail::launch_half_warp_waters<DeviceOps, Dev, launch_t, Real>(mgr, ctx))
    return;
#endif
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
