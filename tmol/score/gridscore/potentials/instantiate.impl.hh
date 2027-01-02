#pragma once

#include <tmol/score/gridscore/potentials/grid_build.impl.hh>
#include <tmol/backends/torch/torch_exact_common.hh>
#include <tmol/backends/torch/grid.hh>
#include <tmol/kernels/grid_adapter.hh>
#include <tmol/score/gridscore/potentials/grid_score.impl.hh>
#include <tmol/score/gridscore/potentials/live_hbond.impl.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.impl.hh>

namespace tmol::score::gridscore::potentials {

static_assert(
    !enable_tensor_view<grid_build_detail::PairEval<float>>::enabled
        && !enable_tensor_view<grid_build_detail::PairEval<double>>::enabled,
    "PairEval must not opt into enable_tensor_view");

using common::DeviceOperations;
constexpr auto grid_device = TMOL_GRID_DEVICE;
// Every scoring family has both gradient and energy-only entry points.
#define TMOL_GRID_SCORES(Dispatch, ...)                                       \
  template struct Dispatch<DeviceOperations, grid_device, __VA_ARGS__, true>; \
  template struct Dispatch<DeviceOperations, grid_device, __VA_ARGS__, false>
#define TMOL_GRID_REAL(Real)                          \
  TMOL_GRID_SCORES(LiveHBondDispatch, Real, int64_t); \
  TMOL_GRID_SCORES(LiveLKBallDispatch, Real, int64_t)
TMOL_GRID_REAL(float);
TMOL_GRID_REAL(double);
#undef TMOL_GRID_REAL
// Float32 uses empty scales for unscaled inputs to reuse the same kernels.
#define TMOL_GRID_STORAGE(Real, Storage, Scales) \
  TMOL_GRID_SCORES(GridScoreDispatch, Real, int64_t, Storage, Scales)
TMOL_GRID_STORAGE(double, double, false);
TMOL_GRID_STORAGE(float, float, true);
TMOL_GRID_STORAGE(float, GridHalf, true);
TMOL_GRID_STORAGE(float, GridBFloat16, true);
TMOL_GRID_STORAGE(float, GridFP8E4M3, true);
#undef TMOL_GRID_STORAGE
#undef TMOL_GRID_SCORES
}  // namespace tmol::score::gridscore::potentials

namespace tmol::torch_bridge {
template <>
void run_grid<TMOL_GRID_DEVICE>(
    const Tensor& anchor,
    const kernels::StageCtx& stage,
    double spacing,
    double penalty) {
  with_device_guard<TMOL_GRID_DEVICE>(anchor, [&] {
#ifdef __CUDACC__
    // Keep GPU scratch allocations on the caller's caching allocator.
    if (stage.op == int64_t(kernels::GridOp::Build)) {
      return kernels::dispatch_real(
          kernels::require_real(stage.a[0]), [&](auto real) {
            kernels::build_receptor_grid<
                score::common::DeviceOperations,
                Device::CUDA,
                decltype(real),
                TorchPack>(stage, spacing);
          });
    }
#endif
    kernels::GridStage::run<KernelOps, TMOL_GRID_DEVICE>(
        stage, spacing, penalty);
  });
}
}  // namespace tmol::torch_bridge
