#pragma once

#include <tmol/score/gridscore/potentials/grid_build.impl.hh>
#include <tmol/backends/torch/grid.hh>
#include <tmol/kernels/grid_adapter.hh>
#include <tmol/score/gridscore/potentials/grid_score.impl.hh>
#include <tmol/score/gridscore/potentials/live_hbond.impl.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.impl.hh>

namespace tmol::score::gridscore::potentials {

using common::DeviceOperations;
constexpr auto grid_device = TMOL_GRID_DEVICE;
// Every scoring family has both gradient and energy-only entry points.
#define TMOL_GRID_SCORES(Dispatch, ...)                                       \
  template struct Dispatch<DeviceOperations, grid_device, __VA_ARGS__, true>; \
  template struct Dispatch<DeviceOperations, grid_device, __VA_ARGS__, false>
#define TMOL_GRID_REAL(Real)                          \
  template struct GridBuildDispatch<                  \
      DeviceOperations,                               \
      grid_device,                                    \
      Real,                                           \
      int64_t>;                                       \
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
    kernels::GridStage::run<KernelOps, TMOL_GRID_DEVICE>(
        stage, spacing, penalty);
  });
}
}  // namespace tmol::torch_bridge
