#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#include <tmol/score/gridscore/potentials/bspline_prefilter.impl.hh>
#include <tmol/score/gridscore/potentials/grid_build.impl.hh>
#include <tmol/score/gridscore/potentials/grid_interp_pose_score.impl.hh>
#include <tmol/score/gridscore/potentials/grid_score.impl.hh>
#include <tmol/score/gridscore/potentials/live_hbond.impl.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.impl.hh>

namespace tmol::score::gridscore::potentials {

#define TMOL_INSTANTIATE_GRIDSCORE_CPU(Dispatch) \
  template struct Dispatch<                      \
      common::DeviceOperations,                  \
      tmol::Device::CPU,                         \
      float,                                     \
      int64_t>;                                  \
  template struct Dispatch<                      \
      common::DeviceOperations,                  \
      tmol::Device::CPU,                         \
      double,                                    \
      int64_t>

template struct BSplinePrefilterDispatch<
    common::DeviceOperations,
    tmol::Device::CPU>;

TMOL_INSTANTIATE_GRIDSCORE_CPU(GridBuildDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(LiveHBondDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(LiveLKBallDispatch);

// Float32 CPU/CUDA grid interpolation and scoring reuse the HasScales=true
// instantiation with empty scale views, avoiding duplicate float32 kernels.
template struct GridInterpDispatch<
    common::DeviceOperations,
    tmol::Device::CPU,
    double,
    int64_t>;
template struct GridScoreDispatch<
    common::DeviceOperations,
    tmol::Device::CPU,
    double,
    int64_t>;

#define TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(Dispatch, Storage) \
  template struct Dispatch<                                       \
      common::DeviceOperations,                                   \
      tmol::Device::CPU,                                          \
      float,                                                      \
      int64_t,                                                    \
      Storage,                                                    \
      true>

TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpDispatch, GridFP8E4M3);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreDispatch, GridFP8E4M3);

#undef TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU
#undef TMOL_INSTANTIATE_GRIDSCORE_CPU

}  // namespace tmol::score::gridscore::potentials
