#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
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

TMOL_INSTANTIATE_GRIDSCORE_CPU(GridBuildDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(GridInterpDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(GridScoreDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(LiveHBondDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CPU(LiveLKBallDispatch);

#define TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(Dispatch, Storage) \
  template struct Dispatch<                                       \
      common::DeviceOperations,                                   \
      tmol::Device::CPU,                                          \
      float,                                                      \
      Storage,                                                    \
      int64_t>

TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpStorageDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpStorageDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpStorageDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridInterpStorageDispatch, GridFP8E4M3);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreStorageDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreStorageDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreStorageDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU(GridScoreStorageDispatch, GridFP8E4M3);

#undef TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CPU
#undef TMOL_INSTANTIATE_GRIDSCORE_CPU

}  // namespace tmol::score::gridscore::potentials
