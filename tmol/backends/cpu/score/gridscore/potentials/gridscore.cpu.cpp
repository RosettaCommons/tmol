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

#undef TMOL_INSTANTIATE_GRIDSCORE_CPU

}  // namespace tmol::score::gridscore::potentials
