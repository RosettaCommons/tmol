#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/score/gridscore/potentials/grid_build.impl.hh>
#include <tmol/score/gridscore/potentials/grid_interp_pose_score.impl.hh>
#include <tmol/score/gridscore/potentials/grid_score.impl.hh>
#include <tmol/score/gridscore/potentials/live_hbond.impl.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.impl.hh>

namespace tmol::score::gridscore::potentials {

#define TMOL_INSTANTIATE_GRIDSCORE_CUDA(Dispatch) \
  template struct Dispatch<                       \
      common::DeviceOperations,                   \
      tmol::Device::CUDA,                         \
      float,                                      \
      int64_t>;                                   \
  template struct Dispatch<                       \
      common::DeviceOperations,                   \
      tmol::Device::CUDA,                         \
      double,                                     \
      int64_t>

TMOL_INSTANTIATE_GRIDSCORE_CUDA(GridBuildDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CUDA(GridInterpDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CUDA(GridScoreDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CUDA(LiveHBondDispatch);
TMOL_INSTANTIATE_GRIDSCORE_CUDA(LiveLKBallDispatch);

#define TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(Dispatch, Storage) \
  template struct Dispatch<                                        \
      common::DeviceOperations,                                    \
      tmol::Device::CUDA,                                          \
      float,                                                       \
      int64_t,                                                     \
      Storage,                                                     \
      true>

TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridInterpDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridInterpDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridInterpDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridInterpDispatch, GridFP8E4M3);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridScoreDispatch, float);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridScoreDispatch, GridHalf);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridScoreDispatch, GridBFloat16);
TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA(GridScoreDispatch, GridFP8E4M3);

#undef TMOL_INSTANTIATE_GRIDSCORE_STORAGE_CUDA
#undef TMOL_INSTANTIATE_GRIDSCORE_CUDA

}  // namespace tmol::score::gridscore::potentials
