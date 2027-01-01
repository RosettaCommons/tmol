// Nonbonded CUDA Torch bridge: standalone HBond pose forward scoring (compiled
// WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_hbond_pose.hh>

namespace tmol::torch_bridge::detail {

template decltype(nb_hbond_pose_fwd<Device::CUDA>)
    nb_hbond_pose_fwd<Device::CUDA>;

}  // namespace tmol::torch_bridge::detail
