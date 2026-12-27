// Nonbonded CUDA Torch bridge: standalone HBond pose forward scoring (compiled
// WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_hbond_pose.hh>

namespace tmol::torch_bridge::detail {

template std::vector<Tensor> nb_hbond_pose_fwd<Device::CUDA>(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool,
    bool,
    bool);

}  // namespace tmol::torch_bridge::detail
