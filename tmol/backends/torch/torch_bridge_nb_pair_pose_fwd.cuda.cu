// Nonbonded CUDA Torch bridge: standalone pose pair/HBond forward scoring
// (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_pair.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> NonbondedDispatch<Device::CUDA>::nb_pose_fwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool,
    bool,
    bool);

}  // namespace tmol::torch_bridge
