// Nonbonded CUDA Torch bridge: fused LJLK+Elec pose scoring (compiled WITH
// --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor>
NonbondedDispatch<Device::CUDA>::ljlk_elec_pose_fwd(
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    bool,
    bool,
    int64_t);

}  // namespace tmol::torch_bridge
