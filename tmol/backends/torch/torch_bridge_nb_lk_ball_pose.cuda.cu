// Nonbonded CUDA Torch bridge: LK-Ball pose scoring (compiled WITH
// --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_lk_ball.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> NonbondedDispatch<Device::CUDA>::lk_ball_pose_fwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool);
template std::vector<Tensor> NonbondedDispatch<Device::CUDA>::lk_ball_pose_bwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    bool,
    bool,
    const std::vector<Tensor>&);

}  // namespace tmol::torch_bridge
