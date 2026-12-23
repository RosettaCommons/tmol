// CPU fused LJLK+Elec and LK-Ball nonbonded dispatch instantiations for the
// PyTorch bridge.
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/backends/torch/torch_nb_lk_ball.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> NonbondedDispatch<Device::CPU>::ljlk_elec_pose_fwd(
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    bool,
    bool,
    int64_t);
template std::vector<Tensor>
NonbondedDispatch<Device::CPU>::ljlk_elec_weighted_rot(
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    const Tensor&,
    const Tensor&,
    const Tensor&);
template std::vector<Tensor> NonbondedDispatch<Device::CPU>::lk_ball_pose_fwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool);
template std::vector<Tensor> NonbondedDispatch<Device::CPU>::lk_ball_pose_bwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    bool,
    bool,
    const std::vector<Tensor>&);
template std::vector<Tensor> NonbondedDispatch<Device::CPU>::lk_ball_rot_fwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool);
template std::vector<Tensor> NonbondedDispatch<Device::CPU>::lk_ball_rot_bwd(
    WaterScore,
    const Tensor&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&);

}  // namespace tmol::torch_bridge
