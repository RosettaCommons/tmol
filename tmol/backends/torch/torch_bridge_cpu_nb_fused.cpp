// CPU fused LJLK+Elec and LK-Ball nonbonded dispatch instantiations for the
// PyTorch bridge.
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/backends/torch/torch_nb_lk_ball.hh>

namespace tmol::torch_bridge {

// Instantiate only the members defined in this translation unit.
using NonbondedCpu = NonbondedDispatch<Device::CPU>;

template decltype(NonbondedCpu::ljlk_elec_pose_fwd)
    NonbondedDispatch<Device::CPU>::ljlk_elec_pose_fwd;
template decltype(NonbondedCpu::ljlk_elec_weighted_rot)
    NonbondedDispatch<Device::CPU>::ljlk_elec_weighted_rot;
template decltype(NonbondedCpu::lk_ball_pose_fwd)
    NonbondedDispatch<Device::CPU>::lk_ball_pose_fwd;
template decltype(NonbondedCpu::lk_ball_pose_bwd)
    NonbondedDispatch<Device::CPU>::lk_ball_pose_bwd;
template decltype(NonbondedCpu::lk_ball_rot_fwd)
    NonbondedDispatch<Device::CPU>::lk_ball_rot_fwd;
template decltype(NonbondedCpu::lk_ball_rot_bwd)
    NonbondedDispatch<Device::CPU>::lk_ball_rot_bwd;

}  // namespace tmol::torch_bridge
