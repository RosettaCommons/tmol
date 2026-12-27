// CPU standalone nonbonded pair, HBond, weighted sum, and neighbor dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/torch_nb_hbond_pose.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>

namespace tmol::torch_bridge {

namespace detail {

template decltype(resolve_pose_nb<Device::CPU, float>)
    resolve_pose_nb<Device::CPU, float>;
template decltype(resolve_pose_nb<Device::CPU, double>)
    resolve_pose_nb<Device::CPU, double>;
template decltype(resolve_rot_dispatch<Device::CPU, float>)
    resolve_rot_dispatch<Device::CPU, float>;
template decltype(resolve_rot_dispatch<Device::CPU, double>)
    resolve_rot_dispatch<Device::CPU, double>;

}  // namespace detail

double hbond_neighbor_reach_op() {
  return score::hbond::potentials::hbond_neighbor_reach();
}

template struct NeighborDispatch<Device::CPU>;

// Instantiate only the members defined in this translation unit.
using NonbondedCpu = NonbondedDispatch<Device::CPU>;

template decltype(NonbondedCpu::nb_pose_fwd)
    NonbondedDispatch<Device::CPU>::nb_pose_fwd;
template decltype(NonbondedCpu::nb_pose_bwd)
    NonbondedDispatch<Device::CPU>::nb_pose_bwd;
template decltype(NonbondedCpu::nb_rot_fwd)
    NonbondedDispatch<Device::CPU>::nb_rot_fwd;
template decltype(NonbondedCpu::nb_rot_bwd)
    NonbondedDispatch<Device::CPU>::nb_rot_bwd;
template decltype(NonbondedCpu::weighted_fused_sum_fwd)
    NonbondedDispatch<Device::CPU>::weighted_fused_sum_fwd;
template decltype(NonbondedCpu::weighted_fused_sum_bwd)
    NonbondedDispatch<Device::CPU>::weighted_fused_sum_bwd;

}  // namespace tmol::torch_bridge
