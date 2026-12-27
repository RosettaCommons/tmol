// CPU exact-math score dispatch instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_score.hh>

namespace tmol::torch_bridge {

// Instantiate only the members defined in this translation unit.
using ExactCpu = ExactDispatch<Device::CPU>;

template decltype(ExactCpu::pose_fwd) ExactDispatch<Device::CPU>::pose_fwd;
template decltype(ExactCpu::pose_bwd) ExactDispatch<Device::CPU>::pose_bwd;
template decltype(ExactCpu::rot_fwd) ExactDispatch<Device::CPU>::rot_fwd;
template decltype(ExactCpu::rot_bwd) ExactDispatch<Device::CPU>::rot_bwd;
template decltype(ExactCpu::na_score) ExactDispatch<Device::CPU>::na_score;
template decltype(ExactCpu::na_bwd) ExactDispatch<Device::CPU>::na_bwd;
template decltype(ExactCpu::na_topo) ExactDispatch<Device::CPU>::na_topo;
template decltype(ExactCpu::torsion_angle)
    ExactDispatch<Device::CPU>::torsion_angle;
template decltype(ExactCpu::expand_constraint)
    ExactDispatch<Device::CPU>::expand_constraint;

}  // namespace tmol::torch_bridge
