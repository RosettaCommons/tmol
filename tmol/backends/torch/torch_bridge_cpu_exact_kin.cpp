// CPU exact-math kinematics, conformer, packing, and optimizer dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_kin.hh>
#include <tmol/backends/torch/torch_exact_pack_opt.hh>

namespace tmol::torch_bridge {

// Instantiate only the members defined in this translation unit.
using ExactCpu = ExactDispatch<Device::CPU>;

template decltype(ExactCpu::armijo) ExactDispatch<Device::CPU>::armijo;
template decltype(ExactCpu::lbfgs_op) ExactDispatch<Device::CPU>::lbfgs_op;
template decltype(ExactCpu::leaf_atoms) ExactDispatch<Device::CPU>::leaf_atoms;
template decltype(ExactCpu::io_op) ExactDispatch<Device::CPU>::io_op;
template decltype(ExactCpu::conformer_inplace)
    ExactDispatch<Device::CPU>::conformer_inplace;
template decltype(ExactCpu::conformer_op)
    ExactDispatch<Device::CPU>::conformer_op;
template decltype(ExactCpu::dun_sample_chi)
    ExactDispatch<Device::CPU>::dun_sample_chi;
template decltype(ExactCpu::kin_fwd) ExactDispatch<Device::CPU>::kin_fwd;
template decltype(ExactCpu::kin_fwd_batched)
    ExactDispatch<Device::CPU>::kin_fwd_batched;
template decltype(ExactCpu::kin_deriv) ExactDispatch<Device::CPU>::kin_deriv;
template decltype(ExactCpu::kin_deriv_batched)
    ExactDispatch<Device::CPU>::kin_deriv_batched;
template decltype(ExactCpu::kin_inv) ExactDispatch<Device::CPU>::kin_inv;
template decltype(ExactCpu::kin_stencil)
    ExactDispatch<Device::CPU>::kin_stencil;
template decltype(ExactCpu::hbond_base_indices)
    ExactDispatch<Device::CPU>::hbond_base_indices;
template decltype(ExactCpu::water_gen_fwd)
    ExactDispatch<Device::CPU>::water_gen_fwd;
template decltype(ExactCpu::water_gen_bwd)
    ExactDispatch<Device::CPU>::water_gen_bwd;
template decltype(ExactCpu::pack_build_ig)
    ExactDispatch<Device::CPU>::pack_build_ig;
template decltype(ExactCpu::pack_stream_ig)
    ExactDispatch<Device::CPU>::pack_stream_ig;
template decltype(ExactCpu::pack_anneal)
    ExactDispatch<Device::CPU>::pack_anneal;

}  // namespace tmol::torch_bridge
