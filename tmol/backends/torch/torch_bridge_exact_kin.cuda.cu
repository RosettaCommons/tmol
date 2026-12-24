// Exact-math CUDA Torch bridge: kinematics, conformer, Dunbrack sampling,
// HBond bases, and LK-Ball water generation (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_kin.hh>

namespace tmol::torch_bridge {

template void ExactDispatch<Device::CUDA>::conformer_inplace(
    int64_t, const Tensor&, const std::vector<Tensor>&, int64_t, int64_t);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::conformer_op(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t, bool);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::dun_sample_chi(
    const std::vector<Tensor>&, int64_t);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::kin_fwd(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::kin_fwd_batched(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int64_t,
    int64_t);
template Tensor ExactDispatch<Device::CUDA>::kin_deriv(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&);
template Tensor ExactDispatch<Device::CUDA>::kin_deriv_batched(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int64_t,
    int64_t);
template Tensor ExactDispatch<Device::CUDA>::kin_inv(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::kin_stencil(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t);
template Tensor ExactDispatch<Device::CUDA>::hbond_base_indices(
    int64_t, const std::vector<Tensor>&);
template Tensor ExactDispatch<Device::CUDA>::water_gen_fwd(
    const Tensor&, const std::vector<Tensor>&);
template Tensor ExactDispatch<Device::CUDA>::water_gen_bwd(
    const Tensor&, const Tensor&, const std::vector<Tensor>&);

}  // namespace tmol::torch_bridge
