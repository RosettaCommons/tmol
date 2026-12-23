// CPU exact-math kinematics, conformer, packing, and optimizer dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_kin.hh>
#include <tmol/backends/torch/torch_exact_pack_opt.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> ExactDispatch<Device::CPU>::armijo(
    int64_t, const std::vector<Tensor>&, double, double);
template void ExactDispatch<Device::CPU>::lbfgs_op(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t);
template Tensor ExactDispatch<Device::CPU>::leaf_atoms(
    bool, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::io_op(
    int64_t, const std::vector<Tensor>&, double, int64_t);
template void ExactDispatch<Device::CPU>::conformer_inplace(
    int64_t, const Tensor&, const std::vector<Tensor>&, int64_t, int64_t);
template std::vector<Tensor> ExactDispatch<Device::CPU>::conformer_op(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t, bool);
template std::vector<Tensor> ExactDispatch<Device::CPU>::dun_sample_chi(
    const std::vector<Tensor>&, int64_t);
template std::vector<Tensor> ExactDispatch<Device::CPU>::kin_fwd(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::kin_fwd_batched(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int64_t,
    int64_t);
template Tensor ExactDispatch<Device::CPU>::kin_deriv(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&);
template Tensor ExactDispatch<Device::CPU>::kin_deriv_batched(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int64_t,
    int64_t);
template Tensor ExactDispatch<Device::CPU>::kin_inv(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::kin_stencil(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t);
template Tensor ExactDispatch<Device::CPU>::hbond_base_indices(
    int64_t, const std::vector<Tensor>&);
template Tensor ExactDispatch<Device::CPU>::water_gen_fwd(
    const Tensor&, const std::vector<Tensor>&);
template Tensor ExactDispatch<Device::CPU>::water_gen_bwd(
    const Tensor&, const Tensor&, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::pack_build_ig(
    int64_t, int64_t, int64_t, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::pack_stream_ig(
    int64_t, int64_t, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::pack_anneal(
    int64_t, int64_t, int64_t, const std::vector<Tensor>&);

}  // namespace tmol::torch_bridge
