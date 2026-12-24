// Exact-math CUDA Torch bridge: packing, L-BFGS, Armijo, IO, and leaf atoms
// (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_pack_opt.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> ExactDispatch<Device::CUDA>::armijo(
    int64_t, const std::vector<Tensor>&, double, double);
template void ExactDispatch<Device::CUDA>::lbfgs_op(
    int64_t, const std::vector<Tensor>&, int64_t, int64_t);
template Tensor ExactDispatch<Device::CUDA>::leaf_atoms(
    bool, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::io_op(
    int64_t, const std::vector<Tensor>&, double, int64_t);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::pack_build_ig(
    int64_t, int64_t, int64_t, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::pack_stream_ig(
    int64_t, int64_t, const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::pack_anneal(
    int64_t, int64_t, int64_t, const std::vector<Tensor>&);

}  // namespace tmol::torch_bridge
