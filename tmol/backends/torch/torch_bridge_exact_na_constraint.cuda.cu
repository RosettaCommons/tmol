// Exact-math CUDA Torch bridge: NA torsion, torsion angle, and constraint
// expansion (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_score.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> ExactDispatch<Device::CUDA>::na_score(
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    double,
    bool,
    const Tensor&);
template Tensor ExactDispatch<Device::CUDA>::na_bwd(
    const Tensor&, const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::na_topo(
    const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::torsion_angle(
    const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CUDA>::expand_constraint(
    const std::vector<Tensor>&, bool);

}  // namespace tmol::torch_bridge
