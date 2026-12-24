// CPU exact-math score dispatch instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_score.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> ExactDispatch<Device::CPU>::pose_fwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, bool, bool);
template Tensor ExactDispatch<Device::CPU>::pose_bwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::rot_fwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, bool, bool, bool);
template Tensor ExactDispatch<Device::CPU>::rot_bwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    const std::vector<Tensor>&,
    const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::na_score(
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    double,
    bool,
    const Tensor&);
template Tensor ExactDispatch<Device::CPU>::na_bwd(
    const Tensor&, const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::na_topo(
    const std::vector<Tensor>&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::torsion_angle(
    const Tensor&);
template std::vector<Tensor> ExactDispatch<Device::CPU>::expand_constraint(
    const std::vector<Tensor>&, bool);

}  // namespace tmol::torch_bridge
