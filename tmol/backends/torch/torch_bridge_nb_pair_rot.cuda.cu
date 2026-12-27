// Nonbonded CUDA Torch bridge: standalone rotamer pair/HBond scoring and
// weighted fused sum (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_pair.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> NonbondedDispatch<Device::CUDA>::nb_rot_fwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, double, bool, bool);
template Tensor NonbondedDispatch<Device::CUDA>::nb_rot_bwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&);
template Tensor NonbondedDispatch<Device::CUDA>::weighted_fused_sum_fwd(
    const Tensor&, const Tensor&, int64_t, int64_t);
template Tensor NonbondedDispatch<Device::CUDA>::weighted_fused_sum_bwd(
    const Tensor&, const Tensor&, int64_t, int64_t, int64_t);

}  // namespace tmol::torch_bridge
