// Nonbonded CUDA Torch bridge: standalone pose pair/HBond backward scoring and
// neighbor dispatch (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>

namespace tmol::torch_bridge {

namespace detail {

template TPack<int32_t, 1, Device::CUDA> resolve_pose_nb<Device::CUDA, float>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    float);
template TPack<int32_t, 1, Device::CUDA> resolve_pose_nb<Device::CUDA, double>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    double);
template TPack<int32_t, 2, Device::CUDA>
resolve_rot_dispatch<Device::CUDA, float>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    float);
template TPack<int32_t, 2, Device::CUDA>
resolve_rot_dispatch<Device::CUDA, double>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    double);

}  // namespace detail

template struct NeighborDispatch<Device::CUDA>;

template Tensor NonbondedDispatch<Device::CUDA>::nb_pose_bwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&);

}  // namespace tmol::torch_bridge
