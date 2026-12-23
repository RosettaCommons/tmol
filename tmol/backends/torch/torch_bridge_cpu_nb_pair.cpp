// CPU standalone nonbonded pair, HBond, weighted sum, and neighbor dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/torch_nb_hbond_pose.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>

namespace tmol::torch_bridge {

namespace detail {

template TPack<int32_t, 1, Device::CPU> resolve_pose_nb<Device::CPU, float>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    float);
template TPack<int32_t, 1, Device::CPU> resolve_pose_nb<Device::CPU, double>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    double);
template TPack<int32_t, 2, Device::CPU>
resolve_rot_dispatch<Device::CPU, float>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    float);
template TPack<int32_t, 2, Device::CPU>
resolve_rot_dispatch<Device::CPU, double>(
    ContextManager&,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&,
    double);

}  // namespace detail

double hbond_neighbor_reach_op() {
  return score::hbond::potentials::hbond_neighbor_reach();
}

template struct NeighborDispatch<Device::CPU>;

template std::vector<Tensor> NonbondedDispatch<Device::CPU>::nb_pose_fwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    bool,
    bool,
    bool);
template Tensor NonbondedDispatch<Device::CPU>::nb_pose_bwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&);
template std::vector<Tensor> NonbondedDispatch<Device::CPU>::nb_rot_fwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, double, bool, bool);
template Tensor NonbondedDispatch<Device::CPU>::nb_rot_bwd(
    int64_t,
    const Tensor&,
    const std::vector<Tensor>&,
    const Tensor&,
    const Tensor&);
template Tensor NonbondedDispatch<Device::CPU>::weighted_fused_sum_fwd(
    const Tensor&, const Tensor&, int64_t, int64_t);
template Tensor NonbondedDispatch<Device::CPU>::weighted_fused_sum_bwd(
    const Tensor&, const Tensor&, int64_t, int64_t, int64_t);

}  // namespace tmol::torch_bridge
