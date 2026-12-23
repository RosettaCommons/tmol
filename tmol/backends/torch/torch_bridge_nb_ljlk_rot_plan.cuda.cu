// Nonbonded CUDA Torch bridge: fused LJLK+Elec rotamer scoring and
// WholePosePlan LJLK+Elec CUDA launcher (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/kernels/plan_ljlk_elec.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor>
NonbondedDispatch<Device::CUDA>::ljlk_elec_weighted_rot(
    const Tensor&,
    const std::vector<Tensor>&,
    double,
    const Tensor&,
    const Tensor&,
    const Tensor&);

}  // namespace tmol::torch_bridge

namespace tmol::kernels {

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::ljlk_elec() const {
  plan_run_ljlk_elec_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv);
}

template void PlanNonbondedCuda<float, float>::ljlk_elec() const;
template void PlanNonbondedCuda<float, double>::ljlk_elec() const;
template void PlanNonbondedCuda<double, double>::ljlk_elec() const;

}  // namespace tmol::kernels
