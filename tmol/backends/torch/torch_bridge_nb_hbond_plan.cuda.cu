// Nonbonded CUDA Torch bridge: WholePosePlan HBond CUDA launcher (compiled
// WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/kernels/plan_hbond.hh>

namespace tmol::kernels {

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::hbond() const {
  plan_run_hbond_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv);
}

template void PlanNonbondedCuda<float, float>::hbond() const;
template void PlanNonbondedCuda<float, double>::hbond() const;
template void PlanNonbondedCuda<double, double>::hbond() const;

}  // namespace tmol::kernels
