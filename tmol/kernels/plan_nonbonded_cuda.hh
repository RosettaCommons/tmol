// WholePosePlan CUDA launchers (included in --use_fast_math TUs).
#pragma once
#include <tmol/kernels/plan_nonbonded.hh>

namespace tmol::kernels {

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::ljlk_elec() const {
  plan_run_ljlk_elec_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv);
}

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::generate_waters() const {
  plan_run_lk_ball_water_gen_impl<KernelOps, D, Real>(
      h, inputs, lk.waters, lk.lockstep);
}

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::lk_ball(bool generate) {
  plan_run_lk_ball_score_impl<KernelOps, D, Real, AccumReal>(
      h,
      inputs,
      neighbors,
      lk,
      energy,
      contiguous_view<Vec<AccumReal, 3>, 1, D>(grad.data(), {grad.size(1)}),
      deriv,
      generate);
}

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::hbond() const {
  plan_run_hbond_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv, {}, block_bounds);
}

template struct PlanNonbondedCuda<float, float>;
template struct PlanNonbondedCuda<float, double>;
template struct PlanNonbondedCuda<double, double>;

}  // namespace tmol::kernels
