// Nonbonded CUDA Torch bridge: WholePosePlan LK-Ball CUDA launchers (compiled
// WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/kernels/plan_lk_ball.hh>

namespace tmol::kernels {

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

template void PlanNonbondedCuda<float, float>::generate_waters() const;
template void PlanNonbondedCuda<float, double>::generate_waters() const;
template void PlanNonbondedCuda<double, double>::generate_waters() const;
template void PlanNonbondedCuda<float, float>::lk_ball(bool);
template void PlanNonbondedCuda<float, double>::lk_ball(bool);
template void PlanNonbondedCuda<double, double>::lk_ball(bool);

}  // namespace tmol::kernels
