// Nonbonded CUDA Torch bridge: WholePosePlan LK-Ball CUDA launchers (compiled
// WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/kernels/plan_lk_ball.hh>

namespace tmol::kernels {

template void PlanNonbondedCuda<float, float>::generate_waters() const;
template void PlanNonbondedCuda<float, double>::generate_waters() const;
template void PlanNonbondedCuda<double, double>::generate_waters() const;
template void PlanNonbondedCuda<float, float>::lk_ball(bool);
template void PlanNonbondedCuda<float, double>::lk_ball(bool);
template void PlanNonbondedCuda<double, double>::lk_ball(bool);

}  // namespace tmol::kernels
