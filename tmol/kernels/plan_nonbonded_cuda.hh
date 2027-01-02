// WholePosePlan CUDA launchers (included in --use_fast_math TUs).
#pragma once
#include <tmol/kernels/plan_nonbonded.hh>

namespace tmol::kernels {

template struct PlanNonbondedCuda<float, float>;
template struct PlanNonbondedCuda<float, double>;
template struct PlanNonbondedCuda<double, double>;

}  // namespace tmol::kernels
