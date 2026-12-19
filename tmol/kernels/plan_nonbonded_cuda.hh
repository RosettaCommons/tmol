// Nonbonded WholePosePlan CUDA launchers (included in --use_fast_math TUs).
#pragma once
#include <tmol/kernels/plan_nonbonded.hh>

namespace tmol::kernels {

template <typename Real, typename AccumReal>
void plan_run_ljlk_elec_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, Device::CUDA> accum_grad,
    bool deriv) {
  detail::StreamScope scope(static_cast<cudaStream_t>(stream));
  plan_run_ljlk_elec_impl<KernelOps, Device::CUDA, Real, AccumReal>(
      h, a, neighbors, accum_energy, accum_grad, deriv);
}

template <typename Real>
void plan_run_lk_ball_water_gen_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    int32_t* lk_lockstep) {
  detail::StreamScope scope(static_cast<cudaStream_t>(stream));
  plan_run_lk_ball_water_gen_impl<KernelOps, Device::CUDA, Real>(
      h, a, lk_waters, lk_lockstep);
}

template <typename Real, typename AccumReal>
void plan_run_lk_ball_score_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    Real* lk_waters,
    AccumReal* lk_water_grad,
    Real* lk_weights,
    double* lk_channel_energy,
    int32_t* lk_lockstep,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 1, Device::CUDA> accum_grad,
    bool deriv,
    bool run_water_gen) {
  detail::StreamScope scope(static_cast<cudaStream_t>(stream));
  plan_run_lk_ball_score_impl<KernelOps, Device::CUDA, Real, AccumReal>(
      h,
      a,
      neighbors,
      lk_waters,
      lk_water_grad,
      lk_weights,
      lk_channel_energy,
      lk_lockstep,
      accum_energy,
      accum_grad,
      deriv,
      run_water_gen);
}

template <typename Real, typename AccumReal>
void plan_run_hbond_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, Device::CUDA> accum_grad,
    bool deriv) {
  detail::StreamScope scope(static_cast<cudaStream_t>(stream));
  plan_run_hbond_impl<KernelOps, Device::CUDA, Real, AccumReal>(
      h, a, neighbors, accum_energy, accum_grad, deriv);
}

#define TMOL_INSTANTIATE_PLAN_NONBONDED(REAL, ACCUM)      \
  template void plan_run_ljlk_elec_cuda<REAL, ACCUM>(     \
      void*,                                              \
      const PlanHeader<Device::CUDA, REAL>&,              \
      TensorSpan,                                         \
      TView<int32_t, 1, Device::CUDA>,                    \
      double*,                                            \
      TView<Vec<ACCUM, 3>, 2, Device::CUDA>,              \
      bool);                                              \
  template void plan_run_lk_ball_score_cuda<REAL, ACCUM>( \
      void*,                                              \
      const PlanHeader<Device::CUDA, REAL>&,              \
      TensorSpan,                                         \
      TView<int32_t, 1, Device::CUDA>,                    \
      REAL*,                                              \
      ACCUM*,                                             \
      REAL*,                                              \
      double*,                                            \
      int32_t*,                                           \
      double*,                                            \
      TView<Vec<ACCUM, 3>, 1, Device::CUDA>,              \
      bool,                                               \
      bool);                                              \
  template void plan_run_hbond_cuda<REAL, ACCUM>(         \
      void*,                                              \
      const PlanHeader<Device::CUDA, REAL>&,              \
      TensorSpan,                                         \
      TView<int32_t, 1, Device::CUDA>,                    \
      double*,                                            \
      TView<Vec<ACCUM, 3>, 2, Device::CUDA>,              \
      bool)

template void plan_run_lk_ball_water_gen_cuda<float>(
    void*,
    const PlanHeader<Device::CUDA, float>&,
    TensorSpan,
    float*,
    int32_t*);
template void plan_run_lk_ball_water_gen_cuda<double>(
    void*,
    const PlanHeader<Device::CUDA, double>&,
    TensorSpan,
    double*,
    int32_t*);

TMOL_INSTANTIATE_PLAN_NONBONDED(float, float);
TMOL_INSTANTIATE_PLAN_NONBONDED(float, double);
TMOL_INSTANTIATE_PLAN_NONBONDED(double, double);

#undef TMOL_INSTANTIATE_PLAN_NONBONDED

}  // namespace tmol::kernels
