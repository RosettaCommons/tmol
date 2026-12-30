// Private same-build entry for already bound adapter operands. Pass the
// calling thread's executor explicitly across the shared-library boundary.
#pragma once

#include <tmol/kernels/host_parallel.hh>
#include <tmol/kernels/tensor_ref.hh>

namespace tmol::kernels {
struct PlanInvocation {
  TensorSpan inputs;
  TensorRef energy;
  const TensorRef* gradient;
  TensorRef scratch;
  uint64_t terms, flags;
  double reach;
  bool precise;
  void* stream;
  detail::HostParallelHook host;
};

extern "C" {
__attribute__((visibility("default"))) int tmol_cpu_plan_v1(
    const PlanInvocation*, char*, size_t);
__attribute__((visibility("default"))) int tmol_cuda_plan_v1(
    const PlanInvocation*, char*, size_t);
}

template <Device D>
void run_shared_plan(
    void* stream,
    TensorSpan inputs,
    TensorRef energy,
    const TensorRef* gradient,
    TensorRef scratch,
    uint64_t terms,
    uint64_t flags,
    double reach,
    bool precise) {
  PlanInvocation call{
      inputs,
      energy,
      gradient,
      scratch,
      terms,
      flags,
      reach,
      precise,
      stream,
      {}};
  if constexpr (D == Device::CPU) call.host = detail::tu_host_parallel();
  constexpr auto run = D == Device::CPU ? tmol_cpu_plan_v1 : tmol_cuda_plan_v1;
  char error[512];
  if (run(&call, error, sizeof(error))) throw std::runtime_error(error);
}
}  // namespace tmol::kernels
