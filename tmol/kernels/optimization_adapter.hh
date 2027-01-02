// Borrow in-place optimizer buffers from the caller. The CPU parallel hook
// and CUDA stream follow the same rules as the scoring and packing stages.
#pragma once

#include <tmol/kernels/stage_adapter.hh>

namespace tmol::kernels {

struct LbfgsCall {
  TensorSpan args;
  int64_t op, first, second;
};

extern "C" {
using LbfgsEntry = int(StageExecutor, const LbfgsCall*, char*, size_t);
using ArmijoEntry =
    int(StageExecutor, const StageCtx*, double, double, char*, size_t);
__attribute__((visibility("default"))) LbfgsEntry tmol_cpu_lbfgs_v1;
__attribute__((visibility("default"))) LbfgsEntry tmol_cuda_lbfgs_v1;
__attribute__((visibility("default"))) ArmijoEntry tmol_cpu_armijo_v1;
__attribute__((visibility("default"))) ArmijoEntry tmol_cuda_armijo_v1;
}

template <Device D>
void execute_lbfgs(const LbfgsCall& call);

template <Device D>
inline void run_lbfgs(const LbfgsCall& call) {
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_lbfgs_v1 : tmol_cuda_lbfgs_v1;
    call_stage_entry<D>(entry, &call);
  } else {
    execute_lbfgs<D>(call);
  }
}

template <Device D>
inline void run_armijo(const StageCtx& stage, double first, double second) {
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_armijo_v1 : tmol_cuda_armijo_v1;
    call_stage_entry<D>(entry, &stage, first, second);
  } else {
    ArmijoStage::run<KernelOps, D>(stage, first, second);
  }
}
}  // namespace tmol::kernels
