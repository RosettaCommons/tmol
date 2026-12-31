// Private same-build entry for already bound adapter operands. Pass the
// calling thread's executor explicitly across the shared-library boundary.
#pragma once

#include <tmol/kernels/host_parallel.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/kernels/plan_layout.hh>
#if !defined(TMOL_SHARED_PLAN) && !defined(TMOL_SHARED_PLAN_CPU)
#include <tmol/kernels/whole_pose_plan.hh>
#endif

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
using WorkspaceEntry =
    uint64_t(uint64_t, int64_t, int64_t, int64_t, int64_t, int, bool, bool);
__attribute__((visibility("default"))) WorkspaceEntry tmol_cpu_workspace_v1;
__attribute__((visibility("default"))) WorkspaceEntry tmol_cuda_workspace_v1;
__attribute__((visibility("default"))) int tmol_cpu_plan_v1(
    const PlanInvocation*, char*, size_t);
__attribute__((visibility("default"))) int tmol_cuda_plan_v1(
    const PlanInvocation*, char*, size_t);
}

// Size the caller-owned buffers with the same layout as the executor.
inline uint64_t plan_workspace(
    uint64_t terms,
    int64_t poses,
    int64_t blocks,
    int64_t atoms,
    int64_t dihedrals,
    int bits,
    bool deriv,
    bool precise) {
#if defined(TMOL_SHARED_PLAN) || defined(TMOL_SHARED_PLAN_CPU)
#ifdef __CUDACC__
  auto query = tmol_cuda_workspace_v1;
#else
  auto query = tmol_cpu_workspace_v1;
#endif
  auto n = query(terms, poses, blocks, atoms, dihedrals, bits, deriv, precise);
  check(n != UINT64_MAX, "invalid whole-pose workspace request");
  return n;
#else
  return whole_pose_plan_workspace_bytes(
      terms, poses, blocks, atoms, dihedrals, bits, deriv, precise);
#endif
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
