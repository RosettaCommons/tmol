// Same-revision adapter calls. The embedding path still instantiates the
// original kernels directly, without a runtime branch or buffer conversion.
#pragma once

#include <tmol/kernels/pack_kin_io_opt.hh>

namespace tmol::kernels {

struct StageExecutor {
  void* stream = nullptr;
  detail::HostParallelHook host{};
};

enum class StructureOp { Leaf, Histidine, Hydrogen, Hydrogen64 };

struct ScanInvocation {
  TensorSpan inputs;
  TensorRef result;
  TensorSpan outputs;
  const int32_t* generations;
  size_t count;
  bool derivative;
};

extern "C" {
using StructureEntry =
    int(StageExecutor, StructureOp, const StageCtx*, char*, size_t);
using ScanEntry = int(StageExecutor, const ScanInvocation*, char*, size_t);
__attribute__((visibility("default"))) StructureEntry tmol_cpu_structure_v1;
__attribute__((visibility("default"))) StructureEntry tmol_cuda_structure_v1;
__attribute__((visibility("default"))) ScanEntry tmol_cpu_scan_v1;
__attribute__((visibility("default"))) ScanEntry tmol_cuda_scan_v1;
}

template <Device D>
inline constexpr bool shared_stages =
#if defined(TMOL_SHARED_PLAN)
    true;
#else
#ifdef TMOL_SHARED_PLAN_CPU
    D == Device::CPU ||
#endif
#ifdef TMOL_SHARED_PLAN_CUDA
    D == Device::CUDA ||
#endif
    false;
#endif

template <Device D, typename F, typename... Args>
inline void call_stage_entry(F entry, Args... args) {
  StageExecutor executor;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) executor.stream = detail::tu_cuda_stream();
#endif
  if constexpr (D == Device::CPU) executor.host = detail::tu_host_parallel();
  char error[512];
  if (entry(executor, args..., error, sizeof(error)))
    throw std::runtime_error(error);
}

template <typename Stage>
inline constexpr bool structure_stage = std::is_same_v<Stage, LeafAtomStage>
                                        || std::is_same_v<Stage, HistidineStage>
                                        || std::is_same_v<Stage, HydrogenStage>;

template <Device D, typename Stage, typename Index = int32_t>
inline void run_structure(const StageCtx& ctx) {
  static_assert(structure_stage<Stage>);
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_structure_v1 : tmol_cuda_structure_v1;
    constexpr auto kind =
        std::is_same_v<Stage, LeafAtomStage>    ? StructureOp::Leaf
        : std::is_same_v<Stage, HistidineStage> ? StructureOp::Histidine
        : std::is_same_v<Index, int64_t>        ? StructureOp::Hydrogen64
                                                : StructureOp::Hydrogen;
    call_stage_entry<D>(entry, kind, &ctx);
  } else if constexpr (std::is_same_v<Stage, HydrogenStage>) {
    Stage::template run<KernelOps, D, Index>(ctx);
  } else {
    Stage::template run<KernelOps, D>(ctx);
  }
}

template <Device D, typename Real, bool Derivative>
inline void run_scan(
    TensorSpan inputs,
    TensorRef result,
    TensorSpan outputs,
    const int32_t* generations,
    size_t count) {
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_scan_v1 : tmol_cuda_scan_v1;
    ScanInvocation scan{
        inputs, result, outputs, generations, count, Derivative};
    call_stage_entry<D>(entry, &scan);
  } else {
    execute_kinematic_scan<D, Real, Derivative>(
        inputs, result, outputs, generations, count);
  }
}

}  // namespace tmol::kernels
