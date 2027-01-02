// Same-revision adapter calls. The embedding path still instantiates the
// original kernels directly, without a runtime branch or buffer conversion.
#pragma once

#include <tmol/kernels/pack_kin_io_opt.hh>

namespace tmol::kernels {

struct StageExecutor {
  void* stream = nullptr;
  detail::HostParallelHook host{};
};

struct NaRotamerTopologyStage;
struct HBondBaseIndicesStage;
enum class StructureOp {
  Leaf,
  Histidine,
  Hydrogen,
  Hydrogen64,
  NaTopology,
  NaTopology64,
  HBondBases
};

enum class PackingOp { Dofs, Assign, Rows, Correct, Inverse };

struct PackingInvocation {
  const KernelCtx* context;
  PackingOp op;
  bool wide;
  int64_t first, second;
};

struct ScanInvocation {
  TensorSpan inputs;
  TensorRef result;
  TensorSpan outputs;
  const int32_t* generations;
  size_t count;
  bool derivative;
  int poses = 0, atoms_per_pose = 0;
};

extern "C" {
using StructureEntry =
    int(StageExecutor, StructureOp, const StageCtx*, char*, size_t);
using ScanEntry = int(StageExecutor, const ScanInvocation*, char*, size_t);
using PackingEntry =
    int(StageExecutor, const PackingInvocation*, char*, size_t);
__attribute__((visibility("default"))) PackingEntry tmol_cpu_packing_v1;
__attribute__((visibility("default"))) PackingEntry tmol_cuda_packing_v1;
__attribute__((visibility("default"))) StructureEntry tmol_cpu_structure_v1;
__attribute__((visibility("default"))) StructureEntry tmol_cuda_structure_v1;
__attribute__((visibility("default"))) int tmol_cpu_rotamer_radial_v1(
    StageExecutor, const StageCtx*, double, char*, size_t);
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
inline constexpr bool structure_stage =
    std::is_same_v<Stage, LeafAtomStage>
    || std::is_same_v<Stage, HistidineStage>
    || std::is_same_v<Stage, HBondBaseIndicesStage>
    || std::is_same_v<Stage, NaRotamerTopologyStage>
    || std::is_same_v<Stage, HydrogenStage>;

template <Device D, typename Stage, typename Index = int32_t>
inline void run_structure(const StageCtx& ctx) {
  static_assert(structure_stage<Stage>);
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_structure_v1 : tmol_cuda_structure_v1;
    constexpr auto kind =
        std::is_same_v<Stage, LeafAtomStage>           ? StructureOp::Leaf
        : std::is_same_v<Stage, HistidineStage>        ? StructureOp::Histidine
        : std::is_same_v<Stage, HBondBaseIndicesStage> ? StructureOp::HBondBases
        : std::is_same_v<Stage, NaRotamerTopologyStage>
            ? (std::is_same_v<Index, int64_t> ? StructureOp::NaTopology64
                                              : StructureOp::NaTopology)
        : std::is_same_v<Index, int64_t> ? StructureOp::Hydrogen64
                                         : StructureOp::Hydrogen;
    call_stage_entry<D>(entry, kind, &ctx);
  } else if constexpr (
      std::is_same_v<Stage, HydrogenStage>
      || std::is_same_v<Stage, NaRotamerTopologyStage>) {
    Stage::template run<KernelOps, D, Index>(ctx);
  } else {
    Stage::template run<KernelOps, D>(ctx);
  }
}

template <Device D, class Index, class Real>
inline void execute_packing(const PackingInvocation& call) {
  auto& k = *call.context;
  switch (call.op) {
    case PackingOp::Dofs:
      return CopyConformerDofsKernel::run<KernelOps, D, Real, Index>(
          k, call.first);
    case PackingOp::Assign:
      return AssignConformerChiKernel::run<KernelOps, D, Real, Index>(k);
    case PackingOp::Rows:
      return CopyConformerRowsKernel::run<KernelOps, D, Real, Index>(
          k, call.first, call.second);
    case PackingOp::Correct:
      return CorrectConformerChiKernel::run<KernelOps, D, Real, Index>(k);
    case PackingOp::Inverse:
      return InverseKinematicsKernel::run<KernelOps, D, Real>(k);
  }
  throw std::invalid_argument("invalid conformer operation");
}

template <Device D, class Index = int32_t>
inline void run_packing(
    const KernelCtx& ctx, PackingOp op, int64_t first = 0, int64_t second = 0) {
  PackingInvocation call{
      &ctx, op, std::is_same_v<Index, int64_t>, first, second};
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_packing_v1 : tmol_cuda_packing_v1;
    call_stage_entry<D>(entry, &call);
  } else {
    dispatch_real(require_real(ctx.a[0]), [&](auto r) {
      execute_packing<D, Index, decltype(r)>(call);
    });
  }
}

template <Device D, typename Real, bool Derivative>
inline void run_scan(
    TensorSpan inputs,
    TensorRef result,
    TensorSpan outputs,
    const int32_t* generations,
    size_t count,
    int poses = 0,
    int atoms_per_pose = 0) {
  if constexpr (shared_stages<D>) {
    constexpr auto entry =
        D == Device::CPU ? tmol_cpu_scan_v1 : tmol_cuda_scan_v1;
    ScanInvocation scan{
        inputs,
        result,
        outputs,
        generations,
        count,
        Derivative,
        poses,
        atoms_per_pose};
    call_stage_entry<D>(entry, &scan);
  } else {
    execute_kinematic_scan<D, Real, Derivative>(
        inputs, result, outputs, generations, count, poses, atoms_per_pose);
  }
}

}  // namespace tmol::kernels
