// Unified XLA FFI bridge over framework-free tmol::kernels TensorRef runners.
#pragma once

#include <tmol/native_scores.hh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <type_traits>

#include "xla/ffi/api/ffi.h"
#include <tmol/kernels/registry.hh>
#ifndef TMOL_JAX_EXCLUDE_NONBONDED
#include <tmol/kernels/score_nonbonded.hh>
#endif
#ifndef TMOL_JAX_ONLY_NONBONDED
#include <tmol/kernels/pack_kin_io_opt.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/kernels/whole_pose_plan.hh>
#endif
#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#else
#include <condition_variable>
#include <mutex>
#endif

namespace tmol::jax {
namespace ffi = xla::ffi;
using kernels::check;
using kernels::DType;
using kernels::KernelCtx;
using kernels::KernelOps;
using kernels::StageCtx;
using kernels::TensorRef;
using kernels::TensorSpan;

inline DType ffi_to_kernel_dtype(ffi::DataType dt) {
  switch (dt) {
    case ffi::DataType::F32:
      return DType::F32;
    case ffi::DataType::F64:
      return DType::F64;
    case ffi::DataType::S32:
      return DType::I32;
    case ffi::DataType::S64:
      return DType::I64;
    case ffi::DataType::S8:
      return DType::I8;
    case ffi::DataType::U8:
      return DType::U8;
    case ffi::DataType::PRED:
      return DType::Bool;
    default:
      throw std::invalid_argument("unsupported XLA FFI dtype");
  }
}

inline TensorRef ffi_to_tensor_ref(ffi::AnyBuffer b) {
  TensorRef r{};
  r.data = b.untyped_data();
  auto dims = b.dimensions();
  check(dims.size() <= 6, "native FFI buffer rank exceeds 6");
  r.ndim = uint8_t(dims.size());
  for (uint8_t i = 0; i < r.ndim; ++i) r.shape[i] = dims[i];
  r.dtype = ffi_to_kernel_dtype(b.element_type());
  return r;
}

template <size_t Capacity = 160>
size_t bind_args(
    ffi::RemainingArgs args, std::array<TensorRef, Capacity>& dst) {
  check(args.size() <= Capacity, "native FFI argument count exceeds capacity");
  for (size_t i = 0; i < args.size(); ++i) {
    auto v = args.get<ffi::AnyBuffer>(i);
    check(bool(v), "native FFI expected buffer operand");
    dst[i] = ffi_to_tensor_ref(*v);
  }
  return args.size();
}

template <size_t Capacity = 32>
size_t bind_rets(
    ffi::RemainingRets rets, std::array<TensorRef, Capacity>& dst) {
  check(rets.size() <= Capacity, "native FFI result count exceeds capacity");
  for (size_t i = 0; i < rets.size(); ++i) {
    auto v = rets.get<ffi::AnyBuffer>(i);
    check(bool(v), "native FFI expected result buffers");
    dst[i] = ffi_to_tensor_ref(**v);
  }
  return rets.size();
}

#ifdef __CUDACC__
namespace {
using kernels::detail::check_cuda;

// Clear up to 3 separate XLA allocations in one launch (1 buffer uses memset).
__global__ __launch_bounds__(256) void zero_native_buffers(
    uint32_t* a,
    size_t na,
    uint32_t* b,
    size_t nb,
    uint32_t* c,
    size_t nc,
    size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) {
    if (i < na) a[i] = 0;
    if (i < nb) b[i] = 0;
    if (i < nc) c[i] = 0;
  }
}

struct XlaPolicy {
  static constexpr Device device = Device::CUDA;
  using Context = cudaStream_t;
  using Scope = kernels::detail::StreamScope;

  static void zero_native(
      cudaStream_t stream,
      const TensorRef& energy,
      const TensorRef* gradient,
      const TensorRef* workspace,
      bool ce,
      bool cg,
      bool cw) {
    void* bufs[] = {
        energy.data,
        gradient ? gradient->data : nullptr,
        workspace ? workspace->data : nullptr};
    size_t bytes[] = {
        ce ? energy.size_bytes() : 0,
        cg && gradient ? gradient->size_bytes() : 0,
        cw && workspace ? workspace->size_bytes() : 0};
    int present = 0;
    size_t count = 0;
    for (int i = 0; i != 3; ++i) {
      present += bytes[i] != 0;
      count = std::max(count, bytes[i] / sizeof(uint32_t));
      check(
          bytes[i] % sizeof(uint32_t) == 0,
          "native zero buffer must contain whole words");
    }
    if (present < 2) {
      for (int i = 0; i != 3; ++i)
        if (bytes[i]) check_cuda(cudaMemsetAsync(bufs[i], 0, bytes[i], stream));
    } else {
      int blocks = int(std::min(size_t(1024), (count - 1) / 256 + 1));
      zero_native_buffers<<<blocks, 256, 0, stream>>>(
          static_cast<uint32_t*>(bufs[0]),
          bytes[0] / sizeof(uint32_t),
          static_cast<uint32_t*>(bufs[1]),
          bytes[1] / sizeof(uint32_t),
          static_cast<uint32_t*>(bufs[2]),
          bytes[2] / sizeof(uint32_t),
          count);
    }
  }
  static void fill(cudaStream_t stream, const TensorRef& r, int v) {
    if (auto bytes = r.size_bytes())
      check_cuda(cudaMemsetAsync(r.data, v, bytes, stream));
  }
  static void finish() { check_cuda(cudaGetLastError()); }
  static ffi::Error kernel_error(const char* msg) {
    return ffi::Error::Internal(msg);
  }
};
}  // namespace
#else
namespace {
void xla_parallel_chunks(
    void* raw_pool,
    int count,
    int threads,
    kernels::detail::ParallelRangeBody body,
    void* body_ctx) {
  // A nested dispatch must never wait on its own pool.
  static std::mutex parallel_workgroups;
  std::unique_lock<std::mutex> dispatch(parallel_workgroups, std::try_to_lock);
  if (!dispatch.owns_lock()) {
    body(body_ctx, 0, count);
    return;
  }
  auto* pool = static_cast<ffi::ThreadPool*>(raw_pool);
  int chunks = std::min(count, threads);
  int width = count / chunks, extra = count % chunks;
  int workers = chunks - 1, scheduled = 0, finished = 0;
  std::mutex mutex;
  std::condition_variable completed;
  std::exception_ptr worker_error, error;
  try {
    int begin = 0;
    for (; scheduled < workers; ++scheduled) {
      int end = begin + width + (scheduled < extra);
      pool->Schedule([&, begin, end] {
        std::exception_ptr local_error;
        try {
          body(body_ctx, begin, end);
        } catch (...) {
          local_error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (local_error && !worker_error) worker_error = local_error;
        if (++finished == workers) completed.notify_one();
      });
      begin = end;
    }
    body(body_ctx, begin, count);
  } catch (...) {
    error = std::current_exception();
  }
  // Scheduling itself can throw. Drain only the tasks that were submitted.
  std::unique_lock<std::mutex> lock(mutex);
  workers = scheduled;
  completed.wait(lock, [&] { return finished == workers; });
  if (error) std::rethrow_exception(error);
  if (worker_error) std::rethrow_exception(worker_error);
}

struct XlaPolicy {
  static constexpr Device device = Device::CPU;
  using Context = ffi::ThreadPool;
  struct Scope {
    ffi::ThreadPool pool;
    kernels::detail::HostParallelScope hook;
    static kernels::detail::HostParallelHook bind(ffi::ThreadPool& pool) {
      int threads = int(pool.num_threads());
      if (threads <= 1) return kernels::detail::tu_host_parallel();
      return {xla_parallel_chunks, &pool, threads};
    }
    explicit Scope(ffi::ThreadPool p) : pool(p), hook(bind(pool)) {}
  };
  static void zero_native(
      ffi::ThreadPool pool,
      const TensorRef& energy,
      const TensorRef* gradient,
      const TensorRef* workspace,
      bool ce,
      bool cg,
      bool cw) {
    if (ce) fill(pool, energy, 0);
    if (gradient && cg) fill(pool, *gradient, 0);
    if (workspace && cw) fill(pool, *workspace, 0);
  }
  static void fill(ffi::ThreadPool, const TensorRef& r, int v) {
    if (auto bytes = r.size_bytes()) std::memset(r.data, v, bytes);
  }
  static void finish() {}
  static ffi::Error kernel_error(const char* msg) {
    return ffi::Error::InvalidArgument(msg);
  }
};
}  // namespace
#endif

template <typename Fn>
ffi::Error ffi_call(Fn fn, ffi::Error (*on_error)(const char*) = nullptr) {
  try {
    fn();
    return ffi::Error::Success();
  } catch (const std::exception& error) {
    return on_error ? on_error(error.what())
                    : ffi::Error::InvalidArgument(error.what());
  } catch (...) {
    return ffi::Error::Internal("unknown native exception");
  }
}

template <typename Kernel, typename... Attributes>
ffi::Error run_kernel(
    typename XlaPolicy::Context ctx,
    ffi::RemainingArgs args,
    ffi::Result<ffi::AnyBuffer> energy_ret,
    ffi::RemainingRets rets,
    Attributes... attributes) {
  return ffi_call(
      [&] {
        std::array<TensorRef, 64> in_bufs{};
        std::array<TensorRef, 8> out_bufs{};
        size_t n_in = bind_args(args, in_bufs);
        size_t n_out = bind_rets(rets, out_bufs);
        constexpr size_t extra = Kernel::has_workspace ? 1 : 0;
        check(
            n_in > 0 && n_out >= extra && n_out <= extra + 1,
            "incorrect native FFI operand or result count");
        TensorRef energy = ffi_to_tensor_ref(*energy_ret);
        const TensorRef* gradient = n_out > extra ? &out_bufs[0] : nullptr;
        const TensorRef* workspace =
            Kernel::has_workspace ? &out_bufs[n_out - 1] : nullptr;
        auto real = Kernel::real_dispatch ? kernels::require_real(in_bufs[0])
                                          : DType::F64;
        struct Prep {
          typename XlaPolicy::Context ctx;
          TensorRef energy;
          const TensorRef* gradient;
          const TensorRef* workspace;
          uint8_t mask;
          bool done = false;
          static void invoke(void* raw, size_t ws_bytes) {
            auto& self = *static_cast<Prep*>(raw);
            if (self.done) return;
            self.done = true;
            if (self.workspace)
              kernels::require_workspace(*self.workspace, ws_bytes);
            XlaPolicy::zero_native(
                self.ctx,
                self.energy,
                self.gradient,
                self.workspace,
                (self.mask & 1) != 0,
                (self.mask & 2) != 0,
                (self.mask & 4) != 0);
          }
        } prep{
            ctx,
            energy,
            gradient,
            workspace,
            Kernel::zero_mask(XlaPolicy::device, real)};
        KernelCtx kc{
            TensorSpan{in_bufs.data(), n_in},
            energy,
            gradient,
            workspace,
            &prep,
            &Prep::invoke};
        {
          typename XlaPolicy::Scope guard(ctx);
          if constexpr (Kernel::real_dispatch) {
            kernels::dispatch_real(real, [&](auto r) {
              Kernel::template run<KernelOps, XlaPolicy::device, decltype(r)>(
                  kc, attributes...);
            });
          } else {
            Kernel::template run<KernelOps, XlaPolicy::device>(
                kc, attributes...);
          }
        }
        XlaPolicy::finish();
      },
      XlaPolicy::kernel_error);
}

template <typename Stage, typename... Attributes>
ffi::Error run_stage(
    typename XlaPolicy::Context ctx,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    int64_t operation,
    int64_t extent,
    int64_t width,
    Attributes... attributes) {
  return ffi_call([&] {
    std::array<TensorRef, 64> in_bufs{};
    std::array<TensorRef, 32> out_bufs{};
    size_t n_in = bind_args(args, in_bufs);
    size_t n_out = bind_rets(rets, out_bufs);
    struct Clear {
      typename XlaPolicy::Context ctx;
      const TensorRef* out;
      size_t n_out;
      int64_t op;
      bool done = false;
      static void invoke(void* raw) {
        auto& self = *static_cast<Clear*>(raw);
        if (self.done) return;
        self.done = true;
        for (size_t i = 0; i < self.n_out; ++i) {
          const auto& r = self.out[i];
          bool cuda_f32 =
              XlaPolicy::device == Device::CUDA && r.dtype == DType::F32;
          int fill = Stage::fill(self.op, i, cuda_f32);
          if (fill >= 0 && r.size_bytes()) XlaPolicy::fill(self.ctx, r, fill);
        }
      }
    } clear{ctx, out_bufs.data(), n_out, operation};
    StageCtx sc{
        TensorSpan{in_bufs.data(), n_in},
        TensorSpan{out_bufs.data(), n_out},
        operation,
        extent,
        width,
        &clear,
        &Clear::invoke};
    {
      typename XlaPolicy::Scope guard(ctx);
      Stage::template run<KernelOps, XlaPolicy::device>(sc, attributes...);
    }
    XlaPolicy::finish();
  });
}

#ifndef TMOL_JAX_ONLY_NONBONDED
using Generations = ffi::Span<const int32_t>;

template <bool Derivative>
ffi::Error run_kinematic_scan(
    typename XlaPolicy::Context ctx,
    ffi::RemainingArgs args,
    ffi::Result<ffi::AnyBuffer> result_ret,
    ffi::RemainingRets rets,
    Generations generations) {
  return ffi_call([&] {
    std::array<TensorRef, 16> in_bufs{};
    std::array<TensorRef, 8> out_bufs{};
    size_t n_in = bind_args(args, in_bufs);
    size_t n_out = bind_rets(rets, out_bufs);
    TensorRef result = ffi_to_tensor_ref(*result_ret);
    typename XlaPolicy::Scope guard(ctx);
    kernels::dispatch_real(kernels::require_real(result), [&](auto real) {
      kernels::
          execute_kinematic_scan<XlaPolicy::device, decltype(real), Derivative>(
              TensorSpan{in_bufs.data(), n_in},
              result,
              TensorSpan{out_bufs.data(), n_out},
              generations.begin(),
              generations.size());
    });
  });
}

inline ffi::Error run_whole_pose_plan_ffi(
    typename XlaPolicy::Context ctx,
    ffi::RemainingArgs args,
    ffi::Result<ffi::AnyBuffer> energy_ret,
    ffi::RemainingRets rets,
    int64_t term_mask,
    int64_t flags,
    double shared_reach,
    bool precise) {
  return ffi_call([&] {
    std::array<TensorRef, 160> in_refs{};
    size_t n_in = bind_args(args, in_refs);
    check(n_in >= 11, "WholePosePlan operand count out of range");
    check(
        rets.size() == 1 || rets.size() == 2,
        "WholePosePlan expects [workspace] or [grad, workspace]");
    TensorRef energy_ref = ffi_to_tensor_ref(*energy_ret);
    TensorRef grad_ref{};
    const TensorRef* grad_ptr = nullptr;
    TensorRef ws_ref{};
    if (rets.size() == 2) {
      grad_ref = ffi_to_tensor_ref(**rets.get<ffi::AnyBuffer>(0));
      grad_ptr = &grad_ref;
      ws_ref = ffi_to_tensor_ref(**rets.get<ffi::AnyBuffer>(1));
    } else {
      ws_ref = ffi_to_tensor_ref(**rets.get<ffi::AnyBuffer>(0));
    }
    void* stream_ptr = nullptr;
#ifdef __CUDACC__
    stream_ptr = static_cast<void*>(ctx);
#endif
    {
      typename XlaPolicy::Scope guard(ctx);
      kernels::execute_whole_pose_plan<XlaPolicy::device>(
          stream_ptr,
          TensorSpan{in_refs.data(), n_in},
          energy_ref,
          grad_ptr,
          ws_ref,
          uint64_t(term_mask),
          uint64_t(flags),
          shared_reach,
          precise);
    }
    XlaPolicy::finish();
  });
}

#ifdef __CUDACC__
template <bool Emit>
ffi::Error run_sampling(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::Result<ffi::AnyBuffer> first,
    ffi::RemainingRets rem,
    int64_t count) {
  return ffi_call([&] {
    XlaPolicy::Scope guard(stream);
    std::array<TensorRef, 40> in_bufs{};
    std::array<TensorRef, 8> out_bufs{};
    size_t n_in = bind_args(args, in_bufs);
    out_bufs[0] = ffi_to_tensor_ref(*first);
    std::array<TensorRef, 8> rem_bufs{};
    size_t n_rem = bind_rets(rem, rem_bufs);
    check(
        1 + n_rem <= out_bufs.size(), "sampling result count exceeds capacity");
    for (size_t i = 0; i < n_rem; ++i) out_bufs[1 + i] = rem_bufs[i];
    check(n_in > 0, "missing sampling inputs");
    kernels::dispatch_real(in_bufs[0].dtype, [&](auto real) {
      kernels::
          execute_sampling<kernels::SamplingKernelOps, decltype(real), Emit>(
              stream,
              TensorSpan{in_bufs.data(), n_in},
              TensorSpan{out_bufs.data(), 1 + n_rem},
              count);
    });
    XlaPolicy::finish();
  });
}
#endif
#endif

}  // namespace tmol::jax

#ifdef __CUDACC__
#define TMOL_JAX_CONTEXT xla::ffi::PlatformStream<cudaStream_t>
#define TMOL_JAX_TRAITS {xla::ffi::Traits::kCmdBufferCompatible}
#else
#define TMOL_JAX_CONTEXT xla::ffi::ThreadPool
#define TMOL_JAX_TRAITS \
  {                     \
  }
#endif

#define TMOL_JAX_ENERGY(NAME, FN, ATTRS) \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(         \
      NAME,                              \
      FN,                                \
      xla::ffi::Ffi::Bind()              \
          .Ctx<TMOL_JAX_CONTEXT>()       \
          .RemainingArgs()               \
          .Ret<xla::ffi::AnyBuffer>()    \
          .RemainingRets() ATTRS,        \
      TMOL_JAX_TRAITS)
#define TMOL_JAX_STAGE(NAME, FN, ATTRS)  \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(         \
      NAME,                              \
      FN,                                \
      xla::ffi::Ffi::Bind()              \
          .Ctx<TMOL_JAX_CONTEXT>()       \
          .RemainingArgs()               \
          .RemainingRets()               \
          .Attr<int64_t>("operation")    \
          .Attr<int64_t>("extent")       \
          .Attr<int64_t>("width") ATTRS, \
      TMOL_JAX_TRAITS)
#define TMOL_JAX_KERNEL(NAME, ...) \
  TMOL_JAX_ENERGY(NAME, (tmol::jax::run_kernel<tmol::kernels::__VA_ARGS__>), )
#define TMOL_JAX_REACH_KERNEL(NAME, ...)                           \
  TMOL_JAX_ENERGY(                                                 \
      NAME,                                                        \
      (tmol::jax::run_kernel<tmol::kernels::__VA_ARGS__, double>), \
      .Attr<double>("reach"))
#define TMOL_JAX_SIMPLE_STAGE(NAME, ...) \
  TMOL_JAX_STAGE(NAME, (tmol::jax::run_stage<tmol::kernels::__VA_ARGS__>), )
#define TMOL_JAX_REACH_STAGE(NAME, ...)                           \
  TMOL_JAX_STAGE(                                                 \
      NAME,                                                       \
      (tmol::jax::run_stage<tmol::kernels::__VA_ARGS__, double>), \
      .Attr<double>("reach"))

#pragma GCC visibility push(default)
#ifndef TMOL_JAX_EXCLUDE_NONBONDED
// Typed poses and charged rotamers support wide gradient accumulation.
// The fused traversal supports both and also has an unweighted pose entry.
#define TMOL_JAX_PAIR_POSE(name, ...)                            \
  TMOL_JAX_REACH_KERNEL(                                         \
      tmol_##name, NonbondedKernel<tmol::kernels::__VA_ARGS__>); \
  TMOL_JAX_REACH_KERNEL(                                         \
      tmol_##name##_precise,                                     \
      NonbondedKernel<tmol::kernels::__VA_ARGS__, true>);
#define TMOL_JAX_PAIR_ROTAMER(name, ...)                                       \
  TMOL_JAX_REACH_STAGE(                                                        \
      tmol_rotamer_##name, RotamerNonbondedStage<tmol::kernels::__VA_ARGS__>); \
  TMOL_JAX_REACH_STAGE(                                                        \
      tmol_rotamer_##name##_precise,                                           \
      RotamerNonbondedStage<tmol::kernels::__VA_ARGS__, true>);
#define TMOL_JAX_TYPED_PAIR(name, type, id, layout)      \
  TMOL_JAX_PAIR_POSE(name, AtomPairKernel<type, layout>) \
  TMOL_JAX_REACH_STAGE(                                  \
      tmol_rotamer_##name,                               \
      RotamerNonbondedStage<tmol::kernels::AtomPairKernel<type, layout>>);
#define TMOL_JAX_CHARGED_PAIR(name, type, id, layout)                \
  TMOL_JAX_REACH_KERNEL(                                             \
      tmol_##name,                                                   \
      NonbondedKernel<tmol::kernels::AtomPairKernel<type, layout>>); \
  TMOL_JAX_PAIR_ROTAMER(name, AtomPairKernel<type, layout>)
TMOL_ATOM_PAIR_SCORES(TMOL_JAX_TYPED_PAIR)
TMOL_CHARGE_PAIR_SCORES(TMOL_JAX_CHARGED_PAIR)
TMOL_JAX_PAIR_POSE(nonbonded, FusedPairKernel<false>)
TMOL_JAX_PAIR_POSE(nonbonded_weighted, FusedPairKernel<true>)
TMOL_JAX_PAIR_ROTAMER(nonbonded_weighted, FusedPairKernel<true>)
#undef TMOL_JAX_TYPED_PAIR
#undef TMOL_JAX_CHARGED_PAIR
#undef TMOL_JAX_PAIR_POSE
#undef TMOL_JAX_PAIR_ROTAMER

#define TMOL_JAX_WATER_PAIR(name, type)                                       \
  TMOL_JAX_REACH_KERNEL(tmol_##name, LKBallKernel<type>);                     \
  TMOL_JAX_REACH_KERNEL(                                                      \
      tmol_##name##_precise, LKBallKernel<type, false, false, true>);         \
  TMOL_JAX_REACH_KERNEL(tmol_##name##_weighted, LKBallKernel<type, true>);    \
  TMOL_JAX_REACH_KERNEL(                                                      \
      tmol_##name##_weighted_precise, LKBallKernel<type, true, false, true>); \
  TMOL_JAX_REACH_STAGE(tmol_rotamer_##name, RotamerLKBallStage<type>);
TMOL_WATER_PAIR_SCORES(TMOL_JAX_WATER_PAIR)
#undef TMOL_JAX_WATER_PAIR
#define TMOL_JAX_HBOND(name, type, id)                               \
  TMOL_JAX_KERNEL(tmol_##name, HBondKernel<type>);                   \
  TMOL_JAX_KERNEL(                                                   \
      tmol_##name##_precise, HBondKernel<type, false, false, true>); \
  TMOL_JAX_REACH_STAGE(tmol_rotamer_##name, RotamerHBondStage<type>);
TMOL_HBOND_SCORES(TMOL_JAX_HBOND)
#undef TMOL_JAX_HBOND
TMOL_JAX_SIMPLE_STAGE(tmol_hbond_base_indices, HBondBaseIndicesStage);
#endif

#ifndef TMOL_JAX_ONLY_NONBONDED
extern "C" {
int tmol_jax_native_abi_version() { return 12; }
uint64_t tmol_whole_pose_plan_workspace_bytes(
    uint64_t term_mask,
    int64_t poses,
    int64_t blocks,
    int64_t atoms,
    int64_t dun_dihedrals,
    int bits,
    int deriv,
    int precise) {
  try {
    return tmol::kernels::whole_pose_plan_workspace_bytes(
        term_mask,
        poses,
        blocks,
        atoms,
        dun_dihedrals,
        bits,
        deriv != 0,
        precise != 0);
  } catch (...) {
    return UINT64_MAX;
  }
}
uint64_t tmol_kinematic_scan_workspace_bytes(
    int64_t count,
    const int32_t* generations,
    int64_t generation_count,
    int bits,
    int derivative) {
  try {
    return tmol::kernels::kinematic_workspace_bytes<
        tmol::jax::XlaPolicy::device>(
        count, generations, generation_count, bits, derivative);
  } catch (...) {
    return UINT64_MAX;
  }
}
}  // extern "C"

TMOL_JAX_ENERGY(
    tmol_forward_kinematics,
    tmol::jax::run_kinematic_scan<false>,
    .Attr<tmol::jax::Generations>("generations"));
TMOL_JAX_ENERGY(
    tmol_kinematic_vjp,
    tmol::jax::run_kinematic_scan<true>,
    .Attr<tmol::jax::Generations>("generations"));

#define TMOL_JAX_BONDED(name, type, id)                                 \
  TMOL_JAX_KERNEL(tmol_##name, BondedKernelT<tmol::kernels::type>);     \
  TMOL_JAX_KERNEL(                                                      \
      tmol_##name##_precise, PreciseBondedKernel<tmol::kernels::type>); \
  TMOL_JAX_REACH_STAGE(                                                 \
      tmol_rotamer_##name, RotamerBondedStage<tmol::kernels::type>);
TMOL_BONDED_SCORES(TMOL_JAX_BONDED)
#undef TMOL_JAX_BONDED

#define TMOL_JAX_CONNECTION(name, type, id, pose)                      \
  TMOL_JAX_KERNEL(tmol_##pose, ConnectionKernel<tmol::kernels::type>); \
  TMOL_JAX_SIMPLE_STAGE(                                               \
      tmol_##name##_rotamer_topology,                                  \
      ConnectionTopologyStage<tmol::kernels::type>);                   \
  TMOL_JAX_REACH_STAGE(                                                \
      tmol_rotamer_##name, RotamerConnectionStage<tmol::kernels::type>);
TMOL_CONNECTION_SCORES(TMOL_JAX_CONNECTION)
#undef TMOL_JAX_CONNECTION

#define TMOL_JAX_TORSION(name, type, id, family, rotamer, stage) \
  TMOL_JAX_KERNEL(tmol_##name, type##Kernel);                    \
  TMOL_JAX_KERNEL(tmol_##name##_precise, type##PreciseKernel);   \
  TMOL_JAX_##stage##_STAGE(                                      \
      tmol_rotamer_##rotamer, Rotamer##type##StageT<false>);     \
  TMOL_JAX_##stage##_STAGE(                                      \
      tmol_rotamer_##rotamer##_precise, Rotamer##type##StageT<true>);
TMOL_TORSION_SCORES(TMOL_JAX_TORSION)
#undef TMOL_JAX_TORSION
TMOL_JAX_ENERGY(
    tmol_na_torsion,
    (tmol::jax::run_kernel<tmol::kernels::NaTorsionKernel, double, double>),
    .Attr<double>("pucker_temperature").Attr<double>("bin_blend_sdev"));
TMOL_JAX_KERNEL(tmol_constraint_torsion, ConstraintTorsionKernel);
TMOL_JAX_KERNEL(tmol_inverse_kinematics, InverseKinematicsKernel);
TMOL_JAX_ENERGY(
    tmol_whole_pose_plan,
    tmol::jax::run_whole_pose_plan_ffi,
    .Attr<int64_t>("term_mask")
        .Attr<int64_t>("flags")
        .Attr<double>("shared_reach")
        .Attr<bool>("precise"));
TMOL_JAX_ENERGY(
    tmol_copy_conformer_dofs,
    (tmol::jax::run_kernel<tmol::kernels::CopyConformerDofsKernel, int64_t>),
    .Attr<int64_t>("sampler"));
TMOL_JAX_KERNEL(tmol_assign_conformer_chi, AssignConformerChiKernel);
TMOL_JAX_ENERGY(
    tmol_copy_conformer_rows,
    (tmol::jax::
         run_kernel<tmol::kernels::CopyConformerRowsKernel, int64_t, int64_t>),
    .Attr<int64_t>("n_rows").Attr<int64_t>("root_shift"));
TMOL_JAX_KERNEL(tmol_correct_conformer_chi, CorrectConformerChiKernel);
TMOL_JAX_STAGE(
    tmol_rotamer_na_torsion,
    (tmol::jax::
         run_stage<tmol::kernels::RotamerNaTorsionStage, double, double>),
    .Attr<double>("pucker_temperature").Attr<double>("bin_blend_sdev"));
TMOL_JAX_SIMPLE_STAGE(tmol_na_rotamer_topology, NaRotamerTopologyStage);
TMOL_JAX_SIMPLE_STAGE(tmol_leaf_atoms, LeafAtomStage);
TMOL_JAX_SIMPLE_STAGE(tmol_histidine, HistidineStage);
TMOL_JAX_SIMPLE_STAGE(tmol_hydrogen_completion, HydrogenStage);
TMOL_JAX_REACH_STAGE(tmol_pose_block_neighbors, PoseBlockNeighborsStage);
#endif
#pragma GCC visibility pop

#undef TMOL_JAX_REACH_STAGE
#undef TMOL_JAX_SIMPLE_STAGE
#undef TMOL_JAX_REACH_KERNEL
#undef TMOL_JAX_KERNEL
#undef TMOL_JAX_STAGE
#undef TMOL_JAX_ENERGY
#undef TMOL_JAX_TRAITS
#undef TMOL_JAX_CONTEXT
