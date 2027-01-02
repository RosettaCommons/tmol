#pragma once
// Unified XLA FFI bridge over framework-free tmol::kernels TensorRef runners.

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
#include <tmol/kernels/grid_adapter.hh>
#include <tmol/kernels/hbond_topology.hh>
#include <tmol/kernels/stage_adapter.hh>
#include <tmol/kernels/plan_adapter.hh>
#include <tmol/kernels/score_bonded.hh>
#endif
#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#else
#include <condition_variable>
#include <mutex>
#endif

namespace tmol::jax {
namespace ffi = xla::ffi;
using namespace tmol::kernels;

// Indexed by the eager DLPack ABI code. Keep both directions in sync.
struct FfiDtype {
  DType kernel;
  ffi::DataType xla;
};
inline constexpr FfiDtype ffi_dtypes[] = {
    {DType::F32, ffi::DataType::F32},
    {DType::F64, ffi::DataType::F64},
    {DType::I32, ffi::DataType::S32},
    {DType::I64, ffi::DataType::S64},
    {DType::I8, ffi::DataType::S8},
    {DType::U8, ffi::DataType::U8},
    {DType::Bool, ffi::DataType::PRED}};

inline DType ffi_to_kernel_dtype(ffi::DataType dt) {
  for (auto t : ffi_dtypes)
    if (t.xla == dt) return t.kernel;
  throw std::invalid_argument("unsupported XLA FFI dtype");
}

inline TensorRef ffi_to_tensor_ref(ffi::AnyBuffer b) {
  auto dims = b.dimensions();
  check(dims.size() <= 6, "native FFI buffer rank exceeds 6");
  auto dt = ffi_to_kernel_dtype(b.element_type());
  TensorRef r{b.untyped_data(), {}, uint8_t(dims.size()), dt};
  for (uint8_t i = 0; i < r.ndim; ++i) r.shape[i] = dims[i];
  return r;
}

// Own the references for the duration of one FFI invocation.
template <size_t Capacity>
struct BoundBuffers {
  std::array<TensorRef, Capacity> dst{};
  size_t count;
  template <class Buffers>
  explicit BoundBuffers(Buffers bufs, const TensorRef* first = nullptr)
      : count(bufs.size() + size_t(first != nullptr)) {
    constexpr bool in = std::is_same_v<Buffers, ffi::RemainingArgs>;
    check(
        count <= Capacity,
        in ? "native FFI argument count exceeds capacity"
           : "native FFI result count exceeds capacity");
    size_t pos = 0;
    if (first) dst[pos++] = *first;
    for (size_t i = 0; i < bufs.size(); ++i) {
      auto v = bufs.template get<ffi::AnyBuffer>(i);
      check(
          bool(v),
          in ? "native FFI expected buffer operand"
             : "native FFI expected result buffers");
      if constexpr (in)
        dst[pos++] = ffi_to_tensor_ref(*v);
      else
        dst[pos++] = ffi_to_tensor_ref(**v);
    }
  }
  operator TensorSpan() const { return {dst.data(), count}; }
  const TensorRef& operator[](size_t i) const { return dst[i]; }
  size_t size() const { return count; }
};

namespace {
#ifdef __CUDACC__
using detail::check_cuda;
struct ZeroBufs {
  uint32_t* p[3]{};
  size_t n[3]{};
};
// Clear up to 3 separate XLA allocations in one launch (1 buffer uses memset).
__global__ __launch_bounds__(256) void zero_native_buffers(
    ZeroBufs b, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) {
    if (i < b.n[0]) b.p[0][i] = 0;
    if (i < b.n[1]) b.p[1][i] = 0;
    if (i < b.n[2]) b.p[2][i] = 0;
  }
}
#else
void xla_parallel_chunks(
    void* raw,
    int count,
    int threads,
    detail::ParallelRangeBody body,
    void* c) {
  // A nested dispatch must never wait on its own pool.
  static std::mutex parallel_workgroups;
  std::unique_lock<std::mutex> dispatch(parallel_workgroups, std::try_to_lock);
  if (!dispatch.owns_lock()) {
    body(c, 0, count);
    return;
  }
  auto* pool = static_cast<ffi::ThreadPool*>(raw);
  int chunks = std::min(count, threads), width = count / chunks,
      extra = count % chunks;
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
          body(c, begin, end);
        } catch (...) {
          local_error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (local_error && !worker_error) worker_error = local_error;
        if (++finished == workers) completed.notify_one();
      });
      begin = end;
    }
    body(c, begin, count);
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
#endif

struct XlaPolicy {
#ifdef __CUDACC__
  static constexpr Device device = Device::CUDA;
  using Context = cudaStream_t;
  using Scope = detail::StreamScope;
  static void zero_native(
      Context s, const TensorRef* const (&refs)[3], uint8_t mask) {
    ZeroBufs zb{};
    int present = 0;
    size_t n = 0;
    for (int i = 0; i != 3; ++i) {
      if (!refs[i] || !(mask & (1u << i))) continue;
      size_t b = refs[i]->size_bytes();
      check(b % 4 == 0, "native zero buffer must contain whole words");
      zb.p[i] = static_cast<uint32_t*>(refs[i]->data);
      zb.n[i] = b / 4;
      present += b != 0;
      n = std::max(n, zb.n[i]);
    }
    if (present < 2) {
      for (int i = 0; i != 3; ++i)
        if (zb.n[i]) check_cuda(cudaMemsetAsync(zb.p[i], 0, zb.n[i] * 4, s));
    } else {
      int blocks = int(std::min(size_t(1024), (n - 1) / 256 + 1));
      zero_native_buffers<<<blocks, 256, 0, s>>>(zb, n);
    }
  }
  static void fill(Context s, const TensorRef& r, int v) {
    if (auto b = r.size_bytes()) check_cuda(cudaMemsetAsync(r.data, v, b, s));
  }
  static void finish() { check_cuda(cudaGetLastError()); }
  static ffi::Error kernel_error(const char* m) {
    return ffi::Error::Internal(m);
  }
#else
  static constexpr Device device = Device::CPU;
  using Context = ffi::ThreadPool;
  struct Scope {
    using Hook = detail::HostParallelHook;
    ffi::ThreadPool pool;
    detail::HostParallelScope hook;
    static Hook bind(ffi::ThreadPool& p) {
      int t = int(p.num_threads());
      return t <= 1 ? detail::tu_host_parallel()
                    : Hook{xla_parallel_chunks, &p, t};
    }
    explicit Scope(ffi::ThreadPool p) : pool(p), hook(bind(pool)) {}
  };
  static void zero_native(
      Context pool, const TensorRef* const (&refs)[3], uint8_t mask) {
    for (int i = 0; i < 3; ++i)
      if (refs[i] && (mask & (1u << i))) fill(pool, *refs[i], 0);
  }
  static void fill(Context, const TensorRef& r, int v) {
    if (auto b = r.size_bytes()) std::memset(r.data, v, b);
  }
  static void finish() {}
  static ffi::Error kernel_error(const char* m) {
    return ffi::Error::InvalidArgument(m);
  }
#endif
};
}  // namespace

using Ctx = XlaPolicy::Context;
using Args = ffi::RemainingArgs;
using Rets = ffi::RemainingRets;
using RetBuf = ffi::Result<ffi::AnyBuffer>;
using I64 = int64_t;
using U64 = uint64_t;
inline constexpr Device kDev = XlaPolicy::device;

template <class Fn>
ffi::Error ffi_call(Fn fn, ffi::Error (*on_err)(const char*) = nullptr) {
  try {
    fn();
    return ffi::Error::Success();
  } catch (const std::exception& e) {
    return on_err ? on_err(e.what()) : ffi::Error::InvalidArgument(e.what());
  } catch (...) {
    return ffi::Error::Internal("unknown native exception");
  }
}

template <class Fn>
void with_scope(Ctx ctx, Fn fn) {
  {
    XlaPolicy::Scope guard(ctx);
    fn();
  }
  XlaPolicy::finish();
}

// Native runners may request initialization more than once per FFI call.
template <class Fn>
struct InitializeOnce {
  Fn fn;
  bool done = false;
  template <class... A>
  static void invoke(void* raw, A... a) {
    auto& s = *static_cast<InitializeOnce*>(raw);
    if (!s.done) {
      s.done = true;
      s.fn(a...);
    }
  }
};

template <class Kernel, class... Attrs>
ffi::Error run_kernel(Ctx ctx, Args args, RetBuf e_ret, Rets rets, Attrs... a) {
  return ffi_call(
      [&] {
        BoundBuffers<64> in(args);
        BoundBuffers<8> out(rets);
        constexpr size_t extra = Kernel::has_workspace ? 1 : 0;
        check(
            in.size() > 0 && (out.size() == extra || out.size() == extra + 1),
            "incorrect native FFI operand or result count");
        TensorRef energy = ffi_to_tensor_ref(*e_ret);
        const TensorRef* grad = out.size() > extra ? &out[0] : nullptr;
        const TensorRef* ws =
            Kernel::has_workspace ? &out[out.size() - 1] : nullptr;
        auto real = Kernel::real_dispatch ? require_real(in[0]) : DType::F64;
        auto prep = [&](size_t bytes) {
          if (ws) require_workspace(*ws, bytes);
          const TensorRef* refs[] = {&energy, grad, ws};
          XlaPolicy::zero_native(ctx, refs, Kernel::zero_mask(kDev, real));
        };
        InitializeOnce<decltype(prep)> init{prep};
        KernelCtx kc{in, energy, grad, ws, &init, decltype(init)::invoke};
        with_scope(ctx, [&] {
#ifndef TMOL_JAX_ONLY_NONBONDED
          if constexpr (
              std::is_base_of_v<ConformerKernelBase, Kernel>
              || std::is_same_v<Kernel, InverseKinematicsKernel>) {
            constexpr auto op =
                std::is_same_v<Kernel, CopyConformerDofsKernel>
                    ? PackingOp::Dofs
                : std::is_same_v<Kernel, AssignConformerChiKernel>
                    ? PackingOp::Assign
                : std::is_same_v<Kernel, CopyConformerRowsKernel>
                    ? PackingOp::Rows
                : std::is_same_v<Kernel, CorrectConformerChiKernel>
                    ? PackingOp::Correct
                    : PackingOp::Inverse;
            run_packing<kDev>(kc, op, a...);
          } else
#endif
              if constexpr (Kernel::real_dispatch) {
            dispatch_real(real, [&](auto r) {
              Kernel::template run<KernelOps, kDev, decltype(r)>(kc, a...);
            });
          } else {
            Kernel::template run<KernelOps, kDev>(kc, a...);
          }
        });
      },
      XlaPolicy::kernel_error);
}

template <class Stage, class... Attrs>
ffi::Error run_stage(
    Ctx c, Args args, Rets rets, I64 op, I64 ext, I64 wid, Attrs... a) {
  return ffi_call([&] {
    BoundBuffers<64> in(args);
    BoundBuffers<32> out(rets);
    auto clear = [&] {
      for (size_t i = 0; i < out.size(); ++i) {
        const auto& r = out[i];
        int f =
            Stage::fill(op, i, kDev == Device::CUDA && r.dtype == DType::F32);
        if (f >= 0 && r.size_bytes()) XlaPolicy::fill(c, r, f);
      }
    };
    InitializeOnce<decltype(clear)> init{clear};
    StageCtx sc{in, out, op, ext, wid, &init, decltype(init)::invoke};
    with_scope(c, [&] {
#ifndef TMOL_JAX_ONLY_NONBONDED
      if constexpr (structure_stage<Stage>) {
        run_structure<kDev, Stage>(sc);
#ifndef TMOL_JAX_EXCLUDE_NONBONDED
      } else if constexpr (
          shared_stages<kDev> && std::is_same_v<Stage, RotamerRadialStage>) {
        static_assert(kDev == Device::CPU);
        call_stage_entry<kDev>(tmol_cpu_rotamer_radial_v1, &sc, a...);
#endif
      } else
#endif
        Stage::template run<KernelOps, kDev>(sc, a...);
    });
  });
}

#ifndef TMOL_JAX_ONLY_NONBONDED
using Generations = ffi::Span<const int32_t>;

template <bool Deriv>
ffi::Error run_kinematic_scan(
    Ctx ctx, Args args, RetBuf ret, Rets rets, Generations gens) {
  return ffi_call([&] {
    BoundBuffers<16> in(args);
    BoundBuffers<8> out(rets);
    TensorRef res = ffi_to_tensor_ref(*ret);
    XlaPolicy::Scope guard(ctx);
    dispatch_real(require_real(res), [&](auto r) {
      run_scan<kDev, decltype(r), Deriv>(
          in, res, out, gens.begin(), gens.size());
    });
  });
}

inline ffi::Error run_whole_pose_plan_ffi(
    Ctx c, Args args, RetBuf e_ret, Rets rets, I64 m, I64 f, double d, bool p) {
  return ffi_call([&] {
    BoundBuffers<224> in(args);
    check(in.size() >= 11, "WholePosePlan operand count out of range");
    check(
        rets.size() == 1 || rets.size() == 2,
        "WholePosePlan expects [workspace] or [grad, workspace]");
    TensorRef en = ffi_to_tensor_ref(*e_ret);
    BoundBuffers<2> out(rets);
    void* sp = nullptr;
#ifdef __CUDACC__
    sp = static_cast<void*>(c);
#endif
    with_scope(c, [&] {
      const TensorRef* g = out.size() == 2 ? &out[0] : nullptr;
      auto& ws = out[out.size() - 1];
      U64 um = U64(m), uf = U64(f);
#ifdef TMOL_SHARED_PLAN
      run_shared_plan<kDev>(sp, in, en, g, ws, um, uf, d, p);
#else
      execute_whole_pose_plan<kDev>(sp, in, en, g, ws, um, uf, d, p);
#endif
    });
  });
}

#ifdef __CUDACC__
template <bool Emit>
ffi::Error run_sampling(
    cudaStream_t s, Args args, RetBuf first, Rets rem, I64 count) {
  return ffi_call([&] {
    BoundBuffers<40> in(args);
    auto head = ffi_to_tensor_ref(*first);
    check(rem.size() < 8, "sampling result count exceeds capacity");
    BoundBuffers<8> out(rem, &head);
    check(in.size() > 0, "missing sampling inputs");
    with_scope(s, [&] {
      dispatch_real(in[0].dtype, [&](auto r) {
        execute_sampling<SamplingKernelOps, decltype(r), Emit>(
            s, in, out, count);
      });
    });
  });
}
#endif
#endif

}  // namespace tmol::jax

#ifdef __CUDACC__
#define TMOL_JH(N, FN, BIND)                             \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(                         \
      N,                                                 \
      FN,                                                \
      xla::ffi::Ffi::Bind()                              \
          .Ctx<xla::ffi::PlatformStream<cudaStream_t>>() \
          .RemainingArgs() BIND,                         \
      {xla::ffi::Traits::kCmdBufferCompatible})
#else
#define TMOL_JH(N, FN, BIND)     \
  XLA_FFI_DEFINE_HANDLER_SYMBOL( \
      N,                         \
      FN,                        \
      xla::ffi::Ffi::Bind().Ctx<xla::ffi::ThreadPool>().RemainingArgs() BIND)
#endif
#define TMOL_JA(T, K) .Attr<T>(K)
#define TMOL_JE(N, FN, ATTRS) \
  TMOL_JH(N, FN, .Ret<xla::ffi::AnyBuffer>().RemainingRets() ATTRS)
#define TMOL_JS(N, FN, ATTRS)                        \
  TMOL_JH(                                           \
      N,                                             \
      FN,                                            \
      .RemainingRets() TMOL_JA(int64_t, "operation") \
          TMOL_JA(int64_t, "extent") TMOL_JA(int64_t, "width") ATTRS)
#define TMOL_JK(N, ...) \
  TMOL_JE(N, (tmol::jax::run_kernel<tmol::kernels::__VA_ARGS__>), )
#define TMOL_JKR(N, ...)                                           \
  TMOL_JE(                                                         \
      N,                                                           \
      (tmol::jax::run_kernel<tmol::kernels::__VA_ARGS__, double>), \
      TMOL_JA(double, "reach"))
#define TMOL_JST(N, ...) \
  TMOL_JS(N, (tmol::jax::run_stage<tmol::kernels::__VA_ARGS__>), )
#define TMOL_JSTR(N, ...)                                         \
  TMOL_JS(                                                        \
      N,                                                          \
      (tmol::jax::run_stage<tmol::kernels::__VA_ARGS__, double>), \
      TMOL_JA(double, "reach"))

#pragma GCC visibility push(default)
#ifndef TMOL_JAX_EXCLUDE_NONBONDED
// Typed poses and charged rotamers support wide gradient accumulation.
// The fused traversal supports both and also has an unweighted pose entry.
#define TMOL_JPP(n, ...)                                           \
  TMOL_JKR(tmol_##n, NonbondedKernel<tmol::kernels::__VA_ARGS__>); \
  TMOL_JKR(                                                        \
      tmol_##n##_precise, NonbondedKernel<tmol::kernels::__VA_ARGS__, true>);
#define TMOL_JPR(n, ...)                                                    \
  TMOL_JSTR(                                                                \
      tmol_rotamer_##n, RotamerNonbondedStage<tmol::kernels::__VA_ARGS__>); \
  TMOL_JSTR(                                                                \
      tmol_rotamer_##n##_precise,                                           \
      RotamerNonbondedStage<tmol::kernels::__VA_ARGS__, true>);
#define TMOL_JTP(n, t, id, ly)       \
  TMOL_JPP(n, AtomPairKernel<t, ly>) \
  TMOL_JSTR(                         \
      tmol_rotamer_##n,              \
      RotamerNonbondedStage<tmol::kernels::AtomPairKernel<t, ly>>);
#define TMOL_JCP(n, t, id, ly)                                               \
  TMOL_JKR(tmol_##n, NonbondedKernel<tmol::kernels::AtomPairKernel<t, ly>>); \
  TMOL_JPR(n, AtomPairKernel<t, ly>)
TMOL_ATOM_PAIR_SCORES(TMOL_JTP)
TMOL_CHARGE_PAIR_SCORES(TMOL_JCP)
TMOL_JPP(nonbonded, FusedPairKernel<false>)
TMOL_JPP(nonbonded_weighted, FusedPairKernel<true>)
TMOL_JPR(nonbonded_weighted, FusedPairKernel<true>)
#undef TMOL_JTP
#undef TMOL_JCP
#undef TMOL_JPP
#undef TMOL_JPR
#define TMOL_JWP(n, t)                                                       \
  TMOL_JKR(tmol_##n, LKBallKernel<t>);                                       \
  TMOL_JKR(tmol_##n##_precise, LKBallKernel<t, false, false, true>);         \
  TMOL_JKR(tmol_##n##_weighted, LKBallKernel<t, true>);                      \
  TMOL_JKR(tmol_##n##_weighted_precise, LKBallKernel<t, true, false, true>); \
  TMOL_JSTR(tmol_rotamer_##n, RotamerLKBallStage<t>);
TMOL_WATER_PAIR_SCORES(TMOL_JWP)
#undef TMOL_JWP
#define TMOL_JHB(n, t, id)                                         \
  TMOL_JK(tmol_##n, HBondKernel<t>);                               \
  TMOL_JK(tmol_##n##_precise, HBondKernel<t, false, false, true>); \
  TMOL_JSTR(tmol_rotamer_##n, RotamerHBondStage<t>);
TMOL_HBOND_SCORES(TMOL_JHB)
#undef TMOL_JHB
#endif

#ifndef TMOL_JAX_ONLY_NONBONDED
extern "C" {
int tmol_jax_native_abi_version() { return 17; }
uint64_t tmol_whole_pose_plan_workspace_bytes(
    uint64_t m,
    int64_t p,
    int64_t b,
    int64_t a,
    int64_t d,
    int bits,
    int dv,
    int pr) {
  try {
    return tmol::kernels::plan_workspace(m, p, b, a, d, bits, dv != 0, pr != 0);
  } catch (...) {
    return UINT64_MAX;
  }
}
uint64_t tmol_kinematic_scan_workspace_bytes(
    int64_t n, const int32_t* g, int64_t ng, int bits, int dv) {
  try {
    return tmol::kernels::kinematic_workspace_bytes<tmol::jax::kDev>(
        n, g, ng, bits, dv);
  } catch (...) {
    return UINT64_MAX;
  }
}
}  // extern "C"

#ifdef __CUDACC__
TMOL_JE(
    tmol_sampling_plan,
    tmol::jax::run_sampling<false>,
    TMOL_JA(int64_t, "count"));
TMOL_JE(
    tmol_sampling_emit,
    tmol::jax::run_sampling<true>,
    TMOL_JA(int64_t, "count"));
#endif
#define TMOL_JG TMOL_JA(tmol::jax::Generations, "generations")
TMOL_JE(tmol_forward_kinematics, tmol::jax::run_kinematic_scan<false>, TMOL_JG);
TMOL_JE(tmol_kinematic_vjp, tmol::jax::run_kinematic_scan<true>, TMOL_JG);
#undef TMOL_JG

#define TMOL_JBD(n, t, id)                                            \
  TMOL_JK(tmol_##n, BondedKernelT<tmol::kernels::t>);                 \
  TMOL_JK(tmol_##n##_precise, PreciseBondedKernel<tmol::kernels::t>); \
  TMOL_JSTR(tmol_rotamer_##n, RotamerBondedStage<tmol::kernels::t>);
TMOL_BONDED_SCORES(TMOL_JBD)
#undef TMOL_JBD
#define TMOL_JCN(n, t, id, pose)                                               \
  TMOL_JK(tmol_##pose, ConnectionKernel<tmol::kernels::t>);                    \
  TMOL_JST(                                                                    \
      tmol_##n##_rotamer_topology, ConnectionTopologyStage<tmol::kernels::t>); \
  TMOL_JSTR(tmol_rotamer_##n, RotamerConnectionStage<tmol::kernels::t>);
TMOL_CONNECTION_SCORES(TMOL_JCN)
#undef TMOL_JCN
#define TMOL_JTR_SIMPLE(N, ...) TMOL_JST(N, __VA_ARGS__)
#define TMOL_JTR_REACH(N, ...) TMOL_JSTR(N, __VA_ARGS__)
#define TMOL_JTOR(n, t, id, fam, rot, stg)                       \
  TMOL_JK(tmol_##n, t##Kernel);                                  \
  TMOL_JK(tmol_##n##_precise, t##PreciseKernel);                 \
  TMOL_JTR_##stg(tmol_rotamer_##rot, Rotamer##t##StageT<false>); \
  TMOL_JTR_##stg(tmol_rotamer_##rot##_precise, Rotamer##t##StageT<true>);
TMOL_TORSION_SCORES(TMOL_JTOR)
#undef TMOL_JTOR
#undef TMOL_JTR_SIMPLE
#undef TMOL_JTR_REACH

#define TMOL_JNA \
  TMOL_JA(double, "pucker_temperature") TMOL_JA(double, "bin_blend_sdev")
#define TMOL_JWP_A              \
  TMOL_JA(int64_t, "term_mask") \
  TMOL_JA(int64_t, "flags")     \
  TMOL_JA(double, "shared_reach") TMOL_JA(bool, "precise")
TMOL_JE(
    tmol_na_torsion,
    (tmol::jax::run_kernel<tmol::kernels::NaTorsionKernel, double, double>),
    TMOL_JNA);
TMOL_JK(tmol_constraint_torsion, ConstraintTorsionKernel);
TMOL_JK(tmol_inverse_kinematics, InverseKinematicsKernel);
TMOL_JE(tmol_whole_pose_plan, tmol::jax::run_whole_pose_plan_ffi, TMOL_JWP_A);
TMOL_JE(
    tmol_copy_conformer_dofs,
    (tmol::jax::run_kernel<tmol::kernels::CopyConformerDofsKernel, int64_t>),
    TMOL_JA(int64_t, "sampler"));
TMOL_JK(tmol_assign_conformer_chi, AssignConformerChiKernel);
TMOL_JE(
    tmol_copy_conformer_rows,
    (tmol::jax::
         run_kernel<tmol::kernels::CopyConformerRowsKernel, int64_t, int64_t>),
    TMOL_JA(int64_t, "n_rows") TMOL_JA(int64_t, "root_shift"));
TMOL_JK(tmol_correct_conformer_chi, CorrectConformerChiKernel);
TMOL_JS(
    tmol_rotamer_na_torsion,
    (tmol::jax::
         run_stage<tmol::kernels::RotamerNaTorsionStage, double, double>),
    TMOL_JNA);
TMOL_JST(tmol_na_rotamer_topology, NaRotamerTopologyStage);
TMOL_JST(tmol_leaf_atoms, LeafAtomStage);
TMOL_JS(
    tmol_grid,
    (tmol::jax::run_stage<tmol::kernels::GridStage, double, double>),
    TMOL_JA(double, "spacing") TMOL_JA(double, "penalty"));
TMOL_JST(tmol_histidine, HistidineStage);
TMOL_JST(tmol_hbond_base_indices, HBondBaseIndicesStage);
TMOL_JST(tmol_hydrogen_completion, HydrogenStage);
TMOL_JSTR(tmol_pose_block_neighbors, PoseBlockNeighborsStage);
#undef TMOL_JWP_A
#undef TMOL_JNA
#endif
#pragma GCC visibility pop

#undef TMOL_JSTR
#undef TMOL_JST
#undef TMOL_JKR
#undef TMOL_JK
#undef TMOL_JS
#undef TMOL_JE
#undef TMOL_JH
#undef TMOL_JA
