#pragma once
// Framework-free CPU/CUDA DeviceDispatch ops and graph-safe CUDA stream pool.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <tmol/kernels/host_parallel.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/load_balance_core.hh>
#include <tmol/score/common/segmented_scan_workspace.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/qualifiers.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/tensor/context_manager.hh>

#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda/functional>
#include <cuda_runtime_api.h>
#include <iterator>
#include <tmol/score/common/segmented_scan_cuda.cuh>
#endif

namespace tmol::kernels {

#define TMOL_OPS_FWD(N, T)            \
  template <class L, class F>         \
  static void N(Ctx& c, int n, F f) { \
    T<L>(c, n, f);                    \
  }
#define TMOL_OPS_FWD2(N, T)                  \
  template <class L, class F>                \
  static void N(Ctx& c, int a, int b, F f) { \
    T<L>(c, a, b, f);                        \
  }
#define TMOL_OPS_POSE(N, T)                        \
  template <class L, class F>                      \
  static void N(Ctx& c, int p, int g, F f) {       \
    T<L>(c, chk_prod(p, g, "CUDA workgroups"), f); \
  }
#define TMOL_SEG_ARGS(TC, IC, W) \
  Ctx &, TC *src, IC *starts, T *dst, int n, int segs, Op op, T id, SegWs<T> W

namespace detail {
template <class Derived, Device D>
struct KernelOpsBase {
  using Ctx = ContextManager;
  using ScanType = tmol::portable::scan_type;
  template <Device LD = D>
  using Lane = score::common::WorkgroupLane<LD>;
  template <class T>
  using SegWs = score::common::SegmentedScanWorkspace<T, D>;
  static int chk_prod(int64_t a, int64_t b, const char* msg) {
    return score::common::checked_dispatch_product(a, b, msg);
  }
  TMOL_OPS_FWD2(
      foreach_grouped_workgroup, Derived::template foreach_pose_workgroup)
};
}  // namespace detail

template <Device D>
struct KernelOps;

template <>
struct KernelOps<Device::CPU>
    : detail::KernelOpsBase<KernelOps<Device::CPU>, Device::CPU> {
  template <class I, class V, std::enable_if_t<std::is_integral_v<I>, int> = 0>
  static void store_idempotent(I& t, V v) {
    __atomic_store_n(&t, static_cast<I>(v), __ATOMIC_RELAXED);
  }
  static uint32_t fetch_bitwise_or(int32_t& t, int32_t v) {
    return static_cast<uint32_t>(__atomic_fetch_or(&t, v, __ATOMIC_RELAXED));
  }
  static void bitwise_or(int32_t& t, int32_t v) { fetch_bitwise_or(t, v); }
  template <class F>
  static void foreach_pose_range(int poses, F f) {
    if (poses <= 0) return;
    if (detail::tu_host_parallel().fn) {
      detail::run_host_parallel(poses, 2, f);
      return;
    }
#ifdef _OPENMP
    if (poses > 1) {
#pragma omp parallel for schedule(static)
      for (int p = 0; p < poses; ++p) f(p, p + 1);
      return;
    }
#endif
    f(0, poses);
  }
  template <class L, class F>
  static void foreach_pose_workgroup(Ctx&, int poses, int g, F f) {
    (void)chk_prod(poses, g, "CPU workgroups");
    if (poses <= 0 || g <= 0) return;
    foreach_pose_range(poses, [&](int b, int e) {
      for (int p = b; p < e; ++p)
        for (int j = 0; j < g; ++j) f(p * g + j);
    });
  }
  template <class L, class F>
  static void forall(Ctx&, int n, F f) {
    for (int i = 0; i < n; ++i) f(i);
  }
  TMOL_OPS_FWD2(forall_grouped, foreach_pose_workgroup)
  TMOL_OPS_FWD2(foreach_pose_warp_workgroup, foreach_pose_workgroup)
  TMOL_OPS_FWD(foreach_workgroup, forall)
  TMOL_OPS_FWD(foreach_warp_workgroup, forall)

  template <class F>
  static void foreach_independent_range(int n, F run) {
    // Only independent workgroups may change order without changing sums.
    constexpr int grain = 128;
    if (detail::tu_host_parallel().fn) {
      std::atomic<int64_t> next{0};
      detail::run_host_parallel(n, 2 * grain, [&](int, int) {
        for (int64_t b;
             (b = next.fetch_add(grain, std::memory_order_relaxed)) < n;)
          run(int(b), int(std::min<int64_t>(n, b + grain)));
      });
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (n > grain)
#endif
    for (int64_t i = 0; i < n; i += grain)
      run(int(i), int(std::min<int64_t>(n, i + grain)));
  }
  template <class L, class F>
  static void foreach_independent_workgroup(Ctx&, int n, F f) {
    foreach_independent_range(n, [&](int b, int e) {
      for (int i = b; i < e; ++i) f(i);
    });
  }
  TMOL_OPS_FWD(
      foreach_independent_warp_workgroup, foreach_independent_workgroup)
  template <class L, class F>
  static void forall_independent(Ctx&, int n, F f) {
    if (detail::tu_host_parallel().fn) {
      detail::run_host_parallel(n, 4096, [&](int b, int e) {
        for (int i = b; i < e; ++i) f(i);
      });
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 1024)
#endif
    for (int i = 0; i < n; ++i) f(i);
  }
  template <int N, int W, class T, Device LD = Device::CPU>
  static void copy_contiguous_data(
      T* __restrict__ d, T* __restrict__ s, int n, Lane<LD> = {}) {
    for (int i = 0; i < n; ++i) d[i] = s[i];
  }
  template <int N, int W, class T, class U, Device LD = Device::CPU>
  static void copy_contiguous_data_and_cast(
      T* __restrict__ d, const U* __restrict__ s, int n, Lane<LD> = {}) {
    for (int i = 0; i < n; ++i) d[i] = static_cast<T>(s[i]);
  }
  template <int N, class F, Device LD = Device::CPU>
  static void for_each_in_workgroup(F f, Lane<LD> = {}) {
    for (int i = 0; i < N; ++i) f(i);
  }
  template <int N, class T, class S, class Op, Device LD = Device::CPU>
  static T reduce_in_workgroup(T v, S&, Op, Lane<LD> = {}) {
    return v;
  }
#define TMOL_CPU_SHUF(NAME)                                    \
  template <int N, class T, class Op, Device LD = Device::CPU> \
  static T NAME(T v, Op, Lane<LD> = {}) {                      \
    return v;                                                  \
  }
  TMOL_CPU_SHUF(shuffle_reduce_in_workgroup)
  TMOL_CPU_SHUF(shuffle_reduce_and_broadcast_in_workgroup)
#undef TMOL_CPU_SHUF
  template <Device LD = Device::CPU>
  static void synchronize_workgroup(Lane<LD> = {}) {}
  static void synchronize_device() {}

  template <ScanType Scan, class T, class Op>
  static T scan_and_return_total(Ctx&, const T* src, T* dst, int n, Op op) {
    if (n <= 0) return T{};
    constexpr bool excl = (Scan == ScanType::exclusive);
    T acc = src[0];
    dst[0] = excl ? T{} : acc;
    for (int i = 1; i < n; ++i) {
      T v = src[i], next = op(acc, v);
      dst[i] = excl ? acc : next;
      acc = next;
    }
    return acc;
  }
  template <ScanType Scan, class T, class Op>
  static void scan(Ctx& c, const T* src, T* dst, int n, Op op) {
    (void)scan_and_return_total<Scan>(c, src, dst, n, op);
  }
  template <class Int, class F>
  static void foreach_combination_triple(Ctx&, Int d1, Int d2, Int d3, F f) {
    for (Int i = 0; i < d1; ++i)
      for (Int j = 0; j < d2; ++j)
        for (Int k = 0; k < d3; ++k) f(i, j, k);
  }
  template <class T, class Int, class Comp>
  static void segmented_sort(
      Ctx&, T* keys, int n, const Int* starts, int n_segs, Comp c) {
    if (n <= 1) return;
    for (int i = 0; i < n_segs; ++i)
      std::sort(
          keys + int(starts[i]),
          keys + (i + 1 < n_segs ? int(starts[i + 1]) : n),
          c);
  }
  template <class T, class Op>
  static T reduce(Ctx&, const T* src, int n, Op op) {
    if (n <= 0) return T{};
    T acc = src[0];
    for (int i = 1; i < n; ++i) acc = op(acc, src[i]);
    return acc;
  }
  template <class Offset, class Int>
  static void load_balance_into(Ctx&, int n, const Offset* off, int g, Int* o) {
    score::common::load_balancing_search_into_cpu(n, off, g, o);
  }
  template <ScanType Scan, class T, class I, class Op>
  static void segmented_scan_into(TMOL_SEG_ARGS(const T, const I, = {})) {
    T acc = id;
    int seg = 0;
    for (int i = 0; i < n; ++i) {
      T v = src[i];
      while (seg < segs && i == int(starts[seg])) {
        acc = id;
        ++seg;
      }
      T next = op(acc, v);
      dst[i] = (Scan == ScanType::exclusive) ? acc : next;
      acc = next;
    }
  }
};

#ifdef __CUDACC__
namespace detail {
inline constexpr int kMaxDevices = 32;
inline void check_cuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
inline int current_device() {
  int d = -1;
  return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kMaxDevices ? d : -1;
}
inline bool is_stream_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(stream, &st);
  if (err == cudaErrorStreamCaptureImplicit) {
    (void)cudaGetLastError();
    return true;
  }
  return err == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
inline void require_not_capturing(cudaStream_t stream, const char* op) {
  if (is_stream_capturing(stream))
    throw std::runtime_error(
        std::string(op)
        + " performs a host synchronization and cannot run during CUDA Graph capture");
}
struct RelaxedCaptureModeGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool exchanged = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  RelaxedCaptureModeGuard() = default;
  ~RelaxedCaptureModeGuard() {
    if (exchanged) (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
  RelaxedCaptureModeGuard(const RelaxedCaptureModeGuard&) = delete;
  RelaxedCaptureModeGuard& operator=(const RelaxedCaptureModeGuard&) = delete;
};
inline cudaStream_t& tu_cuda_stream() {
  thread_local cudaStream_t s = nullptr;
  return s;
}
struct StreamScope {
  cudaStream_t prev;
  explicit StreamScope(cudaStream_t s) : prev(tu_cuda_stream()) {
    tu_cuda_stream() = s;
  }
  ~StreamScope() { tu_cuda_stream() = prev; }
};

// Isolate __global__ template mangling between --use_fast_math nonbonded TUs
// and exact-math TUs so link-time COMDAT merging cannot mix math modes.
#if defined(TMOL_FAST_MATH_TU) || defined(TMOL_JAX_ONLY_NONBONDED) \
    || defined(__FAST_MATH__)
struct TuMathTagFast {};
using TuMathTag = TuMathTagFast;
#else
struct TuMathTagExact {};
using TuMathTag = TuMathTagExact;
#endif

template <class L, class MathTag, class F>
__global__ __launch_bounds__(
    L::sm_ptx::nt, L::sm_ptx::occ) void kernel_workgroups(F f) {
  f(blockIdx.x);
}
template <class L, class MathTag, class F>
__global__ __launch_bounds__(
    L::sm_ptx::nt, L::sm_ptx::occ) void kernel_warp_workgroups(int count, F f) {
  constexpr int warps = L::sm_ptx::nt / 32;
  const int wg = blockIdx.x * warps + int(threadIdx.x >> 5);
  if (wg < count) f(wg);
}
template <class L, class MathTag, class F>
__global__ __launch_bounds__(
    L::sm_ptx::nt, L::sm_ptx::occ) void kernel_independent(int count, F f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) f(i);
}

// Per-device checkout/return worker stream pool safe under concurrent threads,
// multi-stream execution, and CUDA Graph / XLA Command Buffer capture.
struct CudaWorkerPool {
  static constexpr int kWorkers = 3, kFork = 3, kNb = 4, kWater = 5,
                       kEvents = 6;
  struct Entry {
    int dev = -1;
    Entry* next = nullptr;
    cudaStream_t streams[kWorkers] = {};
    cudaEvent_t ev[kEvents] = {};
    ~Entry() {
      for (auto e : ev)
        if (e) cudaEventDestroy(e);
      for (auto s : streams)
        if (s) cudaStreamDestroy(s);
    }
  };
  struct Recycle {
    CudaWorkerPool* pool;
    void operator()(Entry* e) const noexcept {
      std::lock_guard<std::mutex> lock(pool->mu);
      e->next = pool->free_lists[e->dev];
      pool->free_lists[e->dev] = e;
    }
  };
  using Lease = std::unique_ptr<Entry, Recycle>;
  std::mutex mu;
  Entry* free_lists[kMaxDevices] = {};
  static CudaWorkerPool& instance() {
    static auto* pool = new CudaWorkerPool();
    return *pool;
  }
  Lease acquire() {
    int dev = current_device();
    if (dev < 0) return {};
    {
      std::lock_guard<std::mutex> lock(mu);
      if (auto*& head = free_lists[dev]) {
        Entry* e = head;
        head = e->next;
        return Lease(e, Recycle{this});
      }
    }
    auto e = std::make_unique<Entry>();
    e->dev = dev;
    RelaxedCaptureModeGuard guard;
    for (auto& ev : e->ev)
      if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
        return {};
    for (auto& s : e->streams)
      if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
        return {};
    return Lease(e.release(), Recycle{this});
  }
};

// Private per-device CUDA memory pool (64 MiB retention) for CUB scratch.
struct CudaTempMemPool {
  std::mutex mu;
  cudaMemPool_t pools[kMaxDevices] = {};
  std::atomic<bool> ready[kMaxDevices] = {};
  static CudaTempMemPool& instance() {
    static auto* p = new CudaTempMemPool();
    return *p;
  }
  cudaMemPool_t get(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    if (ready[dev].load(std::memory_order_acquire)) return pools[dev];
    std::lock_guard<std::mutex> lock(mu);
    if (ready[dev].load(std::memory_order_relaxed)) return pools[dev];
    auto ok = [](cudaError_t e) {
      if (e != cudaSuccess) (void)cudaGetLastError();
      return e == cudaSuccess;
    };
    int sup = 0;
    if (ok(cudaDeviceGetAttribute(&sup, cudaDevAttrMemoryPoolsSupported, dev))
        && sup) {
      RelaxedCaptureModeGuard guard;
      cudaMemPoolProps props{
          cudaMemAllocationTypePinned,
          cudaMemHandleTypeNone,
          {cudaMemLocationTypeDevice, dev}};
      cudaMemPool_t pool = nullptr;
      if (ok(cudaMemPoolCreate(&pool, &props))) {
        uint64_t thr = uint64_t(64) << 20;
        ok(cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &thr));
        pools[dev] = pool;
      }
    }
    ready[dev].store(true, std::memory_order_release);
    return pools[dev];
  }
};

// Stream-ordered RAII scratch buffer (CUDA-Graph capture safe).
struct StreamTempBuffer {
  void* ptr = nullptr;
  cudaStream_t stream = nullptr;
  StreamTempBuffer(size_t bytes, cudaStream_t s) : stream(s) {
    if (!bytes) return;
    int dev = is_stream_capturing(stream) ? -1 : current_device();
    auto pool = dev >= 0 ? CudaTempMemPool::instance().get(dev) : nullptr;
    auto err = pool ? cudaMallocFromPoolAsync(&ptr, bytes, pool, stream)
                    : cudaMallocAsync(&ptr, bytes, stream);
    if (err != cudaSuccess) throw std::bad_alloc();
  }
  ~StreamTempBuffer() {
    if (ptr) (void)cudaFreeAsync(ptr, stream);
  }
  StreamTempBuffer(const StreamTempBuffer&) = delete;
  StreamTempBuffer& operator=(const StreamTempBuffer&) = delete;
};

template <class F>
void run_cub_temp(cudaStream_t stream, F&& fn) {
  size_t bytes = 0;
  check_cuda(fn(nullptr, bytes));
  StreamTempBuffer tmp(bytes, stream);
  check_cuda(fn(tmp.ptr, bytes));
}
template <class T, class Fn>
struct IndexIter {
  using iterator_category = std::random_access_iterator_tag;
  using value_type = T;
  using difference_type = std::ptrdiff_t;
  using pointer = const T*;
  using reference = T;
  Fn fn;
  int pos = 0;
  TMOL_HOST_DEVICE_FUNC T operator[](difference_type i) const {
    return fn(pos + int(i));
  }
  TMOL_HOST_DEVICE_FUNC T operator*() const { return fn(pos); }
  TMOL_HOST_DEVICE_FUNC IndexIter& operator+=(difference_type n) {
    pos += int(n);
    return *this;
  }
  TMOL_HOST_DEVICE_FUNC IndexIter operator+(difference_type n) const {
    return {fn, pos + int(n)};
  }
  TMOL_HOST_DEVICE_FUNC IndexIter operator-(difference_type n) const {
    return {fn, pos - int(n)};
  }
  TMOL_HOST_DEVICE_FUNC IndexIter& operator-=(difference_type n) {
    pos -= int(n);
    return *this;
  }
  TMOL_HOST_DEVICE_FUNC difference_type operator-(const IndexIter& o) const {
    return difference_type(pos) - difference_type(o.pos);
  }
};
template <class Int>
struct SegmentEndFn {
  const Int* starts;
  int n_segs, count;
  TMOL_HOST_DEVICE_FUNC Int operator()(int i) const {
    return i + 1 < n_segs ? starts[i + 1] : static_cast<Int>(count);
  }
};
template <class T, class Op>
struct OptReduce {
  struct Acc {
    T val;
    bool has;
  };
  struct Wrap {
    const T* p;
    TMOL_HOST_DEVICE_FUNC Acc operator()(int i) const { return {p[i], true}; }
  };
  Op op;
  TMOL_HOST_DEVICE_FUNC Acc operator()(const Acc& a, const Acc& b) const {
    return !a.has ? b : (!b.has ? a : Acc{op(a.val, b.val), true});
  }
};
template <class T, class Op>
__global__ void k_combine_exclusive_scan_total(
    const T* __restrict__ d,
    const T* __restrict__ s,
    T* __restrict__ o,
    int n,
    Op op) {
  *o = (n == 1) ? *s : op(*d, *s);
}
template <class T, class Int, class Comp>
__global__ void k_segmented_sort_generic(
    T* __restrict__ keys,
    int n,
    const Int* __restrict__ starts,
    int n_segs,
    Comp comp) {
  int seg = blockIdx.x * blockDim.x + threadIdx.x;
  if (seg >= n_segs) return;
  int begin = int(starts[seg]);
  int end = (seg + 1 < n_segs) ? int(starts[seg + 1]) : n;
  for (int i = begin + 1; i < end; ++i) {
    T key = keys[i];
    int j = i - 1;
    while (j >= begin && comp(key, keys[j])) {
      keys[j + 1] = keys[j];
      --j;
    }
    keys[j + 1] = key;
  }
}
}  // namespace detail

template <>
struct KernelOps<Device::CUDA>
    : detail::KernelOpsBase<KernelOps<Device::CUDA>, Device::CUDA> {
  using Tag = detail::TuMathTag;
  static cudaStream_t stream() { return detail::tu_cuda_stream(); }
  template <int N>
  __device__ __forceinline__ static int lane_tid() {
    return (N == 32) ? int(threadIdx.x & 31u) : int(threadIdx.x);
  }
  template <class I, class V, std::enable_if_t<std::is_integral_v<I>, int> = 0>
  __device__ static void store_idempotent(I& t, V v) {
    if constexpr (sizeof(I) == 8)
      atomicExch(
          reinterpret_cast<unsigned long long*>(&t),
          static_cast<unsigned long long>(v));
    else
      atomicExch(&t, static_cast<I>(v));
  }
  __device__ static uint32_t fetch_bitwise_or(int32_t& t, int32_t v) {
    return atomicOr(reinterpret_cast<unsigned int*>(&t), unsigned(v));
  }
  __device__ static void bitwise_or(int32_t& t, int32_t v) {
    fetch_bitwise_or(t, v);
  }
  template <class L, class F>
  static void foreach_workgroup(Ctx&, int n, F f) {
    if (n < 0) throw std::invalid_argument("negative CUDA workgroup count");
    if (n > 0)
      detail::kernel_workgroups<L, Tag><<<n, L::sm_ptx::nt, 0, stream()>>>(f);
  }
  template <class L, class F>
  static void forall_grouped(Ctx&, int poses, int groups, F f) {
    int n = chk_prod(poses, groups, "CUDA grouped");
    constexpr int nt = L::sm_ptx::nt;
    if (n > 0)
      detail::kernel_independent<L, Tag>
          <<<(n - 1) / nt + 1, nt, 0, stream()>>>(n, f);
  }
  template <class L, class F>
  static void foreach_warp_workgroup(Ctx&, int n, F f) {
    if (n < 0) throw std::invalid_argument("negative CUDA workgroup count");
    if (n <= 0) return;
    constexpr int nt = L::sm_ptx::nt, warps = nt / 32;
    static_assert(nt >= 32 && (nt % 32) == 0);
    if constexpr (warps == 1)
      detail::kernel_workgroups<L, Tag><<<n, nt, 0, stream()>>>(f);
    else
      detail::kernel_warp_workgroups<L, Tag>
          <<<(n - 1) / warps + 1, nt, 0, stream()>>>(n, f);
  }
  TMOL_OPS_POSE(foreach_pose_workgroup, foreach_workgroup)
  TMOL_OPS_POSE(foreach_pose_warp_workgroup, foreach_warp_workgroup)
  TMOL_OPS_FWD(foreach_independent_workgroup, foreach_workgroup)
  TMOL_OPS_FWD(foreach_independent_warp_workgroup, foreach_warp_workgroup)
  template <class L, class F>
  static void forall(Ctx& c, int n, F f) {
    forall_grouped<L>(c, n, 1, f);
  }
  TMOL_OPS_FWD(forall_independent, forall)

  template <int N, int W, class T, Device LD = Device::CUDA>
  __device__ static void copy_contiguous_data(
      T* __restrict__ d, T* __restrict__ s, int n, Lane<LD> = {}) {
    for (int i = lane_tid<N>(); i < n; i += N) d[i] = s[i];
  }
  template <int N, int W, class T, class U, Device LD = Device::CUDA>
  __device__ static void copy_contiguous_data_and_cast(
      T* __restrict__ d, const U* __restrict__ s, int n, Lane<LD> = {}) {
    for (int i = lane_tid<N>(); i < n; i += N) d[i] = static_cast<T>(s[i]);
  }
  template <int N, class F, Device LD = Device::CUDA>
  __device__ static void for_each_in_workgroup(F f, Lane<LD> = {}) {
    const int tid = lane_tid<N>();
    f(tid);
  }
  template <int N, class T, class S, class Op, Device LD = Device::CUDA>
  __device__ static T reduce_in_workgroup(T v, S& s, Op op, Lane<LD> = {}) {
    if constexpr (N == 32 && std::is_arithmetic_v<T>) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        v = op(v, __shfl_down_sync(0xffffffffu, v, off));
      return __shfl_sync(0xffffffffu, v, 0);
    } else {
      const T agg = cub::BlockReduce<T, N>(s.reduce.temp).Reduce(v, op);
      if constexpr (N == 32) {
        return __shfl_sync(0xffffffffu, agg, 0);
      } else {
        if (threadIdx.x == 0) s.reduce.broadcast = agg;
        __syncthreads();
        T out = s.reduce.broadcast;
        __syncthreads();
        return out;
      }
    }
  }
  template <Device LD = Device::CUDA>
  __device__ static void synchronize_workgroup(Lane<LD> lane = {}) {
    if constexpr (LD == Device::CUDA)
      if (lane.warp_scoped) {
        __syncwarp();
        return;
      }
    __syncthreads();
  }
#define TMOL_CU_SHUF(NAME, METHOD)                                   \
  template <int N, class T, class Op, Device LD = Device::CUDA>      \
  __device__ static T NAME(T v, Op op, Lane<LD> = {}) {              \
    static_assert(N <= 32);                                          \
    auto g = cooperative_groups::coalesced_threads();                \
    return score::common::reduce<Device::CUDA, T>::METHOD(g, v, op); \
  }
  TMOL_CU_SHUF(shuffle_reduce_in_workgroup, reduce_to_head)
  TMOL_CU_SHUF(shuffle_reduce_and_broadcast_in_workgroup, reduce_to_all)
#undef TMOL_CU_SHUF

  struct ScalarD2HScratch {
    static constexpr size_t kSlotBytes = 32, kBytes = 64;
    void* dev_buf[detail::kMaxDevices] = {};
    void* host_buf = nullptr;
    ~ScalarD2HScratch() {
      int prev = -1;
      bool got = cudaGetDevice(&prev) == cudaSuccess;
      for (int d = 0; d < detail::kMaxDevices; ++d)
        if (dev_buf[d] && cudaSetDevice(d) == cudaSuccess) cudaFree(dev_buf[d]);
      if (got && prev >= 0) cudaSetDevice(prev);
      if (host_buf) cudaFreeHost(host_buf);
    }
    template <class T>
    static T* slot(void*& buf, bool host, int idx) {
      static_assert(sizeof(T) <= kSlotBytes);
      if (!buf) {
        detail::RelaxedCaptureModeGuard guard;
        auto err =
            host ? cudaMallocHost(&buf, kBytes) : cudaMalloc(&buf, kBytes);
        if (err != cudaSuccess) throw std::bad_alloc();
      }
      return reinterpret_cast<T*>(static_cast<char*>(buf) + idx * kSlotBytes);
    }
    template <class T>
    T* device_slot(int idx = 0) {
      int d = detail::current_device();
      if (d < 0)
        throw std::runtime_error("Invalid CUDA device for scalar staging");
      return slot<T>(dev_buf[d], false, idx);
    }
    template <class T>
    T* host_slot(int idx = 0) {
      return slot<T>(host_buf, true, idx);
    }
  };
  static ScalarD2HScratch& scalar_scratch() {
    thread_local ScalarD2HScratch s;
    return s;
  }
  template <class T>
  static void copy_scalar_to_host(cudaStream_t s, T* host, const T* dev) {
    detail::check_cuda(
        cudaMemcpyAsync(host, dev, sizeof(T), cudaMemcpyDeviceToHost, s));
    detail::check_cuda(cudaStreamSynchronize(s));
  }

  template <ScanType Scan, class T, class Op>
  static void scan_on_stream(
      cudaStream_t s, const T* src, T* dst, int n, Op op) {
    if (n <= 0) return;
    detail::run_cub_temp(s, [&](void* tmp, size_t& b) {
      using S = cub::DeviceScan;
      constexpr bool sum = std::is_same_v<Op, tmol::portable::plus_t<T>>;
      if constexpr (Scan == ScanType::inclusive) {
        if constexpr (sum)
          return S::InclusiveSum(tmp, b, src, dst, n, s);
        else
          return S::InclusiveScan(tmp, b, src, dst, op, n, s);
      } else {
        if constexpr (sum)
          return S::ExclusiveSum(tmp, b, src, dst, n, s);
#if defined(__NVCC__) && __CUDACC_VER_MAJOR__ == 12
        else if constexpr (__nv_is_extended_device_lambda_closure_type(Op)) {
          auto fn = cuda::proclaim_return_type<T>(op);
          return S::ExclusiveScan(tmp, b, src, dst, fn, T{}, n, s);
        }
#endif
        else
          return S::ExclusiveScan(tmp, b, src, dst, op, T{}, n, s);
      }
    });
  }
  template <ScanType Scan, class T, class Op>
  static void scan(Ctx&, const T* src, T* dst, int n, Op op) {
    scan_on_stream<Scan>(stream(), src, dst, n, op);
  }
  template <ScanType Scan, class T, class Op>
  static T scan_and_return_total(Ctx&, const T* src, T* dst, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t s = stream();
    detail::require_not_capturing(s, "KernelOps::scan_and_return_total");
    auto& sc = scalar_scratch();
    T* host = sc.template host_slot<T>(0);
    if constexpr (Scan == ScanType::inclusive) {
      scan_on_stream<Scan>(s, src, dst, n, op);
      copy_scalar_to_host(s, host, dst + (n - 1));
    } else {
      T *dt = sc.template device_slot<T>(0),
        *ds = sc.template device_slot<T>(1);
      detail::check_cuda(cudaMemcpyAsync(
          ds, src + n - 1, sizeof(T), cudaMemcpyDeviceToDevice, s));
      scan_on_stream<Scan>(s, src, dst, n, op);
      detail::k_combine_exclusive_scan_total<T, Op>
          <<<1, 1, 0, s>>>(dst + n - 1, ds, dt, n, op);
      copy_scalar_to_host(s, host, dt);
    }
    return *host;
  }
  template <class T, class Op>
  static T reduce(Ctx&, const T* src, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t s = stream();
    detail::require_not_capturing(s, "KernelOps::reduce");
    constexpr bool sum = std::is_same_v<Op, tmol::portable::plus_t<T>>;
    constexpr bool max_op = std::is_same_v<Op, tmol::portable::maximum_t<T>>;
    constexpr bool direct =
        sum || max_op || std::is_same_v<Op, tmol::portable::minimum_t<T>>;
    using Opt = detail::OptReduce<T, Op>;
    using Acc = std::conditional_t<direct, T, typename Opt::Acc>;
    auto& sc = scalar_scratch();
    Acc *dev = sc.template device_slot<Acc>(),
        *host = sc.template host_slot<Acc>();
    detail::run_cub_temp(s, [&](void* tmp, size_t& b) {
      using R = cub::DeviceReduce;
      if constexpr (sum)
        return R::Sum(tmp, b, src, dev, n, s);
      else if constexpr (max_op)
        return R::Max(tmp, b, src, dev, n, s);
      else if constexpr (direct)
        return R::Min(tmp, b, src, dev, n, s);
      else {
        detail::IndexIter<Acc, typename Opt::Wrap> it{{src}};
        return R::Reduce(tmp, b, it, dev, n, Opt{op}, Acc{T{}, false}, s);
      }
    });
    copy_scalar_to_host(s, host, dev);
    if constexpr (direct)
      return *host;
    else
      return host->val;
  }
  static int load_balance_spacing() { return 1; }
  template <class Offset, class Int>
  static void load_balance_into(Ctx&, int n, const Offset* off, int g, Int* o) {
    if (n > 0)
      score::common::load_balancing_search_into_cuda_stream(
          n, off, g, o, stream());
  }
  template <ScanType Scan, class T, class I, class Op>
  static void segmented_scan_into(TMOL_SEG_ARGS(T, I, ws)) {
    score::common::segmented_scan_into_cuda<Scan>(
        stream(), src, starts, dst, n, segs, op, id, ws);
  }
  template <class Int, class F>
  static void foreach_combination_triple(
      Ctx& ctx, Int d1, Int d2, Int d3, F f) {
    int d23 = chk_prod(d2, d3, "CUDA combination dispatch");
    int n = chk_prod(d1, d23, "CUDA combination dispatch");
    LAUNCH_BOX_128;
    forall<launch_t>(ctx, n, [=] __device__(int idx) {
      int i = idx / d23;
      idx %= d23;
      f(Int(i), Int(idx / d3), Int(idx % d3));
    });
  }
  template <class T, class Int, class Comp>
  static void segmented_sort(
      Ctx&, T* keys, int n, const Int* starts, int n_segs, Comp comp) {
    if (n <= 1 || n_segs <= 0) return;
    cudaStream_t s = stream();
    if constexpr (
        std::is_arithmetic_v<T>
        && std::is_same_v<Comp, tmol::portable::less_t<T>>) {
      detail::IndexIter<Int, detail::SegmentEndFn<Int>> end_it{
          {starts, n_segs, n}};
      size_t nb = size_t(n) * sizeof(T), alt = (nb + 255) & ~size_t(255),
             bytes = 0;
      cub::DoubleBuffer<T> dk(keys, nullptr);
      auto sort = [&](void* tmp) {
        detail::check_cuda(
            cub::DeviceSegmentedSort::SortKeys(
                tmp, bytes, dk, n, n_segs, starts, end_it, s));
      };
      sort(nullptr);
      detail::StreamTempBuffer buf(alt + bytes, s);
      dk = cub::DoubleBuffer<T>(keys, static_cast<T*>(buf.ptr));
      sort(static_cast<char*>(buf.ptr) + alt);
      if (dk.Current() != keys)
        detail::check_cuda(cudaMemcpyAsync(
            keys, dk.Current(), nb, cudaMemcpyDeviceToDevice, s));
    } else {
      constexpr int kT = 128;
      detail::k_segmented_sort_generic<T, Int, Comp>
          <<<(n_segs - 1) / kT + 1, kT, 0, s>>>(keys, n, starts, n_segs, comp);
    }
  }
  static void synchronize_device() {
    cudaStream_t s = stream();
    detail::require_not_capturing(s, "KernelOps::synchronize_device");
    detail::check_cuda(cudaStreamSynchronize(s));
  }
};
#endif

#undef TMOL_SEG_ARGS
#undef TMOL_OPS_POSE
#undef TMOL_OPS_FWD2
#undef TMOL_OPS_FWD

}  // namespace tmol::kernels
