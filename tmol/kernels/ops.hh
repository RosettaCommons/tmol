// Framework-free CPU/CUDA DeviceDispatch ops and graph-safe CUDA stream pool.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <tmol/kernels/host_parallel.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/load_balance_core.hh>
#include <tmol/score/common/segmented_scan_workspace.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/tensor/context_manager.hh>

#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cuda_runtime_api.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <tmol/score/common/segmented_scan_cuda.cuh>
#include <iterator>
#include <type_traits>
#endif

namespace tmol::kernels {

template <Device D>
struct KernelOps;

template <>
struct KernelOps<Device::CPU> {
  static void store_idempotent(int32_t& t, int32_t v) {
    __atomic_store_n(&t, v, __ATOMIC_RELAXED);
  }
  static void store_idempotent(int64_t& t, int64_t v) {
    __atomic_store_n(&t, v, __ATOMIC_RELAXED);
  }
  static void bitwise_or(int32_t& t, int32_t v) {
    __atomic_fetch_or(&t, v, __ATOMIC_RELAXED);
  }

  template <typename F>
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

  template <typename Launch, typename F>
  static void foreach_pose_workgroup(
      ContextManager&, int poses, int groups, F f) {
    (void)score::common::checked_dispatch_product(
        poses, groups, "CPU workgroups");
    if (poses <= 0 || groups <= 0) return;
    if (detail::tu_host_parallel().fn) {
      detail::run_host_parallel(poses, 2, [&](int b, int e) {
        for (int p = b; p < e; ++p)
          for (int g = 0; g < groups; ++g) f(p * groups + g);
      });
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (poses > 1)
#endif
    for (int p = 0; p < poses; ++p) {
      int base = p * groups;
      for (int g = 0; g < groups; ++g) f(base + g);
    }
  }
  template <typename Launch, typename F>
  static void foreach_grouped_workgroup(
      ContextManager& ctx, int groups, int size, F f) {
    foreach_pose_workgroup<Launch>(ctx, groups, size, f);
  }
  template <typename Launch, typename F>
  static void forall_grouped(ContextManager& ctx, int groups, int items, F f) {
    foreach_pose_workgroup<Launch>(ctx, groups, items, f);
  }
  template <typename Launch, typename F>
  static void foreach_workgroup(ContextManager&, int n, F f) {
    for (int i = 0; i < n; ++i) f(i);
  }
  template <typename Launch, typename F>
  static void foreach_warp_workgroup(ContextManager& ctx, int n, F f) {
    foreach_workgroup<Launch>(ctx, n, f);
  }
  template <typename Launch, typename F>
  static void foreach_pose_warp_workgroup(
      ContextManager& ctx, int poses, int groups, F f) {
    foreach_pose_workgroup<Launch>(ctx, poses, groups, f);
  }
  template <typename F>
  static void foreach_independent_range(int n, F run) {
    // Adjacent rotamer pairs have different costs. Only independent
    // workgroups may change order without changing sums.
    constexpr int grain = 128;
    if (detail::tu_host_parallel().fn) {
      std::atomic<int64_t> next{0};
      detail::run_host_parallel(n, 2 * grain, [&](int, int) {
        for (;;) {
          int64_t const begin =
              next.fetch_add(grain, std::memory_order_relaxed);
          if (begin >= n) break;
          run(int(begin), int(std::min<int64_t>(n, begin + grain)));
        }
      });
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (n > grain)
#endif
    for (int64_t i = 0; i < n; i += grain)
      run(int(i), int(std::min<int64_t>(n, i + grain)));
  }
  template <typename Launch, typename F>
  static void foreach_independent_workgroup(ContextManager&, int n, F f) {
    foreach_independent_range(n, [&](int begin, int end) {
      for (int i = begin; i < end; ++i) f(i);
    });
  }
  template <typename Launch, typename F>
  static void foreach_independent_warp_workgroup(
      ContextManager& ctx, int n, F f) {
    foreach_independent_workgroup<Launch>(ctx, n, f);
  }
  template <typename Launch, typename F>
  static void forall(ContextManager&, int n, F f) {
    for (int i = 0; i < n; ++i) f(i);
  }
  template <typename Launch, typename F>
  static void forall_independent(ContextManager&, int n, F f) {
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
  template <int N, int Width, typename T, Device LaneD = Device::CPU>
  static void copy_contiguous_data(
      T* __restrict__ dst,
      T* __restrict__ src,
      int n,
      score::common::WorkgroupLane<LaneD> = {}) {
    for (int i = 0; i < n; ++i) dst[i] = src[i];
  }
  template <
      int N,
      int Width,
      typename T,
      typename U,
      Device LaneD = Device::CPU>
  static void copy_contiguous_data_and_cast(
      T* __restrict__ dst,
      const U* __restrict__ src,
      int n,
      score::common::WorkgroupLane<LaneD> = {}) {
    for (int i = 0; i < n; ++i) dst[i] = static_cast<T>(src[i]);
  }
  template <int N, typename F, Device LaneD = Device::CPU>
  static void for_each_in_workgroup(
      F f, score::common::WorkgroupLane<LaneD> = {}) {
    for (int i = 0; i < N; ++i) f(i);
  }
  template <
      int N,
      typename T,
      typename Shared,
      typename Op,
      Device LaneD = Device::CPU>
  static T reduce_in_workgroup(
      T v, Shared&, Op, score::common::WorkgroupLane<LaneD> = {}) {
    return v;
  }
  template <int N, typename T, typename Op, Device LaneD = Device::CPU>
  static T shuffle_reduce_in_workgroup(
      T v, Op, score::common::WorkgroupLane<LaneD> = {}) {
    return v;
  }
  template <int N, typename T, typename Op, Device LaneD = Device::CPU>
  static T shuffle_reduce_and_broadcast_in_workgroup(
      T v, Op, score::common::WorkgroupLane<LaneD> = {}) {
    return v;
  }
  template <Device LaneD = Device::CPU>
  static void synchronize_workgroup(score::common::WorkgroupLane<LaneD> = {}) {}

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static T scan_and_return_total(
      ContextManager&, const T* src, T* dst, int n, Op op) {
    if (n <= 0) return T{};
    T acc = src[0];
    if constexpr (Scan == tmol::portable::scan_type::exclusive) {
      dst[0] = T{};
      for (int i = 1; i < n; ++i) {
        T v = src[i];
        dst[i] = acc;
        acc = op(acc, v);
      }
    } else {
      dst[0] = acc;
      for (int i = 1; i < n; ++i) {
        acc = op(acc, src[i]);
        dst[i] = acc;
      }
    }
    return acc;
  }

  template <typename Int, typename F>
  static void foreach_combination_triple(
      ContextManager&, Int dim1, Int dim2, Int dim3, F f) {
    for (Int i = 0; i < dim1; ++i)
      for (Int j = 0; j < dim2; ++j)
        for (Int k = 0; k < dim3; ++k) f(i, j, k);
  }

  template <typename T, typename Int, typename Comp>
  static void segmented_sort(
      ContextManager&,
      T* keys,
      int n,
      const Int* starts,
      int n_segs,
      Comp comp) {
    if (n <= 1) return;
    for (int i = 0; i < n_segs; ++i) {
      int const start = int(starts[i]);
      int const end = i + 1 < n_segs ? int(starts[i + 1]) : n;
      std::sort(keys + start, keys + end, comp);
    }
  }

  static void synchronize_device() {}

  template <typename T, typename Op>
  static T reduce(ContextManager&, const T* src, int n, Op op) {
    if (n <= 0) return T{};
    T acc = src[0];
    for (int i = 1; i < n; ++i) acc = op(acc, src[i]);
    return acc;
  }

  template <typename Offset, typename Int>
  static void load_balance_into(
      ContextManager&, int total, const Offset* offsets, int gens, Int* out) {
    score::common::load_balancing_search_into_cpu(total, offsets, gens, out);
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static void scan(ContextManager& ctx, const T* src, T* dst, int n, Op op) {
    (void)scan_and_return_total<Scan>(ctx, src, dst, n, op);
  }

  template <tmol::portable::scan_type Scan, typename T, typename I, typename Op>
  static void segmented_scan_into(
      ContextManager&,
      const T* src,
      const I* starts,
      T* dst,
      int count,
      int segments,
      Op op,
      T id,
      score::common::SegmentedScanWorkspace<T, Device::CPU> = {}) {
    T acc = id;
    int seg = 0;
    for (int i = 0; i < count; ++i) {
      T v = src[i];
      while (seg < segments && i == int(starts[seg])) {
        acc = id;
        ++seg;
      }
      T next = op(acc, v);
      dst[i] = (Scan == tmol::portable::scan_type::exclusive) ? acc : next;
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

inline bool is_stream_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(stream, &status);
  return err == cudaErrorStreamCaptureImplicit
         || (err == cudaSuccess && status != cudaStreamCaptureStatusNone);
}

inline void require_not_capturing(cudaStream_t stream, const char* op_name) {
  if (is_stream_capturing(stream)) {
    throw std::runtime_error(
        std::string(op_name)
        + " performs a host synchronization and cannot run during CUDA Graph capture");
  }
}

struct RelaxedCaptureModeGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool exchanged = false;
  RelaxedCaptureModeGuard() {
    exchanged = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
  }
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
  explicit StreamScope(cudaStream_t next) : prev(tu_cuda_stream()) {
    tu_cuda_stream() = next;
  }
  ~StreamScope() { tu_cuda_stream() = prev; }
};

// Isolate __global__ template mangling between --use_fast_math nonbonded TUs
// and exact-math TUs so link-time COMDAT merging cannot bleed fast-math codegen
// into exact-math kernels (or vice versa).
#if defined(TMOL_FAST_MATH_TU) || defined(TMOL_JAX_ONLY_NONBONDED) \
    || defined(__FAST_MATH__)
struct TuMathTagFast {};
using TuMathTag = TuMathTagFast;
#else
struct TuMathTagExact {};
using TuMathTag = TuMathTagExact;
#endif

template <typename Launch, typename MathTag, typename F>
__global__ __launch_bounds__(
    Launch::sm_ptx::nt, Launch::sm_ptx::occ) void kernel_workgroups(F f) {
  f(blockIdx.x);
}
template <typename Launch, typename MathTag, typename F>
__global__ __launch_bounds__(
    Launch::sm_ptx::nt,
    Launch::sm_ptx::occ) void kernel_warp_workgroups(int count, F f) {
  constexpr int warps = Launch::sm_ptx::nt / 32;
  int const wg = blockIdx.x * warps + int(threadIdx.x >> 5);
  if (wg < count) f(wg);
}
template <typename Launch, typename MathTag, typename F>
__global__ __launch_bounds__(
    Launch::sm_ptx::nt,
    Launch::sm_ptx::occ) void kernel_independent(int count, F f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) f(i);
}

// Per-device checkout/return worker stream pool safe under concurrent threads,
// multi-stream execution, and CUDA Graph / XLA Command Buffer capture.
struct CudaWorkerPool {
  static constexpr int kWorkers = 3;
  struct Entry {
    int dev = -1;
    Entry* next = nullptr;
    cudaStream_t streams[kWorkers] = {};
    cudaEvent_t fork_ev = nullptr;
    cudaEvent_t nb_ev = nullptr;
    cudaEvent_t water_ev = nullptr;
    cudaEvent_t join_ev[kWorkers] = {};
    ~Entry() {
      for (int i = 0; i < kWorkers; ++i) {
        if (join_ev[i]) cudaEventDestroy(join_ev[i]);
        if (streams[i]) cudaStreamDestroy(streams[i]);
      }
      if (water_ev) cudaEventDestroy(water_ev);
      if (nb_ev) cudaEventDestroy(nb_ev);
      if (fork_ev) cudaEventDestroy(fork_ev);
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
  // Returning a lease must not allocate, including during stack unwinding.
  Entry* free_lists[kMaxDevices] = {};

  static CudaWorkerPool& instance() {
    static CudaWorkerPool* pool = new CudaWorkerPool();
    return *pool;
  }

  // Reuse an idle stream group on the current device when possible.
  Lease acquire() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices)
      return {};
    {
      std::lock_guard<std::mutex> lock(mu);
      auto& head = free_lists[dev];
      if (head) {
        Entry* e = head;
        head = e->next;
        return Lease(e, Recycle{this});
      }
    }
    auto e = std::make_unique<Entry>();
    e->dev = dev;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    bool exchanged =
        (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    auto restore = [&]() {
      if (exchanged) cudaThreadExchangeStreamCaptureMode(&mode);
    };
    if (cudaEventCreateWithFlags(&e->fork_ev, cudaEventDisableTiming)
            != cudaSuccess
        || cudaEventCreateWithFlags(&e->nb_ev, cudaEventDisableTiming)
               != cudaSuccess
        || cudaEventCreateWithFlags(&e->water_ev, cudaEventDisableTiming)
               != cudaSuccess) {
      restore();
      return {};
    }
    for (int i = 0; i < kWorkers; ++i) {
      if (cudaStreamCreateWithFlags(&e->streams[i], cudaStreamNonBlocking)
              != cudaSuccess
          || cudaEventCreateWithFlags(&e->join_ev[i], cudaEventDisableTiming)
                 != cudaSuccess) {
        restore();
        return {};
      }
    }
    restore();
    return Lease(e.release(), Recycle{this});
  }
};

// Private per-device CUDA memory pool for stream-ordered CUB scratch.
// Retaining up to 64 MiB avoids returning small temporary workspaces to the OS
// driver on every cudaFreeAsync, while leaving the process default pool
// untouched.
struct CudaTempMemPool {
  std::mutex mu;
  cudaMemPool_t pools[kMaxDevices] = {};
  std::atomic<bool> ready[kMaxDevices] = {};

  static CudaTempMemPool& instance() {
    static CudaTempMemPool* p = new CudaTempMemPool();
    return *p;
  }

  cudaMemPool_t get(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    if (ready[dev].load(std::memory_order_acquire)) return pools[dev];
    std::lock_guard<std::mutex> lock(mu);
    if (ready[dev].load(std::memory_order_relaxed)) return pools[dev];
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev)
            == cudaSuccess
        && supported) {
      RelaxedCaptureModeGuard capture_guard;
      cudaMemPoolProps props{};
      props.allocType = cudaMemAllocationTypePinned;
      props.handleTypes = cudaMemHandleTypeNone;
      props.location.type = cudaMemLocationTypeDevice;
      props.location.id = dev;
      cudaMemPool_t pool = nullptr;
      if (cudaMemPoolCreate(&pool, &props) == cudaSuccess) {
        uint64_t threshold = uint64_t(64) << 20;
        (void)cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        pools[dev] = pool;
      } else {
        (void)cudaGetLastError();
      }
    } else {
      (void)cudaGetLastError();
    }
    ready[dev].store(true, std::memory_order_release);
    return pools[dev];
  }
};

// Stream-ordered RAII scratch buffer (cold CUDA-Graph capture safe).
// Uses caller-provided scratch when large enough, a private per-device pool
// outside graph capture, and default cudaMallocAsync/cudaFreeAsync during
// CUDA Graph capture (recording graph-private MemAlloc/MemFree nodes).
struct StreamTempBuffer {
  void* ptr = nullptr;
  cudaStream_t stream = nullptr;
  bool owned = false;
  StreamTempBuffer(
      size_t bytes,
      cudaStream_t s,
      void* external_ptr = nullptr,
      size_t external_bytes = 0)
      : stream(s) {
    if (bytes == 0) return;
    if (external_ptr && external_bytes >= bytes) {
      ptr = external_ptr;
      return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool const capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess
         && cap_status != cudaStreamCaptureStatusNone);
    int dev = -1;
    cudaMemPool_t pool = (!capturing && cudaGetDevice(&dev) == cudaSuccess)
                             ? CudaTempMemPool::instance().get(dev)
                             : nullptr;
    if (pool) {
      if (cudaMallocFromPoolAsync(&ptr, bytes, pool, stream) != cudaSuccess)
        throw std::bad_alloc();
    } else {
      if (cudaMallocAsync(&ptr, bytes, stream) != cudaSuccess)
        throw std::bad_alloc();
    }
    owned = true;
  }
  ~StreamTempBuffer() {
    if (owned && ptr) (void)cudaFreeAsync(ptr, stream);
  }
  StreamTempBuffer(const StreamTempBuffer&) = delete;
  StreamTempBuffer& operator=(const StreamTempBuffer&) = delete;
};

template <typename Int>
struct SegmentEndIterator {
  using iterator_category = std::random_access_iterator_tag;
  using value_type = Int;
  using difference_type = std::ptrdiff_t;
  using pointer = const Int*;
  using reference = Int;

  const Int* starts;
  int n_segs;
  int count;
  int offset = 0;

  __host__ __device__ __forceinline__ Int operator[](difference_type i) const {
    int const idx = offset + static_cast<int>(i);
    return (idx + 1 < n_segs) ? starts[idx + 1] : static_cast<Int>(count);
  }
  __host__ __device__ __forceinline__ Int operator*() const {
    return (*this)[0];
  }
  __host__ __device__ __forceinline__ SegmentEndIterator
  operator+(difference_type n) const {
    return {starts, n_segs, count, offset + static_cast<int>(n)};
  }
  __host__ __device__ __forceinline__ SegmentEndIterator& operator+=(
      difference_type n) {
    offset += static_cast<int>(n);
    return *this;
  }
  __host__ __device__ __forceinline__ SegmentEndIterator
  operator-(difference_type n) const {
    return {starts, n_segs, count, offset - static_cast<int>(n)};
  }
  __host__ __device__ __forceinline__ SegmentEndIterator& operator-=(
      difference_type n) {
    offset -= static_cast<int>(n);
    return *this;
  }
  __host__ __device__ __forceinline__ difference_type
  operator-(const SegmentEndIterator& other) const {
    return static_cast<difference_type>(offset)
           - static_cast<difference_type>(other.offset);
  }
};

template <typename T>
struct OptionalAcc {
  T val;
  bool has;
};

template <typename T>
struct WrapOptionalIterator {
  using iterator_category = std::random_access_iterator_tag;
  using value_type = OptionalAcc<T>;
  using difference_type = std::ptrdiff_t;
  using pointer = const OptionalAcc<T>*;
  using reference = OptionalAcc<T>;

  const T* ptr;
  __host__ __device__ __forceinline__ OptionalAcc<T> operator[](
      difference_type i) const {
    return {ptr[i], true};
  }
  __host__ __device__ __forceinline__ OptionalAcc<T> operator*() const {
    return {*ptr, true};
  }
  __host__ __device__ __forceinline__ WrapOptionalIterator
  operator+(difference_type n) const {
    return {ptr + n};
  }
  __host__ __device__ __forceinline__ WrapOptionalIterator& operator+=(
      difference_type n) {
    ptr += n;
    return *this;
  }
  __host__ __device__ __forceinline__ WrapOptionalIterator
  operator-(difference_type n) const {
    return {ptr - n};
  }
  __host__ __device__ __forceinline__ WrapOptionalIterator& operator-=(
      difference_type n) {
    ptr -= n;
    return *this;
  }
  __host__ __device__ __forceinline__ difference_type
  operator-(const WrapOptionalIterator& other) const {
    return ptr - other.ptr;
  }
};

template <typename T, typename Op>
struct OptionalAccOp {
  Op op;
  __host__ __device__ __forceinline__ OptionalAcc<T> operator()(
      const OptionalAcc<T>& a, const OptionalAcc<T>& b) const {
    if (!a.has) return b;
    if (!b.has) return a;
    return {op(a.val, b.val), true};
  }
};

template <typename T, typename Op>
__global__ void k_combine_exclusive_scan_total(
    const T* __restrict__ last_dst,
    const T* __restrict__ saved_last_src,
    T* __restrict__ out_total,
    int n,
    Op op) {
  *out_total = (n == 1) ? *saved_last_src : op(*last_dst, *saved_last_src);
}

template <typename T, typename Int, typename Comp>
__global__ void k_segmented_sort_generic(
    T* __restrict__ keys,
    int n,
    const Int* __restrict__ starts,
    int n_segs,
    Comp comp) {
  int const seg = blockIdx.x * blockDim.x + threadIdx.x;
  if (seg >= n_segs) return;
  int const begin = static_cast<int>(starts[seg]);
  int const end = (seg + 1 < n_segs) ? static_cast<int>(starts[seg + 1]) : n;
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
struct KernelOps<Device::CUDA> {
  __device__ static void store_idempotent(int32_t& t, int32_t v) {
    atomicExch(&t, v);
  }
  __device__ static void store_idempotent(int64_t& t, int64_t v) {
    atomicExch(
        reinterpret_cast<unsigned long long*>(&t),
        static_cast<unsigned long long>(v));
  }
  __device__ static void bitwise_or(int32_t& t, int32_t v) {
    atomicOr(reinterpret_cast<unsigned int*>(&t), unsigned(v));
  }
  template <typename Launch, typename F>
  static void foreach_pose_workgroup(
      ContextManager& ctx, int poses, int groups, F f) {
    int n = score::common::checked_dispatch_product(
        poses, groups, "CUDA workgroups");
    foreach_workgroup<Launch>(ctx, n, f);
  }
  template <typename Launch, typename F>
  static void foreach_grouped_workgroup(
      ContextManager& ctx, int groups, int size, F f) {
    foreach_pose_workgroup<Launch>(ctx, groups, size, f);
  }
  template <typename Launch, typename F>
  static void forall_grouped(ContextManager&, int poses, int groups, F f) {
    int n =
        score::common::checked_dispatch_product(poses, groups, "CUDA grouped");
    constexpr int nt = Launch::sm_ptx::nt;
    if (n > 0)
      detail::kernel_independent<Launch, detail::TuMathTag>
          <<<(n - 1) / nt + 1, nt, 0, detail::tu_cuda_stream()>>>(n, f);
  }
  template <typename Launch, typename F>
  static void foreach_workgroup(ContextManager&, int n, F f) {
    if (n < 0) throw std::invalid_argument("negative CUDA workgroup count");
    if (n > 0)
      detail::kernel_workgroups<Launch, detail::TuMathTag>
          <<<n, Launch::sm_ptx::nt, 0, detail::tu_cuda_stream()>>>(f);
  }
  template <typename Launch, typename F>
  static void foreach_warp_workgroup(ContextManager&, int n, F f) {
    if (n < 0) throw std::invalid_argument("negative CUDA workgroup count");
    if (n <= 0) return;
    constexpr int nt = Launch::sm_ptx::nt;
    static_assert(nt >= 32 && (nt % 32) == 0);
    constexpr int warps = nt / 32;
    if constexpr (warps == 1) {
      detail::kernel_workgroups<Launch, detail::TuMathTag>
          <<<n, nt, 0, detail::tu_cuda_stream()>>>(f);
    } else {
      int const ctas = (n + warps - 1) / warps;
      detail::kernel_warp_workgroups<Launch, detail::TuMathTag>
          <<<ctas, nt, 0, detail::tu_cuda_stream()>>>(n, f);
    }
  }
  template <typename Launch, typename F>
  static void foreach_pose_warp_workgroup(
      ContextManager& ctx, int poses, int groups, F f) {
    int n = score::common::checked_dispatch_product(
        poses, groups, "CUDA workgroups");
    foreach_warp_workgroup<Launch>(ctx, n, f);
  }
  template <typename Launch, typename F>
  static void foreach_independent_workgroup(ContextManager& ctx, int n, F f) {
    foreach_workgroup<Launch>(ctx, n, f);
  }
  // One independent workgroup per warp, packed into Launch-sized CTAs.
  template <typename Launch, typename F>
  static void foreach_independent_warp_workgroup(
      ContextManager& ctx, int n, F f) {
    foreach_warp_workgroup<Launch>(ctx, n, f);
  }
  template <typename Launch, typename F>
  static void forall(ContextManager& ctx, int n, F f) {
    forall_grouped<Launch>(ctx, n, 1, f);
  }
  template <typename Launch, typename F>
  static void forall_independent(ContextManager& ctx, int n, F f) {
    forall<Launch>(ctx, n, f);
  }
  template <int N, int Width, typename T, Device LaneD = Device::CUDA>
  __device__ static void copy_contiguous_data(
      T* __restrict__ dst,
      T* __restrict__ src,
      int n,
      score::common::WorkgroupLane<LaneD> = {}) {
    int const tid = (N == 32) ? int(threadIdx.x & 31u) : int(threadIdx.x);
    for (int i = tid; i < n; i += N) dst[i] = src[i];
  }
  template <
      int N,
      int Width,
      typename T,
      typename U,
      Device LaneD = Device::CUDA>
  __device__ static void copy_contiguous_data_and_cast(
      T* __restrict__ dst,
      const U* __restrict__ src,
      int n,
      score::common::WorkgroupLane<LaneD> = {}) {
    int const tid = (N == 32) ? int(threadIdx.x & 31u) : int(threadIdx.x);
    for (int i = tid; i < n; i += N) dst[i] = static_cast<T>(src[i]);
  }
  template <int N, typename F, Device LaneD = Device::CUDA>
  __device__ static void for_each_in_workgroup(
      F f, score::common::WorkgroupLane<LaneD> = {}) {
    int const tid = (N == 32) ? int(threadIdx.x & 31u) : int(threadIdx.x);
    f(tid);
  }
  template <
      int N,
      typename T,
      typename Shared,
      typename Op,
      Device LaneD = Device::CUDA>
  __device__ static T reduce_in_workgroup(
      T v, Shared& s, Op op, score::common::WorkgroupLane<LaneD> = {}) {
    if constexpr (N == 32 && std::is_arithmetic_v<T>) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v = op(v, __shfl_down_sync(0xffffffffu, v, offset));
      }
      return __shfl_sync(0xffffffffu, v, 0);
    } else {
      T const agg = cub::BlockReduce<T, N>(s.reduce.temp).Reduce(v, op);
      if constexpr (N == 32) {
        return __shfl_sync(0xffffffffu, agg, 0);
      } else {
        if (threadIdx.x == 0) s.reduce.broadcast = agg;
        __syncthreads();
        T const out = s.reduce.broadcast;
        __syncthreads();
        return out;
      }
    }
  }
  template <Device LaneD = Device::CUDA>
  __device__ static void synchronize_workgroup(
      score::common::WorkgroupLane<LaneD> lane = {}) {
    if constexpr (LaneD == Device::CUDA) {
      if (lane.warp_scoped) {
        __syncwarp();
        return;
      }
    }
    __syncthreads();
  }
  template <int N, typename T, typename Op, Device LaneD = Device::CUDA>
  __device__ static T shuffle_reduce_in_workgroup(
      T v, Op op, score::common::WorkgroupLane<LaneD> = {}) {
    static_assert(N <= 32);
    auto group = cooperative_groups::coalesced_threads();
    return score::common::reduce<Device::CUDA, T>::reduce_to_head(group, v, op);
  }
  template <int N, typename T, typename Op, Device LaneD = Device::CUDA>
  __device__ static T shuffle_reduce_and_broadcast_in_workgroup(
      T v, Op op, score::common::WorkgroupLane<LaneD> = {}) {
    static_assert(N <= 32);
    auto group = cooperative_groups::coalesced_threads();
    return score::common::reduce<Device::CUDA, T>::reduce_to_all(group, v, op);
  }

  struct ScalarD2HScratch {
    static constexpr size_t kSlotBytes = 32;
    static constexpr size_t kBytes = 64;
    void* dev_buf[detail::kMaxDevices] = {};
    void* host_buf = nullptr;
    ~ScalarD2HScratch() {
      int prev_dev = -1;
      bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (int d = 0; d < detail::kMaxDevices; ++d) {
        if (dev_buf[d]) {
          if (cudaSetDevice(d) == cudaSuccess) cudaFree(dev_buf[d]);
          dev_buf[d] = nullptr;
        }
      }
      if (got_prev && prev_dev >= 0) cudaSetDevice(prev_dev);
      if (host_buf) {
        cudaFreeHost(host_buf);
        host_buf = nullptr;
      }
    }
    template <typename T>
    T* device_slot(int idx = 0) {
      static_assert(sizeof(T) <= kSlotBytes);
      int dev = 0;
      if (cudaGetDevice(&dev) != cudaSuccess || dev < 0
          || dev >= detail::kMaxDevices)
        throw std::runtime_error("Invalid CUDA device for scalar staging");
      if (!dev_buf[dev]) {
        detail::RelaxedCaptureModeGuard capture_guard;
        if (cudaMalloc(&dev_buf[dev], kBytes) != cudaSuccess)
          throw std::bad_alloc();
      }
      return reinterpret_cast<T*>(
          static_cast<unsigned char*>(dev_buf[dev]) + idx * kSlotBytes);
    }
    template <typename T>
    T* host_slot(int idx = 0) {
      static_assert(sizeof(T) <= kSlotBytes);
      if (!host_buf) {
        detail::RelaxedCaptureModeGuard capture_guard;
        if (cudaMallocHost(&host_buf, kBytes) != cudaSuccess)
          throw std::bad_alloc();
      }
      return reinterpret_cast<T*>(
          static_cast<unsigned char*>(host_buf) + idx * kSlotBytes);
    }
  };

  static ScalarD2HScratch& scalar_scratch() {
    thread_local ScalarD2HScratch s;
    return s;
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static void scan_on_stream(
      cudaStream_t stream, const T* src, T* dst, int n, Op op) {
    if (n <= 0) return;
    size_t temp_bytes = 0;
    auto dispatch = [&](void* temp) {
      if constexpr (Scan == tmol::portable::scan_type::inclusive) {
        if constexpr (std::is_same_v<Op, tmol::portable::plus_t<T>>) {
          detail::check_cuda(
              cub::DeviceScan::InclusiveSum(
                  temp, temp_bytes, src, dst, n, stream));
        } else {
          detail::check_cuda(
              cub::DeviceScan::InclusiveScan(
                  temp, temp_bytes, src, dst, op, n, stream));
        }
      } else {
        if constexpr (std::is_same_v<Op, tmol::portable::plus_t<T>>) {
          detail::check_cuda(
              cub::DeviceScan::ExclusiveSum(
                  temp, temp_bytes, src, dst, n, stream));
        } else {
          detail::check_cuda(
              cub::DeviceScan::ExclusiveScan(
                  temp, temp_bytes, src, dst, op, T{}, n, stream));
        }
      }
    };
    dispatch(nullptr);
    detail::StreamTempBuffer tmp(temp_bytes, stream);
    dispatch(tmp.ptr);
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static T scan_and_return_total(
      ContextManager&, const T* src, T* dst, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t stream = detail::tu_cuda_stream();
    detail::require_not_capturing(stream, "KernelOps::scan_and_return_total");
    auto& scratch = scalar_scratch();
    if constexpr (Scan == tmol::portable::scan_type::inclusive) {
      scan_on_stream<Scan>(stream, src, dst, n, op);
      T* host = scratch.template host_slot<T>(0);
      detail::check_cuda(cudaMemcpyAsync(
          host, dst + (n - 1), sizeof(T), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      return *host;
    } else {
      T* dev_total = scratch.template device_slot<T>(0);
      T* dev_saved_src = scratch.template device_slot<T>(1);
      T* host_total = scratch.template host_slot<T>(0);
      detail::check_cuda(cudaMemcpyAsync(
          dev_saved_src,
          src + (n - 1),
          sizeof(T),
          cudaMemcpyDeviceToDevice,
          stream));
      scan_on_stream<Scan>(stream, src, dst, n, op);
      detail::k_combine_exclusive_scan_total<T, Op>
          <<<1, 1, 0, stream>>>(dst + (n - 1), dev_saved_src, dev_total, n, op);
      detail::check_cuda(cudaMemcpyAsync(
          host_total, dev_total, sizeof(T), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      return *host_total;
    }
  }

  template <typename T, typename Op>
  static T reduce(ContextManager&, const T* src, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t stream = detail::tu_cuda_stream();
    detail::require_not_capturing(stream, "KernelOps::reduce");
    auto& scratch = scalar_scratch();
    size_t temp_bytes = 0;
    if constexpr (
        std::is_same_v<Op, tmol::portable::plus_t<T>>
        || std::is_same_v<Op, tmol::portable::maximum_t<T>>
        || std::is_same_v<Op, tmol::portable::minimum_t<T>>) {
      T* device = scratch.template device_slot<T>();
      T* host = scratch.template host_slot<T>(0);
      auto dispatch = [&](void* temp) {
        if constexpr (std::is_same_v<Op, tmol::portable::plus_t<T>>) {
          detail::check_cuda(
              cub::DeviceReduce::Sum(temp, temp_bytes, src, device, n, stream));
        } else if constexpr (std::is_same_v<Op, tmol::portable::maximum_t<T>>) {
          detail::check_cuda(
              cub::DeviceReduce::Max(temp, temp_bytes, src, device, n, stream));
        } else {
          detail::check_cuda(
              cub::DeviceReduce::Min(temp, temp_bytes, src, device, n, stream));
        }
      };
      dispatch(nullptr);
      detail::StreamTempBuffer tmp(temp_bytes, stream);
      dispatch(tmp.ptr);
      detail::check_cuda(cudaMemcpyAsync(
          host, device, sizeof(T), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      return *host;
    } else {
      using Acc = detail::OptionalAcc<T>;
      detail::WrapOptionalIterator<T> it{src};
      Acc* device = scratch.template device_slot<Acc>();
      Acc* host = reinterpret_cast<Acc*>(scratch.template host_slot<char>(0));
      detail::OptionalAccOp<T, Op> acc_op{op};
      Acc init{T{}, false};
      detail::check_cuda(
          cub::DeviceReduce::Reduce(
              nullptr, temp_bytes, it, device, n, acc_op, init, stream));
      detail::StreamTempBuffer tmp(temp_bytes, stream);
      detail::check_cuda(
          cub::DeviceReduce::Reduce(
              tmp.ptr, temp_bytes, it, device, n, acc_op, init, stream));
      detail::check_cuda(cudaMemcpyAsync(
          host, device, sizeof(Acc), cudaMemcpyDeviceToHost, stream));
      detail::check_cuda(cudaStreamSynchronize(stream));
      return host->val;
    }
  }

  static int load_balance_spacing() { return 1; }

  template <typename Offset, typename Int>
  static void load_balance_into(
      ContextManager&, int total, const Offset* offsets, int gens, Int* out) {
    if (total <= 0) return;
    score::common::load_balancing_search_into_cuda_stream(
        total, offsets, gens, out, detail::tu_cuda_stream());
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static void scan(ContextManager&, const T* src, T* dst, int n, Op op) {
    scan_on_stream<Scan>(detail::tu_cuda_stream(), src, dst, n, op);
  }

  template <tmol::portable::scan_type Scan, typename T, typename I, typename Op>
  static void segmented_scan_into(
      ContextManager&,
      T* src,
      I* starts,
      T* dst,
      int count,
      int segments,
      Op op,
      T id,
      score::common::SegmentedScanWorkspace<T, Device::CUDA> ws) {
    score::common::segmented_scan_into_cuda<Scan>(
        detail::tu_cuda_stream(),
        src,
        starts,
        dst,
        count,
        segments,
        op,
        id,
        ws);
  }
  template <typename Int, typename F>
  static void foreach_combination_triple(
      ContextManager& ctx, Int dim1, Int dim2, Int dim3, F f) {
    int const dim23 = score::common::checked_dispatch_product(
        dim2, dim3, "CUDA combination dispatch");
    int const n_items = score::common::checked_dispatch_product(
        dim1, dim23, "CUDA combination dispatch");
    LAUNCH_BOX_128;
    forall<launch_t>(ctx, n_items, [=] __device__(int index) {
      int i = index / dim23;
      index %= dim23;
      f(Int(i), Int(index / dim3), Int(index % dim3));
    });
  }

  template <typename T, typename Int, typename Comp>
  static void segmented_sort(
      ContextManager&, T* keys, int n, Int* starts, int n_segs, Comp comp) {
    if (n <= 1 || n_segs <= 0) return;
    cudaStream_t stream = detail::tu_cuda_stream();
    if constexpr (
        std::is_arithmetic_v<T>
        && std::is_same_v<Comp, tmol::portable::less_t<T>>) {
      detail::SegmentEndIterator<Int> end_it{starts, n_segs, n, 0};
      size_t const alt_bytes = (size_t(n) * sizeof(T) + 255) & ~size_t(255);
      size_t temp_bytes = 0;
      cub::DoubleBuffer<T> d_keys(keys, nullptr);
      detail::check_cuda(
          cub::DeviceSegmentedSort::SortKeys(
              nullptr, temp_bytes, d_keys, n, n_segs, starts, end_it, stream));
      detail::StreamTempBuffer buf(alt_bytes + temp_bytes, stream);
      T* alt = static_cast<T*>(buf.ptr);
      void* temp = static_cast<unsigned char*>(buf.ptr) + alt_bytes;
      d_keys = cub::DoubleBuffer<T>(keys, alt);
      detail::check_cuda(
          cub::DeviceSegmentedSort::SortKeys(
              temp, temp_bytes, d_keys, n, n_segs, starts, end_it, stream));
      if (d_keys.Current() != keys) {
        detail::check_cuda(cudaMemcpyAsync(
            keys,
            d_keys.Current(),
            size_t(n) * sizeof(T),
            cudaMemcpyDeviceToDevice,
            stream));
      }
    } else {
      constexpr int kThreads = 128;
      int const blocks = (n_segs + kThreads - 1) / kThreads;
      detail::k_segmented_sort_generic<T, Int, Comp>
          <<<blocks, kThreads, 0, stream>>>(keys, n, starts, n_segs, comp);
    }
  }

  static void synchronize_device() {
    cudaStream_t stream = detail::tu_cuda_stream();
    detail::require_not_capturing(stream, "KernelOps::synchronize_device");
    detail::check_cuda(cudaStreamSynchronize(stream));
  }
};
#endif

}  // namespace tmol::kernels
