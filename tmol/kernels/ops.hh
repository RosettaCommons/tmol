// Framework-free CPU/CUDA DeviceDispatch ops and graph-safe CUDA stream pool.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/load_balance.hh>
#include <tmol/score/common/segmented_scan_workspace.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/tensor/context_manager.hh>

#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cuda_runtime_api.h>
#include <moderngpu/cta_reduce.hxx>
#include <moderngpu/kernel_reduce.hxx>
#include <moderngpu/kernel_scan.hxx>
#include <moderngpu/kernel_segsort.hxx>
#include <moderngpu/loadstore.hxx>
#include <tmol/score/common/segmented_scan_cuda.cuh>
#endif

namespace tmol::kernels {

namespace detail {
// Optional host thread-pool parallel_chunks hook (e.g. XLA ThreadPool).
using ParallelRangeBody = void (*)(void*, int, int);
using ParallelChunksFn = void (*)(void*, int, int, ParallelRangeBody, void*);

struct HostParallelHook {
  ParallelChunksFn fn = nullptr;
  void* ctx = nullptr;
  int num_threads = 1;
};

inline HostParallelHook& tu_host_parallel() {
  thread_local HostParallelHook h{};
  return h;
}

inline int host_parallel_threads() {
  auto h = tu_host_parallel();
  return h.fn ? std::max(1, h.num_threads) : 1;
}

inline int default_host_threads() {
  unsigned hw = std::thread::hardware_concurrency();
  return hw > 1 ? int(std::min<unsigned>(hw, 16u)) : 1;
}

inline void std_host_parallel_chunks(
    void*,
    int count,
    int min_parallel,
    ParallelRangeBody body,
    void* body_ctx) {
  int const threads = default_host_threads();
  if (count < min_parallel || threads <= 1) {
    body(body_ctx, 0, count);
    return;
  }
  int const chunks = std::min(count, threads);
  int const base = count / chunks;
  int const extra = count % chunks;
  std::vector<std::thread> workers;
  workers.reserve(size_t(chunks - 1));
  std::vector<std::exception_ptr> excs(size_t(chunks - 1));
  int offset = 0;
  for (int c = 0; c < chunks - 1; ++c) {
    int const begin = offset;
    int const end = begin + base + (c < extra ? 1 : 0);
    offset = end;
    workers.emplace_back([body, body_ctx, begin, end, &exc = excs[size_t(c)]] {
      try {
        body(body_ctx, begin, end);
      } catch (...) {
        exc = std::current_exception();
      }
    });
  }
  std::exception_ptr main_exc;
  try {
    body(body_ctx, offset, count);
  } catch (...) {
    main_exc = std::current_exception();
  }
  for (auto& w : workers) w.join();
  if (main_exc) std::rethrow_exception(main_exc);
  for (auto& e : excs)
    if (e) std::rethrow_exception(e);
}

struct HostParallelScope {
  HostParallelHook prev;
  HostParallelScope(ParallelChunksFn fn, void* ctx, int num_threads = 1)
      : prev(tu_host_parallel()) {
    tu_host_parallel() = {fn, ctx, num_threads};
  }
  ~HostParallelScope() { tu_host_parallel() = prev; }
};

template <typename RangeFn>
inline void run_host_parallel(int count, int min_parallel, RangeFn&& body) {
  auto hook = tu_host_parallel();
  if (hook.fn && count >= min_parallel) {
    auto thunk = [](void* raw, int b, int e) {
      (*static_cast<std::remove_reference_t<RangeFn>*>(raw))(b, e);
    };
    hook.fn(hook.ctx, count, min_parallel, thunk, &body);
    return;
  }
  body(0, count);
}
}  // namespace detail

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
  static void foreach_independent_workgroup(ContextManager&, int n, F f) {
    if (detail::tu_host_parallel().fn) {
      detail::run_host_parallel(n, 256, [&](int b, int e) {
        for (int i = b; i < e; ++i) f(i);
      });
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 1)
#endif
    for (int i = 0; i < n; ++i) f(i);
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
__global__ MGPU_LAUNCH_BOUNDS(Launch) void kernel_workgroups(F f) {
  f(blockIdx.x);
}
template <typename Launch, typename MathTag, typename F>
__global__ MGPU_LAUNCH_BOUNDS(Launch) void kernel_independent(int count, F f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) f(i);
}

// Per-device checkout/return worker stream pool safe under concurrent threads,
// multi-stream execution, and CUDA Graph / XLA Command Buffer capture.
struct CudaWorkerPool {
  static constexpr int kWorkers = 3;
  static constexpr int kMaxDevices = 32;
  struct Entry {
    int dev = -1;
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
  struct Lease {
    CudaWorkerPool* pool = nullptr;
    Entry* entry = nullptr;
    Lease() = default;
    Lease(CudaWorkerPool* p, Entry* e) : pool(p), entry(e) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& o) noexcept : pool(o.pool), entry(o.entry) {
      o.pool = nullptr;
      o.entry = nullptr;
    }
    Lease& operator=(Lease&& o) noexcept {
      if (this != &o) {
        if (pool && entry) pool->release(entry);
        pool = o.pool;
        entry = o.entry;
        o.pool = nullptr;
        o.entry = nullptr;
      }
      return *this;
    }
    ~Lease() {
      if (pool && entry) pool->release(entry);
    }
    explicit operator bool() const { return entry != nullptr; }
    Entry* operator->() const { return entry; }
  };
  std::mutex mu;
  std::vector<Entry*> free_lists[kMaxDevices];

  static CudaWorkerPool& instance() {
    static CudaWorkerPool* pool = new CudaWorkerPool();
    return *pool;
  }

  // Safely checks out or creates a worker entry even during stream capture.
  Lease acquire() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices)
      return {};
    {
      std::lock_guard<std::mutex> lock(mu);
      auto& fl = free_lists[dev];
      if (!fl.empty()) {
        Entry* e = fl.back();
        fl.pop_back();
        return Lease{this, e};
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
    return Lease{this, e.release()};
  }

  void release(Entry* e) {
    if (!e || e->dev < 0 || e->dev >= kMaxDevices) return;
    std::lock_guard<std::mutex> lock(mu);
    free_lists[e->dev].push_back(e);
  }
};

struct KernelMgpuContext final : public mgpu::context_t {
  static constexpr int kMaxDevices = 32;
  cudaStream_t s;
  int ptx;
  const cudaDeviceProp* prop_ptr;
  explicit KernelMgpuContext(cudaStream_t stream) : s(stream) {
    static cudaDeviceProp cached[kMaxDevices];
    static int cached_ptx[kMaxDevices] = {};
    static std::once_flag flags[kMaxDevices];
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    if (dev < 0 || dev >= kMaxDevices)
      throw std::out_of_range(
          "CUDA device index exceeds KernelMgpuContext limit");
    std::call_once(flags[dev], [dev]() {
      cudaError_t pe = cudaGetDeviceProperties(&cached[dev], dev);
      if (pe != cudaSuccess) throw std::runtime_error(cudaGetErrorString(pe));
      cudaFuncAttributes attrs{};
      cudaError_t ae = cudaFuncGetAttributes(&attrs, mgpu::dummy_k<0>);
      if (ae != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ae));
      cached_ptx[dev] = attrs.ptxVersion;
    });
    prop_ptr = &cached[dev];
    ptx = cached_ptx[dev];
  }
  const cudaDeviceProp& props() const override { return *prop_ptr; }
  int ptx_version() const override { return ptx; }
  cudaStream_t stream() override { return s; }
  void* alloc(size_t bytes, mgpu::memory_space_t space) override {
    void* p = nullptr;
    if (space == mgpu::memory_space_device) {
      if (cudaMallocAsync(&p, std::max<size_t>(bytes, 16), s) != cudaSuccess)
        throw std::bad_alloc();
    } else {
      p = std::malloc(std::max<size_t>(bytes, 16));
      if (!p) throw std::bad_alloc();
    }
    return p;
  }
  void free(void* p, mgpu::memory_space_t space) override {
    if (!p) return;
    if (space == mgpu::memory_space_device)
      cudaFreeAsync(p, s);
    else
      std::free(p);
  }
  void synchronize() override {
    cudaError_t err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  }
  cudaEvent_t event() override { return nullptr; }
  void timer_begin() override {}
  double timer_end() override { return 0.0; }
};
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
      ContextManager&, int poses, int groups, F f) {
    int n = score::common::checked_dispatch_product(
        poses, groups, "CUDA workgroups");
    if (n > 0)
      detail::kernel_workgroups<Launch, detail::TuMathTag>
          <<<n, Launch::sm_ptx::nt, 0, detail::tu_cuda_stream()>>>(f);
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
  static void foreach_independent_workgroup(ContextManager& ctx, int n, F f) {
    foreach_workgroup<Launch>(ctx, n, f);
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
    mgpu::mem_to_shared<N, Width>(src, threadIdx.x, n, dst, false);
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
    for (int i = threadIdx.x; i < n; i += N) dst[i] = static_cast<T>(src[i]);
  }
  template <int N, typename F, Device LaneD = Device::CUDA>
  __device__ static void for_each_in_workgroup(
      F f, score::common::WorkgroupLane<LaneD> = {}) {
    f(threadIdx.x);
  }
  template <
      int N,
      typename T,
      typename Shared,
      typename Op,
      Device LaneD = Device::CUDA>
  __device__ static T reduce_in_workgroup(
      T v, Shared& s, Op op, score::common::WorkgroupLane<LaneD> = {}) {
    return mgpu::cta_reduce_t<N, T>().reduce(threadIdx.x, v, s.reduce, N, op);
  }
  template <Device LaneD = Device::CUDA>
  __device__ static void synchronize_workgroup(
      score::common::WorkgroupLane<LaneD> = {}) {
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
    static constexpr int kMaxDevices = 32;
    void* dev_buf[kMaxDevices] = {};
    void* host_buf = nullptr;
    ~ScalarD2HScratch() {
      int prev_dev = -1;
      bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (int d = 0; d < kMaxDevices; ++d) {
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
    T* device_slot() {
      int dev = 0;
      if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices)
        throw std::runtime_error("Invalid CUDA device for scalar staging");
      if (!dev_buf[dev]) {
        if (cudaMalloc(&dev_buf[dev], 16) != cudaSuccess)
          throw std::bad_alloc();
      }
      return static_cast<T*>(dev_buf[dev]);
    }
    template <typename T>
    T* host_slot() {
      if (!host_buf) {
        if (cudaMallocHost(&host_buf, 16) != cudaSuccess)
          throw std::bad_alloc();
      }
      return static_cast<T*>(host_buf);
    }
  };
  static ScalarD2HScratch& scalar_scratch() {
    thread_local ScalarD2HScratch s;
    return s;
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static T scan_and_return_total(
      ContextManager&, const T* src, T* dst, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t s = detail::tu_cuda_stream();
    detail::KernelMgpuContext mctx(s);
    auto& scratch = scalar_scratch();
    T* dev_total = scratch.template device_slot<T>();
    T* host_total = scratch.template host_slot<T>();
    constexpr auto kind = (Scan == tmol::portable::scan_type::inclusive)
                              ? mgpu::scan_type_inc
                              : mgpu::scan_type_exc;
    mgpu::scan<kind>(src, n, dst, op, dev_total, mctx);
    cudaError_t err = cudaMemcpyAsync(
        host_total, dev_total, sizeof(T), cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return *host_total;
  }

  template <typename T, typename Op>
  static T reduce(ContextManager&, const T* src, int n, Op op) {
    static_assert(sizeof(T) <= 16);
    if (n <= 0) return T{};
    cudaStream_t s = detail::tu_cuda_stream();
    detail::KernelMgpuContext mctx(s);
    auto& scratch = scalar_scratch();
    T* dev_total = scratch.template device_slot<T>();
    T* host_total = scratch.template host_slot<T>();
    mgpu::reduce(src, n, dev_total, op, mctx);
    cudaError_t err = cudaMemcpyAsync(
        host_total, dev_total, sizeof(T), cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return *host_total;
  }

  template <typename Offset, typename Int>
  static void load_balance_into(
      ContextManager&, int total, const Offset* offsets, int gens, Int* out) {
    if (total <= 0) return;
    detail::KernelMgpuContext mctx(detail::tu_cuda_stream());
    score::common::load_balancing_search_into_cuda(
        total, offsets, gens, out, mctx);
  }

  template <tmol::portable::scan_type Scan, typename T, typename Op>
  static void scan(ContextManager&, const T* src, T* dst, int n, Op op) {
    if (n <= 0) return;
    detail::KernelMgpuContext mctx(detail::tu_cuda_stream());
    constexpr auto kind = (Scan == tmol::portable::scan_type::inclusive)
                              ? mgpu::scan_type_inc
                              : mgpu::scan_type_exc;
    mgpu::scan<kind>(src, n, dst, op, mgpu::discard_iterator_t<T>(), mctx);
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
    detail::KernelMgpuContext mctx(detail::tu_cuda_stream());
    score::common::segmented_scan_into_cuda<Scan>(
        mctx, src, starts, dst, count, segments, op, id, ws);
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
    if (n <= 1) return;
    detail::KernelMgpuContext mctx(detail::tu_cuda_stream());
    mgpu::segmented_sort(keys, n, starts, n_segs, comp, mctx);
  }

  static void synchronize_device() {
    cudaError_t err = cudaStreamSynchronize(detail::tu_cuda_stream());
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  }
};
#endif

}  // namespace tmol::kernels
