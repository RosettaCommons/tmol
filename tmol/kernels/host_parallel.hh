// Synchronous host dispatch. Each callback owns a disjoint half-open range.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace tmol::kernels::detail {

using ParallelRangeBody = void (*)(void*, int, int);
using ParallelChunksFn =
    void (*)(void*, int count, int threads, ParallelRangeBody, void*);

struct HostParallelHook {
  ParallelChunksFn fn = nullptr;
  void* ctx = nullptr;
  int num_threads = 1;
};

inline HostParallelHook& tu_host_parallel() {
  thread_local HostParallelHook hook;
  return hook;
}

inline int host_parallel_threads() {
  auto hook = tu_host_parallel();
  return hook.fn ? std::max(1, hook.num_threads) : 1;
}

struct HostParallelScope {
  HostParallelHook prev;
  explicit HostParallelScope(HostParallelHook hook)
      : prev(std::exchange(tu_host_parallel(), hook)) {}
  HostParallelScope(const HostParallelScope&) = delete;
  HostParallelScope& operator=(const HostParallelScope&) = delete;
  ~HostParallelScope() { tu_host_parallel() = prev; }
};

template <typename RangeFn>
inline void run_host_parallel(int count, int min_parallel, RangeFn&& body) {
  auto hook = tu_host_parallel();
  if (count <= 0) return;
  if (!hook.fn || count < min_parallel || hook.num_threads <= 1) {
    body(0, count);
    return;
  }
  auto thunk = [](void* raw, int b, int e) {
    (*static_cast<std::remove_reference_t<RangeFn>*>(raw))(b, e);
  };
  hook.fn(hook.ctx, count, hook.num_threads, thunk, &body);
}

// Eager callers without a framework thread pool use the calling thread for
// the last range. Join every started worker even if a later launch throws.
struct ThreadExecutor {
  int64_t threads;

  template <class Fn>
  void operator()(int64_t begin, int64_t end, int64_t grain, Fn body) const {
    if (end <= begin) return;
    if (begin < 0 || grain <= 0)
      throw std::invalid_argument("invalid parallel range or grain size");
    int64_t count = end - begin;
    int64_t chunks = std::min(threads, (count - 1) / grain + 1);
    if (chunks <= 1) {
      body(begin, end);
      return;
    }
    struct Worker {
      std::thread thread;
      std::exception_ptr error;
    };
    std::vector<Worker> workers(size_t(chunks - 1));
    std::exception_ptr error;
    try {
      int64_t width = count / chunks, extra = count % chunks;
      for (auto& worker : workers) {
        int64_t next = begin + width + (extra-- > 0);
        worker.thread = std::thread([&body, &worker, begin, next] {
          try {
            body(begin, next);
          } catch (...) {
            worker.error = std::current_exception();
          }
        });
        begin = next;
      }
      body(begin, end);
    } catch (...) {
      error = std::current_exception();
    }
    for (auto& worker : workers) {
      if (worker.thread.joinable()) worker.thread.join();
      if (!error) error = worker.error;
    }
    if (error) std::rethrow_exception(error);
  }
};

inline int eager_host_thread_count() {
  int hw = int(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
  if (char const* env = std::getenv("OMP_NUM_THREADS")) {
    char* end = nullptr;
    long req = std::strtol(env, &end, 10);
    if (end != env && req > 0) {
      return int(std::clamp<long>(req, 1, hw));
    }
  }
  return hw;
}

inline HostParallelHook eager_host_parallel() {
  auto run =
      [](void*, int count, int threads, ParallelRangeBody body, void* ctx) {
        ThreadExecutor{threads}(
            0, count, 1, [=](int b, int e) { body(ctx, b, e); });
      };
  return {run, nullptr, eager_host_thread_count()};
}

}  // namespace tmol::kernels::detail
