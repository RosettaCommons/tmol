#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#endif

namespace tmol::score::common {

// Map each work item to its generator using exclusive offsets. Callers own
// storage and validate the nondecreasing offsets starting at zero. Empty
// generators are permitted anywhere. No framework allocation is performed.
template <typename Offset, typename Int>
void load_balancing_search_into_cpu(
    int n_work_units_total,
    Offset const* offsets,
    int n_generators,
    Int* output) {
  for (int i = 0; i < n_generators; ++i) {
    int64_t i_offset = offsets[i];
    int64_t i_n_work_units =
        (i + 1 == n_generators ? n_work_units_total : offsets[i + 1])
        - i_offset;
    for (int64_t j = 0; j < i_n_work_units; ++j) {
      output[i_offset + j] = i;
    }
  }
}

inline int64_t checked_load_balance_extent(
    int total, int generators, int spacing = 1) {
  if (total < 0 || generators < 0 || (total > 0 && generators == 0))
    throw std::invalid_argument("invalid load-balancing extent");
  if (spacing <= 0)
    throw std::invalid_argument("unsupported load-balancing PTX version");
  int64_t const combined = int64_t(total) + generators;
  int const last_tile_end = std::numeric_limits<int>::max() / spacing * spacing;
  if (total && combined > last_tile_end)
    throw std::overflow_error(
        "load-balancing launch exceeds int32; reduce the packing batch size");
  return combined;
}

#ifdef __CUDACC__
namespace detail {

template <typename Offset>
__device__ __forceinline__ int upper_bound_offset(
    Offset const* __restrict__ offsets, int lo, int hi, int key) {
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (offsets[mid] <= static_cast<Offset>(key)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename Offset, typename Int>
__global__ void k_load_balance_search(
    int total,
    Offset const* __restrict__ offsets,
    int generators,
    Int* __restrict__ output) {
  __shared__ int s_bounds[2];
  int const block_start = blockIdx.x * blockDim.x;
  int const block_end = min(total - 1, block_start + int(blockDim.x) - 1);
  if (threadIdx.x == 0) {
    s_bounds[0] = upper_bound_offset(offsets, 0, generators, block_start) - 1;
  }
  if (threadIdx.x == 1 || (blockDim.x == 1 && threadIdx.x == 0)) {
    s_bounds[1] = upper_bound_offset(offsets, 0, generators, block_end);
  }
  __syncthreads();

  int const k = block_start + threadIdx.x;
  if (k < total) {
    int const lo = max(0, s_bounds[0]);
    int const hi = min(generators, s_bounds[1]);
    int const gen = upper_bound_offset(offsets, lo, hi, k) - 1;
    output[k] = static_cast<Int>(gen);
  }
}

}  // namespace detail

// Zero-allocation, CUDA-Graph-safe load balancing search on a CUDA stream.
template <typename Offset, typename Int>
void load_balancing_search_into_cuda_stream(
    int total,
    Offset const* offsets,
    int generators,
    Int* output,
    cudaStream_t stream) {
  checked_load_balance_extent(total, generators, 1);
  if (total == 0) return;
  constexpr int kThreads = 256;
  int const blocks = (total + kThreads - 1) / kThreads;
  detail::k_load_balance_search<Offset, Int>
      <<<blocks, kThreads, 0, stream>>>(total, offsets, generators, output);
}
#endif

}  // namespace tmol::score::common
