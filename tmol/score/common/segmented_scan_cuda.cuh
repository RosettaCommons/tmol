#pragma once
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime_api.h>
#include <cub/block/block_scan.cuh>
#include <tmol/score/common/segmented_scan_workspace.hh>
#include <tmol/utility/portable/reduce_ops.hh>

namespace tmol::score::common {
namespace segscan_detail {

constexpr int kSegScanThreads = 128;
constexpr int kSegScanItems = 4;
constexpr int kSegScanTile = kSegScanThreads * kSegScanItems;
constexpr int kSpineThreads = 256;
constexpr int kSpineItems = 4;
constexpr int kSpineTile = kSpineThreads * kSpineItems;

template <typename T>
struct FlaggedVal {
  T val;
  int flag;
};

template <typename T, typename Op>
struct FlaggedOp {
  Op op;
  __device__ __forceinline__ FlaggedVal<T> operator()(
      const FlaggedVal<T>& a, const FlaggedVal<T>& b) const {
    return {b.flag ? b.val : op(a.val, b.val), a.flag | b.flag};
  }
};

template <typename Int>
__device__ __forceinline__ int lower_bound_starts(
    const Int* __restrict__ starts, int segments, int target) {
  int lo = 0, hi = segments;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (int(starts[mid]) < target)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

template <bool Inclusive, typename T, typename Int, typename Op>
__global__ void k_segscan_upsweep(
    const T* __restrict__ source,
    const Int* __restrict__ starts,
    T* __restrict__ destination,
    int count,
    int segments,
    int n_ctas,
    T* __restrict__ carry,
    int* __restrict__ codes,
    Op op,
    T identity) {
  using BlockScanT = cub::BlockScan<FlaggedVal<T>, kSegScanThreads>;
  __shared__ typename BlockScanT::TempStorage s_scan;
  __shared__ uint8_t s_head[kSegScanTile];
  __shared__ int s_bounds[2];
  __shared__ T s_tail[kSegScanThreads];

  int const tid = threadIdx.x;
  int const cta = blockIdx.x;
  int const cta_begin = cta * kSegScanTile;
  int const tile_n = min(kSegScanTile, count - cta_begin);

  for (int i = tid; i < kSegScanTile; i += kSegScanThreads) s_head[i] = 0;
  if (tid == 0) {
    s_bounds[0] = lower_bound_starts(starts, segments, cta_begin);
    s_bounds[1] = lower_bound_starts(starts, segments, cta_begin + tile_n);
  }
  __syncthreads();

  for (int s = s_bounds[0] + tid; s < s_bounds[1]; s += kSegScanThreads) {
    int pos = int(starts[s]) - cta_begin;
    if (pos >= 0 && pos < tile_n) s_head[pos] = 1;
  }
  if (cta == 0 && tid == 0 && tile_n > 0) s_head[0] = 1;
  __syncthreads();

  FlaggedVal<T> items[kSegScanItems];
#pragma unroll
  for (int k = 0; k < kSegScanItems; ++k) {
    int const local = tid * kSegScanItems + k;
    if (local < tile_n) {
      int const h = int(s_head[local]);
      T const v = source[cta_begin + local];
      items[k] = {h ? op(identity, v) : v, h};
    } else {
      items[k] = {identity, 0};
    }
  }

  FlaggedVal<T> block_agg;
  BlockScanT(s_scan).InclusiveScan(
      items, items, FlaggedOp<T, Op>{op}, block_agg);

  if (n_ctas > 1 && tid == 0) {
    carry[cta] = block_agg.val;
    codes[cta] = block_agg.flag;
  }

  if constexpr (Inclusive) {
#pragma unroll
    for (int k = 0; k < kSegScanItems; ++k) {
      int const local = tid * kSegScanItems + k;
      if (local < tile_n) destination[cta_begin + local] = items[k].val;
    }
  } else {
    s_tail[tid] = items[kSegScanItems - 1].val;
    __syncthreads();
    T const prev_left = (tid > 0) ? s_tail[tid - 1] : identity;
#pragma unroll
    for (int k = 0; k < kSegScanItems; ++k) {
      int const local = tid * kSegScanItems + k;
      if (local < tile_n) {
        T const prev = (k == 0) ? prev_left : items[k - 1].val;
        destination[cta_begin + local] = s_head[local] ? identity : prev;
      }
    }
  }
}

template <typename T, typename Op>
__global__ void k_segscan_spine(
    int n_ctas,
    T* __restrict__ carry,
    int* __restrict__ codes,
    Op op,
    T identity) {
  using BlockScanT = cub::BlockScan<FlaggedVal<T>, kSpineThreads>;
  __shared__ typename BlockScanT::TempStorage s_scan;
  __shared__ FlaggedVal<T> s_running;

  int const tid = threadIdx.x;
  FlaggedOp<T, Op> const fop{op};
  if (tid == 0) s_running = {identity, 1};
  __syncthreads();

  for (int base = 0; base < n_ctas; base += kSpineTile) {
    FlaggedVal<T> items[kSpineItems];
#pragma unroll
    for (int k = 0; k < kSpineItems; ++k) {
      int const idx = base + tid * kSpineItems + k;
      if (idx < n_ctas) {
        items[k] = {carry[idx], codes[idx]};
      } else {
        items[k] = {identity, 0};
      }
    }
    if (tid == 0 && base > 0) {
      items[0] = fop(s_running, items[0]);
    }
    FlaggedVal<T> chunk_agg;
    BlockScanT(s_scan).InclusiveScan(items, items, fop, chunk_agg);
#pragma unroll
    for (int k = 0; k < kSpineItems; ++k) {
      int const idx = base + tid * kSpineItems + k;
      if (idx < n_ctas) {
        carry[idx] = items[k].val;
        codes[idx] = items[k].flag;
      }
    }
    if (tid == 0) s_running = chunk_agg;
    __syncthreads();
  }
}

template <bool Inclusive, typename T, typename Int, typename Op>
__global__ void k_segscan_downsweep(
    const Int* __restrict__ starts,
    T* __restrict__ destination,
    int count,
    int segments,
    const T* __restrict__ carry,
    Op op) {
  __shared__ int s_first_head;
  int const tid = threadIdx.x;
  int const cta = blockIdx.x + 1;
  int const cta_begin = cta * kSegScanTile;
  int const tile_n = min(kSegScanTile, count - cta_begin);

  if (tid == 0) {
    int const s_lo = lower_bound_starts(starts, segments, cta_begin);
    int first = tile_n;
    if (s_lo < segments) {
      int const pos = int(starts[s_lo]) - cta_begin;
      if (pos < first) first = pos;
    }
    s_first_head = first;
  }
  __syncthreads();

  int const first_head = s_first_head;
  if (first_head <= 0) return;

  T const prefix = carry[cta - 1];
  for (int local = tid; local < first_head; local += kSegScanThreads) {
    if (!Inclusive && local == 0) {
      destination[cta_begin] = prefix;
    } else {
      destination[cta_begin + local] =
          op(prefix, destination[cta_begin + local]);
    }
  }
}

}  // namespace segscan_detail

// Canonical segmented scan with caller-owned CUDA scratch and stream.
// Zero dynamic allocations and zero host synchronization (CUDA-Graph safe).
template <portable::scan_type Scan, typename T, typename Int, typename Op>
void segmented_scan_into_cuda(
    cudaStream_t stream,
    const T* source,
    const Int* starts,
    T* destination,
    int count,
    int segments,
    Op op,
    T identity,
    SegmentedScanWorkspace<T, Device::CUDA> workspace) {
  if (count < 0 || segments < 0)
    throw std::invalid_argument("Negative segmented-scan extent");
  if (count == 0) return;
  int const n_ctas =
      (count + segscan_detail::kSegScanTile - 1) / segscan_detail::kSegScanTile;
  if (n_ctas > 1
      && (workspace.carry.size(0) < n_ctas || workspace.codes.size(0) < n_ctas))
    throw std::invalid_argument("Insufficient segmented-scan workspace");

  constexpr bool kInclusive = (Scan == portable::scan_type::inclusive);
  segscan_detail::k_segscan_upsweep<kInclusive, T, Int, Op>
      <<<n_ctas, segscan_detail::kSegScanThreads, 0, stream>>>(
          source,
          starts,
          destination,
          count,
          segments,
          n_ctas,
          workspace.carry.data(),
          workspace.codes.data(),
          op,
          identity);
  if (n_ctas > 1) {
    segscan_detail::k_segscan_spine<T, Op>
        <<<1, segscan_detail::kSpineThreads, 0, stream>>>(
            n_ctas,
            workspace.carry.data(),
            workspace.codes.data(),
            op,
            identity);
    segscan_detail::k_segscan_downsweep<kInclusive, T, Int, Op>
        <<<n_ctas - 1, segscan_detail::kSegScanThreads, 0, stream>>>(
            starts, destination, count, segments, workspace.carry.data(), op);
  }
}

}  // namespace tmol::score::common
