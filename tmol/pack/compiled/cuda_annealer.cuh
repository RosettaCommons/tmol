#pragma once
#include <tmol/pack/compiled/cuda_annealer_workspace.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace tmol::pack::compiled {

template <typename T>
__device__ __forceinline__ T warp_sum(
    cooperative_groups::thread_block_tile<32> g, T val) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) val += g.shfl_down(val, offset);
  return g.shfl(val, 0);
}

template <tmol::Device D, typename Int, typename Real>
struct CudaInteractionGraph {
 public:
  TView<Int, 1, D> pose_n_res_;
  TView<Int, 1, D> pose_n_rotamers_;
  TView<Int, 1, D> pose_rotamer_offset_;
  TView<Int, 2, D> n_rotamers_for_res_;
  TView<Int, 2, D> oneb_offsets_;
  TView<Int, 1, D> res_for_rot_;
  int32_t chunk_size_;
  TView<int64_t, 1, D> neighbor_row_offsets_;
  TView<int32_t, 1, D> neighbor_blocks_;
  TView<int64_t, 1, D> neighbor_chunk_offset_offsets_;
  TView<int32_t, 1, D> reverse_neighbor_chunk_offset_offsets_;
  TView<int64_t, 1, D> chunk_offsets_;
  TView<Real, 1, D> energy1b_;
  TView<Real, 1, D> energy2b_;

  __device__ int n_res(int pose) const { return pose_n_res_[pose]; }
  __device__ int n_rotamers(int pose) const { return pose_n_rotamers_[pose]; }
  __device__ int max_n_res() const { return n_rotamers_for_res_.size(1); }
};

namespace annealer_detail {

inline const cudaDeviceProp& cached_device_props() {
  constexpr int kMaxDevices = 64;
  static cudaDeviceProp cached[kMaxDevices];
  static std::once_flag flags[kMaxDevices];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices)
    throw std::runtime_error("Invalid CUDA device for annealer");
  std::call_once(flags[dev], [dev]() {
    if (cudaGetDeviceProperties(&cached[dev], dev) != cudaSuccess)
      throw std::runtime_error("cudaGetDeviceProperties failed in annealer");
  });
  return cached[dev];
}

// Compact raw-pointer graph view to cut kernel parameter size, stride math,
// and register pressure in hot annealing loops.
template <typename Energy2bT = float>
struct AnnealerGraphView {
  int32_t const* __restrict__ pose_n_res;
  int32_t const* __restrict__ pose_n_rotamers;
  int32_t const* __restrict__ pose_rotamer_offset;
  int32_t const* __restrict__ n_rotamers_for_res;
  int32_t const* __restrict__ oneb_offsets;
  int32_t const* __restrict__ res_for_rot;
  int64_t const* __restrict__ neighbor_row_offsets;
  int32_t const* __restrict__ neighbor_blocks;
  int64_t const* __restrict__ neighbor_chunk_offset_offsets;
  int32_t* __restrict__ reverse_offsets;
  int64_t const* __restrict__ chunk_offsets;
  float const* __restrict__ energy1b;
  Energy2bT const* __restrict__ energy2b;
  int32_t max_n_res;
  int32_t chunk_size;
};

template <typename Energy2bT>
__device__ __forceinline__ float load_energy2b(
    Energy2bT const* __restrict__ ptr, int64_t idx) {
  if constexpr (std::is_same_v<Energy2bT, float>) {
    return __ldg(ptr + idx);
  } else if constexpr (std::is_same_v<Energy2bT, __nv_bfloat16>) {
    return __bfloat162float(__ldg(ptr + idx));
  } else if constexpr (std::is_same_v<Energy2bT, __half>) {
    return __half2float(__ldg(ptr + idx));
  } else {
    return static_cast<float>(__ldg(ptr + idx));
  }
}

// Per-pose read-only residue metadata (oneb offset, rotamer count, neighbor
// CSR row bounds), read through the read-only global cache.
struct GlobalResMeta {
  int32_t const* __restrict__ oneb;
  int32_t const* __restrict__ nrot;
  int64_t const* __restrict__ row_offsets;  // neighbor_row_offsets + row_base

  __device__ __forceinline__ int oneb_at(int r) const { return __ldg(oneb + r); }
  __device__ __forceinline__ int nrot_at(int r) const { return __ldg(nrot + r); }
  __device__ __forceinline__ int32_t row_begin(int r) const {
    return static_cast<int32_t>(__ldg(row_offsets + r));
  }
  __device__ __forceinline__ int32_t row_end(int r) const {
    return static_cast<int32_t>(__ldg(row_offsets + r + 1));
  }
};

template <typename Energy2bT>
__device__ __forceinline__ GlobalResMeta global_res_meta(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int pose,
    int32_t const* __restrict__ nrot_ptr) {
  int const row_base = pose * g_ig.max_n_res;
  return {
      g_ig.oneb_offsets + row_base,
      nrot_ptr,
      g_ig.neighbor_row_offsets + row_base};
}

// Same metadata preloaded into shared memory (row offsets narrowed to the
// int32 every consumer already casts to), bitwise identical values.
struct SharedResMeta {
  int32_t const* oneb;
  int32_t const* nrot;
  int32_t const* row_offsets;  // [n_res + 1]

  __device__ __forceinline__ int oneb_at(int r) const { return oneb[r]; }
  __device__ __forceinline__ int nrot_at(int r) const { return nrot[r]; }
  __device__ __forceinline__ int32_t row_begin(int r) const {
    return row_offsets[r];
  }
  __device__ __forceinline__ int32_t row_end(int r) const {
    return row_offsets[r + 1];
  }
};

template <int N>
struct ResMetaCache {
  int32_t oneb[N];
  int32_t nrot[N];
  int32_t row_offsets[N + 1];
};

template <>
struct ResMetaCache<0> {
  int32_t dummy[1];
};

// Lightweight counter-based Philox4x32-10 RNG (no 64-byte cuRAND state struct,
// random-access counter evaluation for speculative multi-warp lookahead).
struct PhiloxStream {
  uint32_t key0;
  uint32_t key1;
  uint32_t seq;
  uint64_t ctr;

  __device__ __forceinline__ void init(
      uint64_t seed, uint32_t sequence, uint64_t offset) {
    key0 = static_cast<uint32_t>(seed);
    key1 = static_cast<uint32_t>(seed >> 32);
    seq = sequence;
    ctr = offset;
  }

  __device__ __forceinline__ uint4 at(uint64_t c_val) const {
    uint4 c;
    c.x = static_cast<uint32_t>(c_val);
    c.y = static_cast<uint32_t>(c_val >> 32);
    c.z = seq;
    c.w = 0u;
    uint2 k{key0, key1};
    return curand_Philox4x32_10(c, k);
  }
};

__device__ __forceinline__ float u32_to_uniform(uint32_t u) {
  return static_cast<float>(u) * 2.3283064365386963e-10f
         + 1.1641532182693481e-10f;
}

__device__ __forceinline__ int u32_in_range(uint32_t u, int n) {
  return static_cast<int>(__umulhi(u, static_cast<uint32_t>(n)));
}

// 4-round cycle-walking Feistel bijection over [0, n). Visits every index
// in [0, n) exactly once with zero global memory reads/writes and zero
// workspace allocation.
__device__ __forceinline__ uint32_t feistel_round_fn(
    uint32_t x, uint32_t k, uint32_t mask) {
  uint32_t h = (x ^ k) * 0x27d4eb2du;
  h ^= h >> 15;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  return h & mask;
}

__device__ __forceinline__ uint32_t feistel_permute(
    uint32_t idx, uint32_t n, uint4 keys) {
  if (n <= 1u) return 0u;
  int const hb = 32 - __clz(n - 1u);
  int const half = (hb + 1) >> 1;
  uint32_t const mask = (1u << half) - 1u;
  uint32_t x = idx;
  do {
    uint32_t L = x >> half;
    uint32_t R = x & mask;
    uint32_t t;
    t = L ^ feistel_round_fn(R, keys.x, mask);
    L = R;
    R = t;
    t = L ^ feistel_round_fn(R, keys.y, mask);
    L = R;
    R = t;
    t = L ^ feistel_round_fn(R, keys.z, mask);
    L = R;
    R = t;
    t = L ^ feistel_round_fn(R, keys.w, mask);
    L = R;
    R = t;
    x = (L << half) | R;
  } while (x >= n);
  return x;
}

struct StridedOffsetIterator {
  using iterator_category = std::random_access_iterator_tag;
  using value_type = int;
  using difference_type = std::ptrdiff_t;
  using pointer = const int*;
  using reference = int;

  int stride;
  int offset = 0;

  __host__ __device__ __forceinline__ int operator[](difference_type i) const {
    return (offset + static_cast<int>(i)) * stride;
  }
  __host__ __device__ __forceinline__ int operator*() const { return (*this)[0]; }
  __host__ __device__ __forceinline__ StridedOffsetIterator
  operator+(difference_type n) const {
    return {stride, offset + static_cast<int>(n)};
  }
  __host__ __device__ __forceinline__ StridedOffsetIterator& operator+=(
      difference_type n) {
    offset += static_cast<int>(n);
    return *this;
  }
  __host__ __device__ __forceinline__ StridedOffsetIterator
  operator-(difference_type n) const {
    return {stride, offset - static_cast<int>(n)};
  }
  __host__ __device__ __forceinline__ StridedOffsetIterator& operator-=(
      difference_type n) {
    offset -= static_cast<int>(n);
    return *this;
  }
  __host__ __device__ __forceinline__ difference_type
  operator-(const StridedOffsetIterator& other) const {
    return static_cast<difference_type>(offset - other.offset);
  }
};

template <typename KeyT>
__device__ __forceinline__ KeyT sort_oob_sentinel() {
  if constexpr (std::is_same_v<KeyT, float>) {
    return __uint_as_float(0x7fffffffu);
  } else {
    return __longlong_as_double(0x7fffffffffffffffLL);
  }
}

template <typename KeyT, int NT, int IPT>
__global__ void k_annealer_block_radix_sort(
    KeyT* __restrict__ scores,
    int32_t* __restrict__ sorted,
    int trajectories) {
  using SortT = cub::BlockRadixSort<KeyT, NT, IPT, int32_t>;
  __shared__ typename SortT::TempStorage s_sort;

  int const pose = blockIdx.x;
  int const base = pose * trajectories;
  KeyT const sentinel = sort_oob_sentinel<KeyT>();

  KeyT keys[IPT];
  int32_t vals[IPT];
#pragma unroll
  for (int k = 0; k < IPT; ++k) {
    int const idx = threadIdx.x * IPT + k;
    if (idx < trajectories) {
      keys[k] = scores[base + idx];
      vals[k] = idx;
    } else {
      keys[k] = sentinel;
      vals[k] = INT32_MAX;
    }
  }

  SortT(s_sort).Sort(keys, vals);

#pragma unroll
  for (int k = 0; k < IPT; ++k) {
    int const idx = threadIdx.x * IPT + k;
    if (idx < trajectories) {
      scores[base + idx] = keys[k];
      sorted[base + idx] = vals[k];
    }
  }
}

template <typename KeyT>
void sort_annealer_trajectories(
    cudaStream_t stream,
    KeyT* scores,
    int32_t* sorted,
    int n_poses,
    int trajectories,
    void* sort_data,
    int64_t sort_bytes) {
  if (n_poses <= 0 || trajectories <= 1) return;
  if (trajectories <= 512) {
    k_annealer_block_radix_sort<KeyT, 128, 4>
        <<<n_poses, 128, 0, stream>>>(scores, sorted, trajectories);
    return;
  }
  if (trajectories <= 2048) {
    k_annealer_block_radix_sort<KeyT, 256, 8>
        <<<n_poses, 256, 0, stream>>>(scores, sorted, trajectories);
    return;
  }

  int64_t const count = int64_t(n_poses) * trajectories;
  auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
  size_t const keys_alt_bytes = align256(size_t(count) * sizeof(KeyT));
  size_t const vals_alt_bytes = align256(size_t(count) * sizeof(int32_t));
  StridedOffsetIterator begin_it{trajectories, 0};
  StridedOffsetIterator end_it{trajectories, 1};

  size_t temp_bytes = 0;
  cub::DoubleBuffer<KeyT> d_keys(scores, nullptr);
  cub::DoubleBuffer<int32_t> d_vals(sorted, nullptr);
  if (cub::DeviceSegmentedSort::SortPairs(
          nullptr,
          temp_bytes,
          d_keys,
          d_vals,
          count,
          n_poses,
          begin_it,
          end_it,
          stream)
      != cudaSuccess) {
    throw std::runtime_error("CUB segmented sort query failed");
  }
  size_t const total_bytes = keys_alt_bytes + vals_alt_bytes + temp_bytes;
  if (!sort_data || int64_t(total_bytes) > sort_bytes) {
    throw std::invalid_argument("CUDA annealer sort workspace is too small");
  }
  auto* base = static_cast<unsigned char*>(sort_data);
  KeyT* keys_alt = reinterpret_cast<KeyT*>(base);
  int32_t* vals_alt = reinterpret_cast<int32_t*>(base + keys_alt_bytes);
  void* temp = base + keys_alt_bytes + vals_alt_bytes;
  d_keys = cub::DoubleBuffer<KeyT>(scores, keys_alt);
  d_vals = cub::DoubleBuffer<int32_t>(sorted, vals_alt);
  if (cub::DeviceSegmentedSort::SortPairs(
          temp,
          temp_bytes,
          d_keys,
          d_vals,
          count,
          n_poses,
          begin_it,
          end_it,
          stream)
      != cudaSuccess) {
    throw std::runtime_error("CUB segmented sort failed");
  }
  if (d_keys.Current() != scores) {
    cudaMemcpyAsync(
        scores,
        d_keys.Current(),
        size_t(count) * sizeof(KeyT),
        cudaMemcpyDeviceToDevice,
        stream);
  }
  if (d_vals.Current() != sorted) {
    cudaMemcpyAsync(
        sorted,
        d_vals.Current(),
        size_t(count) * sizeof(int32_t),
        cudaMemcpyDeviceToDevice,
        stream);
  }
}

template <typename Energy2bT>
__global__ void k_cache_reverse_offsets(
    AnnealerGraphView<Energy2bT> g, int n_rows) {
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_rows) return;
  int const pose = row / g.max_n_res;
  int const block = row % g.max_n_res;
  int64_t const row_begin = g.neighbor_row_offsets[row];
  int64_t const row_end = g.neighbor_row_offsets[row + 1];
  for (int64_t edge = row_begin; edge < row_end; ++edge) {
    int const nb = g.neighbor_blocks[edge];
    int64_t const reverse = ig_find_edge(
        g.neighbor_row_offsets,
        g.neighbor_blocks,
        pose * g.max_n_res + nb,
        block);
    g.reverse_offsets[edge] =
        static_cast<int32_t>(g.neighbor_chunk_offset_offsets[reverse]);
  }
}

// Build the per-pose strided rotamer list for lite quench in warp-parallel
// once before Phase::high (320x smaller workspace than per-trajectory tables).
template <typename Energy2bT>
__global__ void k_build_lite_rotamers(
    AnnealerGraphView<Energy2bT> g,
    int32_t* __restrict__ lite_rotamers,
    int32_t* __restrict__ lite_counts,
    int64_t lite_stride) {
  int const pose = blockIdx.x;
  int const lane = threadIdx.x;
  int const n_res = g.pose_n_res[pose];
  int const n_rot = g.pose_n_rotamers[pose];
  if (n_res <= 0 || n_rot <= 0) {
    if (!lane) lite_counts[pose] = 0;
    return;
  }
  int32_t* out = lite_rotamers + int64_t(pose) * lite_stride;
  int const base_row = pose * g.max_n_res;
  int total = 0;
  for (int base = 0; base < n_res; base += 32) {
    int const i = base + lane;
    int const count = (i < n_res) ? g.n_rotamers_for_res[base_row + i] : 0;
    int const n_i =
        (count > 0)
            ? ((count - 1) / FunnelSchedule::quench_lite_stride + 1)
            : 0;
    int prefix = n_i;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int const other = __shfl_up_sync(0xffffffffu, prefix, off);
      if (lane >= off) prefix += other;
    }
    int const start = total + prefix - n_i;
    total += __shfl_sync(0xffffffffu, prefix, 31);
    if (n_i > 0) {
      int const oneb_off = g.oneb_offsets[base_row + i];
      for (int k = 0; k < n_i; ++k) {
        out[start + k] = oneb_off + k * FunnelSchedule::quench_lite_stride;
      }
    }
  }
  if (!lane) lite_counts[pose] = total;
}

template <typename Energy2bT>
__global__ void k_final_reindexing(
    AnnealerGraphView<Energy2bT> g,
    double const* __restrict__ final_scores,
    int32_t const* __restrict__ sorted_fullquench_traj,
    int32_t const* __restrict__ scratch,
    int64_t scratch_pose_stride,
    int64_t scratch_traj_stride,
    TView<float, 2, Device::CUDA> scores_fullquench,
    TView<int32_t, 3, Device::CUDA> rotamer_assignments_final,
    int n_fullquench_traj,
    int n_threads) {
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_threads) return;
  int const lane = tid & 31;
  int const pose = (tid >> 5) / n_fullquench_traj;
  int const traj = (tid >> 5) % n_fullquench_traj;
  if (!lane) {
    scores_fullquench[pose][traj] =
        static_cast<float>(final_scores[pose * n_fullquench_traj + traj]);
  }
  if (!g.pose_n_rotamers[pose]) return;
  int const source = sorted_fullquench_traj[pose * n_fullquench_traj + traj];
  int32_t const* src =
      scratch + pose * scratch_pose_stride + source * scratch_traj_stride;
  int const n_res = g.pose_n_res[pose];
  for (int i = lane; i < n_res; i += 32) {
    rotamer_assignments_final[pose][traj][i] = src[i];
  }
}

template <int ChunkSize, typename Sum, typename Energy2bT, typename Meta>
__device__ __forceinline__ Sum total_energy_stride(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    int rank,
    int stride,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  Sum totalE = 0;

  for (int i = rank; i < n_res; i += stride) {
    int const irot_local = cur_ptr[i];
    int const irot_global = irot_local + meta.oneb_at(i);
    totalE += static_cast<Sum>(__ldg(g_ig.energy1b + irot_global));
  }

  for (int i = rank; i < n_res; i += stride) {
    int const irot_local = cur_ptr[i];
    auto const a =
        ig_chunk_fast<ChunkSize>(irot_local, meta.nrot_at(i), chunk_size);
    int32_t const edge_begin = meta.row_begin(i);
    int32_t const edge_end = meta.row_end(i);
    for (int32_t edge = edge_begin; edge < edge_end; ++edge) {
      int const j = __ldg(g_ig.neighbor_blocks + edge);
      if (j <= i) continue;
      auto const b =
          ig_chunk_fast<ChunkSize>(cur_ptr[j], meta.nrot_at(j), chunk_size);
      int64_t const pair_idx =
          __ldg(g_ig.neighbor_chunk_offset_offsets + edge)
          + static_cast<int64_t>(a.index) * b.count + b.index;
      int64_t const offset = __ldg(g_ig.chunk_offsets + pair_idx);
      if (offset >= 0) {
        totalE += static_cast<Sum>(load_energy2b(
            g_ig.energy2b, offset + a.offset * b.size + b.offset));
      }
    }
  }
  return totalE;
}

template <int ChunkSize, typename Sum, typename Energy2bT, typename Meta>
__device__ __forceinline__ Sum total_energy_parallel(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<32> g,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta) {
  Sum const partial = total_energy_stride<ChunkSize, Sum>(
      g_ig, n_res, g.thread_rank(), 32, cur_ptr, meta);
  return warp_sum(g, partial);
}

template <int ChunkSize, typename Sum, int K, typename Energy2bT, typename Meta>
__device__ __forceinline__ Sum total_energy_cta(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<32> g,
    int warp_idx,
    Sum* s_reduce,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta) {
  Sum const partial = total_energy_stride<ChunkSize, Sum>(
      g_ig, n_res, threadIdx.x, K * 32, cur_ptr, meta);
  Sum const wsum = warp_sum(g, partial);
  if (g.thread_rank() == 0) s_reduce[warp_idx] = wsum;
  __syncthreads();
  Sum total = 0;
#pragma unroll
  for (int w = 0; w < K; ++w) total += s_reduce[w];
  __syncthreads();
  return total;
}

// Single-sided two-body energy evaluation for a proposed rotamer (used when
// per-residue current two-body energies cur_res_e2b are cached in shared
// memory, cutting random chunk_offsets and energy2b DRAM fetches by 2x).
template <int ChunkSize, typename Energy2bT, typename Meta>
__device__ __forceinline__ float evaluate_move_new_e2b(
    AnnealerGraphView<Energy2bT> const& g_ig,
    cooperative_groups::thread_block_tile<32> g,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta,
    int32_t row_begin,
    int32_t row_end,
    IgChunk proposed,
    int32_t chunk_size) {
  int const tid_lane = g.thread_rank();
  float e2b_new = 0.0f;

  for (int32_t edge = row_begin + tid_lane; edge < row_end; edge += 64) {
    int32_t const edge1 = edge + 32;
    bool const has1 = (edge1 < row_end);

    int const k0 = __ldg(g_ig.neighbor_blocks + edge);
    int32_t const rev0 = __ldg(g_ig.reverse_offsets + edge);
    int k1 = 0;
    int32_t rev1 = 0;
    if (has1) {
      k1 = __ldg(g_ig.neighbor_blocks + edge1);
      rev1 = __ldg(g_ig.reverse_offsets + edge1);
    }

    auto const nb0 =
        ig_chunk_fast<ChunkSize>(cur_ptr[k0], meta.nrot_at(k0), chunk_size);
    int32_t const p_next0 = rev0 + nb0.index * proposed.count + proposed.index;

    IgChunk nb1{0, 0, 0, 0};
    int32_t p_next1 = 0;
    if (has1) {
      nb1 = ig_chunk_fast<ChunkSize>(cur_ptr[k1], meta.nrot_at(k1), chunk_size);
      p_next1 = rev1 + nb1.index * proposed.count + proposed.index;
    }

    int64_t const off_next0 = __ldg(g_ig.chunk_offsets + p_next0);
    int64_t off_next1 = -1;
    if (has1) {
      off_next1 = __ldg(g_ig.chunk_offsets + p_next1);
    }

    float const e_next0 =
        (off_next0 < 0)
            ? 0.0f
            : load_energy2b(
                  g_ig.energy2b,
                  off_next0 + nb0.offset * proposed.size + proposed.offset);
    float e_next1 = 0.0f;
    if (has1 && off_next1 >= 0) {
      e_next1 = load_energy2b(
          g_ig.energy2b,
          off_next1 + nb1.offset * proposed.size + proposed.offset);
    }
    e2b_new += e_next0 + e_next1;
  }

  return warp_sum(g, e2b_new);
}

// Recompute exact per-residue two-body energies into cur_res_e2b (in double to
// prevent cancellation drift across large clash-resolving moves) and return the
// full pose energy (energy1b + 0.5 * sum(cur_res_e2b)).
template <int ChunkSize, int K, typename Energy2bT, typename Meta>
__device__ float recompute_res_e2b_cta(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<32> g,
    int warp_idx,
    float* s_reduce,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const lane = g.thread_rank();
  double warp_total = 0.0;

  for (int r = warp_idx; r < n_res; r += K) {
    int const cur_r = cur_ptr[r];
    auto const a =
        ig_chunk_fast<ChunkSize>(cur_r, meta.nrot_at(r), chunk_size);
    int32_t const rb = meta.row_begin(r);
    int32_t const re = meta.row_end(r);
    double partial = 0.0;
    for (int32_t edge = rb + lane; edge < re; edge += 32) {
      int const k = __ldg(g_ig.neighbor_blocks + edge);
      int32_t const rev = __ldg(g_ig.reverse_offsets + edge);
      auto const nb =
          ig_chunk_fast<ChunkSize>(cur_ptr[k], meta.nrot_at(k), chunk_size);
      int32_t const p = rev + nb.index * a.count + a.index;
      int64_t const off = __ldg(g_ig.chunk_offsets + p);
      if (off >= 0) {
        partial += static_cast<double>(load_energy2b(
            g_ig.energy2b, off + nb.offset * a.size + a.offset));
      }
    }
    double const e2b_r = warp_sum(g, partial);
    if (lane == 0) {
      cur_res_e2b[r] = e2b_r;
      double const e1b_r =
          static_cast<double>(__ldg(g_ig.energy1b + meta.oneb_at(r) + cur_r));
      warp_total += e1b_r + 0.5 * e2b_r;
    }
  }
  if (lane == 0) s_reduce[warp_idx] = static_cast<float>(warp_total);
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < K; ++w) total += s_reduce[w];
  __syncthreads();
  return total;
}

template <int ChunkSize, typename Energy2bT, typename Meta>
__device__ float recompute_res_e2b_warp(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<32> g,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const lane = g.thread_rank();
  double total = 0.0;

  for (int r = 0; r < n_res; ++r) {
    int const cur_r = cur_ptr[r];
    auto const a =
        ig_chunk_fast<ChunkSize>(cur_r, meta.nrot_at(r), chunk_size);
    int32_t const rb = meta.row_begin(r);
    int32_t const re = meta.row_end(r);
    double partial = 0.0;
    for (int32_t edge = rb + lane; edge < re; edge += 32) {
      int const k = __ldg(g_ig.neighbor_blocks + edge);
      int32_t const rev = __ldg(g_ig.reverse_offsets + edge);
      auto const nb =
          ig_chunk_fast<ChunkSize>(cur_ptr[k], meta.nrot_at(k), chunk_size);
      int32_t const p = rev + nb.index * a.count + a.index;
      int64_t const off = __ldg(g_ig.chunk_offsets + p);
      if (off >= 0) {
        partial += static_cast<double>(load_energy2b(
            g_ig.energy2b, off + nb.offset * a.size + a.offset));
      }
    }
    double const e2b_r = warp_sum(g, partial);
    if (lane == 0) {
      cur_res_e2b[r] = e2b_r;
      double const e1b_r =
          static_cast<double>(__ldg(g_ig.energy1b + meta.oneb_at(r) + cur_r));
      total += e1b_r + 0.5 * e2b_r;
    }
  }
  g.sync();
  return static_cast<float>(g.shfl(total, 0));
}

// Two-sided fallback move delta evaluation when n_res > long_cache (no smem
// cur_res_e2b cache).
template <int ChunkSize, typename Energy2bT, typename Meta>
__device__ __forceinline__ float evaluate_move_delta(
    AnnealerGraphView<Energy2bT> const& g_ig,
    cooperative_groups::thread_block_tile<32> g,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta,
    int32_t row_begin,
    int32_t row_end,
    IgChunk proposed,
    IgChunk previous,
    int32_t chunk_size,
    float delta_e_lane0) {
  int const tid_lane = g.thread_rank();
  float delta_e = (tid_lane == 0) ? delta_e_lane0 : 0.0f;
  bool const same_chunk = (proposed.index == previous.index);

  for (int32_t edge = row_begin + tid_lane; edge < row_end; edge += 64) {
    int32_t const edge1 = edge + 32;
    bool const has1 = (edge1 < row_end);

    int const k0 = __ldg(g_ig.neighbor_blocks + edge);
    int32_t const rev0 = __ldg(g_ig.reverse_offsets + edge);
    int k1 = 0;
    int32_t rev1 = 0;
    if (has1) {
      k1 = __ldg(g_ig.neighbor_blocks + edge1);
      rev1 = __ldg(g_ig.reverse_offsets + edge1);
    }

    auto const nb0 =
        ig_chunk_fast<ChunkSize>(cur_ptr[k0], meta.nrot_at(k0), chunk_size);
    int32_t const p_next0 = rev0 + nb0.index * proposed.count + proposed.index;
    int32_t const p_prev0 = rev0 + nb0.index * previous.count + previous.index;

    IgChunk nb1{0, 0, 0, 0};
    int32_t p_next1 = 0;
    int32_t p_prev1 = 0;
    if (has1) {
      nb1 = ig_chunk_fast<ChunkSize>(cur_ptr[k1], meta.nrot_at(k1), chunk_size);
      p_next1 = rev1 + nb1.index * proposed.count + proposed.index;
      p_prev1 = rev1 + nb1.index * previous.count + previous.index;
    }

    int64_t const off_next0 = __ldg(g_ig.chunk_offsets + p_next0);
    int64_t const off_prev0 =
        same_chunk ? off_next0 : __ldg(g_ig.chunk_offsets + p_prev0);
    int64_t off_next1 = -1;
    int64_t off_prev1 = -1;
    if (has1) {
      off_next1 = __ldg(g_ig.chunk_offsets + p_next1);
      off_prev1 = same_chunk ? off_next1 : __ldg(g_ig.chunk_offsets + p_prev1);
    }

    float const e_next0 =
        (off_next0 < 0)
            ? 0.0f
            : load_energy2b(
                  g_ig.energy2b,
                  off_next0 + nb0.offset * proposed.size + proposed.offset);
    float const e_prev0 =
        (off_prev0 < 0)
            ? 0.0f
            : load_energy2b(
                  g_ig.energy2b,
                  off_prev0 + nb0.offset * previous.size + previous.offset);
    float e_next1 = 0.0f;
    float e_prev1 = 0.0f;
    if (has1) {
      e_next1 =
          (off_next1 < 0)
              ? 0.0f
              : load_energy2b(
                    g_ig.energy2b,
                    off_next1 + nb1.offset * proposed.size + proposed.offset);
      e_prev1 =
          (off_prev1 < 0)
              ? 0.0f
              : load_energy2b(
                    g_ig.energy2b,
                    off_prev1 + nb1.offset * previous.size + previous.offset);
    }

    delta_e += (e_next0 - e_prev0) + (e_next1 - e_prev1);
  }

  return warp_sum(g, delta_e);
}

template <int ChunkSize, int Stride, typename Energy2bT, typename Meta>
__device__ __forceinline__ void update_neighbors_e2b(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int res,
    int prev_rot,
    int new_rot,
    int rank,
    int32_t chunk_size,
    int32_t const* __restrict__ cur_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  int32_t const rb = meta.row_begin(res);
  int32_t const re = meta.row_end(res);
  int const n_choices = meta.nrot_at(res);
  auto const proposed = ig_chunk_fast<ChunkSize>(new_rot, n_choices, chunk_size);
  auto const previous =
      ig_chunk_fast<ChunkSize>(prev_rot, n_choices, chunk_size);
  bool const same_chunk = (proposed.index == previous.index);
  for (int32_t edge = rb + rank; edge < re; edge += Stride) {
    int const k = __ldg(g_ig.neighbor_blocks + edge);
    int32_t const rev = __ldg(g_ig.reverse_offsets + edge);
    auto const nb =
        ig_chunk_fast<ChunkSize>(cur_ptr[k], meta.nrot_at(k), chunk_size);
    int32_t const p_next = rev + nb.index * proposed.count + proposed.index;
    int32_t const p_prev = rev + nb.index * previous.count + previous.index;
    int64_t const off_next = __ldg(g_ig.chunk_offsets + p_next);
    int64_t const off_prev =
        same_chunk ? off_next : __ldg(g_ig.chunk_offsets + p_prev);
    float const e_next =
        (off_next < 0)
            ? 0.0f
            : load_energy2b(
                  g_ig.energy2b,
                  off_next + nb.offset * proposed.size + proposed.offset);
    float const e_prev =
        (off_prev < 0)
            ? 0.0f
            : load_energy2b(
                  g_ig.energy2b,
                  off_prev + nb.offset * previous.size + previous.offset);
    cur_res_e2b[k] += static_cast<double>(e_next - e_prev);
  }
}

struct alignas(16) SpecStep {
  float delta_e;
  float e2b_new;
  int32_t res;
  int32_t rot;
  int32_t accept;
  int32_t pad;
};

template <int ChunkSize, bool High, int K, bool UseResE, typename Energy2bT, typename Meta>
__device__ void run_cooling_phase_spec(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int pose,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    PhiloxStream const& rng,
    uint64_t rng_base,
    cooperative_groups::thread_block_tile<32> g,
    int warp_idx,
    SpecStep s_step[2][K],
    float* s_reduce,
    int32_t* __restrict__ cur_ptr,
    int32_t* __restrict__ best_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  using S = FunnelSchedule;
  constexpr int rounds = High ? S::outer_hitemp : S::outer_lotemp;
  constexpr float lo_temp = High ? S::low_temp_initial : S::low_temp_later;
  float temperature = High ? S::high_temp_initial : S::high_temp_later;
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const lane = g.thread_rank();

  float best_energy = 0.0f;
  int const res_e_start_round = High ? ((n_rotamers > 64 * n_res) ? 0 : 4) : 0;
  if constexpr (UseResE) {
    if (res_e_start_round == 0) {
      best_energy = recompute_res_e2b_cta<ChunkSize, K>(
          g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta, cur_res_e2b);
    } else {
      best_energy = total_energy_cta<ChunkSize, float, K>(
          g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta);
    }
  } else {
    best_energy = total_energy_cta<ChunkSize, float, K>(
        g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta);
  }
  float energy = best_energy;
  int n_steps = 0;
  int const steps =
      int(n_rotamers * (High ? S::inner_mult_hitemp : S::inner_mult_lotemp));
  int parity = 0;

  for (int i = 0; i < rounds; ++i) {
    bool const use_res_e_round = UseResE && (i >= res_e_start_round);
    if constexpr (UseResE && High) {
      if (res_e_start_round > 0 && i == res_e_start_round) {
        energy = recompute_res_e2b_cta<ChunkSize, K>(
            g_ig,
            n_res,
            g,
            warp_idx,
            s_reduce,
            cur_ptr,
            meta,
            cur_res_e2b);
        n_steps = 0;
      }
    }
    float const inv_temp = -1.0f / temperature;
    uint64_t const round_base =
        rng_base + static_cast<uint64_t>(i) * static_cast<uint64_t>(steps);

    int j = 0;
    while (j < steps) {
      int const step_idx = j + warp_idx;
      if (step_idx < steps) {
        int res = 0, local_new_rot = 0, n_choices = 0, first = 0;
        int32_t row_begin = 0, row_end = 0;
        float e1b_new = 0.0f, accept_rand = 0.0f;
        if (lane == 0) {
          uint4 const r = rng.at(round_base + static_cast<uint64_t>(step_idx));
          int const rot = u32_in_range(r.x, n_rotamers) + pose_rotamer_offset;
          accept_rand = u32_to_uniform(r.z);
          res = __ldg(g_ig.res_for_rot + rot);
          first = meta.oneb_at(res);
          n_choices = meta.nrot_at(res);
          local_new_rot = u32_in_range(r.y, n_choices);
          e1b_new = __ldg(g_ig.energy1b + first + local_new_rot);
          row_begin = meta.row_begin(res);
          row_end = meta.row_end(res);
        }
        res = g.shfl(res, 0);
        local_new_rot = g.shfl(local_new_rot, 0);
        int const local_prev_rot = cur_ptr[res];
        if (local_new_rot == local_prev_rot) {
          if (lane == 0) s_step[parity][warp_idx].accept = 0;
        } else {
          n_choices = g.shfl(n_choices, 0);
          first = g.shfl(first, 0);
          row_begin = g.shfl(row_begin, 0);
          row_end = g.shfl(row_end, 0);
          e1b_new = g.shfl(e1b_new, 0);
          accept_rand = g.shfl(accept_rand, 0);

          auto const proposed =
              ig_chunk_fast<ChunkSize>(local_new_rot, n_choices, chunk_size);
          float const e1b_delta =
              (lane == 0)
                  ? (e1b_new - __ldg(g_ig.energy1b + first + local_prev_rot))
                  : 0.0f;
          float total_delta_e = 0.0f;
          float e2b_new = 0.0f;
          if (use_res_e_round) {
            e2b_new = evaluate_move_new_e2b<ChunkSize>(
                g_ig,
                g,
                cur_ptr,
                meta,
                row_begin,
                row_end,
                proposed,
                chunk_size);
            if (lane == 0) {
              total_delta_e =
                  e1b_delta
                  + (e2b_new - static_cast<float>(cur_res_e2b[res]));
            }
          } else {
            auto const previous =
                ig_chunk_fast<ChunkSize>(local_prev_rot, n_choices, chunk_size);
            total_delta_e = evaluate_move_delta<ChunkSize>(
                g_ig,
                g,
                cur_ptr,
                meta,
                row_begin,
                row_end,
                proposed,
                previous,
                chunk_size,
                e1b_delta);
          }
          if (lane == 0) {
            bool const acc =
                total_delta_e < 0.0f
                || accept_rand < __expf(total_delta_e * inv_temp);
            s_step[parity][warp_idx] = {
                total_delta_e, e2b_new, res, local_new_rot, acc ? 1 : 0, 0};
          }
        }
      } else if (lane == 0) {
        s_step[parity][warp_idx].accept = 0;
      }

      __syncthreads();

      uint32_t accept_mask = 0u;
#pragma unroll
      for (int w = 0; w < K; ++w) {
        if (s_step[parity][w].accept) accept_mask |= (1u << w);
      }

      int advance = 0;
      if (accept_mask != 0u) {
        int const m = __ffs(accept_mask) - 1;
        SpecStep const win = s_step[parity][m];
        if (use_res_e_round) {
          int const prev_rot = cur_ptr[win.res];
          update_neighbors_e2b<ChunkSize, K * 32>(
              g_ig,
              win.res,
              prev_rot,
              win.rot,
              threadIdx.x,
              chunk_size,
              cur_ptr,
              meta,
              cur_res_e2b);
          __syncthreads();
          if (threadIdx.x == 0) {
            cur_ptr[win.res] = win.rot;
            cur_res_e2b[win.res] = static_cast<double>(win.e2b_new);
          }
        } else {
          if (threadIdx.x == 0) cur_ptr[win.res] = win.rot;
        }
        __syncthreads();
        energy += win.delta_e;
        if (energy < best_energy) {
          best_energy = energy;
          for (int k = threadIdx.x; k < n_res; k += K * 32) {
            best_ptr[k] = cur_ptr[k];
          }
        }
        advance = m + 1;
      } else {
        int const rem = steps - j;
        advance = rem < K ? rem : K;
      }

      j += advance;
      n_steps += advance;
      parity ^= 1;

      if (n_steps >= 10000) {
        n_steps = 0;
        if (use_res_e_round) {
          energy = recompute_res_e2b_cta<ChunkSize, K>(
              g_ig,
              n_res,
              g,
              warp_idx,
              s_reduce,
              cur_ptr,
              meta,
              cur_res_e2b);
        } else {
          energy = total_energy_cta<ChunkSize, float, K>(
              g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta);
        }
      }
    }

    temperature =
        FunnelSchedule::cooling_factor * (temperature - lo_temp) + lo_temp;
  }
}

template <int ChunkSize, bool Full, int K, bool UseResE, typename Energy2bT, typename Meta>
__device__ void run_quench_phase_spec(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int pose,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    int32_t const* __restrict__ lite_rotamers_pose,
    int lite_count,
    uint4 quench_keys,
    cooperative_groups::thread_block_tile<32> g,
    int warp_idx,
    SpecStep s_step[2][K],
    float* s_reduce,
    int32_t* __restrict__ cur_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const lane = g.thread_rank();
  int const steps = Full ? n_rotamers : lite_count;
  if (steps <= 0) return;

  if constexpr (UseResE) {
    recompute_res_e2b_cta<ChunkSize, K>(
        g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta, cur_res_e2b);
  }

  int parity = 0;
  int j = 0;
  while (j < steps) {
    int const step_idx = j + warp_idx;
    if (step_idx < steps) {
      int res = 0, local_new_rot = 0, n_choices = 0, first = 0;
      int32_t row_begin = 0, row_end = 0;
      float e1b_new = 0.0f;
      if (lane == 0) {
        uint32_t const perm = feistel_permute(
            static_cast<uint32_t>(step_idx),
            static_cast<uint32_t>(steps),
            quench_keys);
        int const rot =
            Full ? (pose_rotamer_offset + static_cast<int>(perm))
                 : __ldg(lite_rotamers_pose + perm);
        res = __ldg(g_ig.res_for_rot + rot);
        first = meta.oneb_at(res);
        n_choices = meta.nrot_at(res);
        local_new_rot = rot - first;
        e1b_new = __ldg(g_ig.energy1b + rot);
        row_begin = meta.row_begin(res);
        row_end = meta.row_end(res);
      }
      res = g.shfl(res, 0);
      local_new_rot = g.shfl(local_new_rot, 0);
      int const local_prev_rot = cur_ptr[res];
      if (local_new_rot == local_prev_rot) {
        if (lane == 0) s_step[parity][warp_idx].accept = 0;
      } else {
        n_choices = g.shfl(n_choices, 0);
        first = g.shfl(first, 0);
        row_begin = g.shfl(row_begin, 0);
        row_end = g.shfl(row_end, 0);
        e1b_new = g.shfl(e1b_new, 0);

        auto const proposed =
            ig_chunk_fast<ChunkSize>(local_new_rot, n_choices, chunk_size);
        float const e1b_delta =
            (lane == 0)
                ? (e1b_new - __ldg(g_ig.energy1b + first + local_prev_rot))
                : 0.0f;
        float total_delta_e = 0.0f;
        float e2b_new = 0.0f;
        if constexpr (UseResE) {
          e2b_new = evaluate_move_new_e2b<ChunkSize>(
              g_ig,
              g,
              cur_ptr,
              meta,
              row_begin,
              row_end,
              proposed,
              chunk_size);
          if (lane == 0) {
            total_delta_e =
                e1b_delta
                + (e2b_new - static_cast<float>(cur_res_e2b[res]));
          }
        } else {
          auto const previous =
              ig_chunk_fast<ChunkSize>(local_prev_rot, n_choices, chunk_size);
          total_delta_e = evaluate_move_delta<ChunkSize>(
              g_ig,
              g,
              cur_ptr,
              meta,
              row_begin,
              row_end,
              proposed,
              previous,
              chunk_size,
              e1b_delta);
        }
        if (lane == 0) {
          s_step[parity][warp_idx] = {
              total_delta_e,
              e2b_new,
              res,
              local_new_rot,
              total_delta_e < 0.0f ? 1 : 0,
              0};
        }
      }
    } else if (lane == 0) {
      s_step[parity][warp_idx].accept = 0;
    }

    __syncthreads();

    uint32_t accept_mask = 0u;
#pragma unroll
    for (int w = 0; w < K; ++w) {
      if (s_step[parity][w].accept) accept_mask |= (1u << w);
    }

    if (accept_mask != 0u) {
      int const m = __ffs(accept_mask) - 1;
      SpecStep const win = s_step[parity][m];
      if constexpr (UseResE) {
        int const prev_rot = cur_ptr[win.res];
        update_neighbors_e2b<ChunkSize, K * 32>(
            g_ig,
            win.res,
            prev_rot,
            win.rot,
            threadIdx.x,
            chunk_size,
            cur_ptr,
            meta,
            cur_res_e2b);
        __syncthreads();
        if (threadIdx.x == 0) {
          cur_ptr[win.res] = win.rot;
          cur_res_e2b[win.res] = static_cast<double>(win.e2b_new);
        }
      } else {
        if (threadIdx.x == 0) cur_ptr[win.res] = win.rot;
      }
      __syncthreads();
      j += m + 1;
    } else {
      j += K;
    }
    parity ^= 1;
  }
}

template <int ChunkSize, bool High, bool UseResE, typename Energy2bT, typename Meta>
__device__ void run_cooling_phase(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int pose,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    PhiloxStream const& rng,
    uint64_t rng_base,
    cooperative_groups::thread_block_tile<32> g,
    int32_t* __restrict__ cur_ptr,
    int32_t* __restrict__ best_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  using S = FunnelSchedule;
  constexpr int rounds = High ? S::outer_hitemp : S::outer_lotemp;
  constexpr float lo_temp = High ? S::low_temp_initial : S::low_temp_later;
  float temperature = High ? S::high_temp_initial : S::high_temp_later;
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const tid_lane = g.thread_rank();

  float best_energy = 0.0f;
  int const res_e_start_round = High ? ((n_rotamers > 64 * n_res) ? 0 : 4) : 0;
  if constexpr (UseResE) {
    if (res_e_start_round == 0) {
      best_energy = recompute_res_e2b_warp<ChunkSize>(
          g_ig, n_res, g, cur_ptr, meta, cur_res_e2b);
    } else {
      best_energy = total_energy_parallel<ChunkSize, float>(
          g_ig, n_res, g, cur_ptr, meta);
    }
  } else {
    best_energy = total_energy_parallel<ChunkSize, float>(
        g_ig, n_res, g, cur_ptr, meta);
  }
  float energy = best_energy;
  int n_steps = 0;
  int const steps =
      int(n_rotamers * (High ? S::inner_mult_hitemp : S::inner_mult_lotemp));

  for (int i = 0; i < rounds; ++i) {
    bool const use_res_e_round = UseResE && (i >= res_e_start_round);
    if constexpr (UseResE && High) {
      if (res_e_start_round > 0 && i == res_e_start_round) {
        energy = recompute_res_e2b_warp<ChunkSize>(
            g_ig, n_res, g, cur_ptr, meta, cur_res_e2b);
        n_steps = 0;
      }
    }
    float const inv_temp = -1.0f / temperature;
    uint64_t const round_base =
        rng_base + static_cast<uint64_t>(i) * static_cast<uint64_t>(steps);
    int target = 0, choice = 0;
    int32_t begin = 0, end = 0;
    int offset = 0, count = 0;
    float draw = 0.0f;
    float e1b_new_batch = 0.0f;

    for (int j = 0; j < steps; ++j) {
      int const lane = j & 31;
      if (!lane) {
        uint4 const r =
            rng.at(round_base + static_cast<uint64_t>(j + tid_lane));
        int const rot = u32_in_range(r.x, n_rotamers) + pose_rotamer_offset;
        draw = u32_to_uniform(r.z);
        target = __ldg(g_ig.res_for_rot + rot);
        offset = meta.oneb_at(target);
        count = meta.nrot_at(target);
        choice = u32_in_range(r.y, count);
        e1b_new_batch = __ldg(g_ig.energy1b + offset + choice);
        begin = meta.row_begin(target);
        end = meta.row_end(target);
      }

      int const res = g.shfl(target, lane);
      int const local_new_rot = g.shfl(choice, lane);
      int const local_prev_rot = cur_ptr[res];
      if (local_new_rot == local_prev_rot) continue;

      int const n_choices = g.shfl(count, lane);
      auto const proposed =
          ig_chunk_fast<ChunkSize>(local_new_rot, n_choices, chunk_size);
      int const first = g.shfl(offset, lane);
      float const e1b_new = g.shfl(e1b_new_batch, lane);
      float const e1b_delta =
          (tid_lane == 0)
              ? (e1b_new - __ldg(g_ig.energy1b + first + local_prev_rot))
              : 0.0f;

      int32_t const row_begin = g.shfl(begin, lane);
      int32_t const row_end = g.shfl(end, lane);
      float total_delta_e = 0.0f;
      float e2b_new = 0.0f;
      if (use_res_e_round) {
        e2b_new = evaluate_move_new_e2b<ChunkSize>(
            g_ig, g, cur_ptr, meta, row_begin, row_end, proposed, chunk_size);
        total_delta_e = g.shfl(
            e1b_delta + (e2b_new - static_cast<float>(cur_res_e2b[res])), 0);
      } else {
        auto const previous =
            ig_chunk_fast<ChunkSize>(local_prev_rot, n_choices, chunk_size);
        total_delta_e = evaluate_move_delta<ChunkSize>(
            g_ig,
            g,
            cur_ptr,
            meta,
            row_begin,
            row_end,
            proposed,
            previous,
            chunk_size,
            e1b_delta);
      }

      float const accept_rand = g.shfl(draw, lane);
      bool const accept =
          total_delta_e < 0.0f
          || accept_rand < __expf(total_delta_e * inv_temp);
      if (accept) {
        if (use_res_e_round) {
          update_neighbors_e2b<ChunkSize, 32>(
              g_ig,
              res,
              local_prev_rot,
              local_new_rot,
              tid_lane,
              chunk_size,
              cur_ptr,
              meta,
              cur_res_e2b);
          g.sync();
          if (tid_lane == 0) {
            cur_ptr[res] = local_new_rot;
            cur_res_e2b[res] = static_cast<double>(e2b_new);
          }
        } else {
          if (tid_lane == 0) cur_ptr[res] = local_new_rot;
        }
        g.sync();
        energy += total_delta_e;
        if (energy < best_energy) {
          best_energy = energy;
          for (int k = tid_lane; k < n_res; k += 32) best_ptr[k] = cur_ptr[k];
        }
      }

      if (++n_steps >= 10000) {
        n_steps = 0;
        if (use_res_e_round) {
          energy = recompute_res_e2b_warp<ChunkSize>(
              g_ig, n_res, g, cur_ptr, meta, cur_res_e2b);
        } else {
          energy = total_energy_parallel<ChunkSize, float>(
              g_ig, n_res, g, cur_ptr, meta);
        }
      }
    }

    temperature =
        FunnelSchedule::cooling_factor * (temperature - lo_temp) + lo_temp;
  }
}

template <int ChunkSize, bool Full, bool UseResE, typename Energy2bT, typename Meta>
__device__ void run_quench_phase(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int pose,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    int32_t const* __restrict__ lite_rotamers_pose,
    int lite_count,
    uint4 quench_keys,
    cooperative_groups::thread_block_tile<32> g,
    int32_t* __restrict__ cur_ptr,
    Meta const meta,
    double* __restrict__ cur_res_e2b) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const tid_lane = g.thread_rank();
  int const steps = Full ? n_rotamers : lite_count;
  if (steps <= 0) return;

  if constexpr (UseResE) {
    recompute_res_e2b_warp<ChunkSize>(
        g_ig, n_res, g, cur_ptr, meta, cur_res_e2b);
  }

  int target = 0, choice = 0;
  int32_t begin = 0, end = 0;
  int offset = 0, count = 0;
  float e1b_new_batch = 0.0f;

  for (int j = 0; j < steps; ++j) {
    int const lane = j & 31;
    if (!lane) {
      int const k = j + tid_lane;
      uint32_t const perm = feistel_permute(
          static_cast<uint32_t>(k < steps ? k : j),
          static_cast<uint32_t>(steps),
          quench_keys);
      int const rot =
          Full ? (pose_rotamer_offset + static_cast<int>(perm))
               : __ldg(lite_rotamers_pose + perm);
      target = __ldg(g_ig.res_for_rot + rot);
      offset = meta.oneb_at(target);
      count = meta.nrot_at(target);
      choice = rot - offset;
      e1b_new_batch = __ldg(g_ig.energy1b + rot);
      begin = meta.row_begin(target);
      end = meta.row_end(target);
    }

    int const res = g.shfl(target, lane);
    int const local_new_rot = g.shfl(choice, lane);
    int const local_prev_rot = cur_ptr[res];
    if (local_new_rot == local_prev_rot) continue;

    int const n_choices = g.shfl(count, lane);
    auto const proposed =
        ig_chunk_fast<ChunkSize>(local_new_rot, n_choices, chunk_size);
    int const first = g.shfl(offset, lane);
    float const e1b_new = g.shfl(e1b_new_batch, lane);
    float const e1b_delta =
        (tid_lane == 0)
            ? (e1b_new - __ldg(g_ig.energy1b + first + local_prev_rot))
            : 0.0f;

    int32_t const row_begin = g.shfl(begin, lane);
    int32_t const row_end = g.shfl(end, lane);
    float total_delta_e = 0.0f;
    float e2b_new = 0.0f;
    if constexpr (UseResE) {
      e2b_new = evaluate_move_new_e2b<ChunkSize>(
          g_ig, g, cur_ptr, meta, row_begin, row_end, proposed, chunk_size);
      total_delta_e = g.shfl(
          e1b_delta + (e2b_new - static_cast<float>(cur_res_e2b[res])), 0);
    } else {
      auto const previous =
          ig_chunk_fast<ChunkSize>(local_prev_rot, n_choices, chunk_size);
      total_delta_e = evaluate_move_delta<ChunkSize>(
          g_ig,
          g,
          cur_ptr,
          meta,
          row_begin,
          row_end,
          proposed,
          previous,
          chunk_size,
          e1b_delta);
    }

    if (total_delta_e < 0.0f) {
      if constexpr (UseResE) {
        update_neighbors_e2b<ChunkSize, 32>(
            g_ig,
            res,
            local_prev_rot,
            local_new_rot,
            tid_lane,
            chunk_size,
            cur_ptr,
            meta,
            cur_res_e2b);
        g.sync();
        if (tid_lane == 0) {
          cur_ptr[res] = local_new_rot;
          cur_res_e2b[res] = static_cast<double>(e2b_new);
        }
      } else {
        if (tid_lane == 0) cur_ptr[res] = local_new_rot;
      }
      g.sync();
    }
  }
}

template <int Warps, int CacheSize>
struct AnnealerSharedCache {
  int32_t current[Warps][CacheSize];
  double res_e2b[Warps][CacheSize];
};

template <int Warps>
struct AnnealerSharedCache<Warps, 0> {
  int32_t dummy[1];
  double dummy_e[1];
};

template <int CacheSize>
struct SingleTrajSharedCache {
  int32_t current[CacheSize];
  double res_e2b[CacheSize];
};

template <>
struct SingleTrajSharedCache<0> {
  int32_t dummy[1];
  double dummy_e[1];
};

}  // namespace annealer_detail

constexpr int short_cache = 256;
constexpr int long_cache = 2048;

enum class AnnealPhase { high, low, full };

template <AnnealPhase Phase>
using PhaseScore =
    std::conditional_t<Phase == AnnealPhase::full, double, float>;

// Speculative K-warp-per-trajectory kernel: all K warps evaluate consecutive
// proposals j, j+1, ..., j+K-1 simultaneously against a single shared cur_ptr
// + cur_res_e2b cache and commit up to the first accepted proposal.
template <
    int ChunkSize,
    AnnealPhase Phase,
    int CacheSize,
    int K,
    typename Energy2bT = float>
__global__ __launch_bounds__(K * 32, (K == 8 ? 4 : 8)) void k_anneal_trajectory_spec(
    annealer_detail::AnnealerGraphView<Energy2bT> g_ig,
    uint64_t const* __restrict__ seeds,
    int32_t* __restrict__ high_survivors,
    int32_t* __restrict__ low_survivors,
    int32_t* __restrict__ scratch,
    int32_t const* __restrict__ prev_sorted_traj,
    int32_t const* __restrict__ lite_rotamers,
    int32_t const* __restrict__ lite_counts,
    int64_t lite_stride,
    int high_traj,
    int low_traj,
    PhaseScore<Phase>* __restrict__ scores,
    int32_t* __restrict__ sorted_trajectories,
    int trajectories,
    bool independent_pose_seeds) {
  using S = FunnelSchedule;
  constexpr bool high = Phase == AnnealPhase::high;
  constexpr bool low = Phase == AnnealPhase::low;
  constexpr bool full = Phase == AnnealPhase::full;
  constexpr bool use_res_e = (CacheSize > 0);
  using Sum = PhaseScore<Phase>;

  // Preload per-residue read-only metadata into smem only for short poses:
  // at long_cache it would cost 24 KB/CTA and halve occupancy.
  constexpr bool smem_meta = CacheSize > 0 && CacheSize <= short_cache;
  using Meta = std::conditional_t<
      smem_meta,
      annealer_detail::SharedResMeta,
      annealer_detail::GlobalResMeta>;
  __shared__ annealer_detail::SingleTrajSharedCache<CacheSize> smem;
  __shared__ annealer_detail::ResMetaCache<smem_meta ? CacheSize : 0> s_meta;
  __shared__ annealer_detail::SpecStep s_step[2][K];
  __shared__ Sum s_reduce[K];
  __shared__ float s_reduce_f[K];

  int const traj_global = blockIdx.x;
  int const pose = traj_global / trajectories;
  int const traj = traj_global % trajectories;

  cooperative_groups::thread_block_tile<32> g =
      cooperative_groups::tiled_partition<32>(
          cooperative_groups::this_thread_block());
  int const warp_idx = threadIdx.x >> 5;
  int const n_res = g_ig.pose_n_res[pose];
  int const n_rotamers = g_ig.pose_n_rotamers[pose];
  if (threadIdx.x == 0) {
    sorted_trajectories[pose * trajectories + traj] = traj;
  }
  if (n_res <= 0 || n_rotamers <= 0) {
    if (threadIdx.x == 0) scores[pose * trajectories + traj] = 0;
    return;
  }

  int const max_n_res = g_ig.max_n_res;
  int const pose_rotamer_offset = g_ig.pose_rotamer_offset[pose];
  int32_t const* __restrict__ nrot_ptr =
      g_ig.n_rotamers_for_res + pose * max_n_res;

  int32_t* global_high =
      high_survivors + (int64_t(pose) * high_traj + traj) * max_n_res;
  int32_t* global_low =
      low_survivors + (int64_t(pose) * low_traj + traj) * max_n_res;
  int32_t* global_scratch =
      scratch + (int64_t(pose) * low_traj + traj) * max_n_res;

  int32_t* cur_ptr = nullptr;
  int32_t* best_ptr = high ? global_high : global_scratch;
  double* cur_res_e2b = nullptr;

  if constexpr (CacheSize > 0) {
    cur_ptr = smem.current;
    cur_res_e2b = smem.res_e2b;
  } else {
    cur_ptr = low ? global_low : global_scratch;
  }

  annealer_detail::GlobalResMeta const gmeta =
      annealer_detail::global_res_meta(g_ig, pose, nrot_ptr);
  Meta meta;
  if constexpr (smem_meta) {
    // Published by the __syncthreads() after the cur_ptr fill below.
    for (int k = threadIdx.x; k <= n_res; k += K * 32) {
      if (k < n_res) {
        s_meta.oneb[k] = gmeta.oneb_at(k);
        s_meta.nrot[k] = gmeta.nrot_at(k);
      }
      s_meta.row_offsets[k] = gmeta.row_begin(k);
    }
    meta = {s_meta.oneb, s_meta.nrot, s_meta.row_offsets};
  } else {
    meta = gmeta;
  }

  uint64_t const seed =
      seeds[int(Phase) + (independent_pose_seeds ? 3 * pose : 0)];
  uint32_t const sequence =
      static_cast<uint32_t>((independent_pose_seeds ? traj : traj_global) * 32);

  if constexpr (high) {
    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      int const c = __ldg(nrot_ptr + k);
      annealer_detail::PhiloxStream init_rng;
      init_rng.init(seed, sequence + static_cast<uint32_t>(k & 31), 0u);
      uint4 const r = init_rng.at(static_cast<uint64_t>(k >> 5));
      int const rot = (c > 0) ? annealer_detail::u32_in_range(r.x, c) : 0;
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else if constexpr (low) {
    int const source =
        prev_sorted_traj[pose * high_traj + traj / S::lotemp_expansions];
    int32_t const* src =
        high_survivors + (int64_t(pose) * high_traj + source) * max_n_res;
    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      int const rot = src[k];
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else {
    int const source = prev_sorted_traj[pose * low_traj + traj];
    int32_t const* src =
        low_survivors + (int64_t(pose) * low_traj + source) * max_n_res;
    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      cur_ptr[k] = src[k];
    }
  }
  __syncthreads();

  uint64_t const initial =
      high ? static_cast<uint64_t>((n_res - 1) / 32 + 1) : 0ull;
  annealer_detail::PhiloxStream prop_rng;
  prop_rng.init(seed, sequence, 0ull);

  if constexpr (!full) {
    annealer_detail::run_cooling_phase_spec<ChunkSize, high, K, use_res_e>(
        g_ig,
        pose,
        n_res,
        n_rotamers,
        pose_rotamer_offset,
        prop_rng,
        initial,
        g,
        warp_idx,
        s_step,
        s_reduce_f,
        cur_ptr,
        best_ptr,
        meta,
        cur_res_e2b);

    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      cur_ptr[k] = best_ptr[k];
    }
    __syncthreads();
  }

  annealer_detail::PhiloxStream quench_rng;
  quench_rng.init(seed ^ 0x9e3779b97f4a7c15ull, sequence, 0ull);
  uint4 const quench_keys = quench_rng.at(0ull);

  int32_t const* lite_pose =
      full ? nullptr : (lite_rotamers + int64_t(pose) * lite_stride);
  int const lite_count = full ? 0 : lite_counts[pose];
  annealer_detail::run_quench_phase_spec<ChunkSize, full, K, use_res_e>(
      g_ig,
      pose,
      n_res,
      n_rotamers,
      pose_rotamer_offset,
      lite_pose,
      lite_count,
      quench_keys,
      g,
      warp_idx,
      s_step,
      s_reduce_f,
      cur_ptr,
      meta,
      cur_res_e2b);

  if constexpr (low && CacheSize > 0) {
    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      global_low[k] = cur_ptr[k];
    }
  } else if constexpr (full && CacheSize > 0) {
    for (int k = threadIdx.x; k < n_res; k += K * 32) {
      global_scratch[k] = cur_ptr[k];
    }
  }

  Sum const score = annealer_detail::total_energy_cta<ChunkSize, Sum, K>(
      g_ig, n_res, g, warp_idx, s_reduce, cur_ptr, meta);
  if (threadIdx.x == 0) scores[pose * trajectories + traj] = score;
}

// High-batch throughput kernel: 4 independent trajectories per 128-thread CTA
// (1 warp per trajectory) when total trajectory count already saturates all SMs.
template <
    int ChunkSize,
    AnnealPhase Phase,
    int CacheSize,
    int NT,
    typename Energy2bT = float>
__global__ __launch_bounds__(NT, 8) void k_anneal_trajectory(
    annealer_detail::AnnealerGraphView<Energy2bT> g_ig,
    uint64_t const* __restrict__ seeds,
    int32_t* __restrict__ high_survivors,
    int32_t* __restrict__ low_survivors,
    int32_t* __restrict__ scratch,
    int32_t const* __restrict__ prev_sorted_traj,
    int32_t const* __restrict__ lite_rotamers,
    int32_t const* __restrict__ lite_counts,
    int64_t lite_stride,
    int high_traj,
    int low_traj,
    PhaseScore<Phase>* __restrict__ scores,
    int32_t* __restrict__ sorted_trajectories,
    int trajectories,
    bool independent_pose_seeds,
    int n_threads) {
  using S = FunnelSchedule;
  constexpr bool high = Phase == AnnealPhase::high;
  constexpr bool low = Phase == AnnealPhase::low;
  constexpr bool full = Phase == AnnealPhase::full;
  constexpr bool use_res_e = (CacheSize > 0);
  constexpr int warps = NT / 32;

  __shared__ annealer_detail::AnnealerSharedCache<warps, CacheSize> smem;

  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_threads) return;

  cooperative_groups::thread_block_tile<32> g =
      cooperative_groups::tiled_partition<32>(
          cooperative_groups::this_thread_block());
  int const lane = g.thread_rank();
  int const warp_idx = threadIdx.x >> 5;
  int const pose = (tid >> 5) / trajectories;
  int const traj = (tid >> 5) % trajectories;
  int const n_res = g_ig.pose_n_res[pose];
  int const n_rotamers = g_ig.pose_n_rotamers[pose];
  if (!lane) {
    sorted_trajectories[pose * trajectories + traj] = traj;
  }
  if (n_res <= 0 || n_rotamers <= 0) {
    if (!lane) scores[pose * trajectories + traj] = 0;
    return;
  }

  int const max_n_res = g_ig.max_n_res;
  int const pose_rotamer_offset = g_ig.pose_rotamer_offset[pose];
  int32_t const* __restrict__ nrot_ptr =
      g_ig.n_rotamers_for_res + pose * max_n_res;
  annealer_detail::GlobalResMeta const meta =
      annealer_detail::global_res_meta(g_ig, pose, nrot_ptr);

  int32_t* global_high =
      high_survivors + (int64_t(pose) * high_traj + traj) * max_n_res;
  int32_t* global_low =
      low_survivors + (int64_t(pose) * low_traj + traj) * max_n_res;
  int32_t* global_scratch =
      scratch + (int64_t(pose) * low_traj + traj) * max_n_res;

  int32_t* cur_ptr = nullptr;
  int32_t* best_ptr = high ? global_high : global_scratch;
  double* cur_res_e2b = nullptr;

  if constexpr (CacheSize > 0) {
    cur_ptr = smem.current[warp_idx];
    cur_res_e2b = smem.res_e2b[warp_idx];
  } else {
    cur_ptr = low ? global_low : global_scratch;
  }

  uint64_t const seed =
      seeds[int(Phase) + (independent_pose_seeds ? 3 * pose : 0)];
  uint32_t const sequence =
      static_cast<uint32_t>(independent_pose_seeds ? traj * 32 : tid - lane);

  if constexpr (high) {
    annealer_detail::PhiloxStream init_rng;
    init_rng.init(seed, sequence + static_cast<uint32_t>(lane), 0u);
    for (int k = lane; k < n_res; k += 32) {
      int const c = __ldg(nrot_ptr + k);
      uint4 const r = init_rng.at(static_cast<uint64_t>(k >> 5));
      int const rot = (c > 0) ? annealer_detail::u32_in_range(r.x, c) : 0;
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else if constexpr (low) {
    int const source =
        prev_sorted_traj[pose * high_traj + traj / S::lotemp_expansions];
    int32_t const* src =
        high_survivors + (int64_t(pose) * high_traj + source) * max_n_res;
    for (int k = lane; k < n_res; k += 32) {
      int const rot = src[k];
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else {
    int const source = prev_sorted_traj[pose * low_traj + traj];
    int32_t const* src =
        low_survivors + (int64_t(pose) * low_traj + source) * max_n_res;
    for (int k = lane; k < n_res; k += 32) {
      cur_ptr[k] = src[k];
    }
  }
  g.sync();

  uint64_t const initial =
      high ? static_cast<uint64_t>((n_res - 1) / 32 + 1) : 0ull;
  annealer_detail::PhiloxStream prop_rng;
  prop_rng.init(seed, sequence, 0ull);

  if constexpr (!full) {
    annealer_detail::run_cooling_phase<ChunkSize, high, use_res_e>(
        g_ig,
        pose,
        n_res,
        n_rotamers,
        pose_rotamer_offset,
        prop_rng,
        initial,
        g,
        cur_ptr,
        best_ptr,
        meta,
        cur_res_e2b);

    for (int k = lane; k < n_res; k += 32) {
      cur_ptr[k] = best_ptr[k];
    }
    g.sync();
  }

  annealer_detail::PhiloxStream quench_rng;
  quench_rng.init(seed ^ 0x9e3779b97f4a7c15ull, sequence, 0ull);
  uint4 const quench_keys = quench_rng.at(0ull);

  int32_t const* lite_pose =
      full ? nullptr : (lite_rotamers + int64_t(pose) * lite_stride);
  int const lite_count = full ? 0 : lite_counts[pose];
  annealer_detail::run_quench_phase<ChunkSize, full, use_res_e>(
      g_ig,
      pose,
      n_res,
      n_rotamers,
      pose_rotamer_offset,
      lite_pose,
      lite_count,
      quench_keys,
      g,
      cur_ptr,
      meta,
      cur_res_e2b);

  if constexpr (low && CacheSize > 0) {
    for (int k = lane; k < n_res; k += 32) {
      global_low[k] = cur_ptr[k];
    }
  } else if constexpr (full && CacheSize > 0) {
    for (int k = lane; k < n_res; k += 32) {
      global_scratch[k] = cur_ptr[k];
    }
  }

  using Sum = PhaseScore<Phase>;
  Sum const score = annealer_detail::total_energy_parallel<ChunkSize, Sum>(
      g_ig, n_res, g, cur_ptr, meta);
  if (!lane) scores[pose * trajectories + traj] = score;
}

template <int ChunkSize, class IG, typename Energy2bT = float>
void run_cuda_annealer_with_e2b(
    cudaStream_t stream,
    IG ig,
    Energy2bT const* energy2b_ptr,
    uint64_t const* seeds,
    CudaAnnealerWorkspace ws,
    TView<float, 2, Device::CUDA> scores_fullquench,
    TView<int32_t, 3, Device::CUDA> rotamer_assignments_final,
    bool independent_pose_seeds) {
  using Phase = AnnealPhase;
  int const n_poses = ig.pose_n_res_.size(0);
  int const max_n_res = ig.n_rotamers_for_res_.size(1);
  if (scores_fullquench.size(0) != n_poses
      || scores_fullquench.size(1) != ws.counts.final
      || rotamer_assignments_final.size(0) != n_poses
      || rotamer_assignments_final.size(1) != ws.counts.final
      || rotamer_assignments_final.size(2) != max_n_res)
    throw std::invalid_argument("CUDA annealer output axes differ");
  if (!n_poses) return;
  if (!ws.data || !seeds)
    throw std::invalid_argument(
        "CUDA annealer requires workspace and phase seeds");
  if (ig.neighbor_blocks_.size(0) > INT32_MAX
      || ig.chunk_offsets_.size(0) > INT32_MAX)
    throw std::invalid_argument(
        "CUDA annealer edge or chunk table exceeds int32 indexing");

  annealer_detail::AnnealerGraphView<Energy2bT> g_ig{
      ig.pose_n_res_.data(),
      ig.pose_n_rotamers_.data(),
      ig.pose_rotamer_offset_.data(),
      ig.n_rotamers_for_res_.data(),
      ig.oneb_offsets_.data(),
      ig.res_for_rot_.data(),
      ig.neighbor_row_offsets_.data(),
      ig.neighbor_blocks_.data(),
      ig.neighbor_chunk_offset_offsets_.data(),
      ws.reverse_offsets.data(),
      ig.chunk_offsets_.data(),
      ig.energy1b_.data(),
      energy2b_ptr,
      max_n_res,
      ig.chunk_size_};

  int const n_rows = n_poses * max_n_res;
  if (n_rows > 0) {
    constexpr int kRevThreads = 128;
    int const rev_blocks = (n_rows + kRevThreads - 1) / kRevThreads;
    annealer_detail::k_cache_reverse_offsets<Energy2bT>
        <<<rev_blocks, kRevThreads, 0, stream>>>(g_ig, n_rows);
  }

  int64_t const lite_stride = ws.lite_rotamers.size(1);
  annealer_detail::k_build_lite_rotamers<Energy2bT>
      <<<n_poses, 32, 0, stream>>>(
          g_ig, ws.lite_rotamers.data(), ws.lite_counts.data(), lite_stride);

  auto const& props = annealer_detail::cached_device_props();
  int const sm_ver = props.major * 10 + props.minor;
  int const sm_count = props.multiProcessorCount;

  auto launch = [&](auto phase_tag,
                    auto scores,
                    auto sorted,
                    int32_t const* prev_sorted) {
    constexpr Phase phase = decltype(phase_tag)::value;
    constexpr int spec_k = (phase == Phase::full) ? 8 : 4;
    int const trajectories = scores.size(1);
    int const count = n_poses * trajectories;

    auto run_spec = [&](auto cache_tag) {
      constexpr int cache_sz = decltype(cache_tag)::value;
      k_anneal_trajectory_spec<ChunkSize, phase, cache_sz, spec_k, Energy2bT>
          <<<count, spec_k * 32, 0, stream>>>(
              g_ig,
              seeds,
              ws.high_survivors.data(),
              ws.low_survivors.data(),
              ws.scratch.data(),
              prev_sorted,
              ws.lite_rotamers.data(),
              ws.lite_counts.data(),
              lite_stride,
              ws.counts.high,
              ws.counts.low,
              scores.data(),
              sorted.data(),
              trajectories,
              independent_pose_seeds);
    };

    auto run_batch = [&](auto cache_tag) {
      constexpr int cache_sz = decltype(cache_tag)::value;
      constexpr int nt = 128;
      int const threads = 32 * count;
      int const blocks = (threads + nt - 1) / nt;
      k_anneal_trajectory<ChunkSize, phase, cache_sz, nt, Energy2bT>
          <<<blocks, nt, 0, stream>>>(
              g_ig,
              seeds,
              ws.high_survivors.data(),
              ws.low_survivors.data(),
              ws.scratch.data(),
              prev_sorted,
              ws.lite_rotamers.data(),
              ws.lite_counts.data(),
              lite_stride,
              ws.counts.high,
              ws.counts.low,
              scores.data(),
              sorted.data(),
              trajectories,
              independent_pose_seeds,
              threads);
    };

    bool const use_cache = (sm_ver >= 75);
    bool const use_spec =
        (phase == Phase::full) ? (count <= 8 * sm_count)
                               : (count <= 4 * sm_count);
    if (use_spec) {
      if (use_cache && max_n_res <= short_cache)
        run_spec(std::integral_constant<int, short_cache>{});
      else if (use_cache && max_n_res <= long_cache)
        run_spec(std::integral_constant<int, long_cache>{});
      else
        run_spec(std::integral_constant<int, 0>{});
    } else {
      if (use_cache && max_n_res <= short_cache)
        run_batch(std::integral_constant<int, short_cache>{});
      else
        run_batch(std::integral_constant<int, 0>{});
    }

    annealer_detail::sort_annealer_trajectories<PhaseScore<phase>>(
        stream,
        scores.data(),
        sorted.data(),
        n_poses,
        trajectories,
        ws.sort_data,
        ws.sort_bytes);
  };

  launch(
      std::integral_constant<Phase, Phase::high>{},
      ws.scores_hitemp,
      ws.sorted_hitemp_traj,
      nullptr);
  launch(
      std::integral_constant<Phase, Phase::low>{},
      ws.scores_lotemp,
      ws.sorted_lotemp_traj,
      ws.sorted_hitemp_traj.data());
  launch(
      std::integral_constant<Phase, Phase::full>{},
      ws.final_scores,
      ws.sorted_fullquench_traj,
      ws.sorted_lotemp_traj.data());

  int const n_fullquench_traj = ws.counts.final;
  int const n_fullquench_threads = 32 * n_poses * n_fullquench_traj;
  if (n_fullquench_threads > 0) {
    constexpr int kFinalThreads = 128;
    int const final_blocks =
        (n_fullquench_threads + kFinalThreads - 1) / kFinalThreads;
    annealer_detail::k_final_reindexing<Energy2bT>
        <<<final_blocks, kFinalThreads, 0, stream>>>(
            g_ig,
            ws.final_scores.data(),
            ws.sorted_fullquench_traj.data(),
            ws.scratch.data(),
            ws.scratch.stride(0),
            ws.scratch.stride(1),
            scores_fullquench,
            rotamer_assignments_final,
            n_fullquench_traj,
            n_fullquench_threads);
  }
}

template <int ChunkSize, class IG>
void run_cuda_annealer(
    cudaStream_t stream,
    IG ig,
    uint64_t const* seeds,
    CudaAnnealerWorkspace ws,
    TView<float, 2, Device::CUDA> scores_fullquench,
    TView<int32_t, 3, Device::CUDA> rotamer_assignments_final,
    bool independent_pose_seeds) {
  run_cuda_annealer_with_e2b<ChunkSize, IG, float>(
      stream,
      ig,
      ig.energy2b_.data(),
      seeds,
      ws,
      scores_fullquench,
      rotamer_assignments_final,
      independent_pose_seeds);
}

}  // namespace tmol::pack::compiled
