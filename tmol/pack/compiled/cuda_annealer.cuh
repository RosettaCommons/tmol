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

template <int TileSize, typename T>
__device__ __forceinline__ T
tile_sum(cooperative_groups::thread_block_tile<TileSize> g, T val) {
#pragma unroll
  for (int offset = TileSize >> 1; offset > 0; offset >>= 1)
    val += g.shfl_down(val, offset);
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
  int2* __restrict__ edge_pack;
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

  __device__ __forceinline__ int oneb_at(int r) const {
    return __ldg(oneb + r);
  }
  __device__ __forceinline__ int nrot_at(int r) const {
    return __ldg(nrot + r);
  }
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
__device__ __forceinline__ uint32_t
feistel_round_fn(uint32_t x, uint32_t k, uint32_t mask) {
  uint32_t h = (x ^ k) * 0x27d4eb2du;
  h ^= h >> 15;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  return h & mask;
}

__device__ __forceinline__ uint32_t
feistel_permute(uint32_t idx, uint32_t n, uint4 keys) {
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
  __host__ __device__ __forceinline__ int operator*() const {
    return (*this)[0];
  }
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
    return static_cast<difference_type>(offset)
           - static_cast<difference_type>(other.offset);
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
    KeyT* __restrict__ scores, int32_t* __restrict__ sorted, int trajectories) {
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
    AnnealerGraphView<Energy2bT> g, int n_rows, int32_t* high_deg_flag) {
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_rows) return;
  int const pose = row / g.max_n_res;
  int const block = row % g.max_n_res;
  int64_t const row_begin = g.neighbor_row_offsets[row];
  int64_t const row_end = g.neighbor_row_offsets[row + 1];
  if (high_deg_flag != nullptr && (row_end - row_begin) > 16) {
    atomicExch(high_deg_flag, 1);
  }
  for (int64_t edge = row_begin; edge < row_end; ++edge) {
    int const nb = g.neighbor_blocks[edge];
    int64_t const reverse = ig_find_edge(
        g.neighbor_row_offsets,
        g.neighbor_blocks,
        pose * g.max_n_res + nb,
        block);
    g.edge_pack[edge] = make_int2(
        nb, static_cast<int32_t>(g.neighbor_chunk_offset_offsets[reverse]));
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
    int const n_i = (count > 0)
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

template <
    int ChunkSize,
    typename Sum,
    typename Energy2bT,
    typename CurT,
    typename Meta>
__device__ __forceinline__ Sum total_energy_stride(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    int rank,
    int stride,
    CurT const* __restrict__ cur_ptr,
    Meta const meta) {
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  Sum totalE = 0;

  for (int i = rank; i < n_res; i += stride) {
    int const irot_local = static_cast<int>(cur_ptr[i]);
    int const irot_global = irot_local + meta.oneb_at(i);
    totalE += static_cast<Sum>(__ldg(g_ig.energy1b + irot_global));
  }

  for (int i = rank; i < n_res; i += stride) {
    int const irot_local = static_cast<int>(cur_ptr[i]);
    auto const a =
        ig_chunk_fast<ChunkSize>(irot_local, meta.nrot_at(i), chunk_size);
    int64_t const edge_begin = meta.row_begin(i);
    int64_t const edge_end = meta.row_end(i);
    for (int64_t edge = edge_begin; edge < edge_end; ++edge) {
      int const j = __ldg(g_ig.neighbor_blocks + edge);
      if (j <= i) continue;
      auto const b = ig_chunk_fast<ChunkSize>(
          static_cast<int>(cur_ptr[j]), meta.nrot_at(j), chunk_size);
      int64_t const pair_idx = __ldg(g_ig.neighbor_chunk_offset_offsets + edge)
                               + static_cast<int64_t>(a.index) * b.count
                               + b.index;
      int64_t const offset = __ldg(g_ig.chunk_offsets + pair_idx);
      if (offset >= 0) {
        totalE +=
            static_cast<Sum>(load_energy2b(g_ig.energy2b, offset + a.entry(b)));
      }
    }
  }
  return totalE;
}

template <
    int ChunkSize,
    int TileSize,
    typename Sum,
    typename Energy2bT,
    typename CurT,
    typename Meta>
__device__ __forceinline__ Sum total_energy_parallel(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<TileSize> g,
    CurT const* __restrict__ cur_ptr,
    Meta const meta) {
  if constexpr (TileSize == 16) {
    int const lane = g.thread_rank();
    Sum const p0 = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, lane, 32, cur_ptr, meta);
    Sum const p1 = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, lane + 16, 32, cur_ptr, meta);
    return tile_sum<16>(g, p0 + p1);
  } else {
    Sum const partial = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, g.thread_rank(), TileSize, cur_ptr, meta);
    return tile_sum<TileSize>(g, partial);
  }
}

template <
    int ChunkSize,
    int TileSize,
    typename Sum,
    int K,
    typename Energy2bT,
    typename CurT,
    typename Meta>
__device__ __forceinline__ Sum total_energy_cta(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    cooperative_groups::thread_block_tile<TileSize> g,
    int tile_idx,
    Sum* s_reduce,
    CurT const* __restrict__ cur_ptr,
    Meta const meta) {
  Sum wsum;
  if constexpr (TileSize == 16) {
    int const base_tid = tile_idx * 32 + g.thread_rank();
    Sum const p0 = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, base_tid, K * 32, cur_ptr, meta);
    Sum const p1 = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, base_tid + 16, K * 32, cur_ptr, meta);
    wsum = tile_sum<16>(g, p0 + p1);
  } else {
    Sum const partial = total_energy_stride<ChunkSize, Sum>(
        g_ig, n_res, threadIdx.x, K * TileSize, cur_ptr, meta);
    wsum = tile_sum<TileSize>(g, partial);
  }
  if (g.thread_rank() == 0) s_reduce[tile_idx] = wsum;
  __syncthreads();
  Sum total = 0;
#pragma unroll
  for (int w = 0; w < K; ++w) total += s_reduce[w];
  __syncthreads();
  return total;
}

// Exact per-edge two-sided delta evaluation in FP64:
//   delta_e = (double(e1b_new) - double(e1b_prev))
//             + sum_k (double(e2b(new, k)) - double(e2b(prev, k)))
// Widening before per-edge subtraction and reducing in double prevents both
// FP32 cancellation and intermediate +/-inf overflow on extreme pair terms.
template <int ChunkSize, int TileSize, typename Energy2bT, typename CurT>
__device__ __forceinline__ double evaluate_proposed_move(
    AnnealerGraphView<Energy2bT> const& g_ig,
    cooperative_groups::thread_block_tile<TileSize> g,
    CurT const* __restrict__ cur_ptr,
    int local_prev_rot,
    int local_new_rot,
    int n_choices,
    int first,
    int32_t row_begin,
    int32_t row_end,
    float e1b_new,
    int32_t chunk_size) {
  int const tid_lane = g.thread_rank();
  auto const proposed =
      ig_chunk_fast<ChunkSize>(local_new_rot, n_choices, chunk_size);
  auto const previous =
      ig_chunk_fast<ChunkSize>(local_prev_rot, n_choices, chunk_size);
  double acc = (tid_lane == 0) ? (static_cast<double>(e1b_new)
                                  - static_cast<double>(__ldg(
                                      g_ig.energy1b + first + local_prev_rot)))
                               : 0.0;

  // Fetch both reverse chunk offsets before following either dependent load.
  // Within one chunk the old and new rotamers share the same sparse offset.
  struct PairOffsets {
    int64_t next, prev;
    int neighbor_offset;
  };
  auto sum_edges = [&](auto same_chunk_tag) {
    constexpr bool same_chunk = decltype(same_chunk_tag)::value;
    auto offsets = [&](int64_t edge) {
      int2 const e = __ldg(g_ig.edge_pack + edge);
      auto const nb = ig_chunk_pos<ChunkSize>(cur_ptr[e.x], chunk_size);
      int64_t const base = e.y + int64_t(nb.index) * proposed.count;
      int64_t const next = __ldg(g_ig.chunk_offsets + base + proposed.index);
      int64_t const prev =
          same_chunk ? next : __ldg(g_ig.chunk_offsets + base + previous.index);
      return PairOffsets{next, prev, nb.offset};
    };
    auto add_delta = [&](PairOffsets off) {
      if constexpr (same_chunk) {
        if (off.next < 0) return;
        int64_t const base =
            off.next + int64_t(off.neighbor_offset) * proposed.size;
        acc += double(load_energy2b(g_ig.energy2b, base + proposed.offset))
               - double(load_energy2b(g_ig.energy2b, base + previous.offset));
      } else {
        auto read = [&](int64_t offset, IgChunk rot) -> double {
          return offset < 0
                     ? 0.0
                     : double(load_energy2b(
                           g_ig.energy2b,
                           offset + int64_t(off.neighbor_offset) * rot.size
                               + rot.offset));
        };
        acc += read(off.next, proposed) - read(off.prev, previous);
      }
    };
    int64_t edge = int64_t(row_begin) + tid_lane;
    if (row_end - row_begin <= TileSize) {
      if (edge < row_end) add_delta(offsets(edge));
    } else {
      for (; edge < row_end; edge += 2 * TileSize) {
        auto const first = offsets(edge);
        if (edge + TileSize < row_end) {
          auto const second = offsets(edge + TileSize);
          add_delta(first);
          add_delta(second);
        } else {
          add_delta(first);
        }
      }
    }
  };
  if (proposed.index == previous.index) {
    sum_edges(std::true_type{});
  } else {
    sum_edges(std::false_type{});
  }
  return tile_sum<TileSize>(g, acc);
}

template <bool High, bool Low, int Stride, typename CurT>
__device__ __forceinline__ void init_trajectory_rotamers(
    int pose,
    int traj,
    int n_res,
    int max_n_res,
    int high_traj,
    int low_traj,
    int rank,
    uint64_t seed,
    uint32_t sequence,
    int32_t const* __restrict__ nrot_ptr,
    int32_t const* __restrict__ high_survivors,
    int32_t const* __restrict__ low_survivors,
    int32_t const* __restrict__ prev_sorted_traj,
    CurT* __restrict__ cur_ptr,
    int32_t* __restrict__ best_ptr) {
  using S = FunnelSchedule;
  if constexpr (High) {
    if constexpr (Stride % 32 == 0) {
      PhiloxStream init_rng;
      init_rng.init(seed, sequence + static_cast<uint32_t>(rank & 31), 0u);
      for (int k = rank; k < n_res; k += Stride) {
        int const c = __ldg(nrot_ptr + k);
        uint4 const r = init_rng.at(static_cast<uint64_t>(k >> 5));
        int const rot = (c > 0) ? u32_in_range(r.x, c) : 0;
        cur_ptr[k] = rot;
        best_ptr[k] = rot;
      }
    } else {
      for (int k = rank; k < n_res; k += Stride) {
        PhiloxStream init_rng;
        init_rng.init(seed, sequence + static_cast<uint32_t>(k & 31), 0u);
        int const c = __ldg(nrot_ptr + k);
        uint4 const r = init_rng.at(static_cast<uint64_t>(k >> 5));
        int const rot = (c > 0) ? u32_in_range(r.x, c) : 0;
        cur_ptr[k] = rot;
        best_ptr[k] = rot;
      }
    }
  } else if constexpr (Low) {
    int const source =
        prev_sorted_traj[pose * high_traj + traj / S::lotemp_expansions];
    int32_t const* src =
        high_survivors + (int64_t(pose) * high_traj + source) * max_n_res;
    for (int k = rank; k < n_res; k += Stride) {
      int const rot = src[k];
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else {
    int const source = prev_sorted_traj[pose * low_traj + traj];
    int32_t const* src =
        low_survivors + (int64_t(pose) * low_traj + source) * max_n_res;
    for (int k = rank; k < n_res; k += Stride) {
      cur_ptr[k] = src[k];
    }
  }
}

template <bool Low, bool Full, bool UseCache, int Stride, typename CurT>
__device__ __forceinline__ void writeback_survivors(
    int n_res,
    int rank,
    CurT const* __restrict__ cur_ptr,
    int32_t* __restrict__ global_low,
    int32_t* __restrict__ global_scratch) {
  if constexpr ((Low || Full) && UseCache) {
    int32_t* dst = Low ? global_low : global_scratch;
    for (int k = rank; k < n_res; k += Stride) {
      dst[k] = static_cast<int32_t>(cur_ptr[k]);
    }
  }
}

struct alignas(16) SpecStep {
  double delta_e;
  int32_t res;
  int32_t rot;
  int32_t accept;
};

struct MoveProposal {
  int res;
  int local_new_rot;
  int n_choices;
  int first;
  int32_t row_begin;
  int32_t row_end;
  float e1b_new;
  float accept_rand;
};

template <typename Energy2bT, typename Meta>
__device__ __forceinline__ MoveProposal sample_cooling_proposal(
    AnnealerGraphView<Energy2bT> const& g_ig,
    Meta const meta,
    PhiloxStream const& rng,
    uint64_t counter,
    int n_rotamers,
    int pose_rotamer_offset) {
  MoveProposal p{};
  uint4 const r = rng.at(counter);
  int const rot = u32_in_range(r.x, n_rotamers) + pose_rotamer_offset;
  p.accept_rand = u32_to_uniform(r.z);
  p.res = __ldg(g_ig.res_for_rot + rot);
  p.first = meta.oneb_at(p.res);
  p.n_choices = meta.nrot_at(p.res);
  p.local_new_rot = u32_in_range(r.y, p.n_choices);
  p.e1b_new = __ldg(g_ig.energy1b + p.first + p.local_new_rot);
  p.row_begin = meta.row_begin(p.res);
  p.row_end = meta.row_end(p.res);
  return p;
}

template <bool Full, typename Energy2bT, typename Meta>
__device__ __forceinline__ MoveProposal sample_quench_proposal(
    AnnealerGraphView<Energy2bT> const& g_ig,
    Meta const meta,
    int step_idx,
    int steps,
    int pose_rotamer_offset,
    int32_t const* __restrict__ lite_rotamers_pose,
    uint4 quench_keys) {
  MoveProposal p{};
  uint32_t const perm = feistel_permute(
      static_cast<uint32_t>(step_idx),
      static_cast<uint32_t>(steps),
      quench_keys);
  int const rot = Full ? (pose_rotamer_offset + static_cast<int>(perm))
                       : __ldg(lite_rotamers_pose + perm);
  p.res = __ldg(g_ig.res_for_rot + rot);
  p.first = meta.oneb_at(p.res);
  p.n_choices = meta.nrot_at(p.res);
  p.local_new_rot = rot - p.first;
  p.e1b_new = __ldg(g_ig.energy1b + rot);
  p.row_begin = meta.row_begin(p.res);
  p.row_end = meta.row_end(p.res);
  return p;
}

template <
    int ChunkSize,
    int TileSize,
    bool Metropolis,
    typename Energy2bT,
    typename CurT>
__device__ __forceinline__ void eval_spec_step(
    AnnealerGraphView<Energy2bT> const& g_ig,
    cooperative_groups::thread_block_tile<TileSize> g,
    CurT const* __restrict__ cur_ptr,
    MoveProposal p,
    int32_t chunk_size,
    double inv_temp,
    SpecStep& out,
    int src_lane = 0) {
  int const lane = g.thread_rank();
  p.res = g.shfl(p.res, src_lane);
  p.local_new_rot = g.shfl(p.local_new_rot, src_lane);
  int const local_prev_rot = static_cast<int>(cur_ptr[p.res]);
  if (p.local_new_rot == local_prev_rot) {
    if (lane == 0) out.accept = 0;
    return;
  }
  p.n_choices = g.shfl(p.n_choices, src_lane);
  p.first = g.shfl(p.first, src_lane);
  p.row_begin = g.shfl(p.row_begin, src_lane);
  p.row_end = g.shfl(p.row_end, src_lane);
  p.e1b_new = g.shfl(p.e1b_new, src_lane);
  if constexpr (Metropolis) p.accept_rand = g.shfl(p.accept_rand, src_lane);

  double const total_delta_e = evaluate_proposed_move<ChunkSize, TileSize>(
      g_ig,
      g,
      cur_ptr,
      local_prev_rot,
      p.local_new_rot,
      p.n_choices,
      p.first,
      p.row_begin,
      p.row_end,
      p.e1b_new,
      chunk_size);
  if (lane == 0) {
    bool const acc = Metropolis ? (total_delta_e <= 0.0
                                   || static_cast<double>(p.accept_rand)
                                          < exp(total_delta_e * inv_temp))
                                : (total_delta_e < 0.0);
    out = {total_delta_e, p.res, p.local_new_rot, acc ? 1 : 0};
  }
}

template <int K>
__device__ __forceinline__ uint32_t spec_accept_mask(SpecStep const* steps) {
  uint32_t mask = 0u;
#pragma unroll
  for (int w = 0; w < K; ++w) {
    if (steps[w].accept) mask |= (1u << w);
  }
  return mask;
}

template <
    int ChunkSize,
    int TileSize,
    bool High,
    int SpecK,
    typename Energy2bT,
    typename CurT,
    typename Meta>
__device__ void run_cooling_phase(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    PhiloxStream const& rng,
    uint64_t rng_base,
    cooperative_groups::thread_block_tile<TileSize> g,
    int tile_idx,
    SpecStep (*s_step)[SpecK > 0 ? SpecK : 1],
    double* s_reduce,
    CurT* __restrict__ cur_ptr,
    int32_t* __restrict__ best_ptr,
    Meta const meta) {
  using S = FunnelSchedule;
  constexpr bool is_spec = (SpecK > 0);
  constexpr int rounds = High ? S::outer_hitemp : S::outer_lotemp;
  constexpr float lo_temp = High ? S::low_temp_initial : S::low_temp_later;
  float temperature = High ? S::high_temp_initial : S::high_temp_later;
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const tid_lane = g.thread_rank();
  auto recompute_energy = [&]() {
    if constexpr (is_spec) {
      return total_energy_cta<ChunkSize, TileSize, double, SpecK>(
          g_ig, n_res, g, tile_idx, s_reduce, cur_ptr, meta);
    } else {
      return total_energy_parallel<ChunkSize, TileSize, double>(
          g_ig, n_res, g, cur_ptr, meta);
    }
  };

  double best_energy = recompute_energy();
  double energy = best_energy;
  int n_steps = 0;
  int const steps =
      int(n_rotamers * (High ? S::inner_mult_hitemp : S::inner_mult_lotemp));
  int parity = 0;

  for (int i = 0; i < rounds; ++i) {
    double const inv_temp = -1.0 / static_cast<double>(temperature);
    uint64_t const round_base =
        rng_base + static_cast<uint64_t>(i) * static_cast<uint64_t>(steps);

    if constexpr (is_spec) {
      // Each lane prepares one state-independent proposal. Rejected lookahead
      // is retried against the new assignment, reusing only its RNG and static
      // graph metadata (never a previous rotamer or an acceptance decision).
      int batch_base = -1;
      MoveProposal batch{};
      int j = 0;
      while (j < steps) {
        int const step_idx = j + tile_idx;
        if (step_idx < steps) {
          int const base = step_idx & ~(TileSize - 1);
          if (batch_base != base) {
            batch_base = base;
            batch = sample_cooling_proposal(
                g_ig,
                meta,
                rng,
                round_base + static_cast<uint64_t>(base + tid_lane),
                n_rotamers,
                pose_rotamer_offset);
          }
          eval_spec_step<ChunkSize, TileSize, true>(
              g_ig,
              g,
              cur_ptr,
              batch,
              chunk_size,
              inv_temp,
              s_step[parity][tile_idx],
              step_idx & (TileSize - 1));
        } else if (tid_lane == 0) {
          s_step[parity][tile_idx].accept = 0;
        }

        __syncthreads();

        uint32_t const accept_mask = spec_accept_mask<SpecK>(s_step[parity]);
        int advance = 0;
        if (accept_mask != 0u) {
          int const m = __ffs(accept_mask) - 1;
          SpecStep const win = s_step[parity][m];
          if (threadIdx.x == 0) cur_ptr[win.res] = static_cast<CurT>(win.rot);
          __syncthreads();
          energy += win.delta_e;
          if (energy < best_energy) {
            best_energy = energy;
            for (int k = threadIdx.x; k < n_res; k += SpecK * TileSize) {
              best_ptr[k] = static_cast<int32_t>(cur_ptr[k]);
            }
          }
          advance = m + 1;
        } else {
          int const rem = steps - j;
          advance = rem < SpecK ? rem : SpecK;
        }

        j += advance;
        n_steps += advance;
        parity ^= 1;
        if (n_steps >= 10000) {
          n_steps = 0;
          energy = recompute_energy();
        }
      }
    } else {
      MoveProposal batch{};
      for (int j = 0; j < steps; ++j) {
        int const lane = j & (TileSize - 1);
        if (!lane) {
          batch = sample_cooling_proposal(
              g_ig,
              meta,
              rng,
              round_base + static_cast<uint64_t>(j + tid_lane),
              n_rotamers,
              pose_rotamer_offset);
        }
        int const res = g.shfl(batch.res, lane);
        int const local_new_rot = g.shfl(batch.local_new_rot, lane);
        int const local_prev_rot = static_cast<int>(cur_ptr[res]);
        if (local_new_rot == local_prev_rot) continue;

        double const total_delta_e =
            evaluate_proposed_move<ChunkSize, TileSize>(
                g_ig,
                g,
                cur_ptr,
                local_prev_rot,
                local_new_rot,
                g.shfl(batch.n_choices, lane),
                g.shfl(batch.first, lane),
                g.shfl(batch.row_begin, lane),
                g.shfl(batch.row_end, lane),
                g.shfl(batch.e1b_new, lane),
                chunk_size);

        float const accept_rand = g.shfl(batch.accept_rand, lane);
        int accept = 0;
        if (tid_lane == 0) {
          accept = (total_delta_e <= 0.0
                    || static_cast<double>(accept_rand)
                           < exp(total_delta_e * inv_temp))
                       ? 1
                       : 0;
        }
        if (g.shfl(accept, 0)) {
          g.sync();
          if (tid_lane == 0) cur_ptr[res] = static_cast<CurT>(local_new_rot);
          g.sync();
          energy += total_delta_e;
          if (energy < best_energy) {
            best_energy = energy;
            for (int k = tid_lane; k < n_res; k += TileSize) {
              best_ptr[k] = static_cast<int32_t>(cur_ptr[k]);
            }
          }
        }
        if (++n_steps >= 10000) {
          n_steps = 0;
          energy = recompute_energy();
        }
      }
    }

    temperature =
        FunnelSchedule::cooling_factor * (temperature - lo_temp) + lo_temp;
  }
}

template <
    int ChunkSize,
    int TileSize,
    bool Full,
    int SpecK,
    typename Energy2bT,
    typename CurT,
    typename Meta>
__device__ void run_quench_phase(
    AnnealerGraphView<Energy2bT> const& g_ig,
    int n_res,
    int n_rotamers,
    int pose_rotamer_offset,
    int32_t const* __restrict__ lite_rotamers_pose,
    int lite_count,
    uint4 quench_keys,
    cooperative_groups::thread_block_tile<TileSize> g,
    int tile_idx,
    SpecStep (*s_step)[SpecK > 0 ? SpecK : 1],
    CurT* __restrict__ cur_ptr,
    Meta const meta) {
  constexpr bool is_spec = (SpecK > 0);
  int32_t const chunk_size =
      ChunkSize == 0 ? g_ig.chunk_size : static_cast<int32_t>(ChunkSize);
  int const tid_lane = g.thread_rank();
  int const steps = Full ? n_rotamers : lite_count;
  if (steps <= 0) return;

  if constexpr (is_spec) {
    int batch_base = -1;
    MoveProposal batch{};
    int parity = 0;
    int j = 0;
    while (j < steps) {
      int const step_idx = j + tile_idx;
      if (step_idx < steps) {
        int const base = step_idx & ~(TileSize - 1);
        if (batch_base != base) {
          batch_base = base;
          int const k = base + tid_lane;
          batch = sample_quench_proposal<Full>(
              g_ig,
              meta,
              (k < steps ? k : base),
              steps,
              pose_rotamer_offset,
              lite_rotamers_pose,
              quench_keys);
        }
        eval_spec_step<ChunkSize, TileSize, false>(
            g_ig,
            g,
            cur_ptr,
            batch,
            chunk_size,
            0.0,
            s_step[parity][tile_idx],
            step_idx & (TileSize - 1));
      } else if (tid_lane == 0) {
        s_step[parity][tile_idx].accept = 0;
      }

      __syncthreads();

      uint32_t const accept_mask = spec_accept_mask<SpecK>(s_step[parity]);
      if (accept_mask != 0u) {
        int const m = __ffs(accept_mask) - 1;
        SpecStep const win = s_step[parity][m];
        if (threadIdx.x == 0) cur_ptr[win.res] = static_cast<CurT>(win.rot);
        __syncthreads();
        j += m + 1;
      } else {
        j += SpecK;
      }
      parity ^= 1;
    }
  } else {
    MoveProposal batch{};
    for (int j = 0; j < steps; ++j) {
      int const lane = j & (TileSize - 1);
      if (!lane) {
        int const k = j + tid_lane;
        batch = sample_quench_proposal<Full>(
            g_ig,
            meta,
            (k < steps ? k : j),
            steps,
            pose_rotamer_offset,
            lite_rotamers_pose,
            quench_keys);
      }
      int const res = g.shfl(batch.res, lane);
      int const local_new_rot = g.shfl(batch.local_new_rot, lane);
      int const local_prev_rot = static_cast<int>(cur_ptr[res]);
      if (local_new_rot == local_prev_rot) continue;

      double const total_delta_e = evaluate_proposed_move<ChunkSize, TileSize>(
          g_ig,
          g,
          cur_ptr,
          local_prev_rot,
          local_new_rot,
          g.shfl(batch.n_choices, lane),
          g.shfl(batch.first, lane),
          g.shfl(batch.row_begin, lane),
          g.shfl(batch.row_end, lane),
          g.shfl(batch.e1b_new, lane),
          chunk_size);

      if (total_delta_e < 0.0) {
        g.sync();
        if (tid_lane == 0) cur_ptr[res] = static_cast<CurT>(local_new_rot);
        g.sync();
      }
    }
  }
}

}  // namespace annealer_detail

constexpr int mid_cache = 512;
constexpr int batch_long_cache = 1024;
constexpr int long_cache = 2048;

enum class AnnealPhase { high, low, full };

template <AnnealPhase Phase>
using PhaseScore =
    std::conditional_t<Phase == AnnealPhase::full, double, float>;

template <AnnealPhase Phase>
struct AnnealerTrajectoryArgs {
  uint64_t const* __restrict__ seeds;
  int32_t* __restrict__ high_survivors;
  int32_t* __restrict__ low_survivors;
  int32_t* __restrict__ scratch;
  int32_t const* __restrict__ prev_sorted_traj;
  int32_t const* __restrict__ lite_rotamers;
  int32_t const* __restrict__ lite_counts;
  int64_t lite_stride;
  int high_traj;
  int low_traj;
  PhaseScore<Phase>* __restrict__ scores;
  int32_t* __restrict__ sorted_trajectories;
  int trajectories;
  bool independent_pose_seeds;
};

namespace annealer_detail {

template <
    int ChunkSize,
    int TileSize,
    AnnealPhase Phase,
    bool UseCache,
    int SpecK,
    typename Energy2bT,
    typename Meta>
__device__ __forceinline__ void execute_anneal_trajectory(
    AnnealerGraphView<Energy2bT> const& g_ig,
    AnnealerTrajectoryArgs<Phase> const& args,
    int pose,
    int traj,
    int traj_global,
    int n_res,
    int n_rotamers,
    int rank,
    int tile_idx,
    cooperative_groups::thread_block_tile<TileSize> g,
    int32_t const* __restrict__ nrot_ptr,
    Meta const meta,
    uint16_t* smem_cur,
    SpecStep (*s_step)[SpecK > 0 ? SpecK : 1],
    double* s_reduce) {
  constexpr bool high = Phase == AnnealPhase::high;
  constexpr bool low = Phase == AnnealPhase::low;
  constexpr bool full = Phase == AnnealPhase::full;
  constexpr bool is_spec = (SpecK > 0);
  constexpr int stride = is_spec ? (SpecK * TileSize) : TileSize;
  using Sum = PhaseScore<Phase>;
  using CurT = std::conditional_t<UseCache, uint16_t, int32_t>;
  auto sync = [&]() {
    if constexpr (is_spec) {
      __syncthreads();
    } else {
      g.sync();
    }
  };

  int const max_n_res = g_ig.max_n_res;
  int const pose_rotamer_offset = g_ig.pose_rotamer_offset[pose];
  int32_t* global_high =
      args.high_survivors + (int64_t(pose) * args.high_traj + traj) * max_n_res;
  int32_t* global_low =
      args.low_survivors + (int64_t(pose) * args.low_traj + traj) * max_n_res;
  int32_t* global_scratch =
      args.scratch + (int64_t(pose) * args.low_traj + traj) * max_n_res;

  CurT* cur_ptr = [&]() -> CurT* {
    if constexpr (UseCache) {
      return smem_cur;
    } else {
      return low ? global_low : global_scratch;
    }
  }();
  int32_t* best_ptr = high ? global_high : global_scratch;

  uint64_t const seed =
      args.seeds[int(Phase) + (args.independent_pose_seeds ? 3 * pose : 0)];
  uint32_t const sequence = static_cast<uint32_t>(
      (args.independent_pose_seeds ? traj : traj_global) * 32);

  init_trajectory_rotamers<high, low, stride>(
      pose,
      traj,
      n_res,
      max_n_res,
      args.high_traj,
      args.low_traj,
      rank,
      seed,
      sequence,
      nrot_ptr,
      args.high_survivors,
      args.low_survivors,
      args.prev_sorted_traj,
      cur_ptr,
      best_ptr);
  sync();

  uint64_t const initial =
      high ? static_cast<uint64_t>((n_res - 1) / 32 + 1) : 0ull;
  PhiloxStream prop_rng;
  prop_rng.init(seed, sequence, 0ull);

  if constexpr (!full) {
    run_cooling_phase<ChunkSize, TileSize, high, SpecK>(
        g_ig,
        n_res,
        n_rotamers,
        pose_rotamer_offset,
        prop_rng,
        initial,
        g,
        tile_idx,
        s_step,
        s_reduce,
        cur_ptr,
        best_ptr,
        meta);
    sync();
    for (int k = rank; k < n_res; k += stride) {
      cur_ptr[k] = static_cast<CurT>(best_ptr[k]);
    }
    sync();
  }

  PhiloxStream quench_rng;
  quench_rng.init(seed ^ 0x9e3779b97f4a7c15ull, sequence, 0ull);
  uint4 const quench_keys = quench_rng.at(0ull);
  int32_t const* lite_pose =
      full ? nullptr : (args.lite_rotamers + int64_t(pose) * args.lite_stride);
  int const lite_count = full ? 0 : args.lite_counts[pose];
  run_quench_phase<ChunkSize, TileSize, full, SpecK>(
      g_ig,
      n_res,
      n_rotamers,
      pose_rotamer_offset,
      lite_pose,
      lite_count,
      quench_keys,
      g,
      tile_idx,
      s_step,
      cur_ptr,
      meta);

  writeback_survivors<low, full, UseCache, stride>(
      n_res, rank, cur_ptr, global_low, global_scratch);

  double const score = [&]() {
    if constexpr (is_spec) {
      return total_energy_cta<ChunkSize, TileSize, double, SpecK>(
          g_ig, n_res, g, tile_idx, s_reduce, cur_ptr, meta);
    } else {
      return total_energy_parallel<ChunkSize, TileSize, double>(
          g_ig, n_res, g, cur_ptr, meta);
    }
  }();
  if (rank == 0) {
    args.scores[pose * args.trajectories + traj] = static_cast<Sum>(score);
  }
}

}  // namespace annealer_detail

// Speculative K-tile-per-trajectory kernel: all K tiles evaluate consecutive
// proposals j, j+1, ..., j+K-1 simultaneously against a single shared cur_ptr
// cache and commit up to the first accepted proposal.
template <
    int ChunkSize,
    AnnealPhase Phase,
    bool UseCache,
    bool SmemMeta,
    int TileSize,
    int K,
    typename Energy2bT = float>
__global__
__launch_bounds__(K* TileSize, (K * TileSize == 256 ? 4 : (K * TileSize == 128 ? 5 : 10))) void k_anneal_trajectory_spec(
    annealer_detail::AnnealerGraphView<Energy2bT> g_ig,
    AnnealerTrajectoryArgs<Phase> args,
    int res_stride) {
  using Meta = std::conditional_t<
      SmemMeta,
      annealer_detail::SharedResMeta,
      annealer_detail::GlobalResMeta>;
  extern __shared__ __align__(8) unsigned char dyn_smem[];
  __shared__ annealer_detail::SpecStep s_step[2][K];
  __shared__ double s_reduce[K];

  int const traj_global = blockIdx.x;
  int const pose = traj_global / args.trajectories;
  int const traj = traj_global % args.trajectories;
  cooperative_groups::thread_block_tile<TileSize> g =
      cooperative_groups::tiled_partition<TileSize>(
          cooperative_groups::this_thread_block());
  int const n_res = g_ig.pose_n_res[pose];
  int const n_rotamers = g_ig.pose_n_rotamers[pose];
  if (threadIdx.x == 0) {
    args.sorted_trajectories[pose * args.trajectories + traj] = traj;
  }
  if (n_res <= 0 || n_rotamers <= 0) {
    if (threadIdx.x == 0) args.scores[pose * args.trajectories + traj] = 0;
    return;
  }

  int32_t const* __restrict__ nrot_ptr =
      g_ig.n_rotamers_for_res + pose * g_ig.max_n_res;
  annealer_detail::GlobalResMeta const gmeta =
      annealer_detail::global_res_meta(g_ig, pose, nrot_ptr);

  uint16_t* smem_cur = nullptr;
  int32_t* smem_meta_base = nullptr;
  if constexpr (UseCache) {
    smem_cur = reinterpret_cast<uint16_t*>(dyn_smem);
    smem_meta_base = reinterpret_cast<int32_t*>(smem_cur + res_stride);
  }

  Meta meta;
  if constexpr (SmemMeta) {
    int32_t* const s_oneb = smem_meta_base;
    int32_t* const s_nrot = s_oneb + res_stride;
    int32_t* const s_row_offsets = s_nrot + res_stride;
    // Published by the __syncthreads() after init_trajectory_rotamers below.
    for (int k = threadIdx.x; k <= n_res; k += K * TileSize) {
      if (k < n_res) {
        s_oneb[k] = gmeta.oneb_at(k);
        s_nrot[k] = gmeta.nrot_at(k);
      }
      s_row_offsets[k] = gmeta.row_begin(k);
    }
    meta = {s_oneb, s_nrot, s_row_offsets};
  } else {
    meta = gmeta;
  }

  annealer_detail::
      execute_anneal_trajectory<ChunkSize, TileSize, Phase, UseCache, K>(
          g_ig,
          args,
          pose,
          traj,
          traj_global,
          n_res,
          n_rotamers,
          threadIdx.x,
          threadIdx.x / TileSize,
          g,
          nrot_ptr,
          meta,
          smem_cur,
          s_step,
          s_reduce);
}

// High-batch throughput kernel: NT/TileSize independent trajectories per CTA
// when total trajectory count already saturates all SMs.
template <
    int ChunkSize,
    AnnealPhase Phase,
    bool UseCache,
    int TileSize,
    int NT,
    typename Energy2bT = float>
__global__ __launch_bounds__(NT, (NT == 128 ? 5 : 8)) void k_anneal_trajectory(
    annealer_detail::AnnealerGraphView<Energy2bT> g_ig,
    AnnealerTrajectoryArgs<Phase> args,
    int n_threads,
    int res_stride) {
  extern __shared__ __align__(8) unsigned char dyn_smem[];

  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  cooperative_groups::thread_block_tile<TileSize> g =
      cooperative_groups::tiled_partition<TileSize>(
          cooperative_groups::this_thread_block());
  if (tid >= n_threads) return;
  int const lane = g.thread_rank();
  int const tile_idx = threadIdx.x / TileSize;
  int const traj_global = tid / TileSize;
  int const pose = traj_global / args.trajectories;
  int const traj = traj_global % args.trajectories;
  int const n_res = g_ig.pose_n_res[pose];
  int const n_rotamers = g_ig.pose_n_rotamers[pose];
  if (!lane) {
    args.sorted_trajectories[pose * args.trajectories + traj] = traj;
  }
  if (n_res <= 0 || n_rotamers <= 0) {
    if (!lane) args.scores[pose * args.trajectories + traj] = 0;
    return;
  }

  int32_t const* __restrict__ nrot_ptr =
      g_ig.n_rotamers_for_res + pose * g_ig.max_n_res;
  annealer_detail::GlobalResMeta const meta =
      annealer_detail::global_res_meta(g_ig, pose, nrot_ptr);
  uint16_t* smem_cur = nullptr;
  if constexpr (UseCache) {
    smem_cur = reinterpret_cast<uint16_t*>(dyn_smem) + tile_idx * res_stride;
  }
  annealer_detail::
      execute_anneal_trajectory<ChunkSize, TileSize, Phase, UseCache, 0>(
          g_ig,
          args,
          pose,
          traj,
          traj_global,
          n_res,
          n_rotamers,
          lane,
          tile_idx,
          g,
          nrot_ptr,
          meta,
          smem_cur,
          nullptr,
          nullptr);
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
      reinterpret_cast<int2*>(ws.edge_pack.data()),
      ig.chunk_offsets_.data(),
      ig.energy1b_.data(),
      energy2b_ptr,
      max_n_res,
      ig.chunk_size_};

  int const n_rows = n_poses * max_n_res;
  int64_t const n_edges = ig.neighbor_blocks_.size(0);
  int64_t const total_res = int64_t(n_poses) * max_n_res;
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  bool const stream_capturing =
      (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess)
      && (capture_status != cudaStreamCaptureStatusNone);
  bool const check_max_deg = (ChunkSize == 16) && (n_rows > 0) && (n_edges > 0)
                             && (n_edges <= total_res * 16)
                             && !stream_capturing;
  if (check_max_deg) {
    cudaMemsetAsync(ws.degree_flag.data(), 0, sizeof(int32_t), stream);
  }
  if (n_rows > 0) {
    constexpr int kRevThreads = 128;
    int const rev_blocks = (n_rows - 1) / kRevThreads + 1;
    annealer_detail::k_cache_reverse_offsets<Energy2bT>
        <<<rev_blocks, kRevThreads, 0, stream>>>(
            g_ig, n_rows, check_max_deg ? ws.degree_flag.data() : nullptr);
  }

  int64_t const lite_stride = ws.lite_rotamers.size(1);
  annealer_detail::k_build_lite_rotamers<Energy2bT><<<n_poses, 32, 0, stream>>>(
      g_ig, ws.lite_rotamers.data(), ws.lite_counts.data(), lite_stride);

  auto const& props = annealer_detail::cached_device_props();
  int const sm_ver = props.major * 10 + props.minor;
  int const sm_count = props.multiProcessorCount;
  // Only cached kernels need a stride. Round to two uint16 entries so the
  // speculative int32 metadata starts at its required alignment.
  int const res_stride = max_n_res <= long_cache ? (max_n_res + 1) & ~1 : 0;
  bool low_degree = false;
  if (n_edges == 0) {
    low_degree = (total_res > 0);
  } else if (check_max_deg) {
    int32_t has_high_deg = 1;
    if (cudaMemcpyAsync(
            &has_high_deg,
            ws.degree_flag.data(),
            sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream)
            == cudaSuccess
        && cudaStreamSynchronize(stream) == cudaSuccess) {
      low_degree = (has_high_deg == 0);
    }
  }

  auto launch = [&](auto phase_tag,
                    auto scores,
                    auto sorted,
                    int32_t const* prev_sorted) {
    constexpr Phase phase = decltype(phase_tag)::value;
    int const trajectories = scores.size(1);
    int const count = n_poses * trajectories;

    AnnealerTrajectoryArgs<phase> const run_args{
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
        independent_pose_seeds};

    int64_t const max_res_rotamers_ub = std::min<int64_t>(
        ig.energy1b_.size(0),
        ws.lite_rotamers.size(1) * int64_t(FunnelSchedule::quench_lite_stride));
    bool const use_cache = (sm_ver >= 75) && (max_n_res > 0)
                           && (max_res_rotamers_ub <= UINT16_MAX);
    bool const use_spec = (phase == Phase::full) ? (count <= 8 * sm_count)
                                                 : (count <= 4 * sm_count);

    auto dispatch_tile = [&](auto tile_tag) {
      constexpr int tile_sz = decltype(tile_tag)::value;
      constexpr int spec_k = (phase == Phase::full) ? 8 : 4;
      constexpr int nt = 64;
      constexpr int batch_tiles = nt / tile_sz;

      if (use_spec) {
        if (use_cache && max_n_res <= mid_cache) {
          size_t const smem_bytes =
              size_t(res_stride) * (sizeof(uint16_t) + 2 * sizeof(int32_t))
              + size_t(max_n_res + 1) * sizeof(int32_t);
          k_anneal_trajectory_spec<
              ChunkSize,
              phase,
              true,
              true,
              tile_sz,
              spec_k,
              Energy2bT><<<count, spec_k * tile_sz, smem_bytes, stream>>>(
              g_ig, run_args, res_stride);
        } else if constexpr (tile_sz == 32) {
          if (use_cache && max_n_res <= long_cache) {
            size_t const smem_bytes = size_t(res_stride) * sizeof(uint16_t);
            k_anneal_trajectory_spec<
                ChunkSize,
                phase,
                true,
                false,
                tile_sz,
                spec_k,
                Energy2bT><<<count, spec_k * tile_sz, smem_bytes, stream>>>(
                g_ig, run_args, res_stride);
          } else {
            k_anneal_trajectory_spec<
                ChunkSize,
                phase,
                false,
                false,
                tile_sz,
                spec_k,
                Energy2bT><<<count, spec_k * tile_sz, 0, stream>>>(
                g_ig, run_args, res_stride);
          }
        }
      } else {
        int const threads = tile_sz * count;
        int const blocks = (threads + nt - 1) / nt;
        size_t const smem_bytes =
            size_t(batch_tiles) * size_t(res_stride) * sizeof(uint16_t);
        if (use_cache && max_n_res <= batch_long_cache) {
          k_anneal_trajectory<ChunkSize, phase, true, tile_sz, nt, Energy2bT>
              <<<blocks, nt, smem_bytes, stream>>>(
                  g_ig, run_args, threads, res_stride);
        } else if constexpr (tile_sz == 32) {
          k_anneal_trajectory<ChunkSize, phase, false, tile_sz, nt, Energy2bT>
              <<<blocks, nt, 0, stream>>>(g_ig, run_args, threads, res_stride);
        }
      }
    };

    bool const can_tile16 = low_degree && use_cache
                            && (use_spec ? (max_n_res <= mid_cache)
                                         : (max_n_res <= batch_long_cache));
    if constexpr (ChunkSize == 16) {
      if (can_tile16) {
        dispatch_tile(std::integral_constant<int, 16>{});
      } else {
        dispatch_tile(std::integral_constant<int, 32>{});
      }
    } else {
      dispatch_tile(std::integral_constant<int, 32>{});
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
