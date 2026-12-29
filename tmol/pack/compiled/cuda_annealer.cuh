#pragma once
#include <tmol/pack/compiled/cuda_annealer_workspace.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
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
  TView<Int, 1, D> pose_n_res_, pose_n_rotamers_, pose_rotamer_offset_;
  TView<Int, 2, D> n_rotamers_for_res_, oneb_offsets_;
  TView<Int, 1, D> res_for_rot_;
  int32_t chunk_size_;
  TView<int64_t, 1, D> neighbor_row_offsets_;
  TView<int32_t, 1, D> neighbor_blocks_;
  TView<int64_t, 1, D> neighbor_chunk_offset_offsets_;
  TView<int32_t, 1, D> reverse_neighbor_chunk_offset_offsets_;
  TView<int64_t, 1, D> chunk_offsets_;
  TView<Real, 1, D> energy1b_, energy2b_;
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
  float const* __restrict__ energy2b;
  int32_t max_n_res;
  int32_t chunk_size;
};

// Per-pose read-only residue metadata (oneb offset, rotamer count, neighbor
// CSR row bounds). Shared copies use narrowed row offsets.
template <class Offset>
struct ResMeta {
  int32_t const* __restrict__ oneb;
  int32_t const* __restrict__ nrot;
  Offset const* __restrict__ row_offsets;
  template <class T>
  __device__ __forceinline__ static int read(T const* ptr) {
    return std::is_same_v<Offset, int64_t> ? int(__ldg(ptr)) : int(*ptr);
  }
  __device__ __forceinline__ int oneb_at(int r) const { return read(oneb + r); }
  __device__ __forceinline__ int nrot_at(int r) const { return read(nrot + r); }
  __device__ __forceinline__ int row_begin(int r) const {
    return read(row_offsets + r);
  }
  __device__ __forceinline__ int row_end(int r) const {
    return row_begin(r + 1);
  }
};
using GlobalResMeta = ResMeta<int64_t>;
using SharedResMeta = ResMeta<int32_t>;

// Lightweight counter-based Philox4x32-10 RNG (no 64-byte cuRAND state struct,
// random-access counter evaluation for speculative multi-warp lookahead).
struct PhiloxStream {
  uint2 key;
  uint32_t seq;
  __device__ PhiloxStream(uint64_t seed, uint32_t sequence)
      : key{uint32_t(seed), uint32_t(seed >> 32)}, seq(sequence) {}
  __device__ __forceinline__ uint4 at(uint64_t c_val) const {
    return curand_Philox4x32_10(
        uint4{uint32_t(c_val), uint32_t(c_val >> 32), seq, 0u}, key);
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
  int const half = (33 - __clz(n - 1u)) >> 1;
  uint32_t const mask = (1u << half) - 1u;
  uint32_t x = idx;
  do {
    uint32_t L = x >> half, R = x & mask;
    L ^= feistel_round_fn(R, keys.x, mask);
    R ^= feistel_round_fn(L, keys.y, mask);
    L ^= feistel_round_fn(R, keys.z, mask);
    R ^= feistel_round_fn(L, keys.w, mask);
    x = (L << half) | R;
  } while (x >= n);
  return x;
}

template <typename KeyT, int NT, int IPT, bool Tiled = false>
__global__ void k_annealer_block_radix_sort(
    KeyT* __restrict__ scores, int32_t* __restrict__ sorted, int trajectories) {
  using SortT = cub::BlockRadixSort<KeyT, NT, IPT, int32_t>;
  __shared__ typename SortT::TempStorage s_sort;

  int const tile_begin = Tiled ? int(blockIdx.x) * (NT * IPT) : 0;
  int const base = int(Tiled ? blockIdx.y : blockIdx.x) * trajectories;
  KeyT const sentinel = [&] {
    if constexpr (std::is_same_v<KeyT, float>)
      return __uint_as_float(0x7fffffffu);
    else
      return __longlong_as_double(0x7fffffffffffffffLL);
  }();

  KeyT keys[IPT];
  int32_t vals[IPT];
#pragma unroll
  for (int k = 0; k < IPT; ++k) {
    int const idx = tile_begin + threadIdx.x * IPT + k;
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
    int const idx = tile_begin + threadIdx.x * IPT + k;
    if (idx < trajectories) {
      scores[base + idx] = keys[k];
      sorted[base + idx] = vals[k];
    }
  }
}

// Use the same bit order as BlockRadixSort. Signed zeros compare equal.
// Including the sign of a NaN and its payload avoids unordered comparisons.
template <typename T>
__device__ auto annealer_sort_key(T key) {
  auto bits = [&] {
    if constexpr (std::is_same_v<T, float>)
      return __float_as_uint(key);
    else
      return static_cast<uint64_t>(__double_as_longlong(key));
  }();
  auto const sign = decltype(bits)(1) << (sizeof(T) * 8 - 1);
  if (bits == sign) bits = 0;
  return bits ^ ((bits & sign) ? ~decltype(bits)(0) : sign);
}

// Merge adjacent sorted runs. Each item ranks itself in the opposite run;
// lower/upper bound gives the left run precedence on ties.
template <typename T>
__global__ void k_merge_trajectory_runs(
    T const* keys,
    int32_t const* ids,
    T* out_keys,
    int32_t* out_ids,
    int n,
    int width) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int const base = blockIdx.y * n;
  int const run = i & ~(width - 1);
  int const other = run ^ width;
  bool const right = other < run;
  int lo = other, hi = other + min(width, n - other);
  auto const value = keys[base + i];
  auto const key = annealer_sort_key(value);
  while (lo < hi) {
    int const mid = lo + (hi - lo) / 2;
    auto const candidate = annealer_sort_key(keys[base + mid]);
    if (candidate < key || (right && candidate == key))
      lo = mid + 1;
    else
      hi = mid;
  }
  int const dest = base + min(run, other) + (i - run) + (lo - other);
  out_keys[dest] = value;
  out_ids[dest] = ids[base + i];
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
  // Workspace construction bounds 32 * poses * trajectories by INT32_MAX.
  // With >2048 trajectories this also keeps the grid's y dimension in range.
  int const count = n_poses * trajectories;
  size_t const key_bytes = sizeof(KeyT) * size_t(count);
  if (!sort_data
      || int64_t(key_bytes + sizeof(int32_t) * size_t(count)) > sort_bytes)
    throw std::invalid_argument("CUDA annealer sort workspace is too small");
  auto* aux_keys = static_cast<KeyT*>(sort_data);
  auto* aux_ids = reinterpret_cast<int32_t*>(aux_keys + count);
  dim3 tiles((trajectories - 1) / 2048 + 1, n_poses);
  k_annealer_block_radix_sort<KeyT, 256, 8, true>
      <<<tiles, 256, 0, stream>>>(scores, sorted, trajectories);
  KeyT* from = scores;
  int32_t* ids = sorted;
  dim3 grid((trajectories - 1) / 128 + 1, n_poses);
  for (int width = 2048; width < trajectories; width *= 2) {
    k_merge_trajectory_runs<<<grid, 128, 0, stream>>>(
        from, ids, aux_keys, aux_ids, trajectories, width);
    std::swap(from, aux_keys);
    std::swap(ids, aux_ids);
  }
  if (ids != sorted) {
    auto copy_back = [&](auto* dst, auto* src) {
      cudaMemcpyAsync(
          dst,
          src,
          sizeof(*dst) * size_t(count),
          cudaMemcpyDeviceToDevice,
          stream);
    };
    if constexpr (std::is_same_v<KeyT, double>) copy_back(scores, from);
    copy_back(sorted, ids);
  }
}

template <typename Energy2bT>
__global__ void k_cache_reverse_offsets(
    AnnealerGraphView g, int n_rows, int32_t* high_deg_flag) {
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_rows) return;
  int const pose = row / g.max_n_res, block = row % g.max_n_res;
  int64_t const row_begin = g.neighbor_row_offsets[row];
  int64_t const row_end = g.neighbor_row_offsets[row + 1];
  if (high_deg_flag != nullptr && (row_end - row_begin) > 16)
    atomicExch(high_deg_flag, 1);
  for (int64_t edge = row_begin; edge < row_end; ++edge) {
    int const nb = g.neighbor_blocks[edge];
    int64_t const rev = ig_find_edge(
        g.neighbor_row_offsets,
        g.neighbor_blocks,
        pose * g.max_n_res + nb,
        block);
    g.edge_pack[edge] = make_int2(
        nb, static_cast<int32_t>(g.neighbor_chunk_offset_offsets[rev]));
  }
}

// For a pose with N rotamers the next prefix advances by at least
// max_n_res + floor(N / stride), enough for sum(ceil(count_i / stride)).
__device__ __forceinline__ int64_t
lite_offset(int pose, int max_n_res, int rotamer_offset) {
  return int64_t(pose) * max_n_res
         + rotamer_offset / FunnelSchedule::quench_lite_stride;
}

// Build the per-pose strided rotamer list for lite quench in warp-parallel
// once before Phase::high (320x smaller workspace than per-trajectory tables).
template <typename Energy2bT>
__global__ void k_build_lite_rotamers(
    AnnealerGraphView g,
    int32_t* __restrict__ lite_rotamers,
    int32_t* __restrict__ lite_counts,
    int64_t capacity) {
  constexpr int kStride = FunnelSchedule::quench_lite_stride;
  int const pose = blockIdx.x, lane = threadIdx.x;
  int const n_res = g.pose_n_res[pose], n_rot = g.pose_n_rotamers[pose];
  if (n_res <= 0 || n_rot <= 0) {
    if (!lane) lite_counts[pose] = 0;
    return;
  }
  int64_t const begin =
      lite_offset(pose, g.max_n_res, g.pose_rotamer_offset[pose]);
  int64_t const limit = int64_t(n_res) + n_rot / kStride;
  if (g.pose_rotamer_offset[pose] < 0 || n_res > g.max_n_res
      || n_rot > INT32_MAX / 2 || begin + limit > capacity)
    __trap();
  int32_t* out = lite_rotamers + begin;
  int const base_row = pose * g.max_n_res;
  int64_t total = 0;
  for (int base = 0; base < n_res; base += 32) {
    int const i = base + lane;
    int const count = i < n_res ? g.n_rotamers_for_res[base_row + i] : 0;
    if (count > n_rot) __trap();
    int const n_i = count > 0 ? ((count - 1) / kStride + 1) : 0;
    int prefix = n_i;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int const other = __shfl_up_sync(0xffffffffu, prefix, off);
      if (lane >= off) prefix += other;
    }
    int64_t const start = total + prefix - n_i;
    total += __shfl_sync(0xffffffffu, prefix, 31);
    if (total > n_rot || total > limit) __trap();
    if (n_i > 0) {
      int const oneb_off = g.oneb_offsets[base_row + i];
      for (int k = 0; k < n_i; ++k) out[start + k] = oneb_off + k * kStride;
    }
  }
  if (!lane) lite_counts[pose] = total;
}

template <typename Energy2bT>
__global__ void k_final_reindexing(
    AnnealerGraphView g,
    double const* __restrict__ final_scores,
    int32_t const* __restrict__ sorted_traj,
    int32_t const* __restrict__ scratch,
    int64_t scratch_pose_stride,
    int64_t scratch_traj_stride,
    TView<float, 2, Device::CUDA> scores_out,
    TView<int32_t, 3, Device::CUDA> assign_out,
    int final_count,
    int n_threads) {
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_threads) return;
  int const lane = tid & 31;
  int const pose = (tid >> 5) / final_count, traj = (tid >> 5) % final_count;
  if (!lane)
    scores_out[pose][traj] =
        static_cast<float>(final_scores[pose * final_count + traj]);
  if (!g.pose_n_rotamers[pose]) return;
  int const source = sorted_traj[pose * final_count + traj];
  int32_t const* src =
      scratch + pose * scratch_pose_stride + source * scratch_traj_stride;
  int const n_res = g.pose_n_res[pose];
  for (int i = lane; i < n_res; i += 32) assign_out[pose][traj][i] = src[i];
}

// Full-energy reseeds are infrequent. Share their scan across cooling and
// final scoring instead of extending the proposal loop's live register set.
template <int ChunkSize, class CurT, class Meta>
__device__ __noinline__ double total_energy_stride(
    AnnealerGraphView const& graph,
    int n_res,
    int rank,
    int stride,
    CurT const* __restrict__ cur_ptr,
    Meta const meta) {
  int const chunk_size = ChunkSize ? ChunkSize : graph.chunk_size;
  double totalE = 0;
  for (int i = rank; i < n_res; i += stride)
    totalE += double(__ldg(graph.energy1b + int(cur_ptr[i]) + meta.oneb_at(i)));
  for (int i = rank; i < n_res; i += stride) {
    auto const a =
        ig_chunk_fast<ChunkSize>(int(cur_ptr[i]), meta.nrot_at(i), chunk_size);
    int64_t const edge_end = meta.row_end(i);
    for (int64_t edge = meta.row_begin(i); edge < edge_end; ++edge) {
      int const j = __ldg(graph.neighbor_blocks + edge);
      if (j <= i) continue;
      auto const b = ig_chunk_fast<ChunkSize>(
          int(cur_ptr[j]), meta.nrot_at(j), chunk_size);
      int64_t const pair_idx = __ldg(graph.neighbor_chunk_offset_offsets + edge)
                               + static_cast<int64_t>(a.index) * b.count
                               + b.index;
      int64_t const offset = __ldg(graph.chunk_offsets + pair_idx);
      if (offset >= 0)
        totalE += double(__ldg(graph.energy2b + offset + a.entry(b)));
    }
  }
  return totalE;
}

struct MoveProposal {
  int res, new_rot, n_choices, first;
  int32_t row_begin, row_end;
  float e1b_new, accept_rand;
};

struct alignas(16) SpecStep {
  double delta_e;
  int32_t res, rot, accept;
};

// Keep the rare exact comparison out of the trajectory's register allocation.
static __device__ __noinline__ bool exact_accept(double z, float u) {
  return double(u) < exp(z);
}

// u is in [2^-33, 1], so log(u) is in [-23, 0]. Near a decision
// boundary, __logf and the rounded float product each err by < 1e-5
// there. Outside the conservative guard band the sign is unambiguous.
// Keep the libdevice comparison inside it, including ties at u == 1.
__device__ __forceinline__ bool accept_move(
    double delta, double inv_temp, float u) {
  if (delta <= 0.0) return true;
  float const d = float(delta) * float(inv_temp) - __logf(u);
  if (d > 0.0001f) return true;
  if (d < -0.0001f) return false;
  return exact_accept(delta * inv_temp, u);
}

template <int ChunkSize, int TileSize, int SpecK, class CurT, class Meta>
struct TrajectoryRunner {
  static constexpr bool is_spec = SpecK > 0;
  cooperative_groups::thread_block_tile<TileSize> g;
  int n_res, tile_idx;
  SpecStep (*s_step)[SpecK > 0 ? SpecK : 1];
  double* s_reduce;
  CurT* __restrict__ cur_ptr;
  Meta meta;

  template <class Rows>
  static __device__ __forceinline__ double energy(
      AnnealerGraphView const& graph,
      int n_res,
      cooperative_groups::thread_block_tile<TileSize> g,
      int tile_idx,
      double* s_reduce,
      CurT const* __restrict__ cur_ptr,
      Rows const rows) {
    // A 16-lane tile folds two halves of the same 32-lane energy tree.
    constexpr int stride = (SpecK ? SpecK : 1) * 32;
    int const lane =
        SpecK == 0
            ? g.thread_rank()
            : (TileSize == 16 ? tile_idx * 32 + g.thread_rank() : threadIdx.x);
    double partial = total_energy_stride<ChunkSize>(
        graph, n_res, lane, stride, cur_ptr, rows);
    if constexpr (TileSize == 16)
      partial += total_energy_stride<ChunkSize>(
          graph, n_res, lane + 16, stride, cur_ptr, rows);
    double const wsum = tile_sum<TileSize>(g, partial);
    if constexpr (SpecK == 0) return wsum;
    if (g.thread_rank() == 0) s_reduce[tile_idx] = wsum;
    __syncthreads();
    double total = 0;
#pragma unroll
    for (int w = 0; w < SpecK; ++w) total += s_reduce[w];
    __syncthreads();
    return total;
  }

  // Exact per-edge two-sided delta evaluation in FP64:
  //   delta_e = (double(e1b_new) - double(e1b_prev))
  //             + sum_k (double(e2b(new, k)) - double(e2b(prev, k)))
  // Widening before per-edge subtraction and reducing in double prevents both
  // FP32 cancellation and intermediate +/-inf overflow on extreme pair terms.
  __device__ __forceinline__ double eval_delta(
      AnnealerGraphView const& graph,
      int prev_rot,
      MoveProposal const& move,
      int32_t chunk_size) const {
    int const lane = g.thread_rank();
    auto const prop =
        ig_chunk_fast<ChunkSize>(move.new_rot, move.n_choices, chunk_size);
    auto const prev =
        ig_chunk_fast<ChunkSize>(prev_rot, move.n_choices, chunk_size);
    double acc =
        lane == 0 ? double(move.e1b_new)
                        - double(__ldg(graph.energy1b + move.first + prev_rot))
                  : 0.0;
    // Each chunk-table index fits int32 (validated before launch). Energy
    // offsets stay int64. Load both sparse offsets before following either.
    for (int64_t edge = int64_t(move.row_begin) + lane; edge < move.row_end;
         edge += TileSize) {
      int2 const e = __ldg(graph.edge_pack + edge);
      auto const nb = ig_chunk_pos<ChunkSize>(cur_ptr[e.x], chunk_size);
      int const base = e.y + nb.index * prop.count;
      int64_t const next = __ldg(graph.chunk_offsets + (base + prop.index));
      int64_t const old =
          prop.index == prev.index
              ? next
              : __ldg(graph.chunk_offsets + (base + prev.index));
      auto read = [&](int64_t off, IgChunk rot) -> double {
        int64_t const entry = ChunkSize
                                  ? int64_t(nb.offset * rot.size + rot.offset)
                                  : int64_t(nb.offset) * rot.size + rot.offset;
        return off < 0 ? 0.0 : double(__ldg(graph.energy2b + off + entry));
      };
      acc += read(next, prop) - read(old, prev);
    }
    return tile_sum<TileSize>(g, acc);
  }

  template <bool Cooling>
  __device__ __forceinline__ MoveProposal
  proposal(AnnealerGraphView const& graph, int rot, uint4 r = {}) const {
    MoveProposal p{};
    if constexpr (Cooling) p.accept_rand = u32_to_uniform(r.z);
    p.res = __ldg(graph.res_for_rot + rot);
    p.first = meta.oneb_at(p.res);
    p.n_choices = meta.nrot_at(p.res);
    p.new_rot = Cooling ? u32_in_range(r.y, p.n_choices) : rot - p.first;
    p.e1b_new = __ldg(graph.energy1b + (Cooling ? p.first + p.new_rot : rot));
    p.row_begin = meta.row_begin(p.res);
    p.row_end = meta.row_end(p.res);
    return p;
  }

  __device__ __forceinline__ int broadcast_move(
      MoveProposal& p, int src_lane) const {
    p.res = g.shfl(p.res, src_lane);
    p.new_rot = g.shfl(p.new_rot, src_lane);
    int const prev_rot = static_cast<int>(cur_ptr[p.res]);
    if (p.new_rot == prev_rot) return prev_rot;
    p.n_choices = g.shfl(p.n_choices, src_lane);
    p.first = g.shfl(p.first, src_lane);
    p.row_begin = g.shfl(p.row_begin, src_lane);
    p.row_end = g.shfl(p.row_end, src_lane);
    p.e1b_new = g.shfl(p.e1b_new, src_lane);
    return prev_rot;
  }

  template <bool Cooling, class Sample, class Record, class Advance>
  __device__ __forceinline__ void run_round(
      AnnealerGraphView const& graph,
      int steps,
      bool single,
      int& parity,
      double inv_temp,
      Sample sample,
      Record record,
      Advance advance_clock) const {
    int const chunk_size = ChunkSize ? ChunkSize : graph.chunk_size;
    int const lane_id = g.thread_rank();
    if (is_spec && !single) {
      // Each lane prepares one state-independent proposal. Rejected lookahead
      // is retried against the new assignment, reusing only its RNG and static
      // graph metadata (never a previous rotamer or an acceptance decision).
      int batch_base = -1, j = 0;
      MoveProposal batch{};
      while (j < steps) {
        int const step_idx = j + tile_idx;
        if (step_idx < steps) {
          int const base = step_idx & ~(TileSize - 1);
          if (batch_base != base) {
            batch_base = base;
            batch = sample(base);
          }
          MoveProposal p = batch;
          int const src = step_idx & (TileSize - 1);
          int const prev = broadcast_move(p, src);
          if (prev == p.new_rot) {
            if (lane_id == 0) s_step[parity][tile_idx].accept = 0;
          } else {
            if constexpr (Cooling) p.accept_rand = g.shfl(p.accept_rand, src);
            double const delta = eval_delta(graph, prev, p, chunk_size);
            if (lane_id == 0) {
              bool const acc = Cooling
                                   ? accept_move(delta, inv_temp, p.accept_rand)
                                   : (delta < 0.0);
              s_step[parity][tile_idx] = {delta, p.res, p.new_rot, acc ? 1 : 0};
            }
          }
        } else if (lane_id == 0) {
          s_step[parity][tile_idx].accept = 0;
        }
        __syncthreads();

        uint32_t accept_mask = 0u;
#pragma unroll
        for (int w = 0; w < SpecK; ++w)
          if (s_step[parity][w].accept) accept_mask |= (1u << w);
        int advance = SpecK;
        if (accept_mask != 0u) {
          int const m = __ffs(accept_mask) - 1;
          SpecStep const win = s_step[parity][m];
          if (threadIdx.x == 0) cur_ptr[win.res] = static_cast<CurT>(win.rot);
          __syncthreads();
          record(win.delta_e, threadIdx.x, SpecK * TileSize);
          advance = m + 1;
        } else if constexpr (Cooling) {
          int const rem = steps - j;
          advance = rem < SpecK ? rem : SpecK;
        }
        j += advance;
        parity ^= 1;
        advance_clock(advance);
      }
    } else if (!is_spec || tile_idx == 0) {
      MoveProposal batch{};
      for (int j = 0; j < steps; ++j) {
        int const lane = j & (TileSize - 1);
        if (!lane) batch = sample(j);
        auto p = batch;
        int const prev = broadcast_move(p, lane);
        if (p.new_rot == prev) continue;
        double const delta = eval_delta(graph, prev, p, chunk_size);
        bool accepted;
        if constexpr (Cooling) {
          float const u = g.shfl(batch.accept_rand, lane);
          int acc = lane_id == 0 ? accept_move(delta, inv_temp, u) : 0;
          accepted = g.shfl(acc, 0);
        } else {
          accepted = delta < 0.0;
        }
        if (accepted) {
          g.sync();
          if (lane_id == 0) cur_ptr[p.res] = static_cast<CurT>(p.new_rot);
          g.sync();
          record(delta, lane_id, TileSize);
        }
        if constexpr (!is_spec) advance_clock(1);
      }
    }
  }

  template <bool High>
  __device__ void cool(
      AnnealerGraphView const& graph,
      int n_rotamers,
      int pose_rotamer_offset,
      PhiloxStream const& rng,
      uint64_t rng_base,
      int32_t* __restrict__ best_ptr) const {
    using S = FunnelSchedule;
    constexpr int rounds = High ? S::outer_hitemp : S::outer_lotemp;
    constexpr float lo_temp = High ? S::low_temp_initial : S::low_temp_later;
    float temperature = High ? S::high_temp_initial : S::high_temp_later;
    int const lane_id = g.thread_rank();
    double best_energy =
        energy(graph, n_res, g, tile_idx, s_reduce, cur_ptr, meta);
    double cur_energy = best_energy;
    int n_steps = 0, parity = 0;
    int const steps =
        int(n_rotamers * (High ? S::inner_mult_hitemp : S::inner_mult_lotemp));
    // On short, sparse hot trajectories, a single tile can advance the state
    // without block-wide proposal arbitration. Preserve the CTA energy tree
    // and only switch when the 10,000-step recalculation cannot occur.
    bool const single =
        High && is_spec
        && std::is_same_v<Meta, SharedResMeta> && steps <= 9999 / rounds
        && int64_t(meta.row_end(n_res - 1)) - meta.row_begin(0) <= 8LL * n_res;

    for (int i = 0; i < rounds; ++i) {
      double const inv_temp = -1.0 / static_cast<double>(temperature);
      uint64_t const round_base =
          rng_base + static_cast<uint64_t>(i) * static_cast<uint64_t>(steps);
      auto sample = [&](int base) {
        auto const r = rng.at(round_base + uint64_t(base + lane_id));
        int const rot = u32_in_range(r.x, n_rotamers) + pose_rotamer_offset;
        return proposal<true>(graph, rot, r);
      };
      auto record = [&](double delta, int rank, int stride) {
        cur_energy += delta;
        if (cur_energy < best_energy) {
          best_energy = cur_energy;
          for (int k = rank; k < n_res; k += stride)
            best_ptr[k] = static_cast<int32_t>(cur_ptr[k]);
        }
      };
      auto advance_clock = [&](int count) {
        n_steps += count;
        if (n_steps >= 10000) {
          n_steps = 0;
          cur_energy =
              energy(graph, n_res, g, tile_idx, s_reduce, cur_ptr, meta);
        }
      };
      run_round<true>(
          graph,
          steps,
          single,
          parity,
          inv_temp,
          sample,
          record,
          advance_clock);
      temperature = S::cooling_factor * (temperature - lo_temp) + lo_temp;
    }
  }
};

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
  int high_traj, low_traj;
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
    bool SmemMeta>
__device__ __forceinline__ void execute_anneal_trajectory(
    AnnealerGraphView const& graph,
    AnnealerTrajectoryArgs<Phase> const& args,
    int n_threads,
    int res_stride,
    unsigned char* dyn_smem,
    SpecStep (*s_step)[SpecK > 0 ? SpecK : 1],
    double* s_reduce) {
  auto g = cooperative_groups::tiled_partition<TileSize>(
      cooperative_groups::this_thread_block());
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (!SpecK) {
    if (tid >= n_threads) return;
  }
  constexpr bool high = Phase == AnnealPhase::high;
  constexpr bool low = Phase == AnnealPhase::low;
  constexpr bool full = Phase == AnnealPhase::full;
  constexpr bool is_spec = SpecK > 0;
  constexpr int stride = is_spec ? (SpecK * TileSize) : TileSize;
  int const traj_global = SpecK ? blockIdx.x : tid / TileSize;
  int const tile_idx = threadIdx.x / TileSize;
  int const rank = SpecK ? threadIdx.x : g.thread_rank();
  int const pose = traj_global / args.trajectories;
  int const traj = traj_global % args.trajectories;
  // Keep the CTA-wide output address uniform through speculative rounds.
  int const slot_index =
      is_spec ? pose * args.trajectories + traj : traj_global;
  int const n_res = graph.pose_n_res[pose];
  int const n_rotamers = graph.pose_n_rotamers[pose];
  if (rank == 0) args.sorted_trajectories[slot_index] = traj;
  if (n_res <= 0 || n_rotamers <= 0) {
    if (rank == 0) args.scores[slot_index] = 0;
    return;
  }

  int const row_base = pose * graph.max_n_res;
  GlobalResMeta const gmeta{
      graph.oneb_offsets + row_base,
      graph.n_rotamers_for_res + row_base,
      graph.neighbor_row_offsets + row_base};

  uint16_t* smem_cur = nullptr;
  if constexpr (UseCache) {
    smem_cur = reinterpret_cast<uint16_t*>(dyn_smem);
    if constexpr (!is_spec) smem_cur += tile_idx * res_stride;
  }
  using Meta = std::conditional_t<SmemMeta, SharedResMeta, GlobalResMeta>;
  Meta meta;
  if constexpr (SmemMeta) {
    static_assert(UseCache);
    auto* const s_oneb = reinterpret_cast<int32_t*>(smem_cur + res_stride);
    int32_t* const s_nrot = s_oneb + res_stride;
    int32_t* const s_row_offsets = s_nrot + res_stride;
    // Published by the sync() after trajectory initialization below.
    for (int k = rank; k <= n_res; k += stride) {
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

  using CurT = std::conditional_t<UseCache, uint16_t, int32_t>;
  auto sync = [&]() {
    if constexpr (is_spec)
      __syncthreads();
    else
      g.sync();
  };

  int const max_n_res = graph.max_n_res;
  int const pose_rotamer_offset = graph.pose_rotamer_offset[pose];
  auto assignment = [&](auto* base, int width, int index) {
    return base + (int64_t(pose) * width + index) * max_n_res;
  };
  auto* scratch = assignment(args.scratch, args.low_traj, traj);
  auto* output =
      low ? assignment(args.low_survivors, args.low_traj, traj) : scratch;
  CurT* cur_ptr = [&] {
    if constexpr (UseCache)
      return smem_cur;
    else
      return output;
  }();
  auto* best_ptr =
      high ? assignment(args.high_survivors, args.high_traj, traj) : scratch;

  uint64_t const seed =
      args.seeds[int(Phase) + (args.independent_pose_seeds ? 3 * pose : 0)];
  uint32_t const sequence = static_cast<uint32_t>(
      (args.independent_pose_seeds ? traj : traj_global) * 32);

  if constexpr (high) {
    for (int k = rank; k < n_res; k += stride) {
      int const lane = stride % 32 == 0 ? rank & 31 : k & 31;
      PhiloxStream const init_rng(seed, sequence + lane);
      int const count = gmeta.nrot_at(k);
      int const rot =
          count > 0 ? u32_in_range(init_rng.at(k >> 5).x, count) : 0;
      cur_ptr[k] = rot;
      best_ptr[k] = rot;
    }
  } else {
    int const width = low ? args.high_traj : args.low_traj;
    int const slot = low ? traj / FunnelSchedule::lotemp_expansions : traj;
    int const source = args.prev_sorted_traj[pose * width + slot];
    auto const* src = assignment(
        low ? args.high_survivors : args.low_survivors, width, source);
    for (int k = rank; k < n_res; k += stride) {
      int const rot = src[k];
      cur_ptr[k] = rot;
      if constexpr (low) best_ptr[k] = rot;
    }
  }
  sync();

  TrajectoryRunner<ChunkSize, TileSize, SpecK, CurT, Meta> const runner{
      g, n_res, tile_idx, s_step, s_reduce, cur_ptr, meta};

  if constexpr (!full) {
    uint64_t const initial =
        high ? static_cast<uint64_t>((n_res - 1) / 32 + 1) : 0ull;
    runner.template cool<high>(
        graph,
        n_rotamers,
        pose_rotamer_offset,
        PhiloxStream(seed, sequence),
        initial,
        best_ptr);
    sync();
    for (int k = rank; k < n_res; k += stride)
      cur_ptr[k] = static_cast<CurT>(best_ptr[k]);
    sync();
  }

  uint4 const quench_keys =
      PhiloxStream(seed ^ 0x9e3779b97f4a7c15ull, sequence).at(0);
  int32_t const* lite_pose =
      full ? nullptr
           : args.lite_rotamers
                 + lite_offset(pose, max_n_res, pose_rotamer_offset);
  int const steps = full ? n_rotamers : args.lite_counts[pose];
  if (steps > 0) {
    int parity = 0;
    auto sample = [&](int base) {
      int const k = base + g.thread_rank();
      auto const i = feistel_permute(k < steps ? k : base, steps, quench_keys);
      int const rot =
          full ? pose_rotamer_offset + int(i) : __ldg(lite_pose + i);
      return runner.template proposal<false>(graph, rot);
    };
    runner.template run_round<false>(
        graph,
        steps,
        false,
        parity,
        0.0,
        sample,
        [](double, int, int) {},
        [](int) {});
  }

  if constexpr (!high && UseCache) {
    for (int k = rank; k < n_res; k += stride) output[k] = cur_ptr[k];
  }

  // Full-warp quench scores only once. The global scan shortens live ranges
  // there. Half-warps reuse their staged metadata across two scan calls.
  using Runner = TrajectoryRunner<ChunkSize, TileSize, SpecK, CurT, Meta>;
  double score;
  if constexpr (full && TileSize == 32)
    score = Runner::energy(graph, n_res, g, tile_idx, s_reduce, cur_ptr, gmeta);
  else
    score = Runner::energy(graph, n_res, g, tile_idx, s_reduce, cur_ptr, meta);
  if (rank == 0)
    args.scores[slot_index] = static_cast<PhaseScore<Phase>>(score);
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
    int K>
__global__
__launch_bounds__(K* TileSize, (K * TileSize == 256 ? 4 : (K * TileSize == 128 ? 5 : 10))) void k_anneal_trajectory_spec(
    annealer_detail::AnnealerGraphView graph,
    AnnealerTrajectoryArgs<Phase> args,
    int res_stride) {
  extern __shared__ __align__(8) unsigned char dyn_smem[];
  __shared__ annealer_detail::SpecStep s_step[2][K];
  __shared__ double s_reduce[K];
  annealer_detail::execute_anneal_trajectory<
      ChunkSize,
      TileSize,
      Phase,
      UseCache,
      K,
      SmemMeta>(graph, args, 0, res_stride, dyn_smem, s_step, s_reduce);
}

// High-batch throughput kernel: 64/TileSize independent trajectories per CTA
// when total trajectory count already saturates all SMs.
template <int ChunkSize, AnnealPhase Phase, bool UseCache, int TileSize>
__global__ __launch_bounds__(64, 8) void k_anneal_trajectory(
    annealer_detail::AnnealerGraphView graph,
    AnnealerTrajectoryArgs<Phase> args,
    int n_threads,
    int res_stride) {
  extern __shared__ __align__(8) unsigned char dyn_smem[];
  annealer_detail::
      execute_anneal_trajectory<ChunkSize, TileSize, Phase, UseCache, 0, false>(
          graph, args, n_threads, res_stride, dyn_smem, nullptr, nullptr);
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

  annealer_detail::AnnealerGraphView graph{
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
      ig.energy2b_.data(),
      max_n_res,
      ig.chunk_size_};

  constexpr int nt_io = 128;
  int const n_rows = n_poses * max_n_res;
  int64_t const n_edges = ig.neighbor_blocks_.size(0);
  int64_t const total_res = int64_t(n_poses) * max_n_res;
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  bool const stream_capturing =
      cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess
      && capture_status != cudaStreamCaptureStatusNone;
  bool const check_max_deg = ChunkSize == 16 && n_rows > 0 && n_edges > 0
                             && n_edges <= total_res * 16 && !stream_capturing;
  auto* flag = check_max_deg ? ws.degree_flag.data() : nullptr;
  if (check_max_deg) cudaMemsetAsync(flag, 0, sizeof(int32_t), stream);
  if (n_rows > 0)
    annealer_detail::k_cache_reverse_offsets<float>
        <<<(n_rows - 1) / nt_io + 1, nt_io, 0, stream>>>(graph, n_rows, flag);
  annealer_detail::k_build_lite_rotamers<float><<<n_poses, 32, 0, stream>>>(
      graph,
      ws.lite_rotamers.data(),
      ws.lite_counts.data(),
      ws.lite_rotamers.size(0));

  auto const& props = annealer_detail::cached_device_props();
  int const sm_ver = props.major * 10 + props.minor;
  int const sm_count = props.multiProcessorCount;
  // Only cached kernels need a stride. Round to two uint16 entries so the
  // speculative int32 metadata starts at its required alignment.
  int const res_stride = max_n_res <= long_cache ? (max_n_res + 1) & ~1 : 0;
  bool low_degree = n_edges == 0 && total_res > 0;
  if (check_max_deg) {
    int32_t degree = 1;
    auto status = cudaMemcpyAsync(
        &degree, flag, sizeof(degree), cudaMemcpyDeviceToHost, stream);
    low_degree = status == cudaSuccess
                 && cudaStreamSynchronize(stream) == cudaSuccess && degree == 0;
  }
  bool const use_cache =
      sm_ver >= 75 && max_n_res > 0 && ig.energy1b_.size(0) <= UINT16_MAX;
  size_t const cache_bytes = size_t(res_stride) * sizeof(uint16_t);

  auto launch = [&](auto phase_tag,
                    auto scores,
                    auto sorted,
                    int32_t const* prev_sorted) {
    constexpr Phase phase = decltype(phase_tag)::value;
    int const trajectories = scores.size(1), count = n_poses * trajectories;
    AnnealerTrajectoryArgs<phase> const run_args{
        seeds,
        ws.high_survivors.data(),
        ws.low_survivors.data(),
        ws.scratch.data(),
        prev_sorted,
        ws.lite_rotamers.data(),
        ws.lite_counts.data(),
        ws.counts.high,
        ws.counts.low,
        scores.data(),
        sorted.data(),
        trajectories,
        independent_pose_seeds};
    constexpr int spec_k = phase == Phase::full ? 8 : 4;
    bool const use_spec = count <= spec_k * sm_count;
    bool const tiled_cache =
        use_cache && max_n_res <= (use_spec ? mid_cache : batch_long_cache);
    auto dispatch_tile = [&](auto tile_tag) {
      constexpr int tile_sz = decltype(tile_tag)::value;
      if (use_spec) {
        auto spec = [&](auto cache, auto metadata, size_t bytes) {
          k_anneal_trajectory_spec<
              ChunkSize,
              phase,
              decltype(cache)::value,
              decltype(metadata)::value,
              tile_sz,
              spec_k><<<count, spec_k * tile_sz, bytes, stream>>>(
              graph, run_args, res_stride);
        };
        if (tiled_cache) {
          spec(
              std::true_type{},
              std::true_type{},
              cache_bytes
                  + size_t(2 * res_stride + max_n_res + 1) * sizeof(int32_t));
        } else if constexpr (tile_sz == 32) {
          if (use_cache && max_n_res <= long_cache)
            spec(std::true_type{}, std::false_type{}, cache_bytes);
          else
            spec(std::false_type{}, std::false_type{}, 0);
        }
      } else {
        int const threads = tile_sz * count, blocks = (threads + 63) / 64;
        auto batch = [&](auto cache) {
          constexpr bool cached = decltype(cache)::value;
          size_t const bytes = cached ? (64 / tile_sz) * cache_bytes : 0;
          k_anneal_trajectory<ChunkSize, phase, cached, tile_sz>
              <<<blocks, 64, bytes, stream>>>(
                  graph, run_args, threads, res_stride);
        };
        if (tiled_cache)
          batch(std::true_type{});
        else if constexpr (tile_sz == 32)
          batch(std::false_type{});
      }
    };

    bool tiled = false;
    if constexpr (ChunkSize == 16) {
      tiled = low_degree && tiled_cache;
      if (tiled) dispatch_tile(std::integral_constant<int, 16>{});
    }
    if (!tiled) dispatch_tile(std::integral_constant<int, 32>{});

    annealer_detail::sort_annealer_trajectories<PhaseScore<phase>>(
        stream,
        scores.data(),
        sorted.data(),
        n_poses,
        trajectories,
        ws.sort_data,
        ws.sort_bytes);
    return sorted.data();
  };

  auto const* high = launch(
      std::integral_constant<Phase, Phase::high>{},
      ws.scores_hitemp,
      ws.sorted_hitemp_traj,
      nullptr);
  auto const* low = launch(
      std::integral_constant<Phase, Phase::low>{},
      ws.scores_lotemp,
      ws.sorted_lotemp_traj,
      high);
  auto const* final_order = launch(
      std::integral_constant<Phase, Phase::full>{},
      ws.final_scores,
      ws.sorted_fullquench_traj,
      low);

  int const final_count = ws.counts.final;
  int const final_threads = 32 * n_poses * final_count;
  if (final_threads > 0) {
    annealer_detail::k_final_reindexing<float>
        <<<(final_threads + nt_io - 1) / nt_io, nt_io, 0, stream>>>(
            graph,
            ws.final_scores.data(),
            final_order,
            ws.scratch.data(),
            ws.scratch.stride(0),
            ws.scratch.stride(1),
            scores_fullquench,
            rotamer_assignments_final,
            final_count,
            final_threads);
  }
}

}  // namespace tmol::pack::compiled
