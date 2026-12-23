#pragma once
#include <tmol/pack/compiled/cuda_annealer_workspace.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace tmol::pack::compiled {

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

  // Fallback for very large trajectory counts (> 2048 per pose) using
  // caller-owned workspace with zero dynamic allocations.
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

template <class IG>
__global__ void k_cache_reverse_offsets(IG ig, int n_rows, int max_n_res) {
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_rows) return;
  int const pose = row / max_n_res;
  int const block = row % max_n_res;
  for (int64_t edge = ig.neighbor_row_offsets_[row];
       edge < ig.neighbor_row_offsets_[row + 1];
       ++edge) {
    int64_t const reverse = ig_find_edge(
        ig.neighbor_row_offsets_,
        ig.neighbor_blocks_,
        pose * max_n_res + ig.neighbor_blocks_[edge],
        block);
    ig.reverse_neighbor_chunk_offset_offsets_[edge] =
        ig.neighbor_chunk_offset_offsets_[reverse];
  }
}

template <class IG>
__global__ void k_final_reindexing(
    IG ig,
    CudaAnnealerWorkspace ws,
    TView<float, 2, Device::CUDA> scores_fullquench,
    TView<int32_t, 3, Device::CUDA> rotamer_assignments_final,
    int n_fullquench_traj,
    int n_threads) {
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_threads) return;
  int const pose = tid / 32 / n_fullquench_traj;
  int const traj = tid / 32 % n_fullquench_traj;
  if (tid % 32 == 0)
    scores_fullquench[pose][traj] = ws.final_scores[pose][traj];
  if (!ig.n_rotamers(pose)) return;
  int const source = ws.sorted_fullquench_traj[pose][traj];
  for (int i = tid % 32; i < ig.n_res(pose); i += 32)
    rotamer_assignments_final[pose][traj][i] = ws.scratch[pose][source][i];
}

}  // namespace annealer_detail

template <typename T>
__device__ __inline__ T warp_sum(
    cooperative_groups::thread_block_tile<32> g, T val) {
  for (int offset = 16; offset; offset /= 2) val += g.shfl_down(val, offset);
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
  TView<int64_t, 1, D> reverse_neighbor_chunk_offset_offsets_;
  TView<int64_t, 1, D> chunk_offsets_;
  TView<Real, 1, D> energy1b_;
  TView<Real, 1, D> energy2b_;

  __device__
  int n_res(int pose) const { return pose_n_res_[pose]; }

  __device__
  int n_rotamers(int pose) const { return pose_n_rotamers_[pose]; }

  __device__
  int max_n_res() const { return n_rotamers_for_res_.size(1); }

  template <int ChunkSize, typename Sum = Real>
  __device__ Sum total_energy_for_assignment_parallel(
      int pose,
      cooperative_groups::thread_block_tile<32> g,
      TensorAccessor<Int, 1, D> rotamer_assignment) const {
    int32_t const chunk_size =
        ChunkSize == 0 ? chunk_size_ : static_cast<int32_t>(ChunkSize);
    Sum totalE = 0;
    int const n_res = pose_n_res_[pose];
    for (int i = g.thread_rank(); i < n_res; i += 32) {
      int const irot_local = rotamer_assignment[i];
      int const irot_global = irot_local + oneb_offsets_[pose][i];

      totalE += energy1b_[irot_global];
    }

    for (int i = g.thread_rank(); i < n_res; i += 32) {
      int const irot_local = rotamer_assignment[i];
      auto const a =
          ig_chunk(irot_local, n_rotamers_for_res_[pose][i], chunk_size);
      int const row = pose * max_n_res() + i;
      for (int64_t edge = neighbor_row_offsets_[row];
           edge < neighbor_row_offsets_[row + 1];
           ++edge) {
        int const j = neighbor_blocks_[edge];
        if (j <= i) {
          continue;
        }
        auto const b = ig_chunk(
            rotamer_assignment[j], n_rotamers_for_res_[pose][j], chunk_size);
        int64_t const offset =
            chunk_offsets_[neighbor_chunk_offset_offsets_[edge] + a.pair(b)];
        totalE += ig_pair_energy(energy2b_, offset, a, b);
      }
    }
    return warp_sum(g, totalE);
  }
};

// Map cuRAND's inclusive upper endpoint to zero.
__device__ __inline__ int curand_in_range(float uniform, int n) {
  int const index = int(uniform * n);
  return index < n ? index : 0;
}

__device__ __inline__ int curand_in_range(
    curandStatePhilox4_32_10_t* state, int n) {
  return curand_in_range(curand_uniform(state), n);
}

// A full quench visits all rotamers. The ranking quench takes a strided
// subset of each residue. Both use the same Fisher-Yates shuffle.
template <class IG, class Order>
__device__ int make_quench_order(
    IG const& ig,
    int pose,
    Order order,
    curandStatePhilox4_32_10_t* state,
    bool lite) {
  int n = 0;
  if (lite) {
    for (int i = 0; i < ig.n_res(pose); ++i) {
      int const count = ig.n_rotamers_for_res_[pose][i];
      for (int j = 0; j < count; j += FunnelSchedule::quench_lite_stride)
        order[n++] = ig.oneb_offsets_[pose][i] + j;
    }
  } else {
    n = ig.n_rotamers(pose);
    for (int i = 0; i < n; ++i) order[i] = ig.pose_rotamer_offset_[pose] + i;
  }
  for (int i = 0; i < n - 1; ++i) {
    int const j = i + curand_in_range(state, n - i);
    int const tmp = order[j];
    order[j] = order[i];
    order[i] = tmp;
  }
  return n;
}

// Bound the two assignment arrays to 8 or 16 KiB per CTA. Keep launch
// dimensions and the warp index into shared memory in agreement.
constexpr int short_cache = 256;
constexpr int long_cache = 2048;
constexpr int trajectory_warps(int capacity) {
  return capacity <= short_cache ? 4 : 1;
}

enum class AnnealPhase { high, low, full };

template <AnnealPhase Phase>
using PhaseScore =
    std::conditional_t<Phase == AnnealPhase::full, double, float>;

// One warp owns a trajectory. Cooling tracks the best state, while a
// greedy quench starts from that state.
template <
    int ChunkSize,
    bool Quench,
    int CacheSize = 0,
    tmol::Device D,
    typename Int,
    typename Real>
__device__ void anneal_trajectory(
    int pose,
    curandStatePhilox4_32_10_t* state,
    cooperative_groups::thread_block_tile<32> g,
    CudaInteractionGraph<D, Int, Real> ig,
    TensorAccessor<Int, 1, D> current,
    TensorAccessor<Int, 1, D> best,
    TensorAccessor<Int, 1, D> quench_order,
    AnnealPhase phase) {
  using S = FunnelSchedule;
  bool const high = phase == AnnealPhase::high;
  int const rounds = Quench ? 1 : (high ? S::outer_hitemp : S::outer_lotemp);
  float const lo_temp = high ? S::low_temp_initial : S::low_temp_later;
  float temperature = high ? S::high_temp_initial : S::high_temp_later;
  int32_t const chunk_size =
      ChunkSize == 0 ? ig.chunk_size_ : static_cast<int32_t>(ChunkSize);
  int const n_res = ig.n_res(pose);
  int const n_rotamers = ig.n_rotamers(pose);
  int const pose_rotamer_offset = ig.pose_rotamer_offset_[pose];

  auto original_best = best;
  int64_t const assignment_size = n_res;
  int64_t const assignment_stride = 1;
  // Both states start at the same assignment. Only the best must be
  // copied back after cooling.
  if constexpr (CacheSize > 0) {
    constexpr int warps = trajectory_warps(CacheSize);
    __shared__ Int current_cache[warps][CacheSize];
    __shared__ Int best_cache[warps][CacheSize];
    int const warp = threadIdx.x / 32;
    for (int k = g.thread_rank(); k < n_res; k += 32) {
      current_cache[warp][k] = current[k];
      best_cache[warp][k] = current[k];
    }
    g.sync();
    current = TensorAccessor<Int, 1, D>(
        current_cache[warp], &assignment_size, &assignment_stride);
    best = TensorAccessor<Int, 1, D>(
        best_cache[warp], &assignment_size, &assignment_stride);
  }

  float best_energy = 0.0f;
  float energy = 0.0f;
  if constexpr (!Quench) {
    best_energy = ig.template total_energy_for_assignment_parallel<ChunkSize>(
        pose, g, current);
    energy = best_energy;
  }
  int n_steps = 0;

  int steps = 0;
  if constexpr (Quench) {
    if (!g.thread_rank())
      steps = make_quench_order(
          ig, pose, quench_order, state, phase != AnnealPhase::full);
    g.sync();
    steps = g.shfl(steps, 0);
  } else {
    steps =
        int(n_rotamers * (high ? S::inner_mult_hitemp : S::inner_mult_lotemp));
  }
  for (int i = 0; i < rounds; ++i) {
    // Proposals depend only on the graph and random stream. Prepare 32 in
    // parallel, then evaluate them in order against the live assignment.
    int target = 0, choice = 0;
    int64_t begin = 0, end = 0;
    int offset = 0, count = 0;
    float draw = 0;
    for (int j = 0; j < steps; ++j) {
      int const lane = j % 32;
      if (!lane) {
        int rot = 0;
        float uniform = 0;
        if constexpr (Quench) {
          int const k = j + g.thread_rank();
          rot = quench_order[k < steps ? k : j];
        } else {
          float4 const rands = curand_uniform4(state);
          rot = curand_in_range(rands.x, n_rotamers) + pose_rotamer_offset;
          uniform = rands.y;
          draw = rands.z;
          // Keep lane zero at the next round's first draw even when the
          // last group has fewer than 32 proposals.
          skipahead(4 * min(31, steps - j - 1), state);
        }
        target = ig.res_for_rot_[rot];
        offset = ig.oneb_offsets_[pose][target];
        count = ig.n_rotamers_for_res_[pose][target];
        choice = Quench ? rot - offset : curand_in_range(uniform, count);
        int const row = pose * ig.max_n_res() + target;
        begin = ig.neighbor_row_offsets_[row];
        end = ig.neighbor_row_offsets_[row + 1];
      }
      int const res = g.shfl(target, lane);
      int const local_new_rot = g.shfl(choice, lane);
      int const local_prev_rot = current[res];
      // Skip no-op substitutions
      if (local_new_rot == local_prev_rot) {
        continue;
      }

      int const n_choices = g.shfl(count, lane);
      auto const proposed = ig_chunk(local_new_rot, n_choices, chunk_size);
      auto const previous = ig_chunk(local_prev_rot, n_choices, chunk_size);

      int const first = g.shfl(offset, lane);
      int const global_new_rot = first + local_new_rot;
      int const global_prev_rot = first + local_prev_rot;
      float delta_e =
          (g.thread_rank() == 0)
              ? ig.energy1b_[global_new_rot] - ig.energy1b_[global_prev_rot]
              : 0.0f;

      int64_t const row_begin = g.shfl(begin, lane);
      int64_t const row_end = g.shfl(end, lane);

      for (int64_t edge = row_begin + g.thread_rank(); edge < row_end;
           edge += 32) {
        int const k = ig.neighbor_blocks_[edge];
        auto const neighbor =
            ig_chunk(current[k], ig.n_rotamers_for_res_[pose][k], chunk_size);
        auto const move = ig_move_energies(
            ig.chunk_offsets_,
            ig.energy2b_,
            ig.reverse_neighbor_chunk_offset_offsets_[edge],
            neighbor,
            proposed,
            previous);
        delta_e += move.proposed - move.previous;
      }

      float const total_delta_e = warp_sum(g, delta_e);

      float const accept_rand = g.shfl(draw, lane);
      bool const accept =
          total_delta_e < 0.0f
          || (!Quench && accept_rand < expf(-total_delta_e / temperature));
      if (accept) {
        // All reads of the preceding assignment must finish before a write.
        g.sync();
        if (g.thread_rank() == 0) {
          current[res] = local_new_rot;
        }
        g.sync();
        if constexpr (!Quench) {
          energy += total_delta_e;
          if (energy < best_energy) {
            best_energy = energy;
            for (int k = g.thread_rank(); k < n_res; k += 32) {
              best[k] = current[k];
            }
          }
        }
      }

      // Periodically recompute total energy to correct floating-point drift
      if constexpr (!Quench) {
        if (++n_steps > 10000) {
          n_steps = 0;
          energy = ig.template total_energy_for_assignment_parallel<ChunkSize>(
              pose, g, current);
        }
      }
    }

    temperature =
        FunnelSchedule::cooling_factor * (temperature - lo_temp) + lo_temp;
  }

  if constexpr (CacheSize > 0) {
    g.sync();
    for (int k = g.thread_rank(); k < n_res; k += 32) {
      original_best[k] = best[k];
    }
    g.sync();
  }
}

template <int ChunkSize, AnnealPhase Phase, int CacheSize, int NT, class IG>
__global__ __launch_bounds__(NT, 5) void k_anneal_trajectory(
    IG ig,
    uint64_t const* __restrict__ seeds,
    CudaAnnealerWorkspace ws,
    TView<PhaseScore<Phase>, 2, Device::CUDA> scores,
    TView<int32_t, 2, Device::CUDA> sorted_trajectories,
    bool independent_pose_seeds,
    int n_threads) {
  using S = FunnelSchedule;
  constexpr bool high = Phase == AnnealPhase::high;
  constexpr bool full = Phase == AnnealPhase::full;

  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_threads) return;

  cooperative_groups::thread_block_tile<32> g =
      cooperative_groups::tiled_partition<32>(
          cooperative_groups::this_thread_block());
  int const trajectories = scores.size(1);
  int const pose = tid / 32 / trajectories;
  int const traj = tid / 32 % trajectories;
  int const n_res = ig.n_res(pose);
  if (!g.thread_rank()) {
    sorted_trajectories[pose][traj] = traj;
  }
  if (!n_res || !ig.n_rotamers(pose)) {
    if (!g.thread_rank()) scores[pose][traj] = 0;
    return;
  }

  int const lane = g.thread_rank();
  auto current =
      (Phase == AnnealPhase::low ? ws.low_survivors : ws.scratch)[pose][traj];
  auto best = (high ? ws.high_survivors : ws.scratch)[pose][traj];
  auto order = (full ? ws.fullquench_order : ws.quench_lite_order)[pose][traj];

  // A per-pose seed reproduces the standalone trajectory numbering.
  uint64_t const seed =
      seeds[int(Phase) + (independent_pose_seeds ? 3 * pose : 0)];
  int const sequence = independent_pose_seeds ? traj * 32 : tid - lane;
  curandStatePhilox4_32_10_t state;
  int source = 0;
  if constexpr (high)
    curand_init(seed, sequence + lane, 0, &state);
  else
    source = full ? ws.sorted_lotemp_traj[pose][traj]
                  : ws.sorted_hitemp_traj[pose][traj / S::lotemp_expansions];
  for (int k = lane; k < n_res; k += 32) {
    int rot;
    if constexpr (high)
      rot = curand_in_range(&state, ig.n_rotamers_for_res_[pose][k]);
    else if constexpr (full)
      rot = ws.low_survivors[pose][source][k];
    else
      rot = ws.high_survivors[pose][source][k];
    current[k] = rot;
    if constexpr (!full && !CacheSize) best[k] = rot;
  }
  g.sync();

  // The serial stream uses lane zero's initial choices, then four
  // draws per proposal. Start each lane at its first proposal.
  int const initial = high ? (n_res - 1) / 32 + 1 : 0;
  curand_init(seed, sequence, initial + 4 * lane, &state);
  if constexpr (!full) {
    anneal_trajectory<ChunkSize, false, CacheSize>(
        pose, &state, g, ig, current, best, order, Phase);
    // Rank by the lite quench, but seed low-temperature trajectories
    // from the unquenched high-temperature best state.
    for (int k = lane; k < n_res; k += 32) current[k] = best[k];
    g.sync();
  }
  anneal_trajectory<ChunkSize, true>(
      pose, &state, g, ig, current, current, order, Phase);
  // Keep close finalists distinct through sorting, without changing
  // the float decisions that generate the trajectories.
  using Sum = PhaseScore<Phase>;
  Sum const score =
      ig.template total_energy_for_assignment_parallel<ChunkSize, Sum>(
          pose, g, current);
  if (!lane) scores[pose][traj] = score;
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
  int const n_fullquench_traj = ws.counts.final;
  int const n_fullquench_threads = 32 * n_poses * n_fullquench_traj;

  // Resolve the transposed chunk table once per edge for all trajectories.
  int const n_rows = n_poses * max_n_res;
  if (n_rows > 0) {
    constexpr int kRevThreads = 128;
    int const rev_blocks = (n_rows + kRevThreads - 1) / kRevThreads;
    annealer_detail::k_cache_reverse_offsets<IG>
        <<<rev_blocks, kRevThreads, 0, stream>>>(ig, n_rows, max_n_res);
  }

  auto const& props = annealer_detail::cached_device_props();
  int const sm_ver = props.major * 10 + props.minor;

  // A large cache helps only when four-warp blocks cannot fill the device.
  constexpr int annealer_cta_threads = 32 * trajectory_warps(0);
  auto launch = [&](auto phase_tag, auto scores, auto sorted) {
    constexpr Phase phase = decltype(phase_tag)::value;
    int const trajectories = scores.size(1);
    int const count = n_poses * trajectories;
    int const threads = 32 * count;
    auto run = [&](auto cache_tag) {
      constexpr int cache_sz = decltype(cache_tag)::value;
      constexpr int nt = 32 * trajectory_warps(cache_sz);
      int const blocks = (threads + nt - 1) / nt;
      k_anneal_trajectory<ChunkSize, phase, cache_sz, nt, IG>
          <<<blocks, nt, 0, stream>>>(
              ig,
              seeds,
              ws,
              scores,
              sorted,
              independent_pose_seeds,
              threads);
    };
    constexpr bool full = phase == Phase::full;
    bool const cache = !full && sm_ver >= 75;
    if (cache && max_n_res <= short_cache)
      run(std::integral_constant<int, short_cache>{});
    else if (
        cache && max_n_res <= long_cache
        && threads <= annealer_cta_threads * props.multiProcessorCount)
      run(std::integral_constant<int, long_cache>{});
    else
      run(std::integral_constant<int, 0>{});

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
      ws.sorted_hitemp_traj);
  launch(
      std::integral_constant<Phase, Phase::low>{},
      ws.scores_lotemp,
      ws.sorted_lotemp_traj);
  launch(
      std::integral_constant<Phase, Phase::full>{},
      ws.final_scores,
      ws.sorted_fullquench_traj);

  // The caller zeroes assignments for empty poses and padding.
  if (n_fullquench_threads > 0) {
    int const final_blocks =
        (n_fullquench_threads + annealer_cta_threads - 1)
        / annealer_cta_threads;
    annealer_detail::k_final_reindexing<IG>
        <<<final_blocks, annealer_cta_threads, 0, stream>>>(
            ig,
            ws,
            scores_fullquench,
            rotamer_assignments_final,
            n_fullquench_traj,
            n_fullquench_threads);
  }
}
}  // namespace tmol::pack::compiled
