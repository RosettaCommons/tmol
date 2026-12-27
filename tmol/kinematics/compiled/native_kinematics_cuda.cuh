#pragma once
#include "native_kinematics.hh"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdexcept>
#include <tmol/utility/nvtx.hh>

namespace tmol {
namespace kinematics {
namespace detail {

constexpr int kMaxFusedGens = 32;
// A single CTA can scan a small tree without a launch per generation.
// Distribute the per-atom transform and force work once the forest exceeds
// two atoms per lane of the fused CTA.
constexpr int kMaxFusedAtoms = 512;
constexpr int kShortPathLimit = 12;
constexpr int kFusedShortPathLimit = 32;
constexpr int kMedPathLimit = 128;
constexpr int kCtaGridScanLimit = 64;
constexpr int kWarpSmallGridScanLimit = 512;
constexpr int kFusedBlockThreads = 256;
constexpr int kHybridBlockThreads = 128;
constexpr int kMaxFusedDefer = 128;

inline int ceil_div_int(int n, int d) {
  return static_cast<int>((int64_t(n) + int64_t(d) - 1) / int64_t(d));
}

struct GenTable {
  int ngens;
  int node_start[kMaxFusedGens + 1];
  int scan_start[kMaxFusedGens + 1];

  template <typename Int>
  explicit GenTable(TView<KinForestGenData<Int>, 1, Device::CPU> gens)
      : ngens(static_cast<int>(gens.size(0)) - 1) {
    for (int g = 0; g <= ngens; ++g) {
      node_start[g] = gens[g].node_start;
      scan_start[g] = gens[g].scan_start;
    }
  }
};

template <typename Int>
struct ScanPaths {
  int nnodes, nscans, num_atoms;
  const Int* nodes;
  const Int* scans;
  __device__ int stop(int path) const {
    return path + 1 == nscans ? nnodes : scans[path + 1];
  }
};

template <typename Real, typename Int>
struct ForwardScan : ScanPaths<Int> {
  KinTransform<Real>* HTs;
  KinCoord<Real>* xs;
};

template <typename SumReal, typename Int>
struct BackwardScan : ScanPaths<Int> {
  int first_atom = 0;  // Shared batched workspace omits virtual root zero.
  Eigen::Matrix<SumReal, 6, 1>* f1f2s;
};

template <typename SumReal>
__device__ __forceinline__ void load_f1f2(
    const Eigen::Matrix<SumReal, 6, 1>* ptr, SumReal out[6]) {
  const SumReal* p = ptr->data();
  if constexpr (std::is_same_v<SumReal, double>) {
    const double2* v = reinterpret_cast<const double2*>(p);
    double2 d0 = v[0], d1 = v[1], d2 = v[2];
    out[0] = d0.x;
    out[1] = d0.y;
    out[2] = d1.x;
    out[3] = d1.y;
    out[4] = d2.x;
    out[5] = d2.y;
  } else {
#pragma unroll
    for (int k = 0; k < 6; ++k) out[k] = p[k];
  }
}

template <typename SumReal>
__device__ __forceinline__ void store_f1f2(
    Eigen::Matrix<SumReal, 6, 1>* ptr, const SumReal in[6]) {
  SumReal* p = ptr->data();
  if constexpr (std::is_same_v<SumReal, double>) {
    double2* v = reinterpret_cast<double2*>(p);
    v[0] = make_double2(in[0], in[1]);
    v[1] = make_double2(in[2], in[3]);
    v[2] = make_double2(in[4], in[5]);
  } else {
#pragma unroll
    for (int k = 0; k < 6; ++k) p[k] = in[k];
  }
}

template <typename SumReal>
__device__ __forceinline__ bool f1f2_nonzero(const SumReal v[6]) {
  return v[0] != SumReal(0) || v[1] != SumReal(0) || v[2] != SumReal(0)
         || v[3] != SumReal(0) || v[4] != SumReal(0) || v[5] != SumReal(0);
}

// Inclusive affine prefix in row-vector composition order. Keeping the five
// shuffle stages rolled avoids copying twelve components of matrix code at
// every stage in each CTA/fused kernel.
template <typename Real>
__device__ __forceinline__ Affine43<Real> warp_affine_prefix(
    Affine43<Real> value, int lane, int count) {
#pragma unroll 1
  for (int offset = 1; offset < count; offset <<= 1) {
    Affine43<Real> prefix;
#pragma unroll
    for (int c = 0; c < 12; ++c)
      prefix.m[c] = __shfl_up_sync(0xffffffff, value.m[c], offset);
    if (lane >= offset) value = Affine43<Real>::compose(value, prefix);
  }
  return value;
}

template <typename Real, typename Int>
__device__ __forceinline__ void scan_path_thread(
    int path, ForwardScan<Real, Int> p) {
  int start = p.scans[path];
  int stop = p.stop(path);
  if (start < 0 || stop <= start || stop > p.nnodes || stop - start <= 1)
    return;
  int root = p.nodes[start];
  if (root < 0 || root >= p.num_atoms) return;
  Affine43<Real> acc = Affine43<Real>::load(p.HTs[root].data());
  for (int k = start + 1; k < stop; ++k) {
    int node = p.nodes[k];
    if (node < 0 || node >= p.num_atoms) continue;
    auto local = Affine43<Real>::load(p.HTs[node].data());
    acc = Affine43<Real>::compose(local, acc);
    acc.store_full(p.HTs[node].data());
    p.xs[node] = acc.translation();
  }
}

template <typename Real, typename Int>
__device__ __forceinline__ void scan_path_warp(
    int path, int lane, ForwardScan<Real, Int> p) {
  int start = p.scans[path];
  int stop = p.stop(path);
  if (start < 0 || stop > p.nnodes || stop <= start) return;

  Affine43<Real> carry = Affine43<Real>::identity();
  for (int base = start;; base += 32) {
    int count = min(stop - base, 32);
    int node = (lane < count) ? p.nodes[base + lane] : -1;
    bool valid = (node >= 0 && node < p.num_atoms);
    Affine43<Real> value = Affine43<Real>::identity();
    if (valid) {
      value = Affine43<Real>::load(p.HTs[node].data());
    }
    if (lane == 0 && base != start) {
      value = Affine43<Real>::compose(value, carry);
    }
    value = warp_affine_prefix(value, lane, count);
    // Paths may share their initial atom, which is already in world space.
    if (valid && (base != start || lane != 0)) {
      value.store_full(p.HTs[node].data());
      p.xs[node] = value.translation();
    }
    if (stop - base <= 32) break;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      carry.m[i] = __shfl_sync(0xffffffff, value.m[i], 31);
    }
  }
}

template <int kBlockThreads, typename Real, typename Int>
__device__ __forceinline__ void scan_path_cta(
    int path, int tid, ForwardScan<Real, Int> p, Affine43<Real>* smem_warp) {
  constexpr int kWarps = kBlockThreads >> 5;
  int const start = p.scans[path];
  int const stop = p.stop(path);
  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  Affine43<Real> carry = Affine43<Real>::identity();
  for (int base = start;;) {
    int const rem = stop - base;
    int const tile_count = min(rem, kBlockThreads);
    int const node = (tid < tile_count) ? p.nodes[base + tid] : -1;
    bool const valid = (node >= 0 && node < p.num_atoms);

    Affine43<Real> value = Affine43<Real>::identity();
    if (valid) {
      value = Affine43<Real>::load(p.HTs[node].data());
    }
    if (tid == 0 && base != start) {
      value = Affine43<Real>::compose(value, carry);
    }

    value = warp_affine_prefix(value, lane, 32);

    if (lane == 31) {
      smem_warp[warp_id] = value;
    }
    __syncthreads();

    if (warp_id == 0) {
      Affine43<Real> wt =
          (lane < kWarps) ? smem_warp[lane] : Affine43<Real>::identity();
      wt = warp_affine_prefix(wt, lane, kWarps);
      if (lane < kWarps) {
        smem_warp[lane] = wt;
      }
    }
    __syncthreads();

    if (warp_id > 0 && tid < tile_count) {
      value = Affine43<Real>::compose(value, smem_warp[warp_id - 1]);
    }
    if (valid && (base != start || tid != 0)) {
      value.store_full(p.HTs[node].data());
      p.xs[node] = value.translation();
    }
    if (tid == 0 && rem > kBlockThreads) {
      carry = smem_warp[kWarps - 1];
    }
    __syncthreads();
    if (rem <= kBlockThreads) break;
    base += kBlockThreads;
  }
}

template <typename Real, typename Int>
__device__ __forceinline__ void init_transform(
    int i,
    const KinDofs<Real>* dofs,
    const KinForestParams<Int>* kintree,
    KinTransform<Real>* HTs,
    KinCoord<Real>* xs) {
  auto const type = static_cast<DOFtype>(kintree[i].doftype);
  auto ht = Affine43<Real>::from_dof(type, dofs[i].data());
  ht.store_full(HTs[i].data());
  if (type == ROOT || kintree[i].parent == i) xs[i] = ht.translation();
}

template <typename Real, typename Int>
__global__ void k_fwd_init_transforms(
    int num_atoms,
    const KinDofs<Real>* dofs,
    const KinForestParams<Int>* kintree,
    KinTransform<Real>* HTs,
    KinCoord<Real>* xs) {
  // Each warp transposes one tile at the I/O boundary. Keep the external
  // AoS layout and the per-atom transform arithmetic unchanged. A padded
  // shared stride avoids a 16-way bank conflict on the column stores.
  constexpr int kThreads = 256;
  __shared__ Real tile[kThreads / 32][32 * 17];
  Real* buf = tile[threadIdx.x / 32];
  int lane = threadIdx.x % 32;
  int64_t base = int64_t(blockIdx.x) * kThreads + (threadIdx.x & ~31);
  if (base >= num_atoms) return;
#pragma unroll
  for (int c = 0; c < 9; ++c) {
    int k = 32 * c + lane;
    if (base + k / 9 < num_atoms) buf[k] = dofs[base + k / 9].data()[k % 9];
  }
  __syncwarp();
  int64_t i = base + lane;
  Affine43<Real> ht;
  if (i < num_atoms) {
    auto type = static_cast<DOFtype>(kintree[i].doftype);
    ht = Affine43<Real>::from_dof(type, buf + 9 * lane);
    if (type == ROOT || kintree[i].parent == i) xs[i] = ht.translation();
  }
  __syncwarp();
  if (i < num_atoms) {
#pragma unroll
    for (int c = 0; c < 12; ++c) buf[17 * lane + c] = ht.m[c];
  }
  __syncwarp();
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    int k = 32 * c + lane, col = k % 16;
    if (base + k / 16 < num_atoms)
      HTs[base + k / 16].data()[col] =
          col < 12 ? buf[17 * (k / 16) + col] : Real(col == 15);
  }
}

template <typename SumReal, typename Int>
__device__ __forceinline__ void scan_path_thread(
    int path, BackwardScan<SumReal, Int> p) {
  int start = p.scans[path];
  int stop = p.stop(path);
  if (start < 0 || stop <= start || stop > p.nnodes || stop - start <= 1)
    return;

  int n0 = p.nodes[start];
  SumReal acc[6] = {0, 0, 0, 0, 0, 0};
  bool acc_nz = false;
  if (n0 >= p.first_atom && n0 < p.num_atoms) {
    load_f1f2(&p.f1f2s[n0 - p.first_atom], acc);
    acc_nz = f1f2_nonzero(acc);
  }

  for (int k = start + 1; k < stop - 1; ++k) {
    int node = p.nodes[k];
    if (node < p.first_atom || node >= p.num_atoms) continue;
    SumReal cur[6];
    load_f1f2(&p.f1f2s[node - p.first_atom], cur);
    if (acc_nz) {
#pragma unroll
      for (int c = 0; c < 6; ++c) acc[c] += cur[c];
      store_f1f2(&p.f1f2s[node - p.first_atom], acc);
      acc_nz = f1f2_nonzero(acc);
    } else if (f1f2_nonzero(cur)) {
#pragma unroll
      for (int c = 0; c < 6; ++c) acc[c] = cur[c];
      acc_nz = true;
    }
  }

  if (acc_nz) {
    int last_node = p.nodes[stop - 1];
    if (last_node >= p.first_atom && last_node < p.num_atoms) {
      SumReal* dst = p.f1f2s[last_node - p.first_atom].data();
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        if (acc[c] != SumReal(0)) atomicAdd(&dst[c], acc[c]);
      }
    }
  }
}

template <typename SumReal, typename Int>
__device__ __forceinline__ void scan_path_warp(
    int path, int lane, BackwardScan<SumReal, Int> p) {
  int start = p.scans[path];
  int stop = p.stop(path);
  if (start < 0 || stop <= start || stop > p.nnodes || stop - start <= 1)
    return;

  SumReal carry[6] = {0, 0, 0, 0, 0, 0};
  bool carry_nz = false;
  for (int base = start;; base += 32) {
    int count = min(stop - base, 32);
    bool in_tile = (lane < count);
    int idx = in_tile ? (base + lane) : -1;
    int node = in_tile ? p.nodes[idx] : -1;
    bool valid = (node >= p.first_atom && node < p.num_atoms);
    bool is_last = in_tile && (idx == stop - 1);

    SumReal v[6] = {0, 0, 0, 0, 0, 0};
    if (valid && !is_last) {
      load_f1f2(&p.f1f2s[node - p.first_atom], v);
    }
    bool lane_nz = f1f2_nonzero(v) || (lane == 0 && carry_nz);
    if (__any_sync(0xffffffff, lane_nz)) {
      if (lane == 0 && carry_nz) {
#pragma unroll
        for (int c = 0; c < 6; ++c) v[c] += carry[c];
      }
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
#pragma unroll
        for (int c = 0; c < 6; ++c) {
          SumReal up = __shfl_up_sync(0xffffffff, v[c], offset);
          if (lane >= offset) v[c] += up;
        }
      }
      if (valid) {
        if (is_last) {
          SumReal* dst = p.f1f2s[node - p.first_atom].data();
#pragma unroll
          for (int c = 0; c < 6; ++c) {
            if (v[c] != SumReal(0)) atomicAdd(&dst[c], v[c]);
          }
        } else if (idx > start) {
          store_f1f2(&p.f1f2s[node - p.first_atom], v);
        }
      }
      if (stop - base <= 32) break;
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        carry[c] = __shfl_sync(0xffffffff, v[c], 31);
      }
      carry_nz = f1f2_nonzero(carry);
    } else {
      if (stop - base <= 32) break;
    }
  }
}

template <int kBlockThreads, typename SumReal, typename Int>
__device__ __forceinline__ void scan_path_cta(
    int path, int tid, BackwardScan<SumReal, Int> p, SumReal* smem_warp) {
  constexpr int kWarps = kBlockThreads >> 5;
  int const start = p.scans[path];
  int const stop = p.stop(path);
  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  SumReal carry[6] = {0, 0, 0, 0, 0, 0};
  bool carry_nz = false;
  for (int base = start;;) {
    int const rem = stop - base;
    int const tile_count = min(rem, kBlockThreads);
    bool const in_tile = (tid < tile_count);
    int const idx = in_tile ? (base + tid) : -1;
    int const node = in_tile ? p.nodes[idx] : -1;
    bool const valid = (node >= p.first_atom && node < p.num_atoms);
    bool const is_last = in_tile && (idx == stop - 1);

    SumReal v[6] = {0, 0, 0, 0, 0, 0};
    if (valid && !is_last) {
      load_f1f2(&p.f1f2s[node - p.first_atom], v);
    }
    bool const tid_nz = f1f2_nonzero(v) || (tid == 0 && carry_nz);
    if (!__syncthreads_or(tid_nz)) {
      if (rem <= kBlockThreads) break;
      base += kBlockThreads;
      continue;
    }

    if (tid == 0 && carry_nz) {
#pragma unroll
      for (int c = 0; c < 6; ++c) v[c] += carry[c];
    }

#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        SumReal up = __shfl_up_sync(0xffffffff, v[c], offset);
        if (lane >= offset) v[c] += up;
      }
    }

    if (lane == 31) {
#pragma unroll
      for (int c = 0; c < 6; ++c) smem_warp[warp_id * 6 + c] = v[c];
    }
    __syncthreads();

    if (warp_id == 0) {
      SumReal ws[6] = {0, 0, 0, 0, 0, 0};
      if (lane < kWarps) {
#pragma unroll
        for (int c = 0; c < 6; ++c) ws[c] = smem_warp[lane * 6 + c];
      }
#pragma unroll
      for (int offset = 1; offset < kWarps; offset <<= 1) {
#pragma unroll
        for (int c = 0; c < 6; ++c) {
          SumReal up = __shfl_up_sync(0xffffffff, ws[c], offset);
          if (lane >= offset) ws[c] += up;
        }
      }
      if (lane < kWarps) {
#pragma unroll
        for (int c = 0; c < 6; ++c) smem_warp[lane * 6 + c] = ws[c];
      }
    }
    __syncthreads();

    if (warp_id > 0 && tid < tile_count) {
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        v[c] += smem_warp[(warp_id - 1) * 6 + c];
      }
    }

    if (valid) {
      if (is_last) {
        SumReal* dst = p.f1f2s[node - p.first_atom].data();
#pragma unroll
        for (int c = 0; c < 6; ++c) {
          if (v[c] != SumReal(0)) atomicAdd(&dst[c], v[c]);
        }
      } else if (idx > start) {
        store_f1f2(&p.f1f2s[node - p.first_atom], v);
      }
    }

    if (tid == 0 && rem > kBlockThreads) {
#pragma unroll
      for (int c = 0; c < 6; ++c) carry[c] = smem_warp[(kWarps - 1) * 6 + c];
      carry_nz = f1f2_nonzero(carry);
    }
    __syncthreads();
    if (rem <= kBlockThreads) break;
    base += kBlockThreads;
  }
}

template <int Threads, typename Real, typename Int>
__device__ auto warp_scratch(ForwardScan<Real, Int>) {
  __shared__ Affine43<Real> s[Threads / 32];
  return s;
}
template <int Threads, typename SumReal, typename Int>
__device__ auto warp_scratch(BackwardScan<SumReal, Int>) {
  __shared__ SumReal s[6 * (Threads / 32)];
  return s;
}

// Short paths run independently in each lane. Queue longer paths for a
// cooperative warp or CTA. Overflow paths stay with the owning thread.
template <int Threads, int ShortLimit, typename Scan>
__device__ void scan_mixed_paths(Scan p, int first, int count) {
  constexpr int capacity = kMaxFusedDefer;
  __shared__ int counts[2], paths[2][capacity];
  int const tid = threadIdx.x;
  if (tid < 2) counts[tid] = 0;
  __syncthreads();
  for (int64_t j = tid; j < count; j += Threads) {
    int path = first + static_cast<int>(j);
    int start = p.scans[path], stop = p.stop(path);
    if (start < 0 || stop <= start || stop > p.nnodes || stop - start <= 1)
      continue;
    if (stop - start > ShortLimit) {
      int tier = stop - start > kMedPathLimit;
      int slot = atomicAdd(&counts[tier], 1);
      if (slot < capacity) {
        paths[tier][slot] = path;
        continue;
      }
    }
    scan_path_thread(path, p);
  }
  __syncthreads();
  for (int j = tid / 32; j < min(counts[0], capacity); j += Threads / 32)
    scan_path_warp(paths[0][j], tid % 32, p);
  for (int j = 0; j < min(counts[1], capacity); ++j)
    scan_path_cta<Threads>(paths[1][j], tid, p, warp_scratch<Threads>(p));
}

template <int Threads, typename Scan>
__global__ void scan_cta(Scan p) {
  int const path = blockIdx.x;
  int const start = p.scans[path], stop = p.stop(path);
  if (start < 0 || stop <= start || stop > p.nnodes || stop - start <= 1)
    return;
  if (stop - start <= 32) {
    if (threadIdx.x < 32) scan_path_warp(path, threadIdx.x, p);
    return;
  }
  scan_path_cta<Threads>(path, threadIdx.x, p, warp_scratch<Threads>(p));
}
template <typename Scan>
__global__ void scan_warp(Scan p) {
  int64_t path = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (path < p.nscans)
    scan_path_warp(static_cast<int>(path), threadIdx.x % 32, p);
}
template <typename Scan>
__global__ void scan_hybrid(Scan p, int paths_per_cta) {
  int first = blockIdx.x * paths_per_cta;
  scan_mixed_paths<kHybridBlockThreads, kShortPathLimit>(
      p, first, min(paths_per_cta, p.nscans - first));
}

template <int CtaThreads, typename Scan>
void launch_scan(Scan p, cudaStream_t stream) {
  if (p.nscans <= kCtaGridScanLimit
      || p.nnodes >= int64_t(kMedPathLimit) * p.nscans) {
    scan_cta<CtaThreads><<<p.nscans, CtaThreads, 0, stream>>>(p);
  } else if (p.nnodes > int64_t(kShortPathLimit) * p.nscans) {
    int threads = p.nscans <= kWarpSmallGridScanLimit ? 64 : 128;
    scan_warp<<<ceil_div_int(p.nscans, threads / 32), threads, 0, stream>>>(p);
  } else {
    // With few independent paths, distribute the serial per-lane scans
    // across more SMs. Keep a full CTA available for a long deferred path.
    int paths_per_cta =
        std::min(kHybridBlockThreads, ceil_div_int(p.nscans, 128));
    scan_hybrid<<<
        ceil_div_int(p.nscans, paths_per_cta),
        kHybridBlockThreads,
        0,
        stream>>>(p, paths_per_cta);
  }
}

// Medium forests have too little work per generation to fill a grid, but too
// much transform/force work for one CTA. Keep their atom-parallel init and
// finalization and synchronize the path scans on a resident cooperative grid.
// This uses only per-warp scratch, independent of the number of atoms.
template <int Threads, typename Scan>
__global__ __launch_bounds__(Threads) void scan_generations(
    Scan all, GenTable table) {
  auto grid = cooperative_groups::this_grid();
  for (int g = 0; g < table.ngens; ++g) {
    Scan p = all;
    p.nodes += table.node_start[g];
    p.scans += table.scan_start[g];
    p.nnodes = table.node_start[g + 1] - table.node_start[g];
    p.nscans = table.scan_start[g + 1] - table.scan_start[g];
    if (!p.nscans || !p.nnodes) continue;
    if (p.nscans <= kCtaGridScanLimit
        || p.nnodes >= int64_t(kMedPathLimit) * p.nscans) {
      for (int path = blockIdx.x; path < p.nscans; path += gridDim.x) {
        int start = p.scans[path], stop = p.stop(path);
        if (start < 0 || stop > p.nnodes || stop <= start + 1) continue;
        if (stop - start <= 32) {
          if (threadIdx.x < 32) scan_path_warp(path, threadIdx.x, p);
        } else {
          scan_path_cta<Threads>(
              path, threadIdx.x, p, warp_scratch<Threads>(p));
        }
      }
    } else if (p.nnodes <= int64_t(kShortPathLimit) * p.nscans) {
      // One lane per short path; use the same warp/CTA ordering as the
      // standalone hybrid scan for the infrequent longer paths.
      for (int first = blockIdx.x * Threads; first < p.nscans;
           first += gridDim.x * Threads) {
        scan_mixed_paths<Threads, kShortPathLimit>(
            p, first, min(Threads, p.nscans - first));
        __syncthreads();
      }
    } else {
      for (int path = (blockIdx.x * Threads + threadIdx.x) / 32;
           path < p.nscans;
           path += gridDim.x * (Threads / 32))
        scan_path_warp(path, threadIdx.x % 32, p);
    }
    grid.sync();
  }
}

template <int Threads, typename Scan, typename Int>
bool launch_fused_generations(
    Scan p,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens,
    cudaStream_t stream) {
  if (p.num_atoms > 98304 || gens.size(0) > kMaxFusedGens + 1) return false;
  int device, supported, sms;
  auto check = [](cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  };
  check(cudaGetDevice(&device));
  check(
      cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
  if (!supported) return false;
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  // At most one CTA per SM. Launch bounds ensure a full block fits.
  int blocks = std::min(sms, ceil_div_int(p.num_atoms, 64));
  GenTable table(gens);
  void* args[] = {&p, &table};
  check(cudaLaunchCooperativeKernel(
      scan_generations<Threads, Scan>, blocks, Threads, args, 0, stream));
  return true;
}

template <typename Real, typename Int>
__global__ void k_fwd_fused_cta(
    int num_atoms,
    GenTable table,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  int const tid = threadIdx.x;
  constexpr int nthreads = kFusedBlockThreads;
  for (int i = tid; i < num_atoms; i += nthreads) {
    init_transform(i, dofs, kintree, HTs, xs);
  }
  __syncthreads();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    ForwardScan<Real, Int> p{
        {nnodes, nscans, num_atoms, nodes + nodestart, scans + scanstart},
        HTs,
        xs};
    scan_mixed_paths<kFusedBlockThreads, kFusedShortPathLimit>(p, 0, nscans);
    __syncthreads();
  }
}

template <typename Real, typename SumReal>
__device__ __forceinline__ void init_f1f2_atom(
    int i,
    const KinCoord<Real>* __restrict__ dVdx,
    const KinTransform<Real>* __restrict__ hts,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ force) {
  KinCoord<Real> g = dVdx[i];
  if (g[0] == Real(0) && g[1] == Real(0) && g[2] == Real(0)) {
    SumReal zeros[6] = {0, 0, 0, 0, 0, 0};
    store_f1f2(force, zeros);
    return;
  }
  const Real* ht_ptr = hts[i].data();
  KinCoord<Real> trans(ht_ptr[3], ht_ptr[7], ht_ptr[11]);
  KinCoord<Real> f1 = trans.cross(trans - g);
  SumReal out[6] = {
      static_cast<SumReal>(f1[0]),
      static_cast<SumReal>(f1[1]),
      static_cast<SumReal>(f1[2]),
      static_cast<SumReal>(g[0]),
      static_cast<SumReal>(g[1]),
      static_cast<SumReal>(g[2])};
  store_f1f2(force, out);
}

template <typename Real, typename Int, typename SumReal>
__device__ __forceinline__ void finalize_deriv_atom(
    int i,
    const KinTransform<Real>* __restrict__ hts,
    const KinDofs<Real>* __restrict__ dofs,
    const KinForestParams<Int>* __restrict__ kintree,
    const Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s,
    KinDofs<Real>* __restrict__ dsc_ddofs) {
  DOFtype doftype = (DOFtype)kintree[i].doftype;
  if (doftype == ROOT) {
    dsc_ddofs[i] = Vec<Real, 9>::Constant(Real(0));
    return;
  }
  SumReal raw[6];
  load_f1f2(f1f2s, raw);
  Vec<Real, 3> f1(
      static_cast<Real>(raw[0]),
      static_cast<Real>(raw[1]),
      static_cast<Real>(raw[2]));
  Vec<Real, 3> f2(
      static_cast<Real>(raw[3]),
      static_cast<Real>(raw[4]),
      static_cast<Real>(raw[5]));
  if (f1[0] == Real(0) && f1[1] == Real(0) && f1[2] == Real(0)
      && f2[0] == Real(0) && f2[1] == Real(0) && f2[2] == Real(0)) {
    dsc_ddofs[i] = Vec<Real, 9>::Constant(Real(0));
    return;
  }
  Int parent = kintree[i].parent;
  if (doftype == JUMP) {
    dsc_ddofs[i] = common<Device::CUDA, Real, Int>::jumpDerivativesPtr(
        dofs[i].data(), hts[i].data(), hts[parent].data(), f1, f2);
  } else if (doftype == BOND) {
    dsc_ddofs[i] = common<Device::CUDA, Real, Int>::bondDerivativesPtr(
        dofs[i].data(), hts[i].data(), hts[parent].data(), f1, f2);
  }
}

template <typename Real, typename SumReal>
__global__ void k_bwd_init_f1f2(
    int num_atoms,
    const KinCoord<Real>* __restrict__ dVdx,
    const KinTransform<Real>* __restrict__ hts,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  int64_t const i64 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i64 >= num_atoms) return;
  init_f1f2_atom(static_cast<int>(i64), dVdx, hts, &f1f2s[i64]);
}

template <typename Real, typename Int, typename SumReal>
__global__ void k_bwd_f1f2_to_deriv(
    int num_atoms,
    const KinTransform<Real>* __restrict__ hts,
    const KinDofs<Real>* __restrict__ dofs,
    const KinForestParams<Int>* __restrict__ kintree,
    const Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s,
    KinDofs<Real>* __restrict__ dsc_ddofs) {
  int64_t const i64 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i64 >= num_atoms) return;
  finalize_deriv_atom(
      static_cast<int>(i64), hts, dofs, kintree, &f1f2s[i64], dsc_ddofs);
}

template <typename Real, typename Int, typename SumReal>
__global__ void k_bwd_fused_cta(
    int num_atoms,
    GenTable table,
    const KinCoord<Real>* __restrict__ dVdx,
    const KinTransform<Real>* __restrict__ hts,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s,
    KinDofs<Real>* __restrict__ dsc_ddofs) {
  int const tid = threadIdx.x;
  constexpr int nthreads = kFusedBlockThreads;
  for (int i = tid; i < num_atoms; i += nthreads) {
    init_f1f2_atom(i, dVdx, hts, &f1f2s[i]);
  }
  __syncthreads();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    BackwardScan<SumReal, Int> p{
        {nnodes, nscans, num_atoms, nodes + nodestart, scans + scanstart},
        0,
        f1f2s};
    scan_mixed_paths<kFusedBlockThreads, kFusedShortPathLimit>(p, 0, nscans);
    __syncthreads();
  }

  for (int i = tid; i < num_atoms; i += nthreads) {
    finalize_deriv_atom(i, hts, dofs, kintree, &f1f2s[i], dsc_ddofs);
  }
}

}  // namespace detail

template <class Real, class Int>
void forward_kinematics_cuda_native(
    cudaStream_t stream,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes,
    TView<Int, 1, Device::CUDA> scans,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<KinTransform<Real>, 1, Device::CUDA> HTs,
    TView<KinCoord<Real>, 1, Device::CUDA> xs) {
  int const num_atoms = static_cast<int>(dofs.size(0));
  if (num_atoms <= 0) return;
  int const ngens = static_cast<int>(gens.size(0)) - 1;

  if (num_atoms <= detail::kMaxFusedAtoms && ngens <= detail::kMaxFusedGens) {
    detail::GenTable table(gens);
    nvtx_range_push("dispatch::kin_fwd_fused");
    detail::k_fwd_fused_cta<Real, Int>
        <<<1, detail::kFusedBlockThreads, 0, stream>>>(
            num_atoms,
            table,
            dofs.data(),
            nodes.data(),
            scans.data(),
            kintree.data(),
            HTs.data(),
            xs.data());
    nvtx_range_pop();
    return;
  }

  constexpr int kThreads = 256;
  constexpr int kFwdCtaThreads = std::is_same_v<Real, float> ? 512 : 256;
  nvtx_range_push("dispatch::kin_fwd_init");
  detail::k_fwd_init_transforms<Real, Int>
      <<<detail::ceil_div_int(num_atoms, kThreads), kThreads, 0, stream>>>(
          num_atoms, dofs.data(), kintree.data(), HTs.data(), xs.data());
  nvtx_range_pop();

  detail::ForwardScan<Real, Int> all{
      {0, 0, num_atoms, nodes.data(), scans.data()}, HTs.data(), xs.data()};
  if (detail::launch_fused_generations<kFwdCtaThreads>(all, gens, stream))
    return;

  for (int gen = 0; gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start;
    int scanstart = gens[gen].scan_start;
    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;
    if (!nscans || !nnodes) continue;

    nvtx_range_push("dispatch::kin_fwd_scan");
    detail::ForwardScan<Real, Int> p{
        {nnodes,
         nscans,
         num_atoms,
         nodes.data() + nodestart,
         scans.data() + scanstart},
        HTs.data(),
        xs.data()};
    detail::launch_scan<kFwdCtaThreads>(p, stream);
    nvtx_range_pop();
  }
}

template <class Real, class Int, class SumReal = Real>
void kin_derivatives_cuda_native(
    cudaStream_t stream,
    TView<KinCoord<Real>, 1, Device::CUDA> dVdx,
    TView<KinTransform<Real>, 1, Device::CUDA> hts,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes,
    TView<Int, 1, Device::CUDA> scans,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<Eigen::Matrix<SumReal, 6, 1>, 1, Device::CUDA> f1f2s,
    TView<KinDofs<Real>, 1, Device::CUDA> dsc_ddofs) {
  int const num_atoms = static_cast<int>(dVdx.size(0));
  if (num_atoms <= 0) return;
  int const ngens = static_cast<int>(gens.size(0)) - 1;

  if (num_atoms <= detail::kMaxFusedAtoms && ngens <= detail::kMaxFusedGens) {
    detail::GenTable table(gens);
    nvtx_range_push("dispatch::kin_bwd_fused");
    detail::k_bwd_fused_cta<Real, Int, SumReal>
        <<<1, detail::kFusedBlockThreads, 0, stream>>>(
            num_atoms,
            table,
            dVdx.data(),
            hts.data(),
            dofs.data(),
            nodes.data(),
            scans.data(),
            kintree.data(),
            f1f2s.data(),
            dsc_ddofs.data());
    nvtx_range_pop();
    return;
  }

  constexpr int kThreads = 256;
  constexpr int kBwdCtaThreads = 512;
  nvtx_range_push("dispatch::ddof2ht");
  detail::k_bwd_init_f1f2<Real, SumReal>
      <<<detail::ceil_div_int(num_atoms, kThreads), kThreads, 0, stream>>>(
          num_atoms, dVdx.data(), hts.data(), f1f2s.data());
  nvtx_range_pop();

  detail::BackwardScan<SumReal, Int> all{
      {0, 0, num_atoms, nodes.data(), scans.data()}, 0, f1f2s.data()};
  bool fused =
      detail::launch_fused_generations<kBwdCtaThreads>(all, gens, stream);
  for (int gen = 0; !fused && gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start;
    int scanstart = gens[gen].scan_start;
    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;
    if (!nscans || !nnodes) continue;

    nvtx_range_push("dispatch::dsegscan");
    detail::BackwardScan<SumReal, Int> p{
        {nnodes,
         nscans,
         num_atoms,
         nodes.data() + nodestart,
         scans.data() + scanstart},
        0,
        f1f2s.data()};
    detail::launch_scan<kBwdCtaThreads>(p, stream);
    nvtx_range_pop();
  }

  nvtx_range_push("dispatch::f1f2_to_deriv");
  detail::k_bwd_f1f2_to_deriv<Real, Int, SumReal>
      <<<detail::ceil_div_int(num_atoms, kThreads), kThreads, 0, stream>>>(
          num_atoms,
          hts.data(),
          dofs.data(),
          kintree.data(),
          f1f2s.data(),
          dsc_ddofs.data());
  nvtx_range_pop();
}

namespace detail {

template <typename Real, typename Int>
__global__ void k_fwd_batched_warp(
    int n_poses,
    int atoms_per_pose,
    GenTable table,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes_0,
    const Int* __restrict__ scans_0,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int const warp_in_block = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const pose = (blockIdx.x * (blockDim.x >> 5)) + warp_in_block;
  if (pose >= n_poses) return;

  int const base = pose * atoms_per_pose;
  Affine43<Real>* smem_ht = reinterpret_cast<Affine43<Real>*>(smem_raw)
                            + warp_in_block * (atoms_per_pose + 1);

  // Materialize local transforms with all lanes active before walking paths.
  // Every pose shares virtual node zero, but only pose zero owns its output.
  for (int a = lane; a <= atoms_per_pose; a += 32) {
    int g = a == 0 ? 0 : base + a;
    DOFtype type = static_cast<DOFtype>(kintree[g].doftype);
    auto ht = Affine43<Real>::from_dof(type, dofs[g].data());
    smem_ht[a] = ht;
    if (a == 0 ? pose == 0 : (type == ROOT || kintree[g].parent == g)) {
      ht.store_full(HTs[g].data());
      xs[g] = ht.translation();
    }
  }
  __syncwarp();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    if (nscans == 1) {
      int const start = scans_0[scanstart];
      int const stop = nnodes;
      if (start >= 0 && stop <= nnodes && stop > start) {
        Affine43<Real> carry = Affine43<Real>::identity();
        for (int base_k = start;; base_k += 32) {
          int const count = min(stop - base_k, 32);
          int const local_node =
              (lane < count) ? nodes_0[nodestart + base_k + lane] : -1;
          bool const valid = (local_node >= 0 && local_node <= atoms_per_pose);
          Affine43<Real> value = Affine43<Real>::identity();
          if (valid) value = smem_ht[local_node];
          if (lane == 0 && base_k != start) {
            value = Affine43<Real>::compose(value, carry);
          }
          value = warp_affine_prefix(value, lane, count);
          if (valid && local_node > 0 && (base_k != start || lane != 0)) {
            smem_ht[local_node] = value;
            int const gnode = base + local_node;
            value.store_full(HTs[gnode].data());
            xs[gnode] = value.translation();
          }
          if (stop - base_k <= 32) break;
#pragma unroll
          for (int c = 0; c < 12; ++c) {
            carry.m[c] = __shfl_sync(0xffffffff, value.m[c], 31);
          }
        }
      }
    } else {
      for (int path = lane; path < nscans; path += 32) {
        int const start = scans_0[scanstart + path];
        int const stop =
            (path + 1 == nscans) ? nnodes : scans_0[scanstart + path + 1];
        if (start < 0 || stop > nnodes || stop <= start + 1) continue;
        int const local_root = nodes_0[nodestart + start];
        if (local_root < 0 || local_root > atoms_per_pose) continue;
        Affine43<Real> acc = smem_ht[local_root];
        for (int k = start + 1; k < stop; ++k) {
          int const local_node = nodes_0[nodestart + k];
          if (local_node <= 0 || local_node > atoms_per_pose) continue;
          int const gnode = base + local_node;
          acc = Affine43<Real>::compose(smem_ht[local_node], acc);
          smem_ht[local_node] = acc;
          acc.store_full(HTs[gnode].data());
          xs[gnode] = acc.translation();
        }
      }
    }
    __syncwarp();
  }
}

template <typename Real, typename Int, typename SumReal>
__global__ void k_bwd_batched_warp(
    int n_poses,
    int atoms_per_pose,
    GenTable table,
    const KinCoord<Real>* __restrict__ dVdx,
    const KinTransform<Real>* __restrict__ hts,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes_0,
    const Int* __restrict__ scans_0,
    const KinForestParams<Int>* __restrict__ kintree,
    KinDofs<Real>* __restrict__ dsc_ddofs) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int const warp_in_block = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const pose = (blockIdx.x * (blockDim.x >> 5)) + warp_in_block;
  if (pose >= n_poses) return;

  int const base = pose * atoms_per_pose;
  using Force = Eigen::Matrix<SumReal, 6, 1>;
  auto* forces =
      reinterpret_cast<Force*>(smem_raw) + warp_in_block * atoms_per_pose;

  if (pose == 0 && lane == 0) {
    dsc_ddofs[0] = Vec<Real, 9>::Constant(Real(0));
  }

  for (int a = 1 + lane; a <= atoms_per_pose; a += 32) {
    init_f1f2_atom(base + a, dVdx, hts, &forces[a - 1]);
  }
  __syncwarp();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    BackwardScan<SumReal, Int> p{
        {nnodes,
         nscans,
         atoms_per_pose + 1,
         nodes_0 + nodestart,
         scans_0 + scanstart},
        1,
        forces};
    if (nscans == 1) {
      scan_path_warp(0, lane, p);
    } else {
      for (int path = lane; path < nscans; path += 32)
        scan_path_thread(path, p);
    }
    __syncwarp();
  }

  for (int a = 1 + lane; a <= atoms_per_pose; a += 32) {
    finalize_deriv_atom(
        base + a, hts, dofs, kintree, &forces[a - 1], dsc_ddofs);
  }
}

}  // namespace detail

template <class Real, class Int>
void forward_kinematics_batched_cuda_native(
    cudaStream_t stream,
    int n_poses,
    int atoms_per_pose,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes_0,
    TView<Int, 1, Device::CUDA> scans_0,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens_0,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<KinTransform<Real>, 1, Device::CUDA> HTs,
    TView<KinCoord<Real>, 1, Device::CUDA> xs) {
  if (n_poses <= 0 || atoms_per_pose <= 0) return;
  detail::GenTable table(gens_0);
  int const warps_per_block = n_poses < 256 ? 1 : 4;
  int const blocks = detail::ceil_div_int(n_poses, warps_per_block);
  size_t const smem_bytes = static_cast<size_t>(warps_per_block)
                            * static_cast<size_t>(atoms_per_pose + 1)
                            * sizeof(Affine43<Real>);
  nvtx_range_push("dispatch::kin_fwd_batched_warp");
  detail::k_fwd_batched_warp<Real, Int>
      <<<blocks, warps_per_block * 32, smem_bytes, stream>>>(
          n_poses,
          atoms_per_pose,
          table,
          dofs.data(),
          nodes_0.data(),
          scans_0.data(),
          kintree.data(),
          HTs.data(),
          xs.data());
  nvtx_range_pop();
}

template <class Real, class Int, class SumReal = double>
void kin_derivatives_batched_cuda_native(
    cudaStream_t stream,
    int n_poses,
    int atoms_per_pose,
    TView<KinCoord<Real>, 1, Device::CUDA> dVdx,
    TView<KinTransform<Real>, 1, Device::CUDA> hts,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes_0,
    TView<Int, 1, Device::CUDA> scans_0,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens_0,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<KinDofs<Real>, 1, Device::CUDA> dsc_ddofs) {
  if (n_poses <= 0 || atoms_per_pose <= 0) return;
  detail::GenTable table(gens_0);
  int const warps_per_block = n_poses < 256 ? 1 : 4;
  int const blocks = detail::ceil_div_int(n_poses, warps_per_block);
  size_t const smem_bytes = static_cast<size_t>(warps_per_block)
                            * static_cast<size_t>(atoms_per_pose) * 6
                            * sizeof(SumReal);
  nvtx_range_push("dispatch::kin_bwd_batched_warp");
  detail::k_bwd_batched_warp<Real, Int, SumReal>
      <<<blocks, warps_per_block * 32, smem_bytes, stream>>>(
          n_poses,
          atoms_per_pose,
          table,
          dVdx.data(),
          hts.data(),
          dofs.data(),
          nodes_0.data(),
          scans_0.data(),
          kintree.data(),
          dsc_ddofs.data());
  nvtx_range_pop();
}

}  // namespace kinematics
}  // namespace tmol
