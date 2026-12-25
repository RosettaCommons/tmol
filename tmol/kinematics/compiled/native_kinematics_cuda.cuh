#pragma once
#include "native_kinematics.hh"
#include <cuda_runtime.h>
#include <tmol/utility/nvtx.hh>

namespace tmol {
namespace kinematics {
namespace detail {

constexpr int kMaxFusedGens = 32;
constexpr int kMaxFusedAtoms = 2048;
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

template <typename Real, typename Int>
__device__ __forceinline__ void fwd_scan_path_thread(
    int path,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  int start = scans[scanstart + path];
  int stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop <= start || stop > nnodes || stop - start <= 1) return;
  int root = nodes[nodestart + start];
  if (root < 0 || root >= num_atoms) return;
  Affine43<Real> acc = Affine43<Real>::load(HTs[root].data());
  for (int k = start + 1; k < stop; ++k) {
    int node = nodes[nodestart + k];
    if (node < 0 || node >= num_atoms) continue;
    Affine43<Real> local = Affine43<Real>::from_dof(
        (DOFtype)kintree[node].doftype, dofs[node].data());
    acc = Affine43<Real>::compose(local, acc);
    acc.store_full(HTs[node].data());
    xs[node] = acc.translation();
  }
}

template <typename Real, typename Int>
__device__ __forceinline__ void fwd_scan_path_warp(
    int path,
    int lane,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  int start = scans[scanstart + path];
  int stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop > nnodes || stop <= start) return;

  Affine43<Real> carry = Affine43<Real>::identity();
  for (int base = start;; base += 32) {
    int count = min(stop - base, 32);
    int node = (lane < count) ? nodes[nodestart + base + lane] : -1;
    bool valid = (node >= 0 && node < num_atoms);
    Affine43<Real> value = Affine43<Real>::identity();
    if (valid) {
      if (base == start && lane == 0) {
        value = Affine43<Real>::load(HTs[node].data());
      } else {
        value = Affine43<Real>::from_dof(
            (DOFtype)kintree[node].doftype, dofs[node].data());
      }
    }
    if (lane == 0 && base != start) {
      value = Affine43<Real>::compose(value, carry);
    }
    for (int offset = 1; offset < count; offset <<= 1) {
      Affine43<Real> prefix;
#pragma unroll
      for (int i = 0; i < 12; ++i) {
        prefix.m[i] = __shfl_up_sync(0xffffffff, value.m[i], offset);
      }
      if (lane >= offset) {
        value = Affine43<Real>::compose(value, prefix);
      }
    }
    // Paths may share their initial atom, which is already in world space.
    if (valid && (base != start || lane != 0)) {
      value.store_full(HTs[node].data());
      xs[node] = value.translation();
    }
    if (stop - base <= 32) break;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      carry.m[i] = __shfl_sync(0xffffffff, value.m[i], 31);
    }
  }
}

template <int kBlockThreads, typename Real, typename Int>
__device__ __forceinline__ void fwd_scan_path_cta(
    int path,
    int tid,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs,
    Affine43<Real>* smem_warp) {
  constexpr int kWarps = kBlockThreads >> 5;
  int const start = scans[scanstart + path];
  int const stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop <= start || stop > nnodes || stop - start <= 1) return;

  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  if (stop - start <= 32) {
    if (warp_id == 0) {
      fwd_scan_path_warp(
          path,
          lane,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          dofs,
          nodes,
          scans,
          kintree,
          HTs,
          xs);
    }
    return;
  }

  Affine43<Real> carry = Affine43<Real>::identity();
  for (int base = start;;) {
    int const rem = stop - base;
    int const tile_count = min(rem, kBlockThreads);
    int const node = (tid < tile_count) ? nodes[nodestart + base + tid] : -1;
    bool const valid = (node >= 0 && node < num_atoms);

    Affine43<Real> value = Affine43<Real>::identity();
    if (valid) {
      if (base == start && tid == 0) {
        value = Affine43<Real>::load(HTs[node].data());
      } else {
        value = Affine43<Real>::from_dof(
            (DOFtype)kintree[node].doftype, dofs[node].data());
      }
    }
    if (tid == 0 && base != start) {
      value = Affine43<Real>::compose(value, carry);
    }

#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      Affine43<Real> prefix;
#pragma unroll
      for (int c = 0; c < 12; ++c) {
        prefix.m[c] = __shfl_up_sync(0xffffffff, value.m[c], offset);
      }
      if (lane >= offset) {
        value = Affine43<Real>::compose(value, prefix);
      }
    }

    if (lane == 31) {
      smem_warp[warp_id] = value;
    }
    __syncthreads();

    if (warp_id == 0) {
      Affine43<Real> wt =
          (lane < kWarps) ? smem_warp[lane] : Affine43<Real>::identity();
#pragma unroll
      for (int offset = 1; offset < kWarps; offset <<= 1) {
        Affine43<Real> prefix;
#pragma unroll
        for (int c = 0; c < 12; ++c) {
          prefix.m[c] = __shfl_up_sync(0xffffffff, wt.m[c], offset);
        }
        if (lane >= offset) {
          wt = Affine43<Real>::compose(wt, prefix);
        }
      }
      if (lane < kWarps) {
        smem_warp[lane] = wt;
      }
    }
    __syncthreads();

    if (warp_id > 0 && tid < tile_count) {
      value = Affine43<Real>::compose(value, smem_warp[warp_id - 1]);
    }
    if (valid && (base != start || tid != 0)) {
      value.store_full(HTs[node].data());
      xs[node] = value.translation();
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
__global__ void k_fwd_init_roots(
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  int64_t const i64 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i64 >= num_atoms) return;
  int const i = static_cast<int>(i64);
  DOFtype doftype = (DOFtype)kintree[i].doftype;
  if (doftype == ROOT || kintree[i].parent == i) {
    Affine43<Real> ht = Affine43<Real>::from_dof(doftype, dofs[i].data());
    ht.store_full(HTs[i].data());
    xs[i] = ht.translation();
  }
}

template <int kBlockThreads, typename Real, typename Int>
__global__ void k_fwd_scan_cta(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  __shared__ Affine43<Real> smem_warp[kBlockThreads >> 5];
  int const path = blockIdx.x;
  if (path >= nscans) return;
  fwd_scan_path_cta<kBlockThreads>(
      path,
      threadIdx.x,
      nodestart,
      scanstart,
      nnodes,
      nscans,
      num_atoms,
      dofs,
      nodes,
      scans,
      kintree,
      HTs,
      xs,
      smem_warp);
}

template <int kBlockThreads, typename Real, typename Int>
__global__ void k_fwd_scan_warp(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  constexpr int kWarps = kBlockThreads >> 5;
  int64_t const path64 = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  if (path64 >= nscans) return;
  fwd_scan_path_warp(
      static_cast<int>(path64),
      threadIdx.x & 31,
      nodestart,
      scanstart,
      nnodes,
      nscans,
      num_atoms,
      dofs,
      nodes,
      scans,
      kintree,
      HTs,
      xs);
}

template <int kBlockThreads, typename Real, typename Int>
__global__ void k_fwd_scan_hybrid(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const KinDofs<Real>* __restrict__ dofs,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    const KinForestParams<Int>* __restrict__ kintree,
    KinTransform<Real>* __restrict__ HTs,
    KinCoord<Real>* __restrict__ xs) {
  constexpr int kWarps = kBlockThreads >> 5;
  __shared__ int smem_med_count;
  __shared__ int smem_long_count;
  __shared__ int smem_med_paths[kBlockThreads];
  __shared__ int smem_long_paths[kBlockThreads];
  __shared__ Affine43<Real> smem_warp[kWarps];

  int const tid = threadIdx.x;
  int const warp_id = tid >> 5;
  int const lane = tid & 31;
  int const cta_start = blockIdx.x * kBlockThreads;

  if (tid == 0) {
    smem_med_count = 0;
    smem_long_count = 0;
  }
  __syncthreads();

  int const cta_count = min(kBlockThreads, nscans - cta_start);
  if (tid < cta_count) {
    int const path = cta_start + tid;
    int const start = scans[scanstart + path];
    int const stop =
        (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
    if (start >= 0 && stop > start && stop <= nnodes && stop - start > 1) {
      int const len = stop - start;
      if (len <= kShortPathLimit) {
        fwd_scan_path_thread(
            path,
            nodestart,
            scanstart,
            nnodes,
            nscans,
            num_atoms,
            dofs,
            nodes,
            scans,
            kintree,
            HTs,
            xs);
      } else if (len <= kMedPathLimit) {
        smem_med_paths[atomicAdd(&smem_med_count, 1)] = path;
      } else {
        smem_long_paths[atomicAdd(&smem_long_count, 1)] = path;
      }
    }
  }
  __syncthreads();

  int const n_med = smem_med_count;
  int const n_long = smem_long_count;
  if (n_med == 0 && n_long == 0) return;

  for (int j = warp_id; j < n_med; j += kWarps) {
    fwd_scan_path_warp(
        smem_med_paths[j],
        lane,
        nodestart,
        scanstart,
        nnodes,
        nscans,
        num_atoms,
        dofs,
        nodes,
        scans,
        kintree,
        HTs,
        xs);
  }
  for (int j = 0; j < n_long; ++j) {
    fwd_scan_path_cta<kBlockThreads>(
        smem_long_paths[j],
        tid,
        nodestart,
        scanstart,
        nnodes,
        nscans,
        num_atoms,
        dofs,
        nodes,
        scans,
        kintree,
        HTs,
        xs,
        smem_warp);
  }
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
  constexpr int kWarps = kFusedBlockThreads >> 5;
  __shared__ int smem_med_count;
  __shared__ int smem_long_count;
  __shared__ int smem_med_paths[kMaxFusedDefer];
  __shared__ int smem_long_paths[kMaxFusedDefer];
  __shared__ Affine43<Real> smem_warp[kWarps];

  int const tid = threadIdx.x;
  int const nthreads = kFusedBlockThreads;
  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  for (int i = tid; i < num_atoms; i += nthreads) {
    DOFtype doftype = (DOFtype)kintree[i].doftype;
    if (doftype == ROOT || kintree[i].parent == i) {
      Affine43<Real> ht = Affine43<Real>::from_dof(doftype, dofs[i].data());
      ht.store_full(HTs[i].data());
      xs[i] = ht.translation();
    }
  }
  __syncthreads();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    if (tid == 0) {
      smem_med_count = 0;
      smem_long_count = 0;
    }
    __syncthreads();

    for (int64_t path_i = tid; path_i < nscans; path_i += nthreads) {
      int const path = static_cast<int>(path_i);
      int const start = scans[scanstart + path];
      int const stop =
          (path_i + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
      if (start < 0 || stop <= start || stop > nnodes) continue;
      int const len = stop - start;
      if (len <= 1) continue;
      if (len <= kFusedShortPathLimit) {
        fwd_scan_path_thread(
            path,
            nodestart,
            scanstart,
            nnodes,
            nscans,
            num_atoms,
            dofs,
            nodes,
            scans,
            kintree,
            HTs,
            xs);
      } else if (len <= kMedPathLimit) {
        int slot = atomicAdd(&smem_med_count, 1);
        if (slot < kMaxFusedDefer) {
          smem_med_paths[slot] = path;
        } else {
          fwd_scan_path_thread(
              path,
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              dofs,
              nodes,
              scans,
              kintree,
              HTs,
              xs);
        }
      } else {
        int slot = atomicAdd(&smem_long_count, 1);
        if (slot < kMaxFusedDefer) {
          smem_long_paths[slot] = path;
        } else {
          fwd_scan_path_thread(
              path,
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              dofs,
              nodes,
              scans,
              kintree,
              HTs,
              xs);
        }
      }
    }
    __syncthreads();

    int const n_med = min(smem_med_count, kMaxFusedDefer);
    int const n_long = min(smem_long_count, kMaxFusedDefer);
    for (int j = warp_id; j < n_med; j += kWarps) {
      fwd_scan_path_warp(
          smem_med_paths[j],
          lane,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          dofs,
          nodes,
          scans,
          kintree,
          HTs,
          xs);
    }
    for (int j = 0; j < n_long; ++j) {
      fwd_scan_path_cta<kFusedBlockThreads>(
          smem_long_paths[j],
          tid,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          dofs,
          nodes,
          scans,
          kintree,
          HTs,
          xs,
          smem_warp);
    }
    __syncthreads();
  }
}

template <typename SumReal, typename Int>
__device__ __forceinline__ void bwd_scan_path_thread(
    int path,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  int start = scans[scanstart + path];
  int stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop <= start || stop > nnodes || stop - start <= 1) return;

  int n0 = nodes[nodestart + start];
  SumReal acc[6] = {0, 0, 0, 0, 0, 0};
  bool acc_nz = false;
  if (n0 >= 0 && n0 < num_atoms) {
    load_f1f2(&f1f2s[n0], acc);
    acc_nz = f1f2_nonzero(acc);
  }

  for (int k = start + 1; k < stop - 1; ++k) {
    int node = nodes[nodestart + k];
    if (node < 0 || node >= num_atoms) continue;
    SumReal cur[6];
    load_f1f2(&f1f2s[node], cur);
    if (acc_nz) {
#pragma unroll
      for (int c = 0; c < 6; ++c) acc[c] += cur[c];
      store_f1f2(&f1f2s[node], acc);
      acc_nz = f1f2_nonzero(acc);
    } else if (f1f2_nonzero(cur)) {
#pragma unroll
      for (int c = 0; c < 6; ++c) acc[c] = cur[c];
      acc_nz = true;
    }
  }

  if (acc_nz) {
    int last_node = nodes[nodestart + stop - 1];
    if (last_node >= 0 && last_node < num_atoms) {
      SumReal* dst = f1f2s[last_node].data();
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        if (acc[c] != SumReal(0)) atomicAdd(&dst[c], acc[c]);
      }
    }
  }
}

template <typename SumReal, typename Int>
__device__ __forceinline__ void bwd_scan_path_warp(
    int path,
    int lane,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  int start = scans[scanstart + path];
  int stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop <= start || stop > nnodes || stop - start <= 1) return;

  SumReal carry[6] = {0, 0, 0, 0, 0, 0};
  bool carry_nz = false;
  for (int base = start;; base += 32) {
    int count = min(stop - base, 32);
    bool in_tile = (lane < count);
    int idx = in_tile ? (base + lane) : -1;
    int node = in_tile ? nodes[nodestart + idx] : -1;
    bool valid = (node >= 0 && node < num_atoms);
    bool is_last = in_tile && (idx == stop - 1);

    SumReal v[6] = {0, 0, 0, 0, 0, 0};
    if (valid && !is_last) {
      load_f1f2(&f1f2s[node], v);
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
          SumReal* dst = f1f2s[node].data();
#pragma unroll
          for (int c = 0; c < 6; ++c) {
            if (v[c] != SumReal(0)) atomicAdd(&dst[c], v[c]);
          }
        } else if (idx > start) {
          store_f1f2(&f1f2s[node], v);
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
__device__ __forceinline__ void bwd_scan_path_cta(
    int path,
    int tid,
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s,
    SumReal* smem_warp) {
  constexpr int kWarps = kBlockThreads >> 5;
  int const start = scans[scanstart + path];
  int const stop = (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
  if (start < 0 || stop <= start || stop > nnodes || stop - start <= 1) return;

  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  if (stop - start <= 32) {
    if (warp_id == 0) {
      bwd_scan_path_warp(
          path,
          lane,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          nodes,
          scans,
          f1f2s);
    }
    return;
  }

  SumReal carry[6] = {0, 0, 0, 0, 0, 0};
  bool carry_nz = false;
  for (int base = start;;) {
    int const rem = stop - base;
    int const tile_count = min(rem, kBlockThreads);
    bool const in_tile = (tid < tile_count);
    int const idx = in_tile ? (base + tid) : -1;
    int const node = in_tile ? nodes[nodestart + idx] : -1;
    bool const valid = (node >= 0 && node < num_atoms);
    bool const is_last = in_tile && (idx == stop - 1);

    SumReal v[6] = {0, 0, 0, 0, 0, 0};
    if (valid && !is_last) {
      load_f1f2(&f1f2s[node], v);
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
        SumReal* dst = f1f2s[node].data();
#pragma unroll
        for (int c = 0; c < 6; ++c) {
          if (v[c] != SumReal(0)) atomicAdd(&dst[c], v[c]);
        }
      } else if (idx > start) {
        store_f1f2(&f1f2s[node], v);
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

template <typename Real, typename SumReal>
__device__ __forceinline__ void init_f1f2_atom(
    int i,
    const KinCoord<Real>* __restrict__ dVdx,
    const KinTransform<Real>* __restrict__ hts,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  KinCoord<Real> g = dVdx[i];
  if (g[0] == Real(0) && g[1] == Real(0) && g[2] == Real(0)) {
    SumReal zeros[6] = {0, 0, 0, 0, 0, 0};
    store_f1f2(&f1f2s[i], zeros);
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
  store_f1f2(&f1f2s[i], out);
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
  load_f1f2(&f1f2s[i], raw);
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
  init_f1f2_atom(static_cast<int>(i64), dVdx, hts, f1f2s);
}

template <int kBlockThreads, typename SumReal, typename Int>
__global__ void k_bwd_scan_cta(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  __shared__ SumReal smem_warp[(kBlockThreads >> 5) * 6];
  int const path = blockIdx.x;
  if (path >= nscans) return;
  bwd_scan_path_cta<kBlockThreads>(
      path,
      threadIdx.x,
      nodestart,
      scanstart,
      nnodes,
      nscans,
      num_atoms,
      nodes,
      scans,
      f1f2s,
      smem_warp);
}

template <int kBlockThreads, typename SumReal, typename Int>
__global__ void k_bwd_scan_warp(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  constexpr int kWarps = kBlockThreads >> 5;
  int64_t const path64 = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  if (path64 >= nscans) return;
  bwd_scan_path_warp(
      static_cast<int>(path64),
      threadIdx.x & 31,
      nodestart,
      scanstart,
      nnodes,
      nscans,
      num_atoms,
      nodes,
      scans,
      f1f2s);
}

template <int kBlockThreads, typename SumReal, typename Int>
__global__ void k_bwd_scan_hybrid(
    int nodestart,
    int scanstart,
    int nnodes,
    int nscans,
    int num_atoms,
    const Int* __restrict__ nodes,
    const Int* __restrict__ scans,
    Eigen::Matrix<SumReal, 6, 1>* __restrict__ f1f2s) {
  constexpr int kWarps = kBlockThreads >> 5;
  __shared__ int smem_med_count;
  __shared__ int smem_long_count;
  __shared__ int smem_med_paths[kBlockThreads];
  __shared__ int smem_long_paths[kBlockThreads];
  __shared__ SumReal smem_warp[kWarps * 6];

  int const tid = threadIdx.x;
  int const warp_id = tid >> 5;
  int const lane = tid & 31;
  int const cta_start = blockIdx.x * kBlockThreads;

  if (tid == 0) {
    smem_med_count = 0;
    smem_long_count = 0;
  }
  __syncthreads();

  int const cta_count = min(kBlockThreads, nscans - cta_start);
  if (tid < cta_count) {
    int const path = cta_start + tid;
    int const start = scans[scanstart + path];
    int const stop =
        (path + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
    if (start >= 0 && stop > start && stop <= nnodes && stop - start > 1) {
      int const len = stop - start;
      if (len <= kShortPathLimit) {
        bwd_scan_path_thread(
            path,
            nodestart,
            scanstart,
            nnodes,
            nscans,
            num_atoms,
            nodes,
            scans,
            f1f2s);
      } else if (len <= kMedPathLimit) {
        smem_med_paths[atomicAdd(&smem_med_count, 1)] = path;
      } else {
        smem_long_paths[atomicAdd(&smem_long_count, 1)] = path;
      }
    }
  }
  __syncthreads();

  int const n_med = smem_med_count;
  int const n_long = smem_long_count;
  if (n_med == 0 && n_long == 0) return;

  for (int j = warp_id; j < n_med; j += kWarps) {
    bwd_scan_path_warp(
        smem_med_paths[j],
        lane,
        nodestart,
        scanstart,
        nnodes,
        nscans,
        num_atoms,
        nodes,
        scans,
        f1f2s);
  }
  for (int j = 0; j < n_long; ++j) {
    bwd_scan_path_cta<kBlockThreads>(
        smem_long_paths[j],
        tid,
        nodestart,
        scanstart,
        nnodes,
        nscans,
        num_atoms,
        nodes,
        scans,
        f1f2s,
        smem_warp);
  }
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
      static_cast<int>(i64), hts, dofs, kintree, f1f2s, dsc_ddofs);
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
  constexpr int kWarps = kFusedBlockThreads >> 5;
  __shared__ int smem_med_count;
  __shared__ int smem_long_count;
  __shared__ int smem_med_paths[kMaxFusedDefer];
  __shared__ int smem_long_paths[kMaxFusedDefer];
  __shared__ SumReal smem_warp[kWarps * 6];

  int const tid = threadIdx.x;
  int const nthreads = kFusedBlockThreads;
  int const warp_id = tid >> 5;
  int const lane = tid & 31;

  for (int i = tid; i < num_atoms; i += nthreads) {
    init_f1f2_atom(i, dVdx, hts, f1f2s);
  }
  __syncthreads();

  for (int gen = 0; gen < table.ngens; ++gen) {
    int const nodestart = table.node_start[gen];
    int const scanstart = table.scan_start[gen];
    int const nnodes = table.node_start[gen + 1] - nodestart;
    int const nscans = table.scan_start[gen + 1] - scanstart;
    if (!nscans || !nnodes) continue;

    if (tid == 0) {
      smem_med_count = 0;
      smem_long_count = 0;
    }
    __syncthreads();

    for (int64_t path_i = tid; path_i < nscans; path_i += nthreads) {
      int const path = static_cast<int>(path_i);
      int const start = scans[scanstart + path];
      int const stop =
          (path_i + 1 == nscans) ? nnodes : scans[scanstart + path + 1];
      if (start < 0 || stop <= start || stop > nnodes) continue;
      int const len = stop - start;
      if (len <= 1) continue;
      if (len <= kFusedShortPathLimit) {
        bwd_scan_path_thread(
            path,
            nodestart,
            scanstart,
            nnodes,
            nscans,
            num_atoms,
            nodes,
            scans,
            f1f2s);
      } else if (len <= kMedPathLimit) {
        int slot = atomicAdd(&smem_med_count, 1);
        if (slot < kMaxFusedDefer) {
          smem_med_paths[slot] = path;
        } else {
          bwd_scan_path_thread(
              path,
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              nodes,
              scans,
              f1f2s);
        }
      } else {
        int slot = atomicAdd(&smem_long_count, 1);
        if (slot < kMaxFusedDefer) {
          smem_long_paths[slot] = path;
        } else {
          bwd_scan_path_thread(
              path,
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              nodes,
              scans,
              f1f2s);
        }
      }
    }
    __syncthreads();

    int const n_med = min(smem_med_count, kMaxFusedDefer);
    int const n_long = min(smem_long_count, kMaxFusedDefer);
    for (int j = warp_id; j < n_med; j += kWarps) {
      bwd_scan_path_warp(
          smem_med_paths[j],
          lane,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          nodes,
          scans,
          f1f2s);
    }
    for (int j = 0; j < n_long; ++j) {
      bwd_scan_path_cta<kFusedBlockThreads>(
          smem_long_paths[j],
          tid,
          nodestart,
          scanstart,
          nnodes,
          nscans,
          num_atoms,
          nodes,
          scans,
          f1f2s,
          smem_warp);
    }
    __syncthreads();
  }

  for (int i = tid; i < num_atoms; i += nthreads) {
    finalize_deriv_atom(i, hts, dofs, kintree, f1f2s, dsc_ddofs);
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
    detail::GenTable table;
    table.ngens = ngens;
    for (int g = 0; g <= ngens; ++g) {
      table.node_start[g] = gens[g].node_start;
      table.scan_start[g] = gens[g].scan_start;
    }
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
  nvtx_range_push("dispatch::kin_fwd_roots");
  detail::k_fwd_init_roots<Real, Int>
      <<<detail::ceil_div_int(num_atoms, kThreads), kThreads, 0, stream>>>(
          num_atoms, dofs.data(), kintree.data(), HTs.data(), xs.data());
  nvtx_range_pop();

  for (int gen = 0; gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start;
    int scanstart = gens[gen].scan_start;
    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;
    if (!nscans || !nnodes) continue;

    nvtx_range_push("dispatch::kin_fwd_scan");
    if (nscans <= detail::kCtaGridScanLimit
        || int64_t(nnodes)
               >= int64_t(detail::kMedPathLimit) * int64_t(nscans)) {
      detail::k_fwd_scan_cta<kFwdCtaThreads, Real, Int>
          <<<nscans, kFwdCtaThreads, 0, stream>>>(
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              dofs.data(),
              nodes.data(),
              scans.data(),
              kintree.data(),
              HTs.data(),
              xs.data());
    } else if (
        int64_t(nnodes) > int64_t(detail::kShortPathLimit) * int64_t(nscans)) {
      if (nscans <= detail::kWarpSmallGridScanLimit) {
        constexpr int kWarpBlock = 64;
        int const nblocks = detail::ceil_div_int(nscans, kWarpBlock >> 5);
        detail::k_fwd_scan_warp<kWarpBlock, Real, Int>
            <<<nblocks, kWarpBlock, 0, stream>>>(
                nodestart,
                scanstart,
                nnodes,
                nscans,
                num_atoms,
                dofs.data(),
                nodes.data(),
                scans.data(),
                kintree.data(),
                HTs.data(),
                xs.data());
      } else {
        constexpr int kWarpBlock = 128;
        int const nblocks = detail::ceil_div_int(nscans, kWarpBlock >> 5);
        detail::k_fwd_scan_warp<kWarpBlock, Real, Int>
            <<<nblocks, kWarpBlock, 0, stream>>>(
                nodestart,
                scanstart,
                nnodes,
                nscans,
                num_atoms,
                dofs.data(),
                nodes.data(),
                scans.data(),
                kintree.data(),
                HTs.data(),
                xs.data());
      }
    } else {
      constexpr int kHybrid = detail::kHybridBlockThreads;
      int const nblocks = detail::ceil_div_int(nscans, kHybrid);
      detail::k_fwd_scan_hybrid<kHybrid, Real, Int>
          <<<nblocks, kHybrid, 0, stream>>>(
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              dofs.data(),
              nodes.data(),
              scans.data(),
              kintree.data(),
              HTs.data(),
              xs.data());
    }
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
    detail::GenTable table;
    table.ngens = ngens;
    for (int g = 0; g <= ngens; ++g) {
      table.node_start[g] = gens[g].node_start;
      table.scan_start[g] = gens[g].scan_start;
    }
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

  for (int gen = 0; gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start;
    int scanstart = gens[gen].scan_start;
    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;
    if (!nscans || !nnodes) continue;

    nvtx_range_push("dispatch::dsegscan");
    if (nscans <= detail::kCtaGridScanLimit
        || int64_t(nnodes)
               >= int64_t(detail::kMedPathLimit) * int64_t(nscans)) {
      detail::k_bwd_scan_cta<kBwdCtaThreads, SumReal, Int>
          <<<nscans, kBwdCtaThreads, 0, stream>>>(
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              nodes.data(),
              scans.data(),
              f1f2s.data());
    } else if (
        int64_t(nnodes) > int64_t(detail::kShortPathLimit) * int64_t(nscans)) {
      if (nscans <= detail::kWarpSmallGridScanLimit) {
        constexpr int kWarpBlock = 64;
        int const nblocks = detail::ceil_div_int(nscans, kWarpBlock >> 5);
        detail::k_bwd_scan_warp<kWarpBlock, SumReal, Int>
            <<<nblocks, kWarpBlock, 0, stream>>>(
                nodestart,
                scanstart,
                nnodes,
                nscans,
                num_atoms,
                nodes.data(),
                scans.data(),
                f1f2s.data());
      } else {
        constexpr int kWarpBlock = 128;
        int const nblocks = detail::ceil_div_int(nscans, kWarpBlock >> 5);
        detail::k_bwd_scan_warp<kWarpBlock, SumReal, Int>
            <<<nblocks, kWarpBlock, 0, stream>>>(
                nodestart,
                scanstart,
                nnodes,
                nscans,
                num_atoms,
                nodes.data(),
                scans.data(),
                f1f2s.data());
      }
    } else {
      constexpr int kHybrid = detail::kHybridBlockThreads;
      int const nblocks = detail::ceil_div_int(nscans, kHybrid);
      detail::k_bwd_scan_hybrid<kHybrid, SumReal, Int>
          <<<nblocks, kHybrid, 0, stream>>>(
              nodestart,
              scanstart,
              nnodes,
              nscans,
              num_atoms,
              nodes.data(),
              scans.data(),
              f1f2s.data());
    }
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

  if (lane == 0) {
    DOFtype dt0 = (DOFtype)kintree[0].doftype;
    Affine43<Real> ht0 = Affine43<Real>::from_dof(dt0, dofs[0].data());
    smem_ht[0] = ht0;
    if (pose == 0) {
      ht0.store_full(HTs[0].data());
      xs[0] = ht0.translation();
    }
  }

  for (int a = 1 + lane; a <= atoms_per_pose; a += 32) {
    int const gnode = base + a;
    DOFtype dt = (DOFtype)kintree[gnode].doftype;
    if (dt == ROOT || kintree[gnode].parent == gnode) {
      Affine43<Real> ht = Affine43<Real>::from_dof(dt, dofs[gnode].data());
      smem_ht[a] = ht;
      ht.store_full(HTs[gnode].data());
      xs[gnode] = ht.translation();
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
          if (valid) {
            if (base_k == start && lane == 0) {
              value = smem_ht[local_node];
            } else {
              int const gnode = (local_node == 0) ? 0 : (base + local_node);
              value = Affine43<Real>::from_dof(
                  (DOFtype)kintree[gnode].doftype, dofs[gnode].data());
            }
          }
          if (lane == 0 && base_k != start) {
            value = Affine43<Real>::compose(value, carry);
          }
          for (int offset = 1; offset < count; offset <<= 1) {
            Affine43<Real> prefix;
#pragma unroll
            for (int c = 0; c < 12; ++c) {
              prefix.m[c] = __shfl_up_sync(0xffffffff, value.m[c], offset);
            }
            if (lane >= offset) {
              value = Affine43<Real>::compose(value, prefix);
            }
          }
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
          Affine43<Real> local = Affine43<Real>::from_dof(
              (DOFtype)kintree[gnode].doftype, dofs[gnode].data());
          acc = Affine43<Real>::compose(local, acc);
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
  SumReal* smem_f =
      reinterpret_cast<SumReal*>(smem_raw) + warp_in_block * atoms_per_pose * 6;

  if (pose == 0 && lane == 0) {
    dsc_ddofs[0] = Vec<Real, 9>::Constant(Real(0));
  }

  for (int a = 1 + lane; a <= atoms_per_pose; a += 32) {
    int const gnode = base + a;
    KinCoord<Real> g = dVdx[gnode];
    SumReal* dst = &smem_f[(a - 1) * 6];
    if (g[0] == Real(0) && g[1] == Real(0) && g[2] == Real(0)) {
#pragma unroll
      for (int c = 0; c < 6; ++c) dst[c] = SumReal(0);
    } else {
      const Real* ht_ptr = hts[gnode].data();
      KinCoord<Real> trans(ht_ptr[3], ht_ptr[7], ht_ptr[11]);
      KinCoord<Real> f1 = trans.cross(trans - g);
      dst[0] = static_cast<SumReal>(f1[0]);
      dst[1] = static_cast<SumReal>(f1[1]);
      dst[2] = static_cast<SumReal>(f1[2]);
      dst[3] = static_cast<SumReal>(g[0]);
      dst[4] = static_cast<SumReal>(g[1]);
      dst[5] = static_cast<SumReal>(g[2]);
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
      if (start >= 0 && stop <= nnodes && stop > start + 1) {
        SumReal carry[6] = {0, 0, 0, 0, 0, 0};
        bool carry_nz = false;
        for (int base_k = start;; base_k += 32) {
          int const count = min(stop - base_k, 32);
          bool const in_tile = (lane < count);
          int const idx = in_tile ? (base_k + lane) : -1;
          int const local_node = in_tile ? nodes_0[nodestart + idx] : -1;
          bool const is_last = in_tile && (idx == stop - 1);
          bool const valid_local =
              (local_node > 0 && local_node <= atoms_per_pose);

          SumReal v[6] = {0, 0, 0, 0, 0, 0};
          if (valid_local && !is_last) {
            const SumReal* src = &smem_f[(local_node - 1) * 6];
#pragma unroll
            for (int c = 0; c < 6; ++c) v[c] = src[c];
          }
          bool const lane_nz = f1f2_nonzero(v) || (lane == 0 && carry_nz);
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
            if (valid_local) {
              SumReal* dst = &smem_f[(local_node - 1) * 6];
              if (is_last) {
#pragma unroll
                for (int c = 0; c < 6; ++c) {
                  if (v[c] != SumReal(0)) atomicAdd(&dst[c], v[c]);
                }
              } else if (idx > start) {
#pragma unroll
                for (int c = 0; c < 6; ++c) dst[c] = v[c];
              }
            }
            if (stop - base_k <= 32) break;
#pragma unroll
            for (int c = 0; c < 6; ++c) {
              carry[c] = __shfl_sync(0xffffffff, v[c], 31);
            }
            carry_nz = f1f2_nonzero(carry);
          } else {
            if (stop - base_k <= 32) break;
          }
        }
      }
    } else {
      for (int path = lane; path < nscans; path += 32) {
        int const start = scans_0[scanstart + path];
        int const stop =
            (path + 1 == nscans) ? nnodes : scans_0[scanstart + path + 1];
        if (start < 0 || stop > nnodes || stop <= start + 1) continue;

        int const n0 = nodes_0[nodestart + start];
        SumReal acc[6] = {0, 0, 0, 0, 0, 0};
        bool acc_nz = false;
        if (n0 > 0 && n0 <= atoms_per_pose) {
          const SumReal* src = &smem_f[(n0 - 1) * 6];
#pragma unroll
          for (int c = 0; c < 6; ++c) acc[c] = src[c];
          acc_nz = f1f2_nonzero(acc);
        }

        for (int k = start + 1; k < stop - 1; ++k) {
          int const local_node = nodes_0[nodestart + k];
          if (local_node <= 0 || local_node > atoms_per_pose) continue;
          SumReal* cur_ptr = &smem_f[(local_node - 1) * 6];
          SumReal cur[6];
#pragma unroll
          for (int c = 0; c < 6; ++c) cur[c] = cur_ptr[c];
          if (acc_nz) {
#pragma unroll
            for (int c = 0; c < 6; ++c) {
              acc[c] += cur[c];
              cur_ptr[c] = acc[c];
            }
            acc_nz = f1f2_nonzero(acc);
          } else if (f1f2_nonzero(cur)) {
#pragma unroll
            for (int c = 0; c < 6; ++c) acc[c] = cur[c];
            acc_nz = true;
          }
        }

        if (acc_nz) {
          int const last_node = nodes_0[nodestart + stop - 1];
          if (last_node > 0 && last_node <= atoms_per_pose) {
            SumReal* dst = &smem_f[(last_node - 1) * 6];
#pragma unroll
            for (int c = 0; c < 6; ++c) {
              if (acc[c] != SumReal(0)) atomicAdd(&dst[c], acc[c]);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  for (int a = 1 + lane; a <= atoms_per_pose; a += 32) {
    int const gnode = base + a;
    DOFtype doftype = (DOFtype)kintree[gnode].doftype;
    if (doftype == ROOT) {
      dsc_ddofs[gnode] = Vec<Real, 9>::Constant(Real(0));
      continue;
    }
    const SumReal* raw = &smem_f[(a - 1) * 6];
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
      dsc_ddofs[gnode] = Vec<Real, 9>::Constant(Real(0));
      continue;
    }
    Int const parent = kintree[gnode].parent;
    if (doftype == JUMP) {
      dsc_ddofs[gnode] = common<Device::CUDA, Real, Int>::jumpDerivativesPtr(
          dofs[gnode].data(), hts[gnode].data(), hts[parent].data(), f1, f2);
    } else if (doftype == BOND) {
      dsc_ddofs[gnode] = common<Device::CUDA, Real, Int>::bondDerivativesPtr(
          dofs[gnode].data(), hts[gnode].data(), hts[parent].data(), f1, f2);
    } else {
      dsc_ddofs[gnode] = Vec<Real, 9>::Constant(Real(0));
    }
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
  int const ngens = static_cast<int>(gens_0.size(0)) - 1;
  detail::GenTable table;
  table.ngens = ngens;
  for (int g = 0; g <= ngens; ++g) {
    table.node_start[g] = gens_0[g].node_start;
    table.scan_start[g] = gens_0[g].scan_start;
  }
  constexpr int kWarpsPerBlock = 4;
  int const blocks = detail::ceil_div_int(n_poses, kWarpsPerBlock);
  size_t const smem_bytes = static_cast<size_t>(kWarpsPerBlock)
                            * static_cast<size_t>(atoms_per_pose + 1)
                            * sizeof(Affine43<Real>);
  nvtx_range_push("dispatch::kin_fwd_batched_warp");
  detail::k_fwd_batched_warp<Real, Int>
      <<<blocks, kWarpsPerBlock * 32, smem_bytes, stream>>>(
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
  int const ngens = static_cast<int>(gens_0.size(0)) - 1;
  detail::GenTable table;
  table.ngens = ngens;
  for (int g = 0; g <= ngens; ++g) {
    table.node_start[g] = gens_0[g].node_start;
    table.scan_start[g] = gens_0[g].scan_start;
  }
  constexpr int kWarpsPerBlock = 4;
  int const blocks = detail::ceil_div_int(n_poses, kWarpsPerBlock);
  size_t const smem_bytes = static_cast<size_t>(kWarpsPerBlock)
                            * static_cast<size_t>(atoms_per_pose) * 6
                            * sizeof(SumReal);
  nvtx_range_push("dispatch::kin_bwd_batched_warp");
  detail::k_bwd_batched_warp<Real, Int, SumReal>
      <<<blocks, kWarpsPerBlock * 32, smem_bytes, stream>>>(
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
