#pragma once
// Fused CPU and CUDA compact L-BFGS direction and incremental history updates.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/optimization/armijo.hh>

namespace tmol::kernels {

namespace lbfgs_detail {
// Rotated history slot (history_start + i) % m for 0 <= i, history_start < m.
TMOL_HOST_DEVICE_FUNC int lbfgs_slot(int start, int i, int m) {
  int const s = start + i;
  return s >= m ? s - m : s;
}

[[noreturn]] inline void throw_no_cuda(const char* name) {
  throw std::runtime_error(
      std::string("CUDA ") + name + " called without CUDA support");
}
}  // namespace lbfgs_detail

#ifdef __CUDACC__
namespace lbfgs_cuda_detail {

using lbfgs_detail::lbfgs_slot;
using Math = detail::TuMathTag;

constexpr int kBlockThreads = 256;
constexpr int kMaxHistory = 256;
constexpr int kDirectionItems = 4;
// With deeper histories, parallel dot-product CTAs beat serial row sweeps.
constexpr int kDirectionRows = 8;

inline bool fits_direction_cta(int n, int rows) {
  return n <= kDirectionItems * kBlockThreads && rows <= kDirectionRows;
}

template <typename T, typename Op>
__device__ __forceinline__ T warp_reduce(T val, int width, Op op) {
  for (int off = width >> 1; off > 0; off >>= 1)
    val = op(val, __shfl_down_sync(0xffffffffu, val, off));
  return val;
}

template <typename T, typename Op>
__device__ __forceinline__ T block_reduce(T val, T identity, Op op) {
  constexpr int kWarps = kBlockThreads / 32;
  val = warp_reduce(val, 32, op);
  __shared__ T sh[kWarps];
  int const lane = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5;
  if (lane == 0) sh[wid] = val;
  __syncthreads();
  if (wid == 0) {
    val = warp_reduce((lane < kWarps) ? sh[lane] : identity, kWarps, op);
    if (lane == 0) sh[0] = val;
  }
  __syncthreads();
  return sh[0];
}

__device__ __forceinline__ double block_reduce_sum(double val) {
  return block_reduce(val, 0.0, [](double a, double b) { return a + b; });
}

template <typename Real>
__device__ __forceinline__ Real nan_propagating_max(Real a, Real b) {
  return (isnan(b) || b > a) ? b : a;
}

template <typename Real>
__device__ __forceinline__ Real block_reduce_max(Real val) {
  return block_reduce(
      val, Real(0), [](Real a, Real b) { return nan_propagating_max(a, b); });
}

__device__ __forceinline__ int block_or(int v) {
  return blockDim.x == 32 ? __any_sync(0xffffffffu, v) : __syncthreads_or(v);
}

template <int K>
__device__ __forceinline__ void block_reduce_sums_t0(double (&v)[K]) {
  constexpr int kWarps = kBlockThreads / 32;
  constexpr unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int c = 0; c < K; ++c) v[c] += __shfl_down_sync(mask, v[c], off);
  }
  __shared__ double sh[K][kWarps];
  int const lane = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5;
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < K; ++c) sh[c][wid] = v[c];
  }
  __syncthreads();
  if (wid == 0) {
#pragma unroll
    for (int c = 0; c < K; ++c) v[c] = (lane < kWarps) ? sh[c][lane] : 0.0;
    for (int off = kWarps >> 1; off > 0; off >>= 1) {
#pragma unroll
      for (int c = 0; c < K; ++c) v[c] += __shfl_down_sync(mask, v[c], off);
    }
  }
}

__device__ __forceinline__ void advance_hist_meta(
    int32_t* meta, int cap, bool any_keep) {
  if (!any_keep) {
    meta[2] = -1;
    return;
  }
  int const cnt = meta[0], start = meta[1];
  if (cnt < cap) {
    meta[0] = cnt + 1;
    meta[2] = cnt;
  } else {
    meta[1] = (start + 1) % cap;
    meta[2] = start;
  }
}

// A captured iteration reads its ring on device; an isolated direction call
// passes the logical depth and start directly. A zero depth requests -grad.
struct HistoryLayout {
  int depth, start, stride;
};

struct HistDesc {
  const int32_t* __restrict__ meta;
  int cap, N, m, hs;

  __device__ __forceinline__ bool paused() const {
    return meta && (meta[3] & 7);
  }
  __device__ __forceinline__ HistoryLayout load() const {
    return {meta ? meta[0] : m, meta ? meta[1] : hs, meta ? cap : m};
  }
};

template <typename Real, bool NegGrad, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_dot_rows(
    const double* __restrict__ mat,
    const Real* __restrict__ vec,
    double* __restrict__ out,
    HistDesc h) {
  if (h.paused()) return;
  auto [m, hs, stride] = h.load();
  int const blk = int(blockIdx.x), p = blk / h.m, i = blk % h.m;
  if (i >= m) return;
  const double* row = mat + (int64_t(p) * h.cap + lbfgs_slot(hs, i, m)) * h.N;
  const Real* v = vec + int64_t(p) * h.N;
  double acc = 0.0;
  for (int k = int(threadIdx.x); k < h.N; k += kBlockThreads) {
    double vk = double(v[k]);
    if constexpr (NegGrad) vk = -vk;
    acc += row[k] * vk;
  }
  double const res = block_reduce_sum(acc);
  if (threadIdx.x == 0) out[int64_t(p) * stride + i] = res;
}

// One-warp backward substitution U u = a with U[i, j] = SY[s_i, s_j] (j > i).
// Left-looking keeps row-s_i reads of SY coalesced and stages diag/rhs in smem.
__device__ __forceinline__ void lbfgs_solve_upper_warp(
    const double* __restrict__ sy_p,
    const double* __restrict__ a_p,
    double* __restrict__ up_p,
    double* __restrict__ du_p,
    int cap,
    int m,
    int hs) {
  __shared__ double u[kMaxHistory], diag[kMaxHistory], rhs[kMaxHistory];
  int const lane = int(threadIdx.x);
  for (int i = lane; i < m; i += 32) {
    int const si = lbfgs_slot(hs, i, m);
    diag[i] = sy_p[si * cap + si];
    rhs[i] = a_p[i];
  }
  __syncwarp();
  for (int i = m - 1; i >= 0; --i) {
    int const si = lbfgs_slot(hs, i, m);
    const double* row = sy_p + si * cap;
    double partial = 0.0;
    for (int j = i + 1 + lane; j < m; j += 32)
      partial += row[lbfgs_slot(hs, j, m)] * u[j];
    for (int off = 16; off > 0; off >>= 1)
      partial += __shfl_down_sync(0xffffffffu, partial, off);
    if (lane == 0) {
      double const d = diag[i];
      double const ui = (rhs[i] - partial) / ((d == 0.0) ? 1.0 : d);
      u[i] = ui;
      up_p[si] = ui;
      du_p[i] = d * ui;
    }
    __syncwarp();
  }
}

// One-warp forward substitution L p = Du - vq with L[i, j] = SY[s_j, s_i]
// (j < i). Right-looking reads row s_i of SY coalesced with one broadcast.
__device__ __forceinline__ void lbfgs_solve_lower_warp(
    const double* __restrict__ sy_p,
    const double* __restrict__ du_p,
    const double* __restrict__ vq_p,
    double* __restrict__ pp_p,
    int cap,
    int m,
    int hs) {
  int const lane = int(threadIdx.x);
  if (m <= 32) {
    int const slot = lbfgs_slot(hs, lane, m);
    double const diag = lane < m ? sy_p[slot * cap + slot] : 0.;
    double rhs = lane < m ? du_p[lane] - vq_p[lane] : 0.;
    for (int i = 0; i < m; ++i) {
      double pi = lane == i ? rhs / (diag == 0. ? 1. : diag) : 0.;
      pi = __shfl_sync(0xffffffffu, pi, i);
      if (lane == i) pp_p[slot] = pi;
      if (lane > i && lane < m)
        rhs -= sy_p[lbfgs_slot(hs, i, m) * cap + slot] * pi;
    }
    return;
  }
  __shared__ double diag[kMaxHistory], rhs[kMaxHistory];
  for (int i = lane; i < m; i += 32) {
    int const si = lbfgs_slot(hs, i, m);
    diag[i] = sy_p[si * cap + si];
    rhs[i] = du_p[i] - vq_p[i];
  }
  __syncwarp();
  for (int i = 0; i < m; ++i) {
    int const owner = i & 31;
    double ri = __shfl_sync(0xffffffffu, (lane == owner) ? rhs[i] : 0.0, owner);
    double const d = diag[i];
    double const pi = ri / ((d == 0.0) ? 1.0 : d);
    int const si = lbfgs_slot(hs, i, m);
    if (lane == 0) pp_p[si] = pi;
    const double* row = sy_p + si * cap;
    int const j0 = (lane > i) ? lane : lane + ((i - lane) / 32 + 1) * 32;
    for (int j = j0; j < m; j += 32) rhs[j] -= row[lbfgs_slot(hs, j, m)] * pi;
  }
}

template <bool Upper, typename MathTag = Math>
__global__ __launch_bounds__(32) void k_lbfgs_solve_tri(
    const double* __restrict__ SY,
    const double* __restrict__ a_or_du,
    double* __restrict__ u_or_vq,
    double* __restrict__ du_or_p,
    const int32_t* __restrict__ meta,
    int cap,
    int host_m,
    int host_hs) {
  HistDesc h{meta, cap, 0, host_m, host_hs};
  if (h.paused()) return;
  auto [m, hs, stride] = h.load();
  if (!m) return;
  int64_t const p = int64_t(blockIdx.x), off = p * stride;
  const double* sy_p = SY + p * cap * cap;
  if constexpr (Upper) {
    lbfgs_solve_upper_warp(
        sy_p, a_or_du + off, u_or_vq + off, du_or_p + off, cap, m, hs);
  } else {
    lbfgs_solve_lower_warp(
        sy_p, a_or_du + off, u_or_vq + off, du_or_p + off, cap, m, hs);
  }
}

template <bool Assemble, typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_combine_rows(
    const Real* __restrict__ grad,
    double* __restrict__ q_buf,
    const double* __restrict__ mat,
    const double* __restrict__ coeff,
    Real* __restrict__ d_out,
    HistDesc h) {
  if (h.paused()) return;
  auto [m, hs, stride] = h.load();
  (void)hs;
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  int64_t const flat = int64_t(p) * h.N + k;
  if (!m) {
    if constexpr (Assemble) {
      if (k < h.N) d_out[flat] = -grad[flat];
    }
    return;
  }
  __shared__ double sh_c[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads)
    sh_c[i] = coeff[int64_t(p) * stride + i];
  __syncthreads();
  if (k >= h.N) return;
  const double* m_p = mat + int64_t(p) * h.cap * h.N + k;
  double v = Assemble ? q_buf[flat] : -double(grad[flat]);
  for (int i = 0; i < m; ++i) {
    if constexpr (Assemble)
      v += sh_c[i] * m_p[int64_t(i) * h.N];
    else
      v -= sh_c[i] * m_p[int64_t(i) * h.N];
  }
  if constexpr (Assemble)
    d_out[flat] = Real(v);
  else
    q_buf[flat] = v;
}

// One CTA owns a pose. Its lanes keep q in registers across both products.
// Keep the same FP64 reduction tree and triangular solves as the grid path.
template <typename Real>
__device__ __forceinline__ void direction_cta(
    const Real* grad,
    const double* Y,
    const double* S,
    const double* SY,
    const double* fused_a,
    Real* d_out,
    HistDesc h) {
  if (h.paused()) return;
  auto const hl = h.load();
  int const m = hl.depth, hs = hl.start, stride = hl.stride;
  int const tid = threadIdx.x, N = h.N, cap = h.cap;
  int64_t const pose = blockIdx.x;
  grad += pose * N;
  d_out += pose * N;
  if (!m) {
    for (int k = tid; k < N; k += kBlockThreads) d_out[k] = -grad[k];
    return;
  }
  Y += pose * cap * N;
  S += pose * cap * N;
  SY += pose * cap * cap;
  __shared__ double gram[kDirectionRows * kDirectionRows];
  __shared__ double a[kDirectionRows], du[kDirectionRows], u[kDirectionRows];
  __shared__ double vq[kDirectionRows], coeff[kDirectionRows];
  for (int i = tid; i < m * m; i += kBlockThreads)
    gram[i] = SY[(i / m) * cap + i % m];
  auto reduce_rows = [&](const double* mat, double* dst, auto term) {
    for (int i = 0; i < m; ++i) {
      const double* row = mat + int64_t(lbfgs_slot(hs, i, m)) * N;
      double const dot = block_reduce_sum(term(row));
      if (!tid) dst[i] = dot;
    }
  };
  if (h.meta) {
    if (tid < m) a[tid] = fused_a[pose * stride + tid];
  } else {
    reduce_rows(S, a, [&](const double* row) {
      double sum = 0.;
      for (int k = tid; k < N; k += kBlockThreads)
        sum += row[k] * -double(grad[k]);
      return sum;
    });
  }
  __syncthreads();
  if (tid < 32) lbfgs_solve_upper_warp(gram, a, u, du, m, m, hs);
  __syncthreads();
  double q[kDirectionItems];
#pragma unroll
  for (int j = 0; j < kDirectionItems; ++j) {
    int const k = tid + j * kBlockThreads;
    if (k < N) {
      double v = -double(grad[k]);
      for (int i = 0; i < m; ++i) v -= u[i] * Y[int64_t(i) * N + k];
      q[j] = v;
    }
  }
  reduce_rows(Y, vq, [&](const double* row) {
    double sum = 0.;
#pragma unroll
    for (int j = 0; j < kDirectionItems; ++j) {
      int const k = tid + j * kBlockThreads;
      if (k < N) sum += row[k] * q[j];
    }
    return sum;
  });
  __syncthreads();
  if (tid < 32) lbfgs_solve_lower_warp(gram, du, vq, coeff, m, m, hs);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kDirectionItems; ++j) {
    int const k = tid + j * kBlockThreads;
    if (k < N) {
      double v = q[j];
      for (int i = 0; i < m; ++i) v += coeff[i] * S[int64_t(i) * N + k];
      d_out[k] = Real(v);
    }
  }
}

template <typename Real, typename MathTag = Math, typename... Args>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_direction_cta(
    const Real* grad, Args... args) {
  direction_cta(grad, args...);
}

template <typename Real>
struct DirLaunch {
  const Real* grad;
  const double *Y, *S, *SY;
  double *q_buf, *small_buf;
  Real* d_out;
  HistDesc h;
  int P;
};

template <typename Real>
void launch_direction(DirLaunch<Real> d, cudaStream_t s) {
  auto [g, Y, S, SY, q, sm, out, h, P] = d;
  constexpr int T = kBlockThreads;
  if (fits_direction_cta(h.N, h.m)) {
    k_lbfgs_direction_cta<Real, Math><<<P, T, 0, s>>>(g, Y, S, SY, sm, out, h);
    return;
  }
  int const pm = P * h.m;
  dim3 const gpn((h.N - 1) / T + 1, P);
  int64_t const st = h.meta ? int64_t(P) * h.cap : pm;
  double *a = sm, *up = a + st, *Du = up + st, *vq = Du + st;
  if (!h.meta) k_lbfgs_dot_rows<Real, true><<<pm, T, 0, s>>>(S, g, a, h);
  k_lbfgs_solve_tri<true>
      <<<P, 32, 0, s>>>(SY, a, up, Du, h.meta, h.cap, h.m, h.hs);
  k_lbfgs_combine_rows<false, Real><<<gpn, T, 0, s>>>(g, q, Y, up, out, h);
  k_lbfgs_dot_rows<double, false><<<pm, T, 0, s>>>(Y, q, vq, h);
  // Reuse up buffer for p_phys once q_update has finished.
  k_lbfgs_solve_tri<false>
      <<<P, 32, 0, s>>>(SY, Du, vq, up, h.meta, h.cap, h.m, h.hs);
  k_lbfgs_combine_rows<true, Real><<<gpn, T, 0, s>>>(g, q, S, up, out, h);
}

template <typename Real>
struct SlotWriteArgs {
  Real* __restrict__ dirs, * __restrict__ stps, * __restrict__ x_ref;
  double* __restrict__ Y, * __restrict__ S;
  const Real* __restrict__ y_or_g, * __restrict__ s_or_pg, * __restrict__ x;
  const bool* __restrict__ keep;
  const int32_t* __restrict__ meta;
  int P, cap, N, host_idx, has_keep;
};

template <typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_write_slot(
    SlotWriteArgs<Real> a) {
  int idx = a.host_idx;
  if (a.meta) {
    if (a.meta[3] & 7) return;
    idx = a.meta[2];
    if (idx < 0) return;
  }
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (k >= a.N) return;
  int64_t const flat = int64_t(p) * a.N + k;
  bool const kp = a.meta ? a.keep[p] : (!a.has_keep || a.keep[p]);
  Real const yv =
      kp ? (a.meta ? a.y_or_g[flat] - a.s_or_pg[flat] : a.y_or_g[flat])
         : Real(0);
  Real const sv =
      kp ? (a.meta ? a.x[flat] - a.x_ref[flat] : a.s_or_pg[flat]) : Real(0);
  int64_t const mat_off = a.meta ? (int64_t(idx) * a.P + p) * a.N + k : flat;
  a.dirs[mat_off] = yv;
  a.stps[mat_off] = sv;
  int64_t const slot_off = (int64_t(p) * a.cap + idx) * a.N + k;
  a.Y[slot_off] = double(yv);
  a.S[slot_off] = double(sv);
  if (kp) a.x_ref[flat] = a.x[flat];
}

// Updates row/column `idx` of the Gram matrix SY. When FuseDotS is true, reads
// metadata from meta and fuses a = -S . grad into the same S[p, j] pass.
template <typename Real, bool FuseDotS, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_update_sy(
    const double* __restrict__ Y,
    const double* __restrict__ S,
    double* __restrict__ SY,
    const Real* __restrict__ grad,
    double* __restrict__ a,
    HistDesc h) {
  int idx = h.hs, m = h.m, hs = 0;
  bool has_idx = true;
  if constexpr (FuseDotS) {
    if (h.paused()) return;
    idx = h.meta[2];
    m = h.meta[0];
    if (m <= 0) return;
    has_idx = idx >= 0;
    hs = h.meta[1];
  }
  int const blk = int(blockIdx.x), p = blk / h.m, j = blk % h.m;
  if constexpr (FuseDotS) {
    if (j >= m) return;
  }
  int const cap = h.cap, N = h.N;
  int64_t const p_off = int64_t(p) * cap;
  const double* s_j = S + (p_off + j) * N;
  double acc[FuseDotS ? 3 : 2] = {};
  if (has_idx) {
    const double* y_j = Y + (p_off + j) * N;
    const double* s_idx = S + (p_off + idx) * N;
    const double* y_idx = Y + (p_off + idx) * N;
    const Real* g = FuseDotS ? (grad + int64_t(p) * N) : nullptr;
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      double const sjk = s_j[k];
      acc[0] += s_idx[k] * y_j[k];
      acc[1] += sjk * y_idx[k];
      if constexpr (FuseDotS) acc[2] += sjk * (-double(g[k]));
    }
  } else if constexpr (FuseDotS) {
    const Real* g = grad + int64_t(p) * N;
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads)
      acc[2] += s_j[k] * (-double(g[k]));
  }
  block_reduce_sums_t0(acc);
  if (threadIdx.x == 0) {
    if (has_idx) {
      double* sy_p = SY + p_off * cap;
      sy_p[idx * cap + j] = acc[0];
      sy_p[j * cap + idx] = acc[1];
    }
    if constexpr (FuseDotS) {
      int const i = (j >= hs) ? j - hs : j - hs + m;
      a[p_off + i] = acc[2];
    }
  }
}

// Reset the ring and trial steps while clearing the per-pose Gram matrix.
// Each CTA owns one SY row so even a full history exposes parallel stores.
template <typename Real, typename MathTag = Math>
__global__ void k_lbfgs_reset_history(
    double* SY, Real* t, int32_t* meta, const double* params, int cap) {
  int const p = blockIdx.y, row = blockIdx.x;
  for (int c = threadIdx.x; c < cap; c += blockDim.x)
    SY[(int64_t(p) * cap + row) * cap + c] = 0.;
  if (row == 0 && threadIdx.x == 0) {
    t[p] = Real(params[0]);
    if (p == 0) {
      meta[0] = meta[1] = meta[3] = 0;
      meta[2] = -1;
    }
  }
}

template <typename Real>
struct StepPrepArgs {
  Real* __restrict__ x, * __restrict__ x_bak, * __restrict__ x_ref, * __restrict__ pg, * __restrict__ d, * __restrict__ dirs, * __restrict__ stps, * __restrict__ t, * __restrict__ sc;
  const Real* __restrict__ g;
  double* __restrict__ Y, * __restrict__ S, * __restrict__ SY, * __restrict__ a;
  bool* __restrict__ conv, * __restrict__ stall, * __restrict__ nr, * __restrict__ wr, * __restrict__ srch;
  int32_t* meta;
  int P, cap, N, iter1;

  SlotWriteArgs<Real> slot_write() const {
    return {dirs, stps, x_ref, Y, S, g, pg, x, srch + P, meta, P, cap, N, 0, 1};
  }
};

template <typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_curvature_check(
    StepPrepArgs<Real> s) {
  if (s.meta[3] & 7) return;
  int const p = int(blockIdx.x);
  int64_t const base = int64_t(p) * s.N;
  double acc = 0.0;
  for (int k = int(threadIdx.x); k < s.N; k += kBlockThreads) {
    double const yv = double(s.g[base + k]) - double(s.pg[base + k]);
    double const sv = double(s.x[base + k]) - double(s.x_ref[base + k]);
    acc += yv * sv;
  }
  double const ys = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    bool const kp = (ys > 1e-6);
    s.srch[s.P + p] = kp;
    if (s.P == 1) advance_hist_meta(s.meta, s.cap, kp);
  }
}

template <typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_advance_meta(
    const bool* __restrict__ keep, int32_t* __restrict__ meta, int P, int cap) {
  if (meta[3] & 7) return;
  int any_k = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads)
    if (keep[p]) any_k = 1;
  any_k = __syncthreads_or(any_k);
  if (threadIdx.x == 0) advance_hist_meta(meta, cap, any_k != 0);
}

// Fuses: restart failed segments, freeze converged/stalled, save prev_flat_grad
// & x_backup & phi0, directional derivative with checks 1 & 2, search prep,
// armijo_start, and first trial update x = x_backup + alpha * d.
template <bool Compact, typename Real, typename MathTag = Math>
__global__ __launch_bounds__(
    kBlockThreads) void k_lbfgs_post_dir_and_first_trial(StepPrepArgs<Real> s) {
  // Snapshot the incoming phase before classify/update overwrite flags.
  // Bits 0..2 mean retry, pause for a diagnostic, and done respectively.
  if (blockIdx.x == 0 && threadIdx.x == 0) s.meta[4] = s.meta[3] & 7;
  if (s.meta[3] & 7) return;
  int const p = int(blockIdx.x), P = s.P, N = s.N, cap = s.cap;
  if (p >= P) return;
  int64_t const base = int64_t(p) * N;
  bool const nr = s.nr[p], inact = s.conv[p] || s.stall[p];

  if constexpr (Compact) {
    if (!nr && !inact) {
      direction_cta(s.g, s.Y, s.S, s.SY, s.a, s.d, {s.meta, cap, N, cap, 0});
      __syncthreads();
    }
  }

  if (nr) {
    for (int slot = 0; slot < cap; ++slot) {
      int64_t const mb = (int64_t(slot) * P + p) * N;
      int64_t const yb = (int64_t(p) * cap + slot) * N;
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        s.dirs[mb + k] = Real(0);
        s.stps[mb + k] = Real(0);
        s.Y[yb + k] = 0.0;
        s.S[yb + k] = 0.0;
      }
    }
    int64_t const sb = int64_t(p) * cap * cap;
    for (int q = int(threadIdx.x); q < cap * cap; q += kBlockThreads)
      s.SY[sb + q] = 0.0;
  }

  auto dot_gd = [&](auto make_d) {
    double acc = 0.0;
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      Real const gk = s.g[base + k], dk = make_d(base + k, gk);
      s.d[base + k] = dk;
      acc += double(gk) * double(dk);
    }
    return Real(block_reduce_sum(acc));
  };

  Real gtd = dot_gd([&](int64_t i, Real gk) {
    Real const xk = s.x[i];
    s.pg[i] = gk;
    s.x_bak[i] = xk;
    if (nr) s.x_ref[i] = xk;
    return inact ? Real(0) : ((s.iter1 || nr) ? -gk : s.d[i]);
  });

  if (!inact && gtd > Real(-1e-5)) {
    // Consume the previous shared result in every warp before reusing scratch.
    __syncthreads();
    gtd = dot_gd([&](int64_t i, Real gk) {
      Real const dk = s.d[i], prod = gk * dk;
      Real const sgn =
          prod > Real(0) ? Real(1) : (prod < Real(0) ? Real(-1) : Real(0));
      return dk * (-sgn);
    });
    if (gtd > Real(-1e-5)) {
      __syncthreads();
      gtd = dot_gd([&](int64_t, Real gk) { return -gk; });
    }
  }

  bool const srch = !inact && gtd < Real(0);
  Real const raw = s.t[p] / Real(0.5);
  Real const st = raw > Real(1) ? Real(1) : raw;
  Real const alpha0 = srch ? st : Real(0);

  if (threadIdx.x == 0) {
    s.wr[p] = nr;
    s.nr[p] = false;
    s.srch[p] = srch;
    s.sc[0 * P + p] = gtd;
    s.sc[1 * P + p] = st;
    s.sc[2 * P + p] = alpha0;
    s.sc[7 * P + p] = s.sc[4 * P + p];  // phi0 = previous accepted energy
  }

  if (alpha0 != Real(0)) {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads)
      s.x[base + k] = s.x_bak[base + k] + alpha0 * s.d[base + k];
  }
}

template <typename Real>
struct ArmijoCtrl {
  Real *ls_scalars, *t;
  int64_t *status, *small_steps;
  bool *ls_bools, *converged, *stalled, *needs_reset;
  const bool* was_reset;
  int32_t* meta;
  const double* params;
  int P;

  __device__ __forceinline__ Real& sc(int row, int p) const {
    return ls_scalars[row * P + p];
  }
  __device__ __forceinline__ bool& bl(int row, int p) const {
    return ls_bools[row * P + p];
  }
  __device__ __forceinline__ Real param(int i) const { return Real(params[i]); }
};

template <typename Real>
struct TrialVecs {
  Real* __restrict__ x, * __restrict__ flat_grad, * __restrict__ grad_accepted;
  const Real* __restrict__ x_backup, * __restrict__ d, * __restrict__ prev_flat_grad;
  int N;
};

template <typename Real>
__device__ __forceinline__ void update_convergence_segment(
    int p, Real max_abs_grad, ArmijoCtrl<Real> c) {
  if (c.params[9] != 0.0) return;  // fixed_iterations
  double const gt = c.params[5], at = c.params[6], rt = c.params[7];
  int64_t const patience = int64_t(c.params[8]);
  bool const has_gt = !isnan(gt), has_at = !isnan(at), has_rt = !isnan(rt);
  Real const loss = c.sc(4, p), prev = c.sc(7, p);
  bool const finite = isfinite(loss) && isfinite(max_abs_grad);
  bool const small_g = has_gt && max_abs_grad <= Real(gt);
  bool const nr = c.needs_reset[p];
  bool const newly_conv = has_gt && ((!has_at && !has_rt) || nr) && small_g;

  Real const dE = fabs(loss - prev);
  bool small = has_at && dE <= Real(at);
  if (has_rt) {
    Real const al = fabs(loss), ap = fabs(prev);
    bool const large = al >= Real(1) || ap >= Real(1);
    Real const half_dE = fabs(Real(0.5) * loss - Real(0.5) * prev);
    Real const half_sum = Real(0.5) * al + Real(0.5) * ap;
    Real const rdiff = large
                           ? (Real(2) * (half_dE / (half_sum + Real(0.5e-10))))
                           : ((Real(2) * dE) / (al + ap + Real(1e-10)));
    small = small || rdiff <= Real(rt);
  }
  int64_t const prev_s = c.small_steps[p];
  int64_t const next_s = nr ? prev_s : (small ? prev_s + 1 : 0);
  c.small_steps[p] = next_s;

  if ((newly_conv || (next_s >= patience && (!has_gt || small_g))) && finite
      && !c.stalled[p])
    c.converged[p] = true;
}

// Phase 0 classifies the first trial, phase 1 updates the accepted point.
// The control CTA decides whether the batch needs another objective call.
template <typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_armijo_transition(
    const Real* __restrict__ phi_eval, ArmijoCtrl<Real> c, int phase) {
  if (c.meta[4] != phase) return;
  int any_act = 0, any_fail = 0;
  for (int p = int(threadIdx.x); p < c.P; p += blockDim.x) {
    using Point = optimization::ArmijoPoint<Real>;
    Real const gtd = c.sc(0, p), phi0 = c.sc(7, p), phi = phi_eval[p];
    Point pt;
    bool failed = false;
    if (phase == 0) {
      pt = Point::classify(
          c.bl(0, p), c.sc(2, p), phi, phi0, gtd, c.param(4), c.param(3));
    } else {
      Real const trial = c.sc(6, p);
      pt = {c.sc(3, p), c.sc(4, p), c.status[p]};
      failed =
          pt.update(trial, phi, c.sc(5, p), phi0, gtd, c.param(3), c.param(1));
      c.sc(2, p) = trial;
    }
    c.sc(3, p) = pt.step;
    c.sc(4, p) = pt.value;
    c.sc(5, p) = phi;
    c.status[p] = pt.status;
    c.bl(2, p) = failed;
    c.bl(3, p) = pt.active();
    any_act |= pt.active();
    any_fail |= failed;
  }
  any_act = block_or(any_act);
  if (phase == 1) any_fail = block_or(any_fail);
  Real const minstep = c.param(1), factor = c.param(2);
  if (any_act) {
    for (int p = int(threadIdx.x); p < c.P; p += blockDim.x) {
      optimization::ArmijoPoint<Real> pt{c.sc(3, p), Real(0), c.status[p]};
      c.sc(6, p) = pt.trial(c.sc(2, p), factor);
    }
  } else {
    for (int p = int(threadIdx.x); p < c.P; p += blockDim.x) {
      c.t[p] = optimization::next_armijo_step(
          c.status[p], c.sc(0, p), c.sc(3, p), c.sc(1, p), c.bl(0, p), minstep);
      if (c.status[p] == optimization::LS_FAILED)
        (c.was_reset[p] ? c.stalled[p] : c.needs_reset[p]) = true;
    }
  }
  if (threadIdx.x == 0) c.meta[3] = (any_act ? 1 : 0) | (any_fail ? 2 : 0);
}

template <typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_trial_post(
    TrialVecs<Real> v, ArmijoCtrl<Real> c, int phase) {
  int const p = int(blockIdx.x), N = v.N;
  int64_t const base = int64_t(p) * N;
  int const any_act = c.meta[3] & 1;
  if (c.meta[4] != phase) {
    // Speculative graph replays can overwrite the accepted gradient while
    // paused.
    if (phase == 0 && !any_act && (c.meta[4] & 6)) {
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads)
        v.flat_grad[base + k] = v.grad_accepted[base + k];
    }
    return;
  }
  if (any_act) {
    bool const save = phase == 0 && c.status[p] == optimization::LS_INCREASE;
    Real const trial = c.sc(6, p);
    bool const zero = trial == Real(0);
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      int64_t const i = base + k;
      if (save) v.grad_accepted[i] = v.flat_grad[i];
      v.x[i] = zero ? v.x_backup[i] : v.x_backup[i] + trial * v.d[i];
    }
    return;
  }
  Real const step = c.sc(3, p);
  bool const restore = phase == 1 && c.sc(2, p) != step;
  bool const zero = step == Real(0);
  bool const want_max = c.params[9] == 0.0;
  Real max_g = Real(0);
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    int64_t const i = base + k;
    if (restore) {
      v.x[i] = zero ? v.x_backup[i] : v.x_backup[i] + step * v.d[i];
      v.flat_grad[i] = zero ? v.prev_flat_grad[i] : v.grad_accepted[i];
    }
    Real const g = v.flat_grad[i];
    v.grad_accepted[i] = g;
    if (want_max) max_g = nan_propagating_max(max_g, Real(fabs(g)));
  }
  if (want_max) {
    max_g = block_reduce_max(max_g);
    if (threadIdx.x == 0) update_convergence_segment(p, max_g, c);
  }
}

template <typename Real, typename MathTag = Math>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_check_all_done(
    ArmijoCtrl<Real> c) {
  if (c.meta[4] & 6) return;
  if (threadIdx.x == 0) {
    ++c.meta[6];  // evaluations, including line-search retries
    if (!(c.meta[3] & 1)) ++c.meta[5];  // completed iterations
  }
  if ((c.meta[3] & 1) != 0) return;
  int any_not_done = 0, any_nr = 0, any_wr = 0, any_inact = 0;
  for (int p = int(threadIdx.x); p < c.P; p += kBlockThreads) {
    bool const inact = c.converged[p] || c.stalled[p];
    any_not_done |= !inact;
    any_inact |= inact;
    any_nr |= c.needs_reset[p];
    any_wr |= c.was_reset[p];
  }
  any_not_done = __syncthreads_or(any_not_done);
  any_inact = __syncthreads_or(any_inact);
  any_nr = __syncthreads_or(any_nr);
  any_wr = __syncthreads_or(any_wr);
  if (threadIdx.x == 0) {
    int32_t bits = c.meta[3];
    if (c.params[9] == 0.0 && !any_not_done) bits |= 4;
    if (any_nr) bits |= 8;
    if (any_wr) bits |= 16;
    if (any_inact) bits |= 32;
    c.meta[3] = bits;
  }
}

}  // namespace lbfgs_cuda_detail
#endif

// Compute compact L-BFGS direction -H_k * grad in FP64 scratch for P segments
// of length N using history depth m <= min(M_cap, 256).
template <Device D, typename Real>
void lbfgs_direction_native(
    const Real* grad,
    const double* Y,
    const double* S,
    const double* SY,
    double* q_buf,
    double* small_buf,  // [4 * P * m]: a, u_phys, Du, vq/p_phys
    Real* d_out,
    int P,
    int M_cap,
    int N,
    int m,
    int history_start) {
  if (m < 0 || P <= 0 || N <= 0) return;
  check(m <= 256 && m <= M_cap, "lbfgs_direction_native: m exceeds capacity");
  check(
      !m || (history_start >= 0 && history_start < m),
      "lbfgs_direction_native: history_start out of range");
  check(
      grad && d_out && (!m || (Y && S && SY && q_buf && small_buf)),
      "lbfgs_direction_native: null buffer pointer");
  int const pm = score::common::checked_dispatch_product(
      P, m, "lbfgs_direction_native P*m");

  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    cudaStream_t s = detail::tu_cuda_stream();
    int const nb = (N - 1) / kBlockThreads + 1;
    if (!m) {
      HistDesc h{nullptr, M_cap, N, 0, 0};
      for (int first = 0; first < P;) {
        int const cnt = std::min(65535, P - first);
        int64_t const off = int64_t(first) * N;
        k_lbfgs_combine_rows<true, Real>
            <<<dim3(nb, cnt), kBlockThreads, 0, s>>>(
                grad + off, q_buf, S, small_buf, d_out + off, h);
        first += cnt;
      }
      return;
    }
    check(P <= 65535, "lbfgs_direction_native: CUDA gridDim.y exceeds 65535");
    HistDesc h{nullptr, M_cap, N, m, history_start};
    launch_direction(
        DirLaunch<Real>{grad, Y, S, SY, q_buf, small_buf, d_out, h, P}, s);
#else
    lbfgs_detail::throw_no_cuda("lbfgs_direction_native");
#endif
    return;
  }

  if (!m) {
    detail::run_host_parallel(P, 2, [&](int pb, int pe) {
      for (int64_t i = int64_t(pb) * N; i < int64_t(pe) * N; ++i)
        d_out[i] = -grad[i];
    });
    return;
  }
  double *a = small_buf, *up = a + pm, *Du = up + pm, *vq = Du + pm;
  int slots[256];
  for (int i = 0; i < m; ++i)
    slots[i] = lbfgs_detail::lbfgs_slot(history_start, i, m);
  detail::run_host_parallel(P, 2, [&](int pb, int pe) {
    double u[256], pr[256];
    auto dot = [&](const double* mat, auto vec, double* dst, auto neg) {
      for (int i = 0; i < m; ++i) {
        const double* row = mat + int64_t(slots[i]) * N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) {
          if constexpr (decltype(neg)::value) {
            acc -= row[k] * double(vec[k]);
          } else {
            acc += row[k] * vec[k];
          }
        }
        dst[i] = acc;
      }
    };
    auto axpy = [&](const double* mat, const double* c, double* dst, auto sub) {
      for (int i = 0; i < m; ++i) {
        double const ci = c[i];
        const double* row = mat + int64_t(i) * N;
        for (int k = 0; k < N; ++k) {
          if constexpr (decltype(sub)::value)
            dst[k] -= ci * row[k];
          else
            dst[k] += ci * row[k];
        }
      }
    };
    for (int p = pb; p < pe; ++p) {
      int64_t const pn = int64_t(p) * N, pm0 = int64_t(p) * m;
      const double *sy_p = SY + int64_t(p) * M_cap * M_cap,
                   *y_p = Y + pn * M_cap, *s_p = S + pn * M_cap;
      const Real* g_p = grad + pn;
      double *q_p = q_buf + pn, *a_p = a + pm0, *up_p = up + pm0,
             *du_p = Du + pm0, *vq_p = vq + pm0;
      dot(s_p, g_p, a_p, std::true_type{});
      for (int i = m - 1; i >= 0; --i) {
        int const si = slots[i];
        double ssum = a_p[i], d = sy_p[si * M_cap + si];
        for (int j = i + 1; j < m; ++j)
          ssum -= sy_p[si * M_cap + slots[j]] * u[j];
        u[i] = up_p[si] = ssum / (d == 0.0 ? 1.0 : d);
        du_p[i] = d * u[i];
      }
      for (int k = 0; k < N; ++k) q_p[k] = -double(g_p[k]);
      axpy(y_p, up_p, q_p, std::true_type{});
      dot(y_p, q_p, vq_p, std::false_type{});
      for (int i = 0; i < m; ++i) {
        int const si = slots[i];
        double ssum = du_p[i] - vq_p[i], d = sy_p[si * M_cap + si];
        for (int j = 0; j < i; ++j) ssum -= sy_p[slots[j] * M_cap + si] * pr[j];
        pr[i] = up_p[si] = ssum / (d == 0.0 ? 1.0 : d);
      }
      axpy(s_p, up_p, q_p, std::false_type{});
      for (int k = 0; k < N; ++k) d_out[pn + k] = Real(q_p[k]);
    }
  });
}

// Write one masked L-BFGS curvature slot into (old_dirs, old_stps, Y, S, x_ref)
// and incrementally update row/column `idx` of the FP64 Gram matrix SY.
template <Device D, typename Real>
void lbfgs_update_history_native(
    Real* dirs,
    Real* stps,
    double* Y,
    double* S,
    double* SY,
    Real* x_ref,
    const Real* y,
    const Real* s,
    const Real* x,
    const bool* keep,
    int P,
    int M_cap,
    int N,
    int idx,
    int m,
    bool has_keep) {
  if (P <= 0 || N <= 0 || m <= 0) return;
  check(
      M_cap > 0 && idx >= 0 && idx < M_cap && m <= M_cap,
      "lbfgs_update_history_native: slot or history depth out of range");
  check(
      dirs && stps && Y && S && SY && x_ref && y && s && x
          && (!has_keep || keep),
      "lbfgs_update_history_native: null buffer pointer");
  int const pm = score::common::checked_dispatch_product(
      P, m, "lbfgs_update_history_native P*m");
  (void)pm;
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    check(
        P <= 65535,
        "lbfgs_update_history_native: CUDA gridDim.y exceeds 65535");
    cudaStream_t st = detail::tu_cuda_stream();
    dim3 const gpn((N - 1) / kBlockThreads + 1, P);
    int const hk = has_keep ? 1 : 0;
    SlotWriteArgs<Real> sw{
        dirs, stps, x_ref, Y, S, y, s, x, keep, nullptr, P, M_cap, N, idx, hk};
    k_lbfgs_write_slot<Real><<<gpn, kBlockThreads, 0, st>>>(sw);
    // Without the fused gradient dot, this kernel only reads FP64 history.
    k_lbfgs_update_sy<double, false><<<pm, kBlockThreads, 0, st>>>(
        Y, S, SY, nullptr, nullptr, {nullptr, M_cap, N, m, idx});
#else
    lbfgs_detail::throw_no_cuda("lbfgs_update_history_native");
#endif
    return;
  }
  detail::run_host_parallel(P, 2, [&](int pb, int pe) {
    for (int p = pb; p < pe; ++p) {
      bool const kp = !has_keep || keep[p];
      int64_t const fb = int64_t(p) * N, sb = (int64_t(p) * M_cap + idx) * N;
      for (int k = 0; k < N; ++k) {
        Real const yv = kp ? y[fb + k] : Real(0), sv = kp ? s[fb + k] : Real(0);
        dirs[fb + k] = yv;
        stps[fb + k] = sv;
        Y[sb + k] = double(yv);
        S[sb + k] = double(sv);
        if (kp) x_ref[fb + k] = x[fb + k];
      }
      double* sy_p = SY + int64_t(p) * M_cap * M_cap;
      for (int j = 0; j < m; ++j) {
        int64_t const jb = (int64_t(p) * M_cap + j) * N;
        double r = 0.0, c = 0.0;
        for (int k = 0; k < N; ++k) {
          r += S[sb + k] * Y[jb + k];
          c += S[jb + k] * Y[sb + k];
        }
        sy_p[idx * M_cap + j] = r;
        sy_p[j * M_cap + idx] = c;
      }
    }
  });
}

// Device-resident CUDA L-BFGS iteration preparation: curvature update,
// two-loop direction, failure restart, convergence freeze, directional
// derivative safeguards, and first Armijo trial update in one zero-sync launch.
template <Device D, typename Real>
void lbfgs_step_prep_cuda_native(
    Real* x,
    Real* x_bak,
    Real* x_ref,
    const Real* g,
    Real* pg,
    Real* d,
    Real* dirs,
    Real* stps,
    double* Y,
    double* S,
    double* SY,
    double* q_buf,
    double* small_buf,
    Real* t,
    Real* ls_sc,
    bool* conv,
    bool* stall,
    bool* nr,
    bool* wr,
    bool* ls_b,
    int32_t* meta,
    const double* params,
    int P,
    int M_cap,
    int N,
    int n_iter,
    int m_bound) {
  if constexpr (D != Device::CUDA)
    throw std::runtime_error("lbfgs_step_prep_cuda_native is CUDA-only");
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    using namespace lbfgs_cuda_detail;
    if (P <= 0 || N <= 0) return;
    check(P <= 65535, "lbfgs_step_prep_cuda_native: P exceeds 65535");
    check(
        M_cap > 0 && M_cap <= kMaxHistory,
        "lbfgs_step_prep_cuda_native: M_cap out of range");
    cudaStream_t st = detail::tu_cuda_stream();
    StepPrepArgs<Real> prep{
        x,     x_bak, x_ref, pg,   d,  dirs,      stps, t,
        ls_sc, g,     Y,     S,    SY, small_buf, conv, stall,
        nr,    wr,    ls_b,  meta, P,  M_cap,     N,    n_iter == 1 ? 1 : 0};

    bool const cta =
        n_iter != 1 && fits_direction_cta(N, std::min(m_bound, M_cap));
    if (n_iter == 1) {
      int64_t const elems = int64_t(M_cap) * P * N;
      cudaMemsetAsync(dirs, 0, sizeof(Real) * elems, st);
      cudaMemsetAsync(stps, 0, sizeof(Real) * elems, st);
      cudaMemsetAsync(Y, 0, sizeof(double) * elems, st);
      cudaMemsetAsync(S, 0, sizeof(double) * elems, st);
      k_lbfgs_reset_history<Real>
          <<<dim3(M_cap, P), 32, 0, st>>>(SY, t, meta, params, M_cap);
    } else {
      int const mb = std::clamp(m_bound, 1, M_cap);
      int const pm = score::common::checked_dispatch_product(
          P, mb, "lbfgs_step_prep_cuda_native P*m_bound");
      dim3 const gpn((N - 1) / kBlockThreads + 1, P);
      k_lbfgs_curvature_check<Real><<<P, kBlockThreads, 0, st>>>(prep);
      if (P > 1)
        k_lbfgs_advance_meta<>
            <<<1, kBlockThreads, 0, st>>>(ls_b + P, meta, P, M_cap);
      k_lbfgs_write_slot<Real>
          <<<gpn, kBlockThreads, 0, st>>>(prep.slot_write());
      HistDesc h{meta, M_cap, N, mb, 0};
      k_lbfgs_update_sy<Real, true>
          <<<pm, kBlockThreads, 0, st>>>(Y, S, SY, g, small_buf, h);
      if (!cta)
        launch_direction(
            DirLaunch<Real>{g, Y, S, SY, q_buf, small_buf, d, h, P}, st);
    }
    if (cta)
      k_lbfgs_post_dir_and_first_trial<true, Real>
          <<<P, kBlockThreads, 0, st>>>(prep);
    else
      k_lbfgs_post_dir_and_first_trial<false, Real>
          <<<P, kBlockThreads, 0, st>>>(prep);
  }
#else
  lbfgs_detail::throw_no_cuda("lbfgs_step_prep_cuda_native");
#endif
}

template <Device D, typename Real>
void launch_lbfgs_armijo_phase(
    int phase,
    Real* x,
    const Real* x_bak,
    const Real* d,
    Real* g,
    const Real* pg,
    Real* g_acc,
    const Real* phi_eval,
    Real* ls_sc,
    int64_t* status,
    bool* ls_b,
    Real* t,
    bool* conv,
    bool* stall,
    bool* nr,
    const bool* wr,
    int64_t* small_s,
    int32_t* meta,
    const double* params,
    int P,
    int N) {
  if constexpr (D != Device::CUDA)
    throw std::runtime_error("lbfgs_armijo_phase is CUDA-only");
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    using namespace lbfgs_cuda_detail;
    if (P <= 0 || N <= 0) return;
    cudaStream_t st = detail::tu_cuda_stream();
    ArmijoCtrl<Real> ctrl{
        ls_sc, t, status, small_s, ls_b, conv, stall, nr, wr, meta, params, P};
    TrialVecs<Real> vecs{x, g, g_acc, x_bak, d, pg, N};
    k_lbfgs_armijo_transition<Real>
        <<<1, P <= 32 ? 32 : kBlockThreads, 0, st>>>(phi_eval, ctrl, phase);
    k_lbfgs_trial_post<Real><<<P, kBlockThreads, 0, st>>>(vecs, ctrl, phase);
    if (phase == 1)
      k_lbfgs_check_all_done<Real><<<1, kBlockThreads, 0, st>>>(ctrl);
  }
#else
  lbfgs_detail::throw_no_cuda("lbfgs_armijo_phase");
#endif
}

template <Device D, typename Real, typename... Buffers>
void lbfgs_armijo_classify_cuda_native(
    Real* x,
    const Real* backup,
    const Real* d,
    Real* grad,
    Buffers... buffers) {
  launch_lbfgs_armijo_phase<D, Real>(
      0, x, backup, d, grad, nullptr, buffers...);
}

template <Device D, typename Real, typename... Buffers>
void lbfgs_armijo_update_cuda_native(Real* x, Buffers... buffers) {
  launch_lbfgs_armijo_phase<D, Real>(1, x, buffers...);
}

}  // namespace tmol::kernels
