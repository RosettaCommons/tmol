// Fused CPU and CUDA compact L-BFGS direction and incremental history updates.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/optimization/armijo.hh>

namespace tmol::kernels {

#ifdef __CUDACC__
namespace lbfgs_cuda_detail {

constexpr int kBlockThreads = 256;
constexpr int kMaxHistory = 256;

__device__ __forceinline__ double block_reduce_sum(double val) {
  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(mask, val, off);
  }
  __shared__ double sh[kBlockThreads / 32];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) sh[wid] = val;
  __syncthreads();
  if (wid == 0) {
    val = (lane < kBlockThreads / 32) ? sh[lane] : 0.0;
    for (int off = (kBlockThreads / 32) >> 1; off > 0; off >>= 1) {
      val += __shfl_down_sync(mask, val, off);
    }
    if (lane == 0) sh[0] = val;
  }
  __syncthreads();
  return sh[0];
}

template <typename Real>
__device__ __forceinline__ Real nan_propagating_max(Real a, Real b) {
  return (isnan(b) || b > a) ? b : a;
}

template <typename Real>
__device__ __forceinline__ Real block_reduce_max(Real val) {
  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    Real other = __shfl_down_sync(mask, val, off);
    val = nan_propagating_max(val, other);
  }
  __shared__ Real sh[kBlockThreads / 32];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) sh[wid] = val;
  __syncthreads();
  if (wid == 0) {
    val = (lane < kBlockThreads / 32) ? sh[lane] : Real(0);
    for (int off = (kBlockThreads / 32) >> 1; off > 0; off >>= 1) {
      Real other = __shfl_down_sync(mask, val, off);
      val = nan_propagating_max(val, other);
    }
    if (lane == 0) sh[0] = val;
  }
  __syncthreads();
  return sh[0];
}

__device__ __forceinline__ void advance_hist_meta(
    int32_t* hist_meta, int M_cap, bool any_keep) {
  if (any_keep) {
    int const h_count = hist_meta[0];
    int const h_start = hist_meta[1];
    int write_idx;
    if (h_count < M_cap) {
      write_idx = h_count;
      hist_meta[0] = h_count + 1;
    } else {
      write_idx = h_start;
      hist_meta[1] = (h_start + 1) % M_cap;
    }
    hist_meta[2] = write_idx;
  } else {
    hist_meta[2] = -1;
  }
}

// A captured iteration reads its ring on device; an isolated direction call
// passes the logical depth and start directly. A zero depth requests -grad.
struct HistoryLayout {
  int depth, start, stride;
  __device__ HistoryLayout(const int32_t* meta, int cap, int m, int hs)
      : depth(meta ? meta[0] : m),
        start(meta ? meta[1] : hs),
        stride(meta ? cap : m) {}
};

template <typename Real, bool NegGrad, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_dot_rows(
    const double* __restrict__ mat,
    const Real* __restrict__ vec,
    double* __restrict__ out,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int host_m,
    int host_history_start) {
  if (hist_meta && (hist_meta[3] & 7)) return;
  auto [m, history_start, out_stride] =
      HistoryLayout(hist_meta, M_cap, host_m, host_history_start);
  int const blk = int(blockIdx.x);
  int const p = blk / host_m;
  int const i = blk % host_m;
  if (i >= m) return;
  int const slot = (history_start + i) % m;
  const double* row = mat + (int64_t(p) * M_cap + slot) * N;
  const Real* v = vec + int64_t(p) * N;

  double acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    double vk = double(v[k]);
    if constexpr (NegGrad) vk = -vk;
    acc += row[k] * vk;
  }
  double const res = block_reduce_sum(acc);
  if (threadIdx.x == 0) out[int64_t(p) * out_stride + i] = res;
}

// Rotated history slot (history_start + i) % m for 0 <= i, history_start < m.
__device__ __forceinline__ int lbfgs_slot(int history_start, int i, int m) {
  int const s = history_start + i;
  return s >= m ? s - m : s;
}

// One-warp backward substitution U u = a with U[i, j] = SY[s_i, s_j] (j > i).
// Left-looking keeps the row-s_i reads of SY coalesced. The xor butterfly gives
// every lane lane 0's shfl_down sum bitwise (pairwise IEEE adds commute), and
// diag / rhs are staged in smem, so the serial chain has no global loads and
// the result is bitwise identical to the lane-0 reduction formulation.
__device__ __forceinline__ void lbfgs_solve_upper_warp(
    const double* __restrict__ sy_p,
    const double* __restrict__ a_p,
    double* __restrict__ up_p,
    double* __restrict__ du_p,
    int M_cap,
    int m,
    int history_start) {
  __shared__ double u[kMaxHistory];
  __shared__ double diag[kMaxHistory];
  __shared__ double rhs[kMaxHistory];
  int const lane = int(threadIdx.x);
  for (int i = lane; i < m; i += 32) {
    int const si = lbfgs_slot(history_start, i, m);
    diag[i] = sy_p[si * M_cap + si];
    rhs[i] = a_p[i];
  }
  __syncwarp();
  for (int i = m - 1; i >= 0; --i) {
    int const si = lbfgs_slot(history_start, i, m);
    const double* row = sy_p + si * M_cap;
    double partial = 0.0;
    for (int j = i + 1 + lane; j < m; j += 32) {
      partial += row[lbfgs_slot(history_start, j, m)] * u[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, off);
    }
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
// (j < i). Right-looking: after p_i is known, lane (j & 31) owns rhs[j] and
// subtracts SY[s_i, s_j] * p_i for j > i, so each step reads row s_i of SY
// coalesced and needs a single broadcast shuffle instead of a reduction tree.
// Summation order differs from left-looking at the rounding level only.
__device__ __forceinline__ void lbfgs_solve_lower_warp(
    const double* __restrict__ sy_p,
    const double* __restrict__ du_p,
    const double* __restrict__ vq_p,
    double* __restrict__ pp_p,
    int M_cap,
    int m,
    int history_start) {
  if (m <= 32) {
    int const lane = threadIdx.x;
    int const slot = lbfgs_slot(history_start, lane, m);
    double const diag = lane < m ? sy_p[slot * M_cap + slot] : 0.;
    double rhs = lane < m ? du_p[lane] - vq_p[lane] : 0.;
    for (int i = 0; i < m; ++i) {
      double pi = lane == i ? rhs / (diag == 0. ? 1. : diag) : 0.;
      pi = __shfl_sync(0xffffffffu, pi, i);
      if (lane == i) pp_p[slot] = pi;
      if (lane > i && lane < m)
        rhs -= sy_p[lbfgs_slot(history_start, i, m) * M_cap + slot] * pi;
    }
    return;
  }
  __shared__ double diag[kMaxHistory];
  __shared__ double rhs[kMaxHistory];
  int const lane = int(threadIdx.x);
  for (int i = lane; i < m; i += 32) {
    int const si = lbfgs_slot(history_start, i, m);
    diag[i] = sy_p[si * M_cap + si];
    rhs[i] = du_p[i] - vq_p[i];
  }
  __syncwarp();
  for (int i = 0; i < m; ++i) {
    int const owner = i & 31;
    double ri = (lane == owner) ? rhs[i] : 0.0;
    ri = __shfl_sync(0xffffffffu, ri, owner);
    double const d = diag[i];
    double const pi = ri / ((d == 0.0) ? 1.0 : d);
    int const si = lbfgs_slot(history_start, i, m);
    if (lane == 0) pp_p[si] = pi;
    const double* row = sy_p + si * M_cap;
    int const j0 = (lane > i) ? lane : lane + ((i - lane) / 32 + 1) * 32;
    for (int j = j0; j < m; j += 32) {
      rhs[j] -= row[lbfgs_slot(history_start, j, m)] * pi;
    }
  }
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(32) void k_lbfgs_solve_upper(
    const double* __restrict__ SY,
    const double* __restrict__ a,
    double* __restrict__ u_phys,
    double* __restrict__ Du,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int host_m,
    int host_history_start) {
  int const p = int(blockIdx.x);
  if (hist_meta && (hist_meta[3] & 7)) return;
  auto [m, hs, stride] =
      HistoryLayout(hist_meta, M_cap, host_m, host_history_start);
  if (!m) return;
  lbfgs_solve_upper_warp(
      SY + int64_t(p) * M_cap * M_cap,
      a + int64_t(p) * stride,
      u_phys + int64_t(p) * stride,
      Du + int64_t(p) * stride,
      M_cap,
      m,
      hs);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_q_update(
    const Real* __restrict__ grad,
    const double* __restrict__ Y,
    const double* __restrict__ u_phys,
    double* __restrict__ q_buf,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int host_m) {
  if (hist_meta && (hist_meta[3] & 7)) return;
  auto [m, hs, stride] = HistoryLayout(hist_meta, M_cap, host_m, 0);
  if (!m) return;
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  __shared__ double sh_u[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_u[i] = u_phys[int64_t(p) * stride + i];
  }
  __syncthreads();
  if (k >= N) return;
  const double* y_p = Y + int64_t(p) * M_cap * N + k;
  double qk = -double(grad[int64_t(p) * N + k]);
  for (int i = 0; i < m; ++i) {
    qk -= sh_u[i] * y_p[int64_t(i) * N];
  }
  q_buf[int64_t(p) * N + k] = qk;
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(32) void k_lbfgs_solve_lower(
    const double* __restrict__ SY,
    const double* __restrict__ Du,
    const double* __restrict__ vq,
    double* __restrict__ p_phys,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int host_m,
    int host_history_start) {
  int const p = int(blockIdx.x);
  if (hist_meta && (hist_meta[3] & 7)) return;
  auto [m, hs, stride] =
      HistoryLayout(hist_meta, M_cap, host_m, host_history_start);
  if (!m) return;
  lbfgs_solve_lower_warp(
      SY + int64_t(p) * M_cap * M_cap,
      Du + int64_t(p) * stride,
      vq + int64_t(p) * stride,
      p_phys + int64_t(p) * stride,
      M_cap,
      m,
      hs);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_assemble_d(
    const Real* __restrict__ grad,
    const double* __restrict__ q_buf,
    const double* __restrict__ S,
    const double* __restrict__ p_phys,
    Real* __restrict__ d_out,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int host_m) {
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (hist_meta && (hist_meta[3] & 7)) return;
  auto [m, hs, stride] = HistoryLayout(hist_meta, M_cap, host_m, 0);
  if (!m) {
    if (k < N) d_out[int64_t(p) * N + k] = -grad[int64_t(p) * N + k];
    return;
  }
  __shared__ double sh_p[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_p[i] = p_phys[int64_t(p) * stride + i];
  }
  __syncthreads();
  if (k >= N) return;
  const double* s_p = S + int64_t(p) * M_cap * N + k;
  double dk = q_buf[int64_t(p) * N + k];
  for (int i = 0; i < m; ++i) {
    dk += sh_p[i] * s_p[int64_t(i) * N];
  }
  d_out[int64_t(p) * N + k] = Real(dk);
}

// One CTA owns a pose. Its lanes keep q in registers across both products.
// Keep the same FP64 reduction tree and triangular solves as the grid path.
constexpr int kDirectionItems = 4;
// With deeper histories, parallel dot-product CTAs beat serial row sweeps.
constexpr int kDirectionRows = 8;

template <typename Real>
__device__ __forceinline__ void direction_cta(
    const Real* grad,
    const double* Y,
    const double* S,
    const double* SY,
    const double* precomputed_a,
    Real* direction,
    const int32_t* meta,
    int cap,
    int N,
    int bound,
    int start) {
  if (meta && (meta[3] & 7)) return;
  auto [m, hs, stride] = HistoryLayout(meta, cap, bound, start);
  int const tid = threadIdx.x;
  int64_t const pose = blockIdx.x;
  grad += pose * N;
  direction += pose * N;
  if (!m) {
    for (int k = tid; k < N; k += kBlockThreads) direction[k] = -grad[k];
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
  if (meta) {
    if (tid < m) a[tid] = precomputed_a[pose * stride + tid];
  } else {
    for (int i = 0; i < m; ++i) {
      const double* row = S + int64_t(lbfgs_slot(hs, i, m)) * N;
      double sum = 0.;
      for (int k = tid; k < N; k += kBlockThreads)
        sum += row[k] * -double(grad[k]);
      double dot = block_reduce_sum(sum);
      if (!tid) a[i] = dot;
    }
  }
  __syncthreads();
  if (tid < 32) lbfgs_solve_upper_warp(gram, a, u, du, m, m, hs);
  __syncthreads();
  double q[kDirectionItems];
#pragma unroll
  for (int j = 0; j < kDirectionItems; ++j) {
    int k = tid + j * kBlockThreads;
    if (k < N) {
      double v = -double(grad[k]);
      for (int i = 0; i < m; ++i) v -= u[i] * Y[int64_t(i) * N + k];
      q[j] = v;
    }
  }
  for (int i = 0; i < m; ++i) {
    const double* row = Y + int64_t(lbfgs_slot(hs, i, m)) * N;
    double sum = 0.;
#pragma unroll
    for (int j = 0; j < kDirectionItems; ++j) {
      int k = tid + j * kBlockThreads;
      if (k < N) sum += row[k] * q[j];
    }
    double dot = block_reduce_sum(sum);
    if (!tid) vq[i] = dot;
  }
  __syncthreads();
  if (tid < 32) lbfgs_solve_lower_warp(gram, du, vq, coeff, m, m, hs);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kDirectionItems; ++j) {
    int k = tid + j * kBlockThreads;
    if (k < N) {
      double v = q[j];
      for (int i = 0; i < m; ++i) v += coeff[i] * S[int64_t(i) * N + k];
      direction[k] = Real(v);
    }
  }
}

template <typename Real, typename MathTag, typename... Args>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_direction_cta(
    const Real* grad, Args... args) {
  direction_cta(grad, args...);
}

template <typename Real>
void launch_direction(
    const Real* grad,
    const double* Y,
    const double* S,
    const double* SY,
    double* q_buf,
    double* small_buf,
    Real* d_out,
    const int32_t* hist_meta,
    int P,
    int M_cap,
    int N,
    int m,
    int history_start,
    int pm,
    dim3 grid_pn,
    cudaStream_t s) {
  if (N <= kDirectionItems * kBlockThreads && m <= kDirectionRows) {
    k_lbfgs_direction_cta<Real, detail::TuMathTag><<<P, kBlockThreads, 0, s>>>(
        grad,
        Y,
        S,
        SY,
        small_buf,
        d_out,
        hist_meta,
        M_cap,
        N,
        m,
        history_start);
    return;
  }
  int64_t stride = hist_meta ? int64_t(P) * M_cap : pm;
  double *a = small_buf, *u_phys = a + stride, *Du = u_phys + stride,
         *vq = Du + stride;
  if (!hist_meta)
    k_lbfgs_dot_rows<Real, true, detail::TuMathTag>
        <<<pm, kBlockThreads, 0, s>>>(
            S, grad, a, hist_meta, P, M_cap, N, m, history_start);
  k_lbfgs_solve_upper<detail::TuMathTag><<<P, 32, 0, s>>>(
      SY, a, u_phys, Du, hist_meta, P, M_cap, m, history_start);
  k_lbfgs_q_update<Real, detail::TuMathTag><<<grid_pn, kBlockThreads, 0, s>>>(
      grad, Y, u_phys, q_buf, hist_meta, P, M_cap, N, m);
  k_lbfgs_dot_rows<double, false, detail::TuMathTag>
      <<<pm, kBlockThreads, 0, s>>>(
          Y, q_buf, vq, hist_meta, P, M_cap, N, m, history_start);
  // Reuse u_phys buffer for p_phys once q_update has finished.
  k_lbfgs_solve_lower<detail::TuMathTag><<<P, 32, 0, s>>>(
      SY, Du, vq, u_phys, hist_meta, P, M_cap, m, history_start);
  k_lbfgs_assemble_d<Real, detail::TuMathTag><<<grid_pn, kBlockThreads, 0, s>>>(
      grad, q_buf, S, u_phys, d_out, hist_meta, P, M_cap, N, m);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_write_slot(
    Real* __restrict__ old_dirs,
    Real* __restrict__ old_stps,
    double* __restrict__ Y,
    double* __restrict__ S,
    Real* __restrict__ x_ref,
    const Real* __restrict__ y_or_grad,
    const Real* __restrict__ s_or_prev_grad,
    const Real* __restrict__ x,
    const bool* __restrict__ keep,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int host_idx,
    int has_keep) {
  int idx;
  if (hist_meta) {
    if (hist_meta[3] & 7) return;
    idx = hist_meta[2];
    if (idx < 0) return;
  } else {
    idx = host_idx;
  }
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (k >= N) return;
  int64_t const flat = int64_t(p) * N + k;
  bool kp;
  Real yv, sv;
  int64_t mat_off;
  if (hist_meta) {
    kp = keep[p];
    yv = kp ? (y_or_grad[flat] - s_or_prev_grad[flat]) : Real(0);
    sv = kp ? (x[flat] - x_ref[flat]) : Real(0);
    mat_off = (int64_t(idx) * P + p) * N + k;
  } else {
    kp = (!has_keep) || keep[p];
    yv = kp ? y_or_grad[flat] : Real(0);
    sv = kp ? s_or_prev_grad[flat] : Real(0);
    mat_off = flat;
  }
  old_dirs[mat_off] = yv;
  old_stps[mat_off] = sv;
  int64_t const slot_off = (int64_t(p) * M_cap + idx) * N + k;
  Y[slot_off] = double(yv);
  S[slot_off] = double(sv);
  if (kp) x_ref[flat] = x[flat];
}

// Updates row/column `idx` of the Gram matrix SY. When FuseDotS is true, reads
// metadata from hist_meta and fuses a = -S . grad into the same S[p, j] pass.
template <typename Real, bool FuseDotS, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_update_sy(
    const double* __restrict__ Y,
    const double* __restrict__ S,
    double* __restrict__ SY,
    const Real* __restrict__ grad,
    double* __restrict__ a,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int host_idx,
    int host_m) {
  int idx, m, history_start = 0;
  bool has_idx = true;
  if constexpr (FuseDotS) {
    if (hist_meta[3] & 7) return;
    idx = hist_meta[2];
    m = hist_meta[0];
    if (m <= 0) return;
    has_idx = idx >= 0;
    history_start = hist_meta[1];
  } else {
    idx = host_idx;
    m = host_m;
  }
  int const blk = int(blockIdx.x);
  int const p = blk / host_m;
  int const j = blk % host_m;
  if constexpr (FuseDotS) {
    if (j >= m) return;
  }
  const double* s_j = S + (int64_t(p) * M_cap + j) * N;
  const double* y_j = Y + (int64_t(p) * M_cap + j) * N;
  const double* s_idx = S + (int64_t(p) * M_cap + (has_idx ? idx : 0)) * N;
  const double* y_idx = Y + (int64_t(p) * M_cap + (has_idx ? idx : 0)) * N;

  double row_acc = 0.0;
  double col_acc = 0.0;
  double a_acc = 0.0;
  if constexpr (FuseDotS) {
    const Real* g = grad + int64_t(p) * N;
    if (has_idx) {
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        double const sjk = s_j[k];
        row_acc += s_idx[k] * y_j[k];
        col_acc += sjk * y_idx[k];
        a_acc += sjk * (-double(g[k]));
      }
    } else {
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        a_acc += s_j[k] * (-double(g[k]));
      }
    }
  } else {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      row_acc += s_idx[k] * y_j[k];
      col_acc += s_j[k] * y_idx[k];
    }
  }

  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    row_acc += __shfl_down_sync(mask, row_acc, off);
    col_acc += __shfl_down_sync(mask, col_acc, off);
    if constexpr (FuseDotS) a_acc += __shfl_down_sync(mask, a_acc, off);
  }
  __shared__ double sh_row[kBlockThreads / 32];
  __shared__ double sh_col[kBlockThreads / 32];
  __shared__ double sh_a[FuseDotS ? (kBlockThreads / 32) : 1];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) {
    sh_row[wid] = row_acc;
    sh_col[wid] = col_acc;
    if constexpr (FuseDotS) sh_a[wid] = a_acc;
  }
  __syncthreads();
  if (wid == 0) {
    row_acc = (lane < kBlockThreads / 32) ? sh_row[lane] : 0.0;
    col_acc = (lane < kBlockThreads / 32) ? sh_col[lane] : 0.0;
    if constexpr (FuseDotS) {
      a_acc = (lane < kBlockThreads / 32) ? sh_a[lane] : 0.0;
    }
    for (int off = (kBlockThreads / 32) >> 1; off > 0; off >>= 1) {
      row_acc += __shfl_down_sync(mask, row_acc, off);
      col_acc += __shfl_down_sync(mask, col_acc, off);
      if constexpr (FuseDotS) a_acc += __shfl_down_sync(mask, a_acc, off);
    }
    if (lane == 0) {
      if (has_idx) {
        double* sy_p = SY + int64_t(p) * M_cap * M_cap;
        sy_p[idx * M_cap + j] = row_acc;
        sy_p[j * M_cap + idx] = col_acc;
      }
      if constexpr (FuseDotS) {
        int const i =
            (j >= history_start) ? j - history_start : j - history_start + m;
        a[int64_t(p) * M_cap + i] = a_acc;
      }
    }
  }
}

// Reset the ring and trial steps while clearing the per-pose Gram matrix.
// Each CTA owns one SY row so even a full history exposes parallel stores.
template <typename Real, typename MathTag = detail::TuMathTag>
__global__ void k_lbfgs_reset_history(
    double* SY, Real* t, int32_t* hist_meta, const double* params, int cap) {
  int const p = blockIdx.y, row = blockIdx.x;
  for (int c = threadIdx.x; c < cap; c += blockDim.x)
    SY[(int64_t(p) * cap + row) * cap + c] = 0.;
  if (row == 0 && threadIdx.x == 0) {
    t[p] = Real(params[0]);
    if (p == 0) {
      hist_meta[0] = hist_meta[1] = hist_meta[3] = 0;
      hist_meta[2] = -1;
    }
  }
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_curvature_check(
    const Real* __restrict__ x,
    const Real* __restrict__ x_ref,
    const Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    bool* __restrict__ keep,
    int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N) {
  if (hist_meta[3] & 7) return;
  int const p = int(blockIdx.x);
  int64_t const base = int64_t(p) * N;
  double acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    double const yv =
        double(flat_grad[base + k]) - double(prev_flat_grad[base + k]);
    double const sv = double(x[base + k]) - double(x_ref[base + k]);
    acc += yv * sv;
  }
  double const ys = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    bool const kp = (ys > 1e-6);
    keep[p] = kp;
    if (P == 1) {
      advance_hist_meta(hist_meta, M_cap, kp);
    }
  }
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_advance_meta(
    const bool* __restrict__ keep,
    int32_t* __restrict__ hist_meta,
    int P,
    int M_cap) {
  if (hist_meta[3] & 7) return;
  int any_k = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    if (keep[p]) any_k = 1;
  }
  any_k = __syncthreads_or(any_k);
  if (threadIdx.x == 0) {
    advance_hist_meta(hist_meta, M_cap, any_k != 0);
  }
}

// Fuses: restart failed segments, freeze converged/stalled, save prev_flat_grad
// & x_backup & phi0, directional derivative with checks 1 & 2, search prep,
// armijo_start, and first trial update x = x_backup + alpha * d.
template <bool Compact, typename Real, typename MathTag = detail::TuMathTag>
__global__
__launch_bounds__(kBlockThreads) void k_lbfgs_post_dir_and_first_trial(
    Real* __restrict__ x,
    Real* __restrict__ x_backup,
    Real* __restrict__ x_ref,
    const Real* __restrict__ flat_grad,
    Real* __restrict__ prev_flat_grad,
    Real* __restrict__ d,
    Real* __restrict__ old_dirs_mat,
    Real* __restrict__ old_stps_mat,
    double* __restrict__ Y,
    double* __restrict__ S,
    double* __restrict__ SY,
    Real* __restrict__ t,
    Real* __restrict__ ls_scalars,  // [8, P]: gtd, start_t, alpha, accepted,
                                    // phi_acc, phi, trial, phi0
    bool* __restrict__ converged,
    bool* __restrict__ stalled,
    bool* __restrict__ needs_reset,
    bool* __restrict__ was_reset,
    bool* __restrict__ searching,
    int P,
    int M_cap,
    int N,
    int32_t* hist_meta,
    int is_iter1,
    const double* a) {
  // Snapshot the incoming phase before classify/update overwrite flags.
  // Bits 0..2 mean retry, pause for a diagnostic, and done respectively.
  if (blockIdx.x == 0 && threadIdx.x == 0) hist_meta[4] = hist_meta[3] & 7;
  if (hist_meta[3] & 7) return;
  int const p = int(blockIdx.x);
  if (p >= P) return;
  int64_t const base = int64_t(p) * N;

  bool const nr = needs_reset[p];
  bool const inactive = converged[p] || stalled[p];

  if constexpr (Compact) {
    if (!nr && !inactive) {
      direction_cta(flat_grad, Y, S, SY, a, d, hist_meta, M_cap, N, M_cap, 0);
      __syncthreads();
    }
  }

  // Restart failed segments: zero this segment's history slots & SY.
  if (nr) {
    for (int slot = 0; slot < M_cap; ++slot) {
      int64_t const mat_base = (int64_t(slot) * P + p) * N;
      int64_t const ys_base = (int64_t(p) * M_cap + slot) * N;
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        old_dirs_mat[mat_base + k] = Real(0);
        old_stps_mat[mat_base + k] = Real(0);
        Y[ys_base + k] = 0.0;
        S[ys_base + k] = 0.0;
      }
    }
    int64_t const sy_base = int64_t(p) * M_cap * M_cap;
    int const sy_sz = M_cap * M_cap;
    for (int q = int(threadIdx.x); q < sy_sz; q += kBlockThreads) {
      SY[sy_base + q] = 0.0;
    }
  }

  // Compute initial g . d while applying iter1/restart/freeze & saving backups.
  double acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    Real const gk = flat_grad[base + k];
    Real const xk = x[base + k];
    prev_flat_grad[base + k] = gk;
    x_backup[base + k] = xk;
    if (nr) x_ref[base + k] = xk;
    Real dk = (is_iter1 || nr) ? -gk : d[base + k];
    if (inactive) dk = Real(0);
    d[base + k] = dk;
    acc += double(gk) * double(dk);
  }
  Real gtd = Real(block_reduce_sum(acc));

  // Directional derivative check 1: flip signs of positive components.
  if (!inactive && gtd > Real(-1e-5)) {
    // Consume the previous shared result in every warp before reusing the
    // reduction scratch for a corrected direction.
    __syncthreads();
    double acc1 = 0.0;
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      Real const gk = flat_grad[base + k];
      Real const dk = d[base + k];
      Real const prod = gk * dk;
      Real const sgn =
          prod > Real(0) ? Real(1) : (prod < Real(0) ? Real(-1) : Real(0));
      Real const nd = dk * (-sgn);
      d[base + k] = nd;
      acc1 += double(gk) * double(nd);
    }
    gtd = Real(block_reduce_sum(acc1));

    // Directional derivative check 2: fall back to steepest descent.
    if (gtd > Real(-1e-5)) {
      __syncthreads();
      double acc2 = 0.0;
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        Real const gk = flat_grad[base + k];
        Real const nd = -gk;
        d[base + k] = nd;
        acc2 += double(gk) * double(nd);
      }
      gtd = Real(block_reduce_sum(acc2));
    }
  }

  bool const srch = (!inactive) && (gtd < Real(0));
  Real const st_raw = t[p] / Real(0.5);
  Real const st = st_raw > Real(1) ? Real(1) : st_raw;
  Real const alpha0 = srch ? st : Real(0);

  if (threadIdx.x == 0) {
    was_reset[p] = nr;
    needs_reset[p] = false;
    searching[p] = srch;
    ls_scalars[0 * P + p] = gtd;
    ls_scalars[1 * P + p] = st;
    ls_scalars[2 * P + p] = alpha0;
    // phi0 = previous accepted energy (row 4 -> row 7)
    ls_scalars[7 * P + p] = ls_scalars[4 * P + p];
  }

  // First trial point x = x_backup + alpha0 * d.
  if (alpha0 == Real(0)) {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      x[base + k] = x_backup[base + k];
    }
  } else {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      x[base + k] = x_backup[base + k] + alpha0 * d[base + k];
    }
  }
}

template <typename Real>
__device__ __forceinline__ void update_convergence_segment(
    int p,
    int P,
    Real max_abs_grad,
    const Real* ls_scalars,
    const double* params,
    const bool* needs_reset,
    const bool* stalled,
    int64_t* small_steps,
    bool* converged) {
  if (params[9] != 0.0) return;  // fixed_iterations
  double const gradtol_d = params[5];
  double const atol_d = params[6];
  double const rtol_d = params[7];
  int64_t const patience = int64_t(params[8]);
  bool const has_gradtol = !isnan(gradtol_d);
  bool const has_atol = !isnan(atol_d);
  bool const has_rtol = !isnan(rtol_d);

  Real const loss_p = ls_scalars[4 * P + p];  // phi_accepted
  bool const finite_state = isfinite(loss_p) && isfinite(max_abs_grad);

  bool newly_converged = false;
  bool const small_grad =
      has_gradtol ? (max_abs_grad <= Real(gradtol_d)) : false;
  if (has_gradtol) {
    if (!has_atol && !has_rtol) {
      newly_converged = newly_converged || small_grad;
    } else {
      newly_converged = newly_converged || (needs_reset[p] && small_grad);
    }
  }

  Real const prev_p = ls_scalars[7 * P + p];  // phi0
  Real const dE = fabs(loss_p - prev_p);
  bool small = false;
  if (has_atol) small = small || (dE <= Real(atol_d));
  if (has_rtol) {
    Real const abs_loss = fabs(loss_p);
    Real const abs_prev = fabs(prev_p);
    bool const large = (abs_loss >= Real(1)) || (abs_prev >= Real(1));
    Real const half_dE = fabs(Real(0.5) * loss_p - Real(0.5) * prev_p);
    Real const half_sum = Real(0.5) * abs_loss + Real(0.5) * abs_prev;
    Real const rdiff =
        large ? (Real(2) * (half_dE / (half_sum + Real(0.5e-10))))
              : ((Real(2) * dE) / (abs_loss + abs_prev + Real(1e-10)));
    small = small || (rdiff <= Real(rtol_d));
  }
  int64_t const prev_small = small_steps[p];
  int64_t const counted = small ? (prev_small + 1) : int64_t(0);
  int64_t const next_small = needs_reset[p] ? prev_small : counted;
  small_steps[p] = next_small;

  bool energy_converged = next_small >= patience;
  if (has_gradtol) energy_converged = energy_converged && small_grad;
  newly_converged = newly_converged || energy_converged;
  if (newly_converged && finite_state && !stalled[p]) {
    converged[p] = true;
  }
}

template <typename Real>
__device__ __forceinline__ void finish_armijo_phase(
    int P,
    Real minstep,
    Real factor,
    int any_act,
    int any_fail,
    Real* ls_scalars,
    const int64_t* status,
    const bool* searching,
    const bool* was_reset,
    Real* t,
    bool* stalled,
    bool* needs_reset,
    int32_t* hist_meta) {
  if (any_act) {
    for (int p = int(threadIdx.x); p < P; p += blockDim.x) {
      int64_t const st_i = status[p];
      Real const alpha = ls_scalars[2 * P + p];
      Real const acc = ls_scalars[3 * P + p];
      optimization::ArmijoPoint<Real> point{acc, Real(0), st_i};
      ls_scalars[6 * P + p] = point.trial(alpha, factor);
    }
    if (threadIdx.x == 0) hist_meta[3] = 1 | (any_fail ? 2 : 0);
  } else {
    for (int p = int(threadIdx.x); p < P; p += blockDim.x) {
      t[p] = optimization::next_armijo_step(
          status[p],
          ls_scalars[p],
          ls_scalars[3 * P + p],
          ls_scalars[P + p],
          searching[p],
          minstep);
      if (status[p] == optimization::LS_FAILED) {
        if (was_reset[p])
          stalled[p] = true;
        else
          needs_reset[p] = true;
      }
    }
    if (threadIdx.x == 0) hist_meta[3] = any_fail ? 2 : 0;
  }
}

// Phase 0 classifies the first trial, phase 1 updates the accepted point.
// The control CTA decides whether the batch needs another objective call.
template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_armijo_transition(
    const Real* __restrict__ phi_eval,
    Real* __restrict__ ls_scalars,
    int64_t* __restrict__ status,
    bool* __restrict__ ls_bools,
    Real* __restrict__ t,
    bool* __restrict__ stalled,
    bool* __restrict__ needs_reset,
    const bool* __restrict__ was_reset,
    int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    int P,
    int phase) {
  if (hist_meta[4] != phase) return;
  int any_act = 0, any_fail = 0;
  for (int p = int(threadIdx.x); p < P; p += blockDim.x) {
    using Point = optimization::ArmijoPoint<Real>;
    Real const gtd = ls_scalars[p], phi0 = ls_scalars[7 * P + p],
               phi = phi_eval[p];
    Point point;
    bool failed = false;
    if (phase == 0) {
      point = Point::classify(
          ls_bools[p],
          ls_scalars[2 * P + p],
          phi,
          phi0,
          gtd,
          Real(params[4]),
          Real(params[3]));
    } else {
      Real const trial = ls_scalars[6 * P + p];
      point = {ls_scalars[3 * P + p], ls_scalars[4 * P + p], status[p]};
      failed = point.update(
          trial,
          phi,
          ls_scalars[5 * P + p],
          phi0,
          gtd,
          Real(params[3]),
          Real(params[1]));
      ls_scalars[2 * P + p] = trial;
    }
    ls_scalars[3 * P + p] = point.step;
    ls_scalars[4 * P + p] = point.value;
    ls_scalars[5 * P + p] = phi;
    status[p] = point.status;
    ls_bools[2 * P + p] = failed;
    ls_bools[3 * P + p] = point.active();
    any_act |= point.active();
    any_fail |= failed;
  }
  if (blockDim.x == 32) {
    any_act = __any_sync(0xffffffffu, any_act);
    if (phase == 1) any_fail = __any_sync(0xffffffffu, any_fail);
  } else {
    any_act = __syncthreads_or(any_act);
    if (phase == 1) any_fail = __syncthreads_or(any_fail);
  }
  finish_armijo_phase(
      P,
      Real(params[1]),
      Real(params[2]),
      any_act,
      any_fail,
      ls_scalars,
      status,
      ls_bools,
      was_reset,
      t,
      stalled,
      needs_reset,
      hist_meta);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_trial_post(
    Real* __restrict__ x,
    const Real* __restrict__ x_backup,
    const Real* __restrict__ d,
    Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    Real* __restrict__ grad_accepted,
    const Real* __restrict__ ls_scalars,
    const int64_t* __restrict__ status,
    const int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    const bool* __restrict__ needs_reset,
    const bool* __restrict__ stalled,
    int64_t* __restrict__ small_steps,
    bool* __restrict__ converged,
    int P,
    int N,
    int phase) {
  int const p = int(blockIdx.x);
  int64_t const base = int64_t(p) * N;
  int const any_act = hist_meta[3] & 1;
  if (hist_meta[4] != phase) {
    // Speculative graph replays can overwrite the accepted gradient while
    // paused.
    if (phase == 0 && !any_act && (hist_meta[4] & 6)) {
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads)
        flat_grad[base + k] = grad_accepted[base + k];
    }
    return;
  }
  if (any_act) {
    bool const save = phase == 0 && status[p] == optimization::LS_INCREASE;
    Real const trial = ls_scalars[6 * P + p];
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      int64_t i = base + k;
      if (save) grad_accepted[i] = flat_grad[i];
      x[i] = trial == Real(0) ? x_backup[i] : x_backup[i] + trial * d[i];
    }
    return;
  }
  Real const step = ls_scalars[3 * P + p];
  bool const restore = phase == 1 && ls_scalars[2 * P + p] != step;
  bool const want_max = params[9] == 0.0;
  Real max_g = Real(0);
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    int64_t i = base + k;
    if (restore) {
      x[i] = step == Real(0) ? x_backup[i] : x_backup[i] + step * d[i];
      flat_grad[i] = step == Real(0) ? prev_flat_grad[i] : grad_accepted[i];
    }
    Real const g = flat_grad[i];
    grad_accepted[i] = g;
    if (want_max) max_g = nan_propagating_max(max_g, Real(fabs(g)));
  }
  if (want_max) {
    max_g = block_reduce_max(max_g);
    if (threadIdx.x == 0)
      update_convergence_segment(
          p,
          P,
          max_g,
          ls_scalars,
          params,
          needs_reset,
          stalled,
          small_steps,
          converged);
  }
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_check_all_done(
    const bool* __restrict__ converged,
    const bool* __restrict__ stalled,
    const bool* __restrict__ needs_reset,
    const bool* __restrict__ was_reset,
    const double* __restrict__ params,
    int32_t* __restrict__ hist_meta,
    int P) {
  if (hist_meta[4] & 6) return;
  if (threadIdx.x == 0) {
    ++hist_meta[6];  // evaluations, including line-search retries
    if (!(hist_meta[3] & 1)) ++hist_meta[5];  // completed iterations
  }
  if ((hist_meta[3] & 1) != 0) return;
  int any_not_done = 0;
  int any_nr = 0;
  int any_wr = 0;
  int any_inact = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    bool const inact = converged[p] || stalled[p];
    if (!inact) any_not_done = 1;
    if (inact) any_inact = 1;
    if (needs_reset[p]) any_nr = 1;
    if (was_reset[p]) any_wr = 1;
  }
  any_not_done = __syncthreads_or(any_not_done);
  any_inact = __syncthreads_or(any_inact);
  any_nr = __syncthreads_or(any_nr);
  any_wr = __syncthreads_or(any_wr);
  if (threadIdx.x == 0) {
    int32_t bits = hist_meta[3];
    if (params[9] == 0.0 && !any_not_done) bits |= 4;
    if (any_nr) bits |= 8;
    if (any_wr) bits |= 16;
    if (any_inact) bits |= 32;
    hist_meta[3] = bits;
  }
}

}  // namespace lbfgs_cuda_detail
#endif

// Compute compact L-BFGS direction -H_k * grad in FP64 scratch for P segments
// of length N using history depth m <= min(M_cap, 256).
// Layouts: grad/d_out [P, N], Y/S [P, M_cap, N], SY [P, M_cap, M_cap],
// q_buf [P, N], small_buf [>= 4 * P * m]. With no history, only grad and
// d_out are accessed; history and scratch pointers may be null.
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
    int const n_blocks_n = (N - 1) / kBlockThreads + 1;

    if (!m) {
      for (int first = 0; first < P;) {
        int const count = std::min(65535, P - first);
        int64_t const offset = int64_t(first) * N;
        k_lbfgs_assemble_d<Real, detail::TuMathTag>
            <<<dim3(n_blocks_n, count), kBlockThreads, 0, s>>>(
                grad + offset,
                q_buf,
                S,
                small_buf,
                d_out + offset,
                nullptr,
                count,
                M_cap,
                N,
                m);
        first += count;
      }
      return;
    }
    check(P <= 65535, "lbfgs_direction_native: CUDA gridDim.y exceeds 65535");
    dim3 const grid_pn(n_blocks_n, P);
    launch_direction(
        grad,
        Y,
        S,
        SY,
        q_buf,
        small_buf,
        d_out,
        nullptr,
        P,
        M_cap,
        N,
        m,
        history_start,
        pm,
        grid_pn,
        s);
#else
    throw std::runtime_error(
        "CUDA lbfgs_direction_native called without CUDA support");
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
  double* a = small_buf;
  double* u_phys = a + int64_t(pm);
  double* Du = u_phys + int64_t(pm);
  double* vq = Du + int64_t(pm);
  int slots[256];
  for (int i = 0; i < m; ++i) slots[i] = (history_start + i) % m;
  detail::run_host_parallel(P, 2, [&](int pb, int pe) {
    double u[256], p_rot[256];
    for (int p = pb; p < pe; ++p) {
      const double* sy_p = SY + int64_t(p) * M_cap * M_cap;
      const double* y_p = Y + int64_t(p) * M_cap * N;
      const double* s_p = S + int64_t(p) * M_cap * N;
      const Real* g_p = grad + int64_t(p) * N;
      double* q_p = q_buf + int64_t(p) * N;
      Real* d_p = d_out + int64_t(p) * N;
      double* a_p = a + int64_t(p) * m;
      double* up_p = u_phys + int64_t(p) * m;
      double* du_p = Du + int64_t(p) * m;
      double* vq_p = vq + int64_t(p) * m;

      for (int i = 0; i < m; ++i) {
        int const si = slots[i];
        const double* s_row = s_p + int64_t(si) * N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) acc -= s_row[k] * double(g_p[k]);
        a_p[i] = acc;
      }
      for (int i = m - 1; i >= 0; --i) {
        int const si = slots[i];
        double ssum = a_p[i];
        for (int j = i + 1; j < m; ++j) {
          int const sj = slots[j];
          ssum -= sy_p[si * M_cap + sj] * u[j];
        }
        double d = sy_p[si * M_cap + si];
        double ui = ssum / (d == 0.0 ? 1.0 : d);
        u[i] = ui;
        up_p[si] = ui;
        du_p[i] = d * ui;
      }
      for (int k = 0; k < N; ++k) q_p[k] = -double(g_p[k]);
      for (int i = 0; i < m; ++i) {
        double ui = up_p[i];
        const double* y_row = y_p + int64_t(i) * N;
        for (int k = 0; k < N; ++k) q_p[k] -= ui * y_row[k];
      }
      for (int i = 0; i < m; ++i) {
        int const si = slots[i];
        const double* y_row = y_p + int64_t(si) * N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) acc += y_row[k] * q_p[k];
        vq_p[i] = acc;
      }
      for (int i = 0; i < m; ++i) {
        int const si = slots[i];
        double ssum = du_p[i] - vq_p[i];
        for (int j = 0; j < i; ++j) {
          int const sj = slots[j];
          ssum -= sy_p[sj * M_cap + si] * p_rot[j];
        }
        double d = sy_p[si * M_cap + si];
        double pi = ssum / (d == 0.0 ? 1.0 : d);
        p_rot[i] = pi;
        up_p[si] = pi;
      }
      for (int i = 0; i < m; ++i) {
        double pi = up_p[i];
        const double* s_row = s_p + int64_t(i) * N;
        for (int k = 0; k < N; ++k) q_p[k] += pi * s_row[k];
      }
      for (int k = 0; k < N; ++k) d_p[k] = Real(q_p[k]);
    }
  });
}

// Write one masked L-BFGS curvature slot into (old_dirs, old_stps, Y, S, x_ref)
// and incrementally update row/column `idx` of the FP64 Gram matrix SY.
template <Device D, typename Real>
void lbfgs_update_history_native(
    Real* old_dirs_slot,
    Real* old_stps_slot,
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
      old_dirs_slot != nullptr && old_stps_slot != nullptr && Y != nullptr
          && S != nullptr && SY != nullptr && x_ref != nullptr && y != nullptr
          && s != nullptr && x != nullptr && (!has_keep || keep != nullptr),
      "lbfgs_update_history_native: null buffer pointer");
  int const pm = score::common::checked_dispatch_product(
      P, m, "lbfgs_update_history_native P*m");
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    check(
        P <= 65535,
        "lbfgs_update_history_native: CUDA gridDim.y exceeds 65535");
    cudaStream_t st = detail::tu_cuda_stream();
    dim3 const grid_pn((N - 1) / kBlockThreads + 1, P);
    k_lbfgs_write_slot<Real, detail::TuMathTag>
        <<<grid_pn, kBlockThreads, 0, st>>>(
            old_dirs_slot,
            old_stps_slot,
            Y,
            S,
            x_ref,
            y,
            s,
            x,
            keep,
            nullptr,
            P,
            M_cap,
            N,
            idx,
            has_keep ? 1 : 0);
    // Without the fused gradient dot, this kernel only reads FP64 history.
    k_lbfgs_update_sy<double, false, detail::TuMathTag>
        <<<pm, kBlockThreads, 0, st>>>(
            Y, S, SY, nullptr, nullptr, nullptr, P, M_cap, N, idx, m);
#else
    throw std::runtime_error(
        "CUDA lbfgs_update_history_native called without CUDA support");
#endif
    return;
  }
  detail::run_host_parallel(P, 2, [&](int pb, int pe) {
    for (int p = pb; p < pe; ++p) {
      bool const kp = (!has_keep) || keep[p];
      int64_t const flat_base = int64_t(p) * N;
      int64_t const slot_base = (int64_t(p) * M_cap + idx) * N;
      for (int k = 0; k < N; ++k) {
        Real yv = kp ? y[flat_base + k] : Real(0);
        Real sv = kp ? s[flat_base + k] : Real(0);
        old_dirs_slot[flat_base + k] = yv;
        old_stps_slot[flat_base + k] = sv;
        Y[slot_base + k] = double(yv);
        S[slot_base + k] = double(sv);
        if (kp) x_ref[flat_base + k] = x[flat_base + k];
      }
      double* sy_p = SY + int64_t(p) * M_cap * M_cap;
      const double* s_idx = S + slot_base;
      const double* y_idx = Y + slot_base;
      for (int j = 0; j < m; ++j) {
        const double* s_j = S + (int64_t(p) * M_cap + j) * N;
        const double* y_j = Y + (int64_t(p) * M_cap + j) * N;
        double r = 0.0, c = 0.0;
        for (int k = 0; k < N; ++k) {
          r += s_idx[k] * y_j[k];
          c += s_j[k] * y_idx[k];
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
    Real* x_backup,
    Real* x_ref,
    const Real* flat_grad,
    Real* prev_flat_grad,
    Real* d,
    Real* old_dirs_mat,
    Real* old_stps_mat,
    double* Y,
    double* S,
    double* SY,
    double* q_buf,
    double* small_buf,
    Real* t,
    Real* ls_scalars,
    bool* converged,
    bool* stalled,
    bool* needs_reset,
    bool* was_reset,
    bool* ls_bools,
    int32_t* hist_meta,
    const double* params,
    int P,
    int M_cap,
    int N,
    int n_iter,
    int m_bound) {
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    if (P <= 0 || N <= 0) return;
    check(P <= 65535, "lbfgs_step_prep_cuda_native: P exceeds 65535");
    check(
        M_cap > 0 && M_cap <= kMaxHistory,
        "lbfgs_step_prep_cuda_native: M_cap out of range");
    cudaStream_t st = detail::tu_cuda_stream();
    bool* searching = ls_bools + 0 * P;
    bool* keep = ls_bools + 1 * P;

    if (n_iter == 1) {
      cudaMemsetAsync(
          old_dirs_mat, 0, sizeof(Real) * int64_t(M_cap) * P * N, st);
      cudaMemsetAsync(
          old_stps_mat, 0, sizeof(Real) * int64_t(M_cap) * P * N, st);
      cudaMemsetAsync(Y, 0, sizeof(double) * int64_t(P) * M_cap * N, st);
      cudaMemsetAsync(S, 0, sizeof(double) * int64_t(P) * M_cap * N, st);
      k_lbfgs_reset_history<Real, detail::TuMathTag>
          <<<dim3(M_cap, P), 32, 0, st>>>(SY, t, hist_meta, params, M_cap);
    } else {
      int const mb = m_bound < 1 ? 1 : (m_bound > M_cap ? M_cap : m_bound);
      int const pm = score::common::checked_dispatch_product(
          P, mb, "lbfgs_step_prep_cuda_native P*m_bound");
      int const n_blocks_n = (N - 1) / kBlockThreads + 1;
      dim3 const grid_pn(n_blocks_n, P);
      double* a = small_buf;
      k_lbfgs_curvature_check<Real, detail::TuMathTag>
          <<<P, kBlockThreads, 0, st>>>(
              x,
              x_ref,
              flat_grad,
              prev_flat_grad,
              keep,
              hist_meta,
              P,
              M_cap,
              N);
      if (P > 1) {
        k_lbfgs_advance_meta<detail::TuMathTag>
            <<<1, kBlockThreads, 0, st>>>(keep, hist_meta, P, M_cap);
      }
      k_lbfgs_write_slot<Real, detail::TuMathTag>
          <<<grid_pn, kBlockThreads, 0, st>>>(
              old_dirs_mat,
              old_stps_mat,
              Y,
              S,
              x_ref,
              flat_grad,
              prev_flat_grad,
              x,
              keep,
              hist_meta,
              P,
              M_cap,
              N,
              0,
              1);
      k_lbfgs_update_sy<Real, true, detail::TuMathTag>
          <<<pm, kBlockThreads, 0, st>>>(
              Y, S, SY, flat_grad, a, hist_meta, P, M_cap, N, 0, mb);
      if (N > kDirectionItems * kBlockThreads || mb > kDirectionRows)
        launch_direction(
            flat_grad,
            Y,
            S,
            SY,
            q_buf,
            small_buf,
            d,
            hist_meta,
            P,
            M_cap,
            N,
            mb,
            0,
            pm,
            grid_pn,
            st);
    }

    auto post = [&](auto compact) {
      k_lbfgs_post_dir_and_first_trial<
          decltype(compact)::value,
          Real,
          detail::TuMathTag><<<P, kBlockThreads, 0, st>>>(
          x,
          x_backup,
          x_ref,
          flat_grad,
          prev_flat_grad,
          d,
          old_dirs_mat,
          old_stps_mat,
          Y,
          S,
          SY,
          t,
          ls_scalars,
          converged,
          stalled,
          needs_reset,
          was_reset,
          searching,
          P,
          M_cap,
          N,
          hist_meta,
          n_iter == 1 ? 1 : 0,
          small_buf);
    };
    if (n_iter != 1 && N <= kDirectionItems * kBlockThreads
        && std::min(m_bound, M_cap) <= kDirectionRows)
      post(std::true_type{});
    else
      post(std::false_type{});

#else
    throw std::runtime_error(
        "CUDA lbfgs_step_prep_cuda_native called without CUDA support");
#endif
  } else {
    throw std::runtime_error("lbfgs_step_prep_cuda_native is CUDA-only");
  }
}

template <Device D, typename Real>
void launch_lbfgs_armijo_phase(
    int phase,
    Real* x,
    const Real* x_backup,
    const Real* d,
    Real* flat_grad,
    const Real* prev_flat_grad,
    Real* grad_accepted,
    const Real* phi_trial_eval,
    Real* ls_scalars,
    int64_t* status,
    bool* ls_bools,
    Real* t,
    bool* converged,
    bool* stalled,
    bool* needs_reset,
    const bool* was_reset,
    int64_t* small_steps,
    int32_t* hist_meta,
    const double* params,
    int P,
    int N) {
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    if (P <= 0 || N <= 0) return;
    cudaStream_t st = detail::tu_cuda_stream();
    k_lbfgs_armijo_transition<Real, detail::TuMathTag>
        <<<1, P <= 32 ? 32 : kBlockThreads, 0, st>>>(
            phi_trial_eval,
            ls_scalars,
            status,
            ls_bools,
            t,
            stalled,
            needs_reset,
            was_reset,
            hist_meta,
            params,
            P,
            phase);
    k_lbfgs_trial_post<Real, detail::TuMathTag><<<P, kBlockThreads, 0, st>>>(
        x,
        x_backup,
        d,
        flat_grad,
        prev_flat_grad,
        grad_accepted,
        ls_scalars,
        status,
        hist_meta,
        params,
        needs_reset,
        stalled,
        small_steps,
        converged,
        P,
        N,
        phase);
    if (phase == 1)
      k_lbfgs_check_all_done<detail::TuMathTag><<<1, kBlockThreads, 0, st>>>(
          converged, stalled, needs_reset, was_reset, params, hist_meta, P);
#else
    throw std::runtime_error(
        "CUDA lbfgs_armijo_phase called without CUDA support");
#endif
  } else {
    throw std::runtime_error("lbfgs_armijo_phase is CUDA-only");
  }
}

// Both bridge opcodes use the same control and work buffers. Classification
// has no previous gradient because it never restores a rejected trial.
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
