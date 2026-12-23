// Fused CPU and CUDA compact L-BFGS direction and incremental history updates.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>

namespace tmol::kernels {

#ifdef __CUDACC__
namespace lbfgs_cuda_detail {

constexpr int kBlockThreads = 256;
constexpr int kMaxHistory = 256;

template <typename Real, bool NegGrad, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_dot_rows(
    const double* __restrict__ mat,
    const Real* __restrict__ vec,
    double* __restrict__ out,
    int P,
    int M_cap,
    int N,
    int m,
    int history_start) {
  int const blk = int(blockIdx.x);
  int const p = blk / m;
  int const i = blk % m;
  int const slot = (history_start + i) % m;
  const double* row = mat + (int64_t(p) * M_cap + slot) * N;
  const Real* v = vec + int64_t(p) * N;

  double acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    double vk = double(v[k]);
    if constexpr (NegGrad) vk = -vk;
    acc += row[k] * vk;
  }

  unsigned const mask = 0xffffffffu;
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(mask, acc, offset);
  }
  __shared__ double warp_sums[kBlockThreads / 32];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) warp_sums[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    acc = (lane < kBlockThreads / 32) ? warp_sums[lane] : 0.0;
    for (int offset = (kBlockThreads / 32) >> 1; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(mask, acc, offset);
    }
    if (lane == 0) out[int64_t(p) * m + i] = acc;
  }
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
    int P,
    int M_cap,
    int m,
    int history_start) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
  lbfgs_solve_upper_warp(
      SY + int64_t(p) * M_cap * M_cap,
      a + int64_t(p) * m,
      u_phys + int64_t(p) * m,
      Du + int64_t(p) * m,
      M_cap,
      m,
      history_start);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_q_update(
    const Real* __restrict__ grad,
    const double* __restrict__ Y,
    const double* __restrict__ u_phys,
    double* __restrict__ q_buf,
    int P,
    int M_cap,
    int N,
    int m) {
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  __shared__ double sh_u[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_u[i] = u_phys[int64_t(p) * m + i];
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
    int P,
    int M_cap,
    int m,
    int history_start) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
  lbfgs_solve_lower_warp(
      SY + int64_t(p) * M_cap * M_cap,
      Du + int64_t(p) * m,
      vq + int64_t(p) * m,
      p_phys + int64_t(p) * m,
      M_cap,
      m,
      history_start);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_assemble_d(
    const double* __restrict__ q_buf,
    const double* __restrict__ S,
    const double* __restrict__ p_phys,
    Real* __restrict__ d_out,
    int P,
    int M_cap,
    int N,
    int m) {
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  __shared__ double sh_p[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_p[i] = p_phys[int64_t(p) * m + i];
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

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_write_slot(
    Real* __restrict__ old_dirs_slot,
    Real* __restrict__ old_stps_slot,
    double* __restrict__ Y,
    double* __restrict__ S,
    Real* __restrict__ x_ref,
    const Real* __restrict__ y,
    const Real* __restrict__ s,
    const Real* __restrict__ x,
    const bool* __restrict__ keep,
    int P,
    int M_cap,
    int N,
    int idx,
    int has_keep) {
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (k >= N) return;
  bool const kp = (!has_keep) || keep[p];
  int64_t const flat = int64_t(p) * N + k;
  Real const yv = kp ? y[flat] : Real(0);
  Real const sv = kp ? s[flat] : Real(0);
  old_dirs_slot[flat] = yv;
  old_stps_slot[flat] = sv;
  int64_t const slot_off = (int64_t(p) * M_cap + idx) * N + k;
  Y[slot_off] = double(yv);
  S[slot_off] = double(sv);
  if (kp) x_ref[flat] = x[flat];
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_update_sy(
    const double* __restrict__ Y,
    const double* __restrict__ S,
    double* __restrict__ SY,
    int P,
    int M_cap,
    int N,
    int idx,
    int m) {
  int const blk = int(blockIdx.x);
  int const p = blk / m;
  int const j = blk % m;
  const double* s_idx = S + (int64_t(p) * M_cap + idx) * N;
  const double* y_idx = Y + (int64_t(p) * M_cap + idx) * N;
  const double* s_j = S + (int64_t(p) * M_cap + j) * N;
  const double* y_j = Y + (int64_t(p) * M_cap + j) * N;

  double row_acc = 0.0;
  double col_acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    row_acc += s_idx[k] * y_j[k];
    col_acc += s_j[k] * y_idx[k];
  }
  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    row_acc += __shfl_down_sync(mask, row_acc, off);
    col_acc += __shfl_down_sync(mask, col_acc, off);
  }
  __shared__ double sh_row[kBlockThreads / 32];
  __shared__ double sh_col[kBlockThreads / 32];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) {
    sh_row[wid] = row_acc;
    sh_col[wid] = col_acc;
  }
  __syncthreads();
  if (wid == 0) {
    row_acc = (lane < kBlockThreads / 32) ? sh_row[lane] : 0.0;
    col_acc = (lane < kBlockThreads / 32) ? sh_col[lane] : 0.0;
    for (int off = (kBlockThreads / 32) >> 1; off > 0; off >>= 1) {
      row_acc += __shfl_down_sync(mask, row_acc, off);
      col_acc += __shfl_down_sync(mask, col_acc, off);
    }
    if (lane == 0) {
      double* sy_p = SY + int64_t(p) * M_cap * M_cap;
      sy_p[idx * M_cap + j] = row_acc;
      sy_p[j * M_cap + idx] = col_acc;
    }
  }
}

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
__device__ __forceinline__ Real block_reduce_max(Real val) {
  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    Real other = __shfl_down_sync(mask, val, off);
    val = other > val ? other : val;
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
      val = other > val ? other : val;
    }
    if (lane == 0) sh[0] = val;
  }
  __syncthreads();
  return sh[0];
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_init_iter1(
    Real* __restrict__ t,
    int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    int P) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    hist_meta[0] = 0;
    hist_meta[1] = 0;
    hist_meta[2] = -1;
    hist_meta[3] = 0;
  }
  Real const lr = Real(params[0]);
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    t[p] = lr;
  }
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_curvature_check(
    const Real* __restrict__ x,
    const Real* __restrict__ x_ref,
    const Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    bool* __restrict__ keep,
    int P,
    int N) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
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
    keep[p] = (ys > 1e-6);
  }
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_advance_meta(
    const bool* __restrict__ keep,
    int32_t* __restrict__ hist_meta,
    int P,
    int M_cap) {
  int any_k = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    if (keep[p]) any_k = 1;
  }
  any_k = __syncthreads_or(any_k);
  if (threadIdx.x == 0) {
    if (any_k) {
      int h_count = hist_meta[0];
      int h_start = hist_meta[1];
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
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_write_slot_dev(
    Real* __restrict__ old_dirs_mat,
    Real* __restrict__ old_stps_mat,
    double* __restrict__ Y,
    double* __restrict__ S,
    Real* __restrict__ x_ref,
    const Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    const Real* __restrict__ x,
    const bool* __restrict__ keep,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N) {
  int const idx = hist_meta[2];
  if (idx < 0) return;
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (k >= N) return;
  bool const kp = keep[p];
  int64_t const flat = int64_t(p) * N + k;
  Real const yv = kp ? (flat_grad[flat] - prev_flat_grad[flat]) : Real(0);
  Real const sv = kp ? (x[flat] - x_ref[flat]) : Real(0);
  int64_t const mat_off = (int64_t(idx) * P + p) * N + k;
  old_dirs_mat[mat_off] = yv;
  old_stps_mat[mat_off] = sv;
  int64_t const slot_off = (int64_t(p) * M_cap + idx) * N + k;
  Y[slot_off] = double(yv);
  S[slot_off] = double(sv);
  if (kp) x_ref[flat] = x[flat];
}

// Fuses the SY row/column update for slot idx with a = -S . grad:
// block (p, j) owns physical slot j, reads S[p, j] once for both the SY column
// dot and a[i] = -S[p, j] . grad (logical i with (history_start + i) % m == j).
// Per-thread accumulation and block reduction orders match the unfused
// kernels, so SY and a are bitwise identical.
template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_update_sy_dot_s_dev(
    const double* __restrict__ Y,
    const double* __restrict__ S,
    double* __restrict__ SY,
    const Real* __restrict__ grad,
    double* __restrict__ a,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int m_bound) {
  int const idx = hist_meta[2];
  int const m = hist_meta[0];
  if (m <= 0) return;
  int const blk = int(blockIdx.x);
  int const p = blk / m_bound;
  int const j = blk % m_bound;
  if (j >= m) return;
  bool const has_idx = idx >= 0;
  int const history_start = hist_meta[1];
  const double* s_j = S + (int64_t(p) * M_cap + j) * N;
  const double* y_j = Y + (int64_t(p) * M_cap + j) * N;
  const double* s_idx = S + (int64_t(p) * M_cap + (has_idx ? idx : 0)) * N;
  const double* y_idx = Y + (int64_t(p) * M_cap + (has_idx ? idx : 0)) * N;
  const Real* g = grad + int64_t(p) * N;

  double row_acc = 0.0;
  double col_acc = 0.0;
  double a_acc = 0.0;
  if (has_idx) {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      double const sjk = s_j[k];
      row_acc += s_idx[k] * y_j[k];
      col_acc += sjk * y_idx[k];
      double const vk = -double(g[k]);
      a_acc += sjk * vk;
    }
  } else {
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      double const vk = -double(g[k]);
      a_acc += s_j[k] * vk;
    }
  }
  unsigned const mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    row_acc += __shfl_down_sync(mask, row_acc, off);
    col_acc += __shfl_down_sync(mask, col_acc, off);
    a_acc += __shfl_down_sync(mask, a_acc, off);
  }
  __shared__ double sh_row[kBlockThreads / 32];
  __shared__ double sh_col[kBlockThreads / 32];
  __shared__ double sh_a[kBlockThreads / 32];
  int const lane = int(threadIdx.x) & 31;
  int const wid = int(threadIdx.x) >> 5;
  if (lane == 0) {
    sh_row[wid] = row_acc;
    sh_col[wid] = col_acc;
    sh_a[wid] = a_acc;
  }
  __syncthreads();
  if (wid == 0) {
    row_acc = (lane < kBlockThreads / 32) ? sh_row[lane] : 0.0;
    col_acc = (lane < kBlockThreads / 32) ? sh_col[lane] : 0.0;
    a_acc = (lane < kBlockThreads / 32) ? sh_a[lane] : 0.0;
    for (int off = (kBlockThreads / 32) >> 1; off > 0; off >>= 1) {
      row_acc += __shfl_down_sync(mask, row_acc, off);
      col_acc += __shfl_down_sync(mask, col_acc, off);
      a_acc += __shfl_down_sync(mask, a_acc, off);
    }
    if (lane == 0) {
      if (has_idx) {
        double* sy_p = SY + int64_t(p) * M_cap * M_cap;
        sy_p[idx * M_cap + j] = row_acc;
        sy_p[j * M_cap + idx] = col_acc;
      }
      int const i =
          (j >= history_start) ? j - history_start : j - history_start + m;
      a[int64_t(p) * M_cap + i] = a_acc;
    }
  }
}

// P == 1 fusion of k_lbfgs_curvature_check and k_lbfgs_advance_meta (same
// reduction order, same history bookkeeping).
template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_curvature_meta_p1(
    const Real* __restrict__ x,
    const Real* __restrict__ x_ref,
    const Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    bool* __restrict__ keep,
    int32_t* __restrict__ hist_meta,
    int M_cap,
    int N) {
  double acc = 0.0;
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    double const yv = double(flat_grad[k]) - double(prev_flat_grad[k]);
    double const sv = double(x[k]) - double(x_ref[k]);
    acc += yv * sv;
  }
  double const ys = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    bool const kp = (ys > 1e-6);
    keep[0] = kp;
    if (kp) {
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
}

template <typename Real, bool NegGrad, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_dot_rows_dev(
    const double* __restrict__ mat,
    const Real* __restrict__ vec,
    double* __restrict__ out,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N,
    int m_bound) {
  int const m = hist_meta[0];
  if (m <= 0) return;
  int const blk = int(blockIdx.x);
  int const p = blk / m_bound;
  int const i = blk % m_bound;
  if (i >= m) return;
  int const history_start = hist_meta[1];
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
  if (threadIdx.x == 0) out[int64_t(p) * M_cap + i] = res;
}

template <typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(32) void k_lbfgs_solve_upper_dev(
    const double* __restrict__ SY,
    const double* __restrict__ a,
    double* __restrict__ u_phys,
    double* __restrict__ Du,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap) {
  int const m = hist_meta[0];
  int const p = int(blockIdx.x);
  if (m <= 0 || p >= P) return;
  lbfgs_solve_upper_warp(
      SY + int64_t(p) * M_cap * M_cap,
      a + int64_t(p) * M_cap,
      u_phys + int64_t(p) * M_cap,
      Du + int64_t(p) * M_cap,
      M_cap,
      m,
      hist_meta[1]);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_q_update_dev(
    const Real* __restrict__ grad,
    const double* __restrict__ Y,
    const double* __restrict__ u_phys,
    double* __restrict__ q_buf,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N) {
  int const m = hist_meta[0];
  if (m <= 0) return;
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  __shared__ double sh_u[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_u[i] = u_phys[int64_t(p) * M_cap + i];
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
__global__ __launch_bounds__(32) void k_lbfgs_solve_lower_dev(
    const double* __restrict__ SY,
    const double* __restrict__ Du,
    const double* __restrict__ vq,
    double* __restrict__ p_phys,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap) {
  int const m = hist_meta[0];
  int const p = int(blockIdx.x);
  if (m <= 0 || p >= P) return;
  lbfgs_solve_lower_warp(
      SY + int64_t(p) * M_cap * M_cap,
      Du + int64_t(p) * M_cap,
      vq + int64_t(p) * M_cap,
      p_phys + int64_t(p) * M_cap,
      M_cap,
      m,
      hist_meta[1]);
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_assemble_d_dev(
    const Real* __restrict__ grad,
    const double* __restrict__ q_buf,
    const double* __restrict__ S,
    const double* __restrict__ p_phys,
    Real* __restrict__ d_out,
    const int32_t* __restrict__ hist_meta,
    int P,
    int M_cap,
    int N) {
  int const m = hist_meta[0];
  int const p = int(blockIdx.y);
  int const k = int(blockIdx.x) * kBlockThreads + int(threadIdx.x);
  if (m <= 0) {
    if (k < N) d_out[int64_t(p) * N + k] = -grad[int64_t(p) * N + k];
    return;
  }
  __shared__ double sh_p[kMaxHistory];
  for (int i = int(threadIdx.x); i < m; i += kBlockThreads) {
    sh_p[i] = p_phys[int64_t(p) * M_cap + i];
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

// Fuses: restart failed segments, freeze converged/stalled, save prev_flat_grad
// & x_backup & phi0, directional derivative with checks 1 & 2, search prep,
// armijo_start, and first trial update x = x_backup + alpha * d.
template <typename Real, typename MathTag = detail::TuMathTag>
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
    int is_iter1) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
  int64_t const base = int64_t(p) * N;

  bool const nr = needs_reset[p];
  bool const inactive = converged[p] || stalled[p];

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
  for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
    x[base + k] = x_backup[base + k] + alpha0 * d[base + k];
  }
}

template <typename Real>
__device__ __forceinline__ void finalize_armijo_segment(
    int p,
    int P,
    Real minstep,
    const int64_t* status,
    const Real* ls_scalars,
    const bool* searching,
    const bool* was_reset,
    Real* t,
    bool* stalled,
    bool* needs_reset) {
  int64_t const st_i = status[p];
  bool const failed_i = (st_i == 3);
  Real selected = ls_scalars[3 * P + p];  // accepted
  if (failed_i) {
    Real magnitude = -ls_scalars[0 * P + p];  // -gtd
    if (magnitude < minstep) magnitude = minstep;
    Real retry = Real(1) / sqrt(magnitude);
    selected = retry < Real(1) ? retry : Real(1);
    if (was_reset[p]) {
      stalled[p] = true;
    } else {
      needs_reset[p] = true;
    }
  }
  t[p] = searching[p] ? selected : ls_scalars[1 * P + p];  // start_t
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

  Real const loss_p = ls_scalars[4 * P + p];  // phi_accepted
  Real const prev_p = ls_scalars[7 * P + p];  // phi0
  Real const dE = fabs(loss_p - prev_p);
  bool small = false;
  if (has_atol) small = small || (dE <= Real(atol_d));
  if (has_rtol) {
    Real const rdiff =
        Real(2) * dE / (fabs(loss_p) + fabs(prev_p) + Real(1e-10));
    small = small || (rdiff <= Real(rtol_d));
  }
  int64_t const prev_small = small_steps[p];
  int64_t const counted = small ? (prev_small + 1) : int64_t(0);
  int64_t const next_small = needs_reset[p] ? prev_small : counted;
  small_steps[p] = next_small;

  bool energy_converged = next_small >= patience;
  if (has_gradtol) energy_converged = energy_converged && small_grad;
  newly_converged = newly_converged || energy_converged;
  if (newly_converged && !stalled[p]) {
    converged[p] = true;
  }
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_armijo_classify(
    const Real* __restrict__ phi_eval,
    Real* __restrict__ ls_scalars,
    int64_t* __restrict__ status,
    bool* __restrict__ ls_bools,  // [4, P]: searching, keep, failed, active
    Real* __restrict__ t,
    bool* __restrict__ stalled,
    bool* __restrict__ needs_reset,
    const bool* __restrict__ was_reset,
    int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    int P) {
  Real const minstep = Real(params[1]);
  Real const factor = Real(params[2]);
  Real const sigma_dec = Real(params[3]);
  Real const sigma_inc = Real(params[4]);
  const bool* searching = ls_bools + 0 * P;
  bool* failed = ls_bools + 2 * P;
  bool* active = ls_bools + 3 * P;

  int any_act = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    Real const gtd = ls_scalars[0 * P + p];
    Real const alpha = ls_scalars[2 * P + p];
    Real const phi = phi_eval[p];
    Real const phi0 = ls_scalars[7 * P + p];
    bool const srch = searching[p];

    Real const delta = phi - phi0;
    bool const linear = delta <= alpha * sigma_inc * gtd;
    bool const sufficient = delta <= alpha * sigma_dec * gtd;
    bool const took = srch && (linear || sufficient);

    ls_scalars[3 * P + p] = took ? alpha : Real(0);
    ls_scalars[4 * P + p] = took ? phi : phi0;
    ls_scalars[5 * P + p] = phi;
    int64_t const st_i = !srch ? 0 : linear ? 1 : !sufficient ? 2 : 0;
    status[p] = st_i;
    bool const act = (st_i == 1 || st_i == 2);
    active[p] = act;
    failed[p] = false;
    if (act) any_act = 1;
  }
  any_act = __syncthreads_or(any_act);

  if (any_act) {
    for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
      int64_t const st_i = status[p];
      Real const alpha = ls_scalars[2 * P + p];
      Real const acc = ls_scalars[3 * P + p];
      ls_scalars[6 * P + p] = st_i == 1   ? (alpha / factor)
                              : st_i == 2 ? (alpha * factor * factor)
                                          : acc;
    }
    if (threadIdx.x == 0) hist_meta[3] = 1;
  } else {
    for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
      finalize_armijo_segment(
          p,
          P,
          minstep,
          status,
          ls_scalars,
          searching,
          was_reset,
          t,
          stalled,
          needs_reset);
    }
    if (threadIdx.x == 0) hist_meta[3] = 0;
  }
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_classify_post(
    Real* __restrict__ x,
    const Real* __restrict__ x_backup,
    const Real* __restrict__ d,
    const Real* __restrict__ flat_grad,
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
    int N) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
  int64_t const base = int64_t(p) * N;
  int const any_act = hist_meta[3] & 1;

  if (any_act) {
    bool const save_g = (status[p] == 1);
    Real const tr = ls_scalars[6 * P + p];
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      if (save_g) grad_accepted[base + k] = flat_grad[base + k];
      x[base + k] = x_backup[base + k] + tr * d[base + k];
    }
  } else {
    Real max_g = Real(0);
    if (params[9] == 0.0 && !isnan(params[5])) {
      for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
        Real const ag = fabs(flat_grad[base + k]);
        if (ag > max_g) max_g = ag;
      }
      max_g = block_reduce_max(max_g);
    }
    if (threadIdx.x == 0) {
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
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_armijo_update(
    const Real* __restrict__ phi_trial_eval,
    Real* __restrict__ ls_scalars,
    int64_t* __restrict__ status,
    bool* __restrict__ ls_bools,
    Real* __restrict__ t,
    bool* __restrict__ stalled,
    bool* __restrict__ needs_reset,
    const bool* __restrict__ was_reset,
    int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    int P) {
  Real const minstep = Real(params[1]);
  Real const factor = Real(params[2]);
  Real const sigma_dec = Real(params[3]);
  const bool* searching = ls_bools + 0 * P;
  bool* failed = ls_bools + 2 * P;
  bool* active = ls_bools + 3 * P;

  int any_act = 0;
  int any_fail = 0;
  for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
    Real const gtd = ls_scalars[0 * P + p];
    Real accepted_i = ls_scalars[3 * P + p];
    Real phi_acc_i = ls_scalars[4 * P + p];
    Real const phi_prev = ls_scalars[5 * P + p];
    Real const trial_i = ls_scalars[6 * P + p];
    Real const phi0 = ls_scalars[7 * P + p];
    Real const phi_tr = phi_trial_eval[p];
    int64_t st_i = status[p];
    bool fail_i = false;

    if (st_i == 1) {
      if (phi_tr < phi_prev) {
        accepted_i = trial_i;
        phi_acc_i = phi_tr;
      }
      st_i = 0;
    } else if (st_i == 2) {
      bool const armijo = (phi_tr - phi0) <= trial_i * sigma_dec * gtd;
      if (armijo) {
        accepted_i = trial_i;
        phi_acc_i = phi_tr;
        st_i = 0;
      } else if (trial_i < minstep) {
        if (phi_tr < phi0) {
          accepted_i = trial_i;
          phi_acc_i = phi_tr;
          st_i = 0;
        } else {
          accepted_i = Real(0);
          phi_acc_i = phi0;
          st_i = 3;
          fail_i = true;
        }
      }
    }

    ls_scalars[2 * P + p] = trial_i;  // alpha = trial
    ls_scalars[3 * P + p] = accepted_i;
    ls_scalars[4 * P + p] = phi_acc_i;
    ls_scalars[5 * P + p] = phi_tr;  // phi = phi_trial
    status[p] = st_i;
    failed[p] = fail_i;
    bool const act = (st_i == 1 || st_i == 2);
    active[p] = act;
    if (act) any_act = 1;
    if (fail_i) any_fail = 1;
  }
  any_act = __syncthreads_or(any_act);
  any_fail = __syncthreads_or(any_fail);

  if (any_act) {
    for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
      int64_t const st_i = status[p];
      Real const alpha = ls_scalars[2 * P + p];
      Real const acc = ls_scalars[3 * P + p];
      ls_scalars[6 * P + p] = st_i == 1   ? (alpha / factor)
                              : st_i == 2 ? (alpha * factor * factor)
                                          : acc;
    }
    if (threadIdx.x == 0) hist_meta[3] = 1 | (any_fail ? 2 : 0);
  } else {
    for (int p = int(threadIdx.x); p < P; p += kBlockThreads) {
      finalize_armijo_segment(
          p,
          P,
          minstep,
          status,
          ls_scalars,
          searching,
          was_reset,
          t,
          stalled,
          needs_reset);
    }
    if (threadIdx.x == 0) hist_meta[3] = (any_fail ? 2 : 0);
  }
}

template <typename Real, typename MathTag = detail::TuMathTag>
__global__ __launch_bounds__(kBlockThreads) void k_lbfgs_update_post(
    Real* __restrict__ x,
    const Real* __restrict__ x_backup,
    const Real* __restrict__ d,
    Real* __restrict__ flat_grad,
    const Real* __restrict__ prev_flat_grad,
    const Real* __restrict__ grad_accepted,
    const Real* __restrict__ ls_scalars,
    const int32_t* __restrict__ hist_meta,
    const double* __restrict__ params,
    const bool* __restrict__ needs_reset,
    const bool* __restrict__ stalled,
    int64_t* __restrict__ small_steps,
    bool* __restrict__ converged,
    int P,
    int N) {
  int const p = int(blockIdx.x);
  if (p >= P) return;
  int64_t const base = int64_t(p) * N;
  int const any_act = hist_meta[3] & 1;

  if (any_act) {
    Real const tr = ls_scalars[6 * P + p];
    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      x[base + k] = x_backup[base + k] + tr * d[base + k];
    }
  } else {
    Real const alpha = ls_scalars[2 * P + p];
    Real const acc = ls_scalars[3 * P + p];
    bool const need_restore = (alpha != acc);
    bool const use_prev = (acc == Real(0));
    Real max_g = Real(0);
    bool const want_max = (params[9] == 0.0 && !isnan(params[5]));

    for (int k = int(threadIdx.x); k < N; k += kBlockThreads) {
      Real gk;
      if (need_restore) {
        x[base + k] = use_prev ? x_backup[base + k]
                               : (x_backup[base + k] + acc * d[base + k]);
        gk = use_prev ? prev_flat_grad[base + k] : grad_accepted[base + k];
        flat_grad[base + k] = gk;
      } else {
        gk = flat_grad[base + k];
      }
      if (want_max) {
        Real const ag = fabs(gk);
        if (ag > max_g) max_g = ag;
      }
    }
    if (want_max) max_g = block_reduce_max(max_g);
    if (threadIdx.x == 0) {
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
// q_buf [P, N], small_buf [>= 4 * P * m].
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
  if (m <= 0 || P <= 0 || N <= 0) return;
  check(
      M_cap > 0 && m <= 256 && m <= M_cap,
      "lbfgs_direction_native: m exceeds capacity");
  check(
      history_start >= 0 && history_start < m,
      "lbfgs_direction_native: history_start out of range");
  check(
      grad != nullptr && Y != nullptr && S != nullptr && SY != nullptr
          && q_buf != nullptr && small_buf != nullptr && d_out != nullptr,
      "lbfgs_direction_native: null buffer pointer");
  int const pm = score::common::checked_dispatch_product(
      P, m, "lbfgs_direction_native P*m");
  double* a = small_buf;
  double* u_phys = a + int64_t(pm);
  double* Du = u_phys + int64_t(pm);
  double* vq = Du + int64_t(pm);

  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    using namespace lbfgs_cuda_detail;
    check(P <= 65535, "lbfgs_direction_native: CUDA gridDim.y exceeds 65535");
    cudaStream_t s = detail::tu_cuda_stream();
    int const n_blocks_n = (N - 1) / kBlockThreads + 1;
    dim3 const grid_pn(n_blocks_n, P);

    k_lbfgs_dot_rows<Real, true, detail::TuMathTag>
        <<<pm, kBlockThreads, 0, s>>>(
            S, grad, a, P, M_cap, N, m, history_start);
    k_lbfgs_solve_upper<detail::TuMathTag>
        <<<P, 32, 0, s>>>(SY, a, u_phys, Du, P, M_cap, m, history_start);
    k_lbfgs_q_update<Real, detail::TuMathTag><<<grid_pn, kBlockThreads, 0, s>>>(
        grad, Y, u_phys, q_buf, P, M_cap, N, m);
    k_lbfgs_dot_rows<double, false, detail::TuMathTag>
        <<<pm, kBlockThreads, 0, s>>>(
            Y, q_buf, vq, P, M_cap, N, m, history_start);
    // Reuse u_phys buffer for p_phys once q_update has finished.
    k_lbfgs_solve_lower<detail::TuMathTag>
        <<<P, 32, 0, s>>>(SY, Du, vq, u_phys, P, M_cap, m, history_start);
    k_lbfgs_assemble_d<Real, detail::TuMathTag>
        <<<grid_pn, kBlockThreads, 0, s>>>(
            q_buf, S, u_phys, d_out, P, M_cap, N, m);
#else
    throw std::runtime_error(
        "CUDA lbfgs_direction_native called without CUDA support");
#endif
    return;
  }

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
        int const si = (history_start + i) % m;
        const double* s_row = s_p + int64_t(si) * N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) acc -= s_row[k] * double(g_p[k]);
        a_p[i] = acc;
      }
      for (int i = m - 1; i >= 0; --i) {
        int const si = (history_start + i) % m;
        double ssum = a_p[i];
        for (int j = i + 1; j < m; ++j) {
          int const sj = (history_start + j) % m;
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
        int const si = (history_start + i) % m;
        const double* y_row = y_p + int64_t(si) * N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) acc += y_row[k] * q_p[k];
        vq_p[i] = acc;
      }
      for (int i = 0; i < m; ++i) {
        int const si = (history_start + i) % m;
        double ssum = du_p[i] - vq_p[i];
        for (int j = 0; j < i; ++j) {
          int const sj = (history_start + j) % m;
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
            P,
            M_cap,
            N,
            idx,
            has_keep ? 1 : 0);
    k_lbfgs_update_sy<detail::TuMathTag>
        <<<pm, kBlockThreads, 0, st>>>(Y, S, SY, P, M_cap, N, idx, m);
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
      cudaMemsetAsync(SY, 0, sizeof(double) * int64_t(P) * M_cap * M_cap, st);
      k_lbfgs_init_iter1<Real, detail::TuMathTag>
          <<<1, kBlockThreads, 0, st>>>(t, hist_meta, params, P);
    } else {
      int const mb = m_bound < 1 ? 1 : (m_bound > M_cap ? M_cap : m_bound);
      int const pm = score::common::checked_dispatch_product(
          P, mb, "lbfgs_step_prep_cuda_native P*m_bound");
      int const n_blocks_n = (N - 1) / kBlockThreads + 1;
      dim3 const grid_pn(n_blocks_n, P);
      int64_t const p_mcap = int64_t(P) * M_cap;
      double* a = small_buf;
      double* u_phys = a + p_mcap;
      double* Du = u_phys + p_mcap;
      double* vq = Du + p_mcap;

      if (P == 1) {
        k_lbfgs_curvature_meta_p1<Real, detail::TuMathTag>
            <<<1, kBlockThreads, 0, st>>>(
                x, x_ref, flat_grad, prev_flat_grad, keep, hist_meta, M_cap, N);
      } else {
        k_lbfgs_curvature_check<Real, detail::TuMathTag>
            <<<P, kBlockThreads, 0, st>>>(
                x, x_ref, flat_grad, prev_flat_grad, keep, P, N);
        k_lbfgs_advance_meta<detail::TuMathTag>
            <<<1, kBlockThreads, 0, st>>>(keep, hist_meta, P, M_cap);
      }
      k_lbfgs_write_slot_dev<Real, detail::TuMathTag>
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
              N);
      k_lbfgs_update_sy_dot_s_dev<Real, detail::TuMathTag>
          <<<pm, kBlockThreads, 0, st>>>(
              Y, S, SY, flat_grad, a, hist_meta, P, M_cap, N, mb);
      k_lbfgs_solve_upper_dev<detail::TuMathTag>
          <<<P, 32, 0, st>>>(SY, a, u_phys, Du, hist_meta, P, M_cap);
      k_lbfgs_q_update_dev<Real, detail::TuMathTag>
          <<<grid_pn, kBlockThreads, 0, st>>>(
              flat_grad, Y, u_phys, q_buf, hist_meta, P, M_cap, N);
      k_lbfgs_dot_rows_dev<double, false, detail::TuMathTag>
          <<<pm, kBlockThreads, 0, st>>>(
              Y, q_buf, vq, hist_meta, P, M_cap, N, mb);
      k_lbfgs_solve_lower_dev<detail::TuMathTag>
          <<<P, 32, 0, st>>>(SY, Du, vq, u_phys, hist_meta, P, M_cap);
      k_lbfgs_assemble_d_dev<Real, detail::TuMathTag>
          <<<grid_pn, kBlockThreads, 0, st>>>(
              flat_grad, q_buf, S, u_phys, d, hist_meta, P, M_cap, N);
    }

    k_lbfgs_post_dir_and_first_trial<Real, detail::TuMathTag>
        <<<P, kBlockThreads, 0, st>>>(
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
            n_iter == 1 ? 1 : 0);
#else
    throw std::runtime_error(
        "CUDA lbfgs_step_prep_cuda_native called without CUDA support");
#endif
  } else {
    throw std::runtime_error("lbfgs_step_prep_cuda_native is CUDA-only");
  }
}

template <Device D, typename Real>
void lbfgs_armijo_classify_cuda_native(
    Real* x,
    const Real* x_backup,
    const Real* d,
    const Real* flat_grad,
    Real* grad_accepted,
    const Real* phi_eval,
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
    k_lbfgs_armijo_classify<Real, detail::TuMathTag>
        <<<1, kBlockThreads, 0, st>>>(
            phi_eval,
            ls_scalars,
            status,
            ls_bools,
            t,
            stalled,
            needs_reset,
            was_reset,
            hist_meta,
            params,
            P);
    k_lbfgs_classify_post<Real, detail::TuMathTag><<<P, kBlockThreads, 0, st>>>(
        x,
        x_backup,
        d,
        flat_grad,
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
        N);
    k_lbfgs_check_all_done<detail::TuMathTag><<<1, kBlockThreads, 0, st>>>(
        converged, stalled, needs_reset, was_reset, params, hist_meta, P);
#else
    throw std::runtime_error(
        "CUDA lbfgs_armijo_classify_cuda_native called without CUDA support");
#endif
  } else {
    throw std::runtime_error("lbfgs_armijo_classify_cuda_native is CUDA-only");
  }
}

template <Device D, typename Real>
void lbfgs_armijo_update_cuda_native(
    Real* x,
    const Real* x_backup,
    const Real* d,
    Real* flat_grad,
    const Real* prev_flat_grad,
    const Real* grad_accepted,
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
    k_lbfgs_armijo_update<Real, detail::TuMathTag><<<1, kBlockThreads, 0, st>>>(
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
        P);
    k_lbfgs_update_post<Real, detail::TuMathTag><<<P, kBlockThreads, 0, st>>>(
        x,
        x_backup,
        d,
        flat_grad,
        prev_flat_grad,
        grad_accepted,
        ls_scalars,
        hist_meta,
        params,
        needs_reset,
        stalled,
        small_steps,
        converged,
        P,
        N);
    k_lbfgs_check_all_done<detail::TuMathTag><<<1, kBlockThreads, 0, st>>>(
        converged, stalled, needs_reset, was_reset, params, hist_meta, P);
#else
    throw std::runtime_error(
        "CUDA lbfgs_armijo_update_cuda_native called without CUDA support");
#endif
  } else {
    throw std::runtime_error("lbfgs_armijo_update_cuda_native is CUDA-only");
  }
}

}  // namespace tmol::kernels
