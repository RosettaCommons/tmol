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
  int const lane = int(threadIdx.x);
  __shared__ double u[kMaxHistory];
  const double* sy_p = SY + int64_t(p) * M_cap * M_cap;
  const double* a_p = a + int64_t(p) * m;
  double* up_p = u_phys + int64_t(p) * m;
  double* du_p = Du + int64_t(p) * m;

  for (int i = m - 1; i >= 0; --i) {
    int const si = (history_start + i) % m;
    double partial = 0.0;
    for (int j = i + 1 + lane; j < m; j += 32) {
      int const sj = (history_start + j) % m;
      partial += sy_p[si * M_cap + sj] * u[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, off);
    }
    if (lane == 0) {
      double d = sy_p[si * M_cap + si];
      double diag = (d == 0.0) ? 1.0 : d;
      double ui = (a_p[i] - partial) / diag;
      u[i] = ui;
      up_p[si] = ui;
      du_p[i] = d * ui;
    }
    __syncwarp();
  }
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
  int const lane = int(threadIdx.x);
  __shared__ double pv[kMaxHistory];
  const double* sy_p = SY + int64_t(p) * M_cap * M_cap;
  const double* du_p = Du + int64_t(p) * m;
  const double* vq_p = vq + int64_t(p) * m;
  double* pp_p = p_phys + int64_t(p) * m;

  for (int i = 0; i < m; ++i) {
    int const si = (history_start + i) % m;
    double partial = 0.0;
    for (int j = lane; j < i; j += 32) {
      int const sj = (history_start + j) % m;
      partial += sy_p[sj * M_cap + si] * pv[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, off);
    }
    if (lane == 0) {
      double d = sy_p[si * M_cap + si];
      double diag = (d == 0.0) ? 1.0 : d;
      double pi = ((du_p[i] - vq_p[i]) - partial) / diag;
      pv[i] = pi;
      pp_p[si] = pi;
    }
    __syncwarp();
  }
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

}  // namespace tmol::kernels
