#include <cmath>
#include <cstdint>

#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/dock/lbfgs_compiled.hh>

namespace tmol {
namespace dock {

namespace {

constexpr int kLbfgsWarpsPerBlock = 4;
constexpr int kLbfgsBlockThreads = kLbfgsWarpsPerBlock * 32;

template <typename Real>
__device__ __forceinline__ Real warp_reduce_sum(Real v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return __shfl_sync(0xffffffffu, v, 0);
}

template <typename Real>
__device__ __forceinline__ Real warp_reduce_max(Real v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    Real const other = __shfl_down_sync(0xffffffffu, v, offset);
    if (other > v) v = other;
  }
  return __shfl_sync(0xffffffffu, v, 0);
}

template <typename Real>
__global__
__launch_bounds__(kLbfgsBlockThreads) void lbfgs_direction_warp_kernel(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    TView<Real, 1, tmol::Device::CUDA> gd_out,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int const i = blockIdx.x * kLbfgsWarpsPerBlock + (threadIdx.x >> 5);
  if (i >= n_poses) return;

  Real rho_lane = (lane < history) ? rho[i][lane] : Real(0);
  Real a_lane = Real(0);
  Real const gamma_i = gamma[i];

  if (n_dofs <= 32) {
    bool const in_dof = lane < n_dofs;
    Real const g_val = in_dof ? g[i][lane] : Real(0);
    Real const x_val = in_dof ? x[i][lane] : Real(0);
    Real d_val = g_val;

    for (int j = history - 1; j >= 0; --j) {
      Real const rho_j = __shfl_sync(0xffffffffu, rho_lane, j);
      if (rho_j != Real(0)) {
        Real const s_val = in_dof ? s_hist[i][j][lane] : Real(0);
        Real const dot = warp_reduce_sum(s_val * d_val);
        Real const a_j = rho_j * dot;
        if (lane == j) a_lane = a_j;
        Real const y_val = in_dof ? y_hist[i][j][lane] : Real(0);
        d_val -= a_j * y_val;
      }
    }

    d_val *= gamma_i;

    for (int j = 0; j < history; ++j) {
      Real const rho_j = __shfl_sync(0xffffffffu, rho_lane, j);
      if (rho_j != Real(0)) {
        Real const y_val = in_dof ? y_hist[i][j][lane] : Real(0);
        Real const dot = warp_reduce_sum(y_val * d_val);
        Real const b = rho_j * dot;
        Real const a_j = __shfl_sync(0xffffffffu, a_lane, j);
        Real const s_val = in_dof ? s_hist[i][j][lane] : Real(0);
        d_val += s_val * (a_j - b);
      }
    }

    d_val = -d_val;
    Real gdv = warp_reduce_sum(g_val * d_val);
    if (gdv >= Real(0)) {
      d_val = -g_val;
      gdv = warp_reduce_sum(g_val * d_val);
      rho_lane = Real(0);
      if (lane < history) rho[i][lane] = Real(0);
    }

    bool const fresh =
        (__ballot_sync(0xffffffffu, (lane < history) && (rho_lane != Real(0)))
         == 0u);
    Real const g_abs = in_dof ? std::abs(g_val) : Real(0);
    Real const gmax = warp_reduce_max(g_abs > Real(1) ? g_abs : Real(1));
    Real const scale = fresh ? (shrink[i] / gmax) : Real(1);
    if (lane == 0) gd_out[i] = gdv;

    Real step = scale;
    for (int t = 0; t < n_trials; ++t) {
      if (lane == 0) alpha[i][t] = step;
      if (in_dof) {
        trial_x[i][t][lane] = x_val + step * d_val;
      }
      step *= Real(0.5);
    }
    return;
  }

  // General warp-coalesced path for n_dofs > 32 (uses each pose's first trial
  // as d scratch).
  for (int k = lane; k < n_dofs; k += 32) {
    trial_x[i][0][k] = g[i][k];
  }
  for (int j = history - 1; j >= 0; --j) {
    Real const rho_j = __shfl_sync(0xffffffffu, rho_lane, j);
    if (rho_j != Real(0)) {
      Real acc = Real(0);
      for (int k = lane; k < n_dofs; k += 32) {
        acc += s_hist[i][j][k] * trial_x[i][0][k];
      }
      Real const a_j = rho_j * warp_reduce_sum(acc);
      if (lane == j) a_lane = a_j;
      for (int k = lane; k < n_dofs; k += 32) {
        trial_x[i][0][k] -= a_j * y_hist[i][j][k];
      }
    }
  }
  for (int k = lane; k < n_dofs; k += 32) {
    trial_x[i][0][k] *= gamma_i;
  }
  for (int j = 0; j < history; ++j) {
    Real const rho_j = __shfl_sync(0xffffffffu, rho_lane, j);
    if (rho_j != Real(0)) {
      Real acc = Real(0);
      for (int k = lane; k < n_dofs; k += 32) {
        acc += y_hist[i][j][k] * trial_x[i][0][k];
      }
      Real const b = rho_j * warp_reduce_sum(acc);
      Real const diff = __shfl_sync(0xffffffffu, a_lane, j) - b;
      for (int k = lane; k < n_dofs; k += 32) {
        trial_x[i][0][k] += s_hist[i][j][k] * diff;
      }
    }
  }
  Real gdv_acc = Real(0);
  Real local_gmax = Real(1);
  for (int k = lane; k < n_dofs; k += 32) {
    Real const gk = g[i][k];
    Real const dk = -trial_x[i][0][k];
    trial_x[i][0][k] = dk;
    gdv_acc += gk * dk;
    Real const ag = std::abs(gk);
    if (ag > local_gmax) local_gmax = ag;
  }
  Real gdv = warp_reduce_sum(gdv_acc);
  if (gdv >= Real(0)) {
    gdv_acc = Real(0);
    for (int k = lane; k < n_dofs; k += 32) {
      Real const gk = g[i][k];
      Real const dk = -gk;
      trial_x[i][0][k] = dk;
      gdv_acc += gk * dk;
    }
    gdv = warp_reduce_sum(gdv_acc);
    rho_lane = Real(0);
    if (lane < history) rho[i][lane] = Real(0);
  }
  bool const fresh =
      (__ballot_sync(0xffffffffu, (lane < history) && (rho_lane != Real(0)))
       == 0u);
  Real const gmax = warp_reduce_max(local_gmax);
  Real const scale = fresh ? (shrink[i] / gmax) : Real(1);
  if (lane == 0) gd_out[i] = gdv;

  for (int t = n_trials - 1; t >= 0; --t) {
    Real factor = Real(1);
    for (int s = 0; s < t; ++s) factor *= Real(0.5);
    Real const step = scale * factor;
    if (lane == 0) alpha[i][t] = step;
    for (int k = lane; k < n_dofs; k += 32) {
      trial_x[i][t][k] = x[i][k] + step * trial_x[i][0][k];
    }
  }
}

template <typename Real>
__global__ __launch_bounds__(kLbfgsBlockThreads) void lbfgs_update_warp_kernel(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 1, tmol::Device::CUDA> f,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    TView<int64_t, 1, tmol::Device::CUDA> small,
    TView<bool, 1, tmol::Device::CUDA> active,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> trial_f,
    TView<Real, 3, tmol::Device::CUDA> trial_g,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    TView<Real, 1, tmol::Device::CUDA> gd,
    Real c1,
    Real atol,
    int64_t patience,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int const i = blockIdx.x * kLbfgsWarpsPerBlock + (threadIdx.x >> 5);
  if (i >= n_poses || !active[i]) return;

  int first = -1;
  if (lane == 0) {
    Real const fi = f[i];
    Real const c1_gd = c1 * gd[i];
    for (int t = 0; t < n_trials && first < 0; ++t) {
      if (trial_f[i][t] <= fi + c1_gd * alpha[i][t]) first = t;
    }
  }
  first = __shfl_sync(0xffffffffu, first, 0);

  if (first < 0) {
    if (lane < history) rho[i][lane] = Real(0);
    if (lane == 0) {
      shrink[i] = shrink[i] / Real(64);
      small[i] = 0;
    }
    return;
  }

  Real sy_acc = Real(0), ss_acc = Real(0), yy_acc = Real(0);
  for (int k = lane; k < n_dofs; k += 32) {
    Real const tx = trial_x[i][first][k];
    Real const tg = trial_g[i][first][k];
    Real const s = tx - x[i][k];
    Real const y = tg - g[i][k];
    sy_acc += s * y;
    ss_acc += s * s;
    yy_acc += y * y;
    if (history > 0) {
      for (int j = 0; j + 1 < history; ++j) {
        s_hist[i][j][k] = s_hist[i][j + 1][k];
        y_hist[i][j][k] = y_hist[i][j + 1][k];
      }
      s_hist[i][history - 1][k] = s;
      y_hist[i][history - 1][k] = y;
    }
    x[i][k] = tx;
    g[i][k] = tg;
  }

  Real const sy = warp_reduce_sum(sy_acc);
  Real const ss = warp_reduce_sum(ss_acc);
  Real const yy = warp_reduce_sum(yy_acc);

  bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
  if (history > 0) {
    Real const rho_next = (lane + 1 < history) ? rho[i][lane + 1] : Real(0);
    __syncwarp(0xffffffffu);
    if (lane + 1 < history) {
      rho[i][lane] = rho_next;
    } else if (lane == history - 1) {
      rho[i][lane] =
          useful ? Real(1) / (sy > Real(1e-30) ? sy : Real(1e-30)) : Real(0);
    }
  }

  if (lane == 0) {
    shrink[i] = Real(1);
    if (useful) {
      gamma[i] = sy / (yy > Real(1e-30) ? yy : Real(1e-30));
    }
    Real const new_f = trial_f[i][first];
    int64_t const next_small =
        std::abs(new_f - f[i]) <= atol ? (small[i] + 1) : 0;
    small[i] = next_small;
    f[i] = new_f;
    if (next_small >= patience) active[i] = false;
  }
}

template <typename Real, int K>
__device__ __forceinline__ void lbfgs_direction_ring_reg(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 2, tmol::Device::CUDA> pose_scalars,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    int i,
    int lane,
    int n_dofs,
    int history,
    int n_trials,
    int head,
    int len,
    Real gamma_i,
    Real rho_lane) {
  Real g_reg[K];
  Real x_reg[K];
  Real d_reg[K];
#pragma unroll
  for (int c = 0; c < K; ++c) {
    int const k = lane + c * 32;
    if (k < n_dofs) {
      g_reg[c] = g[i][k];
      x_reg[c] = x[i][k];
    } else {
      g_reg[c] = Real(0);
      x_reg[c] = Real(0);
    }
    d_reg[c] = g_reg[c];
  }

  Real a_lane = Real(0);
  bool any_rho = false;
  for (int step = 1; step <= len; ++step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      any_rho = true;
      Real acc = Real(0);
#pragma unroll
      for (int c = 0; c < K; ++c) {
        int const k = lane + c * 32;
        if (k < n_dofs) {
          acc += s_hist[i][slot][k] * d_reg[c];
        }
      }
      Real const a_s = rho_s * warp_reduce_sum(acc);
      if (lane == slot) a_lane = a_s;
#pragma unroll
      for (int c = 0; c < K; ++c) {
        int const k = lane + c * 32;
        if (k < n_dofs) {
          d_reg[c] -= a_s * y_hist[i][slot][k];
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < K; ++c) {
    d_reg[c] *= gamma_i;
  }

  for (int step = len; step >= 1; --step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      Real acc = Real(0);
#pragma unroll
      for (int c = 0; c < K; ++c) {
        int const k = lane + c * 32;
        if (k < n_dofs) {
          acc += y_hist[i][slot][k] * d_reg[c];
        }
      }
      Real const b = rho_s * warp_reduce_sum(acc);
      Real const diff = __shfl_sync(0xffffffffu, a_lane, slot) - b;
#pragma unroll
      for (int c = 0; c < K; ++c) {
        int const k = lane + c * 32;
        if (k < n_dofs) {
          d_reg[c] += s_hist[i][slot][k] * diff;
        }
      }
    }
  }

  Real gdv_acc = Real(0);
  Real local_gmax = Real(1);
#pragma unroll
  for (int c = 0; c < K; ++c) {
    d_reg[c] = -d_reg[c];
    gdv_acc += g_reg[c] * d_reg[c];
    Real const ag = std::abs(g_reg[c]);
    if (ag > local_gmax) local_gmax = ag;
  }
  Real gdv = warp_reduce_sum(gdv_acc);
  if (gdv >= Real(0)) {
    gdv_acc = Real(0);
#pragma unroll
    for (int c = 0; c < K; ++c) {
      d_reg[c] = -g_reg[c];
      gdv_acc += g_reg[c] * d_reg[c];
    }
    gdv = warp_reduce_sum(gdv_acc);
    any_rho = false;
    if (lane == 0) hist_state[1][i] = 0;
  }

  bool const fresh = !any_rho;
  Real const gmax = warp_reduce_max(local_gmax);
  Real const scale = fresh ? (pose_scalars[2][i] / gmax) : Real(1);
  if (lane == 0) pose_scalars[3][i] = gdv;

  Real step = scale;
  for (int t = 0; t < n_trials; ++t) {
    if (lane == 0) alpha[i][t] = step;
#pragma unroll
    for (int c = 0; c < K; ++c) {
      int const k = lane + c * 32;
      if (k < n_dofs) {
        trial_x[i][t][k] = x_reg[c] + step * d_reg[c];
      }
    }
    step *= Real(0.5);
  }
}

template <typename Real>
__global__
__launch_bounds__(kLbfgsBlockThreads) void lbfgs_direction_ring_warp_kernel(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 2, tmol::Device::CUDA> pose_scalars,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int const i = blockIdx.x * kLbfgsWarpsPerBlock + (threadIdx.x >> 5);
  if (i >= n_poses) return;

  Real const rho_lane = (lane < history) ? rho[i][lane] : Real(0);
  Real const gamma_i = pose_scalars[1][i];
  int const raw_len = (history > 0) ? int(hist_state[1][i]) : 0;
  int const len = raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
  int const head = (history > 0)
                       ? ((int(hist_state[0][i]) % history + history) % history)
                       : 0;

  if (n_dofs <= 32) {
    lbfgs_direction_ring_reg<Real, 1>(
        x,
        g,
        s_hist,
        y_hist,
        hist_state,
        pose_scalars,
        trial_x,
        alpha,
        i,
        lane,
        n_dofs,
        history,
        n_trials,
        head,
        len,
        gamma_i,
        rho_lane);
    return;
  }
  if (n_dofs <= 64) {
    lbfgs_direction_ring_reg<Real, 2>(
        x,
        g,
        s_hist,
        y_hist,
        hist_state,
        pose_scalars,
        trial_x,
        alpha,
        i,
        lane,
        n_dofs,
        history,
        n_trials,
        head,
        len,
        gamma_i,
        rho_lane);
    return;
  }
  if (n_dofs <= 128) {
    lbfgs_direction_ring_reg<Real, 4>(
        x,
        g,
        s_hist,
        y_hist,
        hist_state,
        pose_scalars,
        trial_x,
        alpha,
        i,
        lane,
        n_dofs,
        history,
        n_trials,
        head,
        len,
        gamma_i,
        rho_lane);
    return;
  }

  // General warp-coalesced path for n_dofs > 128.
  Real a_lane = Real(0);
  bool any_rho = false;
  for (int k = lane; k < n_dofs; k += 32) {
    trial_x[i][0][k] = g[i][k];
  }
  for (int step = 1; step <= len; ++step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      any_rho = true;
      Real acc = Real(0);
      for (int k = lane; k < n_dofs; k += 32) {
        acc += s_hist[i][slot][k] * trial_x[i][0][k];
      }
      Real const a_s = rho_s * warp_reduce_sum(acc);
      if (lane == slot) a_lane = a_s;
      for (int k = lane; k < n_dofs; k += 32) {
        trial_x[i][0][k] -= a_s * y_hist[i][slot][k];
      }
    }
  }
  for (int k = lane; k < n_dofs; k += 32) {
    trial_x[i][0][k] *= gamma_i;
  }
  for (int step = len; step >= 1; --step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      Real acc = Real(0);
      for (int k = lane; k < n_dofs; k += 32) {
        acc += y_hist[i][slot][k] * trial_x[i][0][k];
      }
      Real const b = rho_s * warp_reduce_sum(acc);
      Real const diff = __shfl_sync(0xffffffffu, a_lane, slot) - b;
      for (int k = lane; k < n_dofs; k += 32) {
        trial_x[i][0][k] += s_hist[i][slot][k] * diff;
      }
    }
  }
  Real gdv_acc = Real(0);
  Real local_gmax = Real(1);
  for (int k = lane; k < n_dofs; k += 32) {
    Real const gk = g[i][k];
    Real const dk = -trial_x[i][0][k];
    trial_x[i][0][k] = dk;
    gdv_acc += gk * dk;
    Real const ag = std::abs(gk);
    if (ag > local_gmax) local_gmax = ag;
  }
  Real gdv = warp_reduce_sum(gdv_acc);
  if (gdv >= Real(0)) {
    gdv_acc = Real(0);
    for (int k = lane; k < n_dofs; k += 32) {
      Real const gk = g[i][k];
      Real const dk = -gk;
      trial_x[i][0][k] = dk;
      gdv_acc += gk * dk;
    }
    gdv = warp_reduce_sum(gdv_acc);
    any_rho = false;
    if (lane == 0) hist_state[1][i] = 0;
  }
  bool const fresh = !any_rho;
  Real const gmax = warp_reduce_max(local_gmax);
  Real const scale = fresh ? (pose_scalars[2][i] / gmax) : Real(1);
  if (lane == 0) pose_scalars[3][i] = gdv;

  for (int t = n_trials - 1; t >= 0; --t) {
    Real factor = Real(1);
    for (int s = 0; s < t; ++s) factor *= Real(0.5);
    Real const step = scale * factor;
    if (lane == 0) alpha[i][t] = step;
    for (int k = lane; k < n_dofs; k += 32) {
      trial_x[i][t][k] = x[i][k] + step * trial_x[i][0][k];
    }
  }
}

template <typename Real>
__global__
__launch_bounds__(kLbfgsBlockThreads) void lbfgs_update_ring_warp_kernel(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 2, tmol::Device::CUDA> pose_scalars,
    TView<int64_t, 1, tmol::Device::CUDA> small,
    TView<bool, 1, tmol::Device::CUDA> active,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> trial_f,
    TView<Real, 3, tmol::Device::CUDA> trial_g,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    Real c1,
    Real atol,
    int64_t patience,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int const i = blockIdx.x * kLbfgsWarpsPerBlock + (threadIdx.x >> 5);
  if (i >= n_poses || !active[i]) return;

  int first = -1;
  if (lane == 0) {
    Real const fi = pose_scalars[0][i];
    Real const c1_gd = c1 * pose_scalars[3][i];
    for (int t = 0; t < n_trials && first < 0; ++t) {
      if (trial_f[i][t] <= fi + c1_gd * alpha[i][t]) first = t;
    }
  }
  first = __shfl_sync(0xffffffffu, first, 0);

  if (first < 0) {
    if (lane == 0) {
      hist_state[1][i] = 0;
      pose_scalars[2][i] = pose_scalars[2][i] / Real(64);
      small[i] = 0;
    }
    return;
  }

  int const slot = (history > 0)
                       ? ((int(hist_state[0][i]) % history + history) % history)
                       : 0;
  Real sy_acc = Real(0), ss_acc = Real(0), yy_acc = Real(0);
  for (int k = lane; k < n_dofs; k += 32) {
    Real const tx = trial_x[i][first][k];
    Real const tg = trial_g[i][first][k];
    Real const s = tx - x[i][k];
    Real const y = tg - g[i][k];
    sy_acc += s * y;
    ss_acc += s * s;
    yy_acc += y * y;
    if (history > 0) {
      s_hist[i][slot][k] = s;
      y_hist[i][slot][k] = y;
    }
    x[i][k] = tx;
    g[i][k] = tg;
  }

  Real const sy = warp_reduce_sum(sy_acc);
  Real const ss = warp_reduce_sum(ss_acc);
  Real const yy = warp_reduce_sum(yy_acc);

  bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
  if (lane == 0) {
    if (history > 0) {
      rho[i][slot] =
          useful ? Real(1) / (sy > Real(1e-30) ? sy : Real(1e-30)) : Real(0);
      hist_state[0][i] = (slot + 1 == history) ? 0 : (slot + 1);
      int const raw_len = int(hist_state[1][i]);
      int const clamped =
          raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
      hist_state[1][i] = (clamped < history) ? (clamped + 1) : history;
    }
    pose_scalars[2][i] = Real(1);
    if (useful) {
      pose_scalars[1][i] = sy / (yy > Real(1e-30) ? yy : Real(1e-30));
    }
    Real const new_f = trial_f[i][first];
    int64_t const next_small =
        std::abs(new_f - pose_scalars[0][i]) <= atol ? (small[i] + 1) : 0;
    small[i] = next_small;
    pose_scalars[0][i] = new_f;
    if (next_small >= patience) active[i] = false;
  }
}

template <typename Real>
std::tuple<
    TPack<Real, 3, tmol::Device::CUDA>,
    TPack<Real, 2, tmol::Device::CUDA>,
    TPack<Real, 1, tmol::Device::CUDA>>
lbfgs_direction_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    int64_t n_trials) {
  int const n_poses = x.size(0);
  int const n_dofs = x.size(1);
  int const history = s_hist.size(1);
  auto trial_x_t =
      TPack<Real, 3, tmol::Device::CUDA>::empty({n_poses, n_trials, n_dofs});
  auto alpha_t = TPack<Real, 2, tmol::Device::CUDA>::empty({n_poses, n_trials});
  auto gd_t = TPack<Real, 1, tmol::Device::CUDA>::empty({n_poses});
  if (n_poses > 0 && n_trials > 0) {
    int const n_blocks =
        (n_poses + kLbfgsWarpsPerBlock - 1) / kLbfgsWarpsPerBlock;
    cudaStream_t stream = tmol::native::current_cuda_stream();
    lbfgs_direction_warp_kernel<Real>
        <<<n_blocks, kLbfgsBlockThreads, 0, stream>>>(
            x,
            g,
            s_hist,
            y_hist,
            rho,
            gamma,
            shrink,
            trial_x_t.view,
            alpha_t.view,
            gd_t.view,
            n_poses,
            n_dofs,
            history,
            int(n_trials));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {trial_x_t, alpha_t, gd_t};
}

template <typename Real>
void lbfgs_update_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 1, tmol::Device::CUDA> f,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    TView<int64_t, 1, tmol::Device::CUDA> small,
    TView<bool, 1, tmol::Device::CUDA> active,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> trial_f,
    TView<Real, 3, tmol::Device::CUDA> trial_g,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    TView<Real, 1, tmol::Device::CUDA> gd,
    Real c1,
    Real atol,
    int64_t patience) {
  int const n_poses = x.size(0);
  int const n_dofs = x.size(1);
  int const history = s_hist.size(1);
  int const n_trials = trial_f.size(1);
  if (n_poses == 0) return;
  int const n_blocks =
      (n_poses + kLbfgsWarpsPerBlock - 1) / kLbfgsWarpsPerBlock;
  cudaStream_t stream = tmol::native::current_cuda_stream();
  lbfgs_update_warp_kernel<Real><<<n_blocks, kLbfgsBlockThreads, 0, stream>>>(
      x,
      f,
      g,
      s_hist,
      y_hist,
      rho,
      gamma,
      shrink,
      small,
      active,
      trial_x,
      trial_f,
      trial_g,
      alpha,
      gd,
      c1,
      atol,
      patience,
      n_poses,
      n_dofs,
      history,
      n_trials);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Real>
void lbfgs_direction_ring_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 2, tmol::Device::CUDA> pose_scalars,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> alpha) {
  int const n_poses = x.size(0);
  int const n_dofs = x.size(1);
  int const history = s_hist.size(1);
  int const n_trials = trial_x.size(1);
  if (n_poses > 0 && n_trials > 0) {
    int const n_blocks =
        (n_poses + kLbfgsWarpsPerBlock - 1) / kLbfgsWarpsPerBlock;
    cudaStream_t stream = tmol::native::current_cuda_stream();
    lbfgs_direction_ring_warp_kernel<Real>
        <<<n_blocks, kLbfgsBlockThreads, 0, stream>>>(
            x,
            g,
            s_hist,
            y_hist,
            rho,
            hist_state,
            pose_scalars,
            trial_x,
            alpha,
            n_poses,
            n_dofs,
            history,
            n_trials);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <typename Real>
void lbfgs_update_ring_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 2, tmol::Device::CUDA> pose_scalars,
    TView<int64_t, 1, tmol::Device::CUDA> small,
    TView<bool, 1, tmol::Device::CUDA> active,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> trial_f,
    TView<Real, 3, tmol::Device::CUDA> trial_g,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    Real c1,
    Real atol,
    int64_t patience) {
  int const n_poses = x.size(0);
  int const n_dofs = x.size(1);
  int const history = s_hist.size(1);
  int const n_trials = trial_f.size(1);
  if (n_poses == 0) return;
  int const n_blocks =
      (n_poses + kLbfgsWarpsPerBlock - 1) / kLbfgsWarpsPerBlock;
  cudaStream_t stream = tmol::native::current_cuda_stream();
  lbfgs_update_ring_warp_kernel<Real>
      <<<n_blocks, kLbfgsBlockThreads, 0, stream>>>(
          x,
          g,
          s_hist,
          y_hist,
          rho,
          hist_state,
          pose_scalars,
          small,
          active,
          trial_x,
          trial_f,
          trial_g,
          alpha,
          c1,
          atol,
          patience,
          n_poses,
          n_dofs,
          history,
          n_trials);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void greedy_diverse_mask_kernel(
    bool const* __restrict__ too_close,
    bool* __restrict__ kept,
    uint8_t* __restrict__ rejected,
    int64_t n) {
  int const tid = threadIdx.x;
  int const stride = blockDim.x;
  for (int64_t i = 0; i < n; ++i) {
    if (rejected[i]) {
      continue;
    }
    if (tid == 0) {
      kept[i] = true;
    }
    bool const* row = too_close + i * n;
    for (int64_t j = i + 1 + tid; j < n; j += stride) {
      if (!rejected[j] && row[j]) {
        rejected[j] = 1;
      }
    }
    __syncthreads();
  }
}

}  // namespace

#define TMOL_DEFINE_CUDA_LBFGS(Real)                                          \
  template <>                                                                 \
  std::tuple<                                                                 \
      TPack<Real, 3, tmol::Device::CUDA>,                                     \
      TPack<Real, 2, tmol::Device::CUDA>,                                     \
      TPack<Real, 1, tmol::Device::CUDA>>                                     \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>::  \
      direction(                                                              \
          ContextManager&,                                                    \
          TView<Real, 2, tmol::Device::CUDA> x,                               \
          TView<Real, 2, tmol::Device::CUDA> g,                               \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                          \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                          \
          TView<Real, 2, tmol::Device::CUDA> rho,                             \
          TView<Real, 1, tmol::Device::CUDA> gamma,                           \
          TView<Real, 1, tmol::Device::CUDA> shrink,                          \
          int64_t n_trials) {                                                 \
    return lbfgs_direction_cuda<Real>(                                        \
        x, g, s_hist, y_hist, rho, gamma, shrink, n_trials);                  \
  }                                                                           \
                                                                              \
  template <>                                                                 \
  void                                                                        \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>::  \
      update(                                                                 \
          ContextManager&,                                                    \
          TView<Real, 2, tmol::Device::CUDA> x,                               \
          TView<Real, 1, tmol::Device::CUDA> f,                               \
          TView<Real, 2, tmol::Device::CUDA> g,                               \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                          \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                          \
          TView<Real, 2, tmol::Device::CUDA> rho,                             \
          TView<Real, 1, tmol::Device::CUDA> gamma,                           \
          TView<Real, 1, tmol::Device::CUDA> shrink,                          \
          TView<int64_t, 1, tmol::Device::CUDA> small,                        \
          TView<bool, 1, tmol::Device::CUDA> active,                          \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                         \
          TView<Real, 2, tmol::Device::CUDA> trial_f,                         \
          TView<Real, 3, tmol::Device::CUDA> trial_g,                         \
          TView<Real, 2, tmol::Device::CUDA> alpha,                           \
          TView<Real, 1, tmol::Device::CUDA> gd,                              \
          Real c1,                                                            \
          Real atol,                                                          \
          int64_t patience) {                                                 \
    lbfgs_update_cuda<Real>(                                                  \
        x,                                                                    \
        f,                                                                    \
        g,                                                                    \
        s_hist,                                                               \
        y_hist,                                                               \
        rho,                                                                  \
        gamma,                                                                \
        shrink,                                                               \
        small,                                                                \
        active,                                                               \
        trial_x,                                                              \
        trial_f,                                                              \
        trial_g,                                                              \
        alpha,                                                                \
        gd,                                                                   \
        c1,                                                                   \
        atol,                                                                 \
        patience);                                                            \
  }                                                                           \
                                                                              \
  template <>                                                                 \
  void                                                                        \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>::  \
      direction_ring(                                                         \
          ContextManager&,                                                    \
          TView<Real, 2, tmol::Device::CUDA> x,                               \
          TView<Real, 2, tmol::Device::CUDA> g,                               \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                          \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                          \
          TView<Real, 2, tmol::Device::CUDA> rho,                             \
          TView<int32_t, 2, tmol::Device::CUDA> hist_state,                   \
          TView<Real, 2, tmol::Device::CUDA> pose_scalars,                    \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                         \
          TView<Real, 2, tmol::Device::CUDA> alpha) {                         \
    lbfgs_direction_ring_cuda<Real>(                                          \
        x, g, s_hist, y_hist, rho, hist_state, pose_scalars, trial_x, alpha); \
  }                                                                           \
                                                                              \
  template <>                                                                 \
  void                                                                        \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>::  \
      update_ring(                                                            \
          ContextManager&,                                                    \
          TView<Real, 2, tmol::Device::CUDA> x,                               \
          TView<Real, 2, tmol::Device::CUDA> g,                               \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                          \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                          \
          TView<Real, 2, tmol::Device::CUDA> rho,                             \
          TView<int32_t, 2, tmol::Device::CUDA> hist_state,                   \
          TView<Real, 2, tmol::Device::CUDA> pose_scalars,                    \
          TView<int64_t, 1, tmol::Device::CUDA> small,                        \
          TView<bool, 1, tmol::Device::CUDA> active,                          \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                         \
          TView<Real, 2, tmol::Device::CUDA> trial_f,                         \
          TView<Real, 3, tmol::Device::CUDA> trial_g,                         \
          TView<Real, 2, tmol::Device::CUDA> alpha,                           \
          Real c1,                                                            \
          Real atol,                                                          \
          int64_t patience) {                                                 \
    lbfgs_update_ring_cuda<Real>(                                             \
        x,                                                                    \
        g,                                                                    \
        s_hist,                                                               \
        y_hist,                                                               \
        rho,                                                                  \
        hist_state,                                                           \
        pose_scalars,                                                         \
        small,                                                                \
        active,                                                               \
        trial_x,                                                              \
        trial_f,                                                              \
        trial_g,                                                              \
        alpha,                                                                \
        c1,                                                                   \
        atol,                                                                 \
        patience);                                                            \
  }

TMOL_DEFINE_CUDA_LBFGS(float)
TMOL_DEFINE_CUDA_LBFGS(double)
#undef TMOL_DEFINE_CUDA_LBFGS

template <>
TPack<bool, 1, tmol::Device::CUDA>
DiversityDispatch<tmol::Device::CUDA>::greedy_diverse_mask(
    ContextManager&, TView<bool, 2, tmol::Device::CUDA> too_close) {
  int64_t const n = too_close.size(0);
  auto kept = TPack<bool, 1, tmol::Device::CUDA>::zeros({n});
  if (n == 0) {
    return kept;
  }
  auto rejected = TPack<uint8_t, 1, tmol::Device::CUDA>::zeros({n});
  cudaStream_t stream = tmol::native::current_cuda_stream();
  constexpr int kThreads = 256;
  greedy_diverse_mask_kernel<<<1, kThreads, 0, stream>>>(
      too_close.data(), kept.view.data(), rejected.view.data(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return kept;
}

}  // namespace dock
}  // namespace tmol
