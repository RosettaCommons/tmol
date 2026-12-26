#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/dock/lbfgs_compiled.hh>

namespace tmol {
namespace dock {

namespace {

constexpr int kLbfgsMaxWarpsPerBlock = 4;
constexpr int kLbfgsMaxBlockThreads = kLbfgsMaxWarpsPerBlock * 32;

inline int lbfgs_warps_per_block(int n_poses) {
  if (n_poses <= 256) return 1;
  if (n_poses <= 1024) return 2;
  return kLbfgsMaxWarpsPerBlock;
}

template <typename T>
struct Strided1D {
  T* __restrict__ data;
  int64_t s0;

  __host__ __device__ __forceinline__ T& operator[](int64_t i) const {
    return data[i * s0];
  }
};

template <typename T>
struct Strided2D {
  T* __restrict__ data;
  int64_t s0;
  int64_t s1;

  __host__ __device__ __forceinline__ T* row(int64_t i) const {
    return data + i * s0;
  }
  __host__ __device__ __forceinline__ T& at(int64_t i, int64_t j) const {
    return data[i * s0 + j * s1];
  }
};

template <typename T>
struct Strided3D {
  T* __restrict__ data;
  int64_t s0;
  int64_t s1;
  int64_t s2;

  __host__ __device__ __forceinline__ T* plane(int64_t i) const {
    return data + i * s0;
  }
};

template <typename T>
inline Strided1D<T> make_strided(TView<T, 1, tmol::Device::CUDA> v) {
  return {v.data(), v.stride(0)};
}

template <typename T>
inline Strided2D<T> make_strided(TView<T, 2, tmol::Device::CUDA> v) {
  return {v.data(), v.stride(0), v.stride(1)};
}

template <typename T>
inline Strided3D<T> make_strided(TView<T, 3, tmol::Device::CUDA> v) {
  return {v.data(), v.stride(0), v.stride(1), v.stride(2)};
}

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
__device__ __forceinline__ Real scale_pow2_neg(Real scale, int t) {
  if constexpr (std::is_same_v<Real, float>) {
    return ldexpf(scale, -t);
  } else {
    return ldexp(scale, -t);
  }
}

// Unified L-BFGS direction kernel for both legacy (hist_state.data == nullptr)
// and ring-buffer state. K in {1, 2, 4} keeps up to 32*K DOFs register-resident
// across the two-loop recursion; K == 0 handles arbitrary n_dofs using
// trial_x[i][0] as scratch.
template <typename Real, int K>
__global__
__launch_bounds__(kLbfgsMaxBlockThreads) void lbfgs_direction_warp_kernel(
    Strided2D<Real> x,
    Strided2D<Real> g,
    Strided3D<Real> s_hist,
    Strided3D<Real> y_hist,
    Strided2D<Real> rho,
    Strided2D<int32_t> hist_state,
    Strided1D<Real> gamma,
    Strided1D<Real> shrink,
    Strided1D<Real> gd_out,
    Strided3D<Real> trial_x,
    Strided2D<Real> alpha,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int64_t const pose =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (pose >= n_poses) return;
  int const i = static_cast<int>(pose);

  bool const is_ring = (hist_state.data != nullptr);
  Real* __restrict__ const rho_i = rho.row(i);
  int64_t const rho_s1 = rho.s1;
  Real const rho_lane = (lane < history) ? rho_i[lane * rho_s1] : Real(0);
  Real const gamma_i = gamma[i];

  int len = history;
  int head = history;
  if (is_ring) {
    int const raw_len = (history > 0) ? int(hist_state.at(1, i)) : 0;
    len = raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
    head = (history > 0)
               ? ((int(hist_state.at(0, i)) % history + history) % history)
               : 0;
  }

  Real const* __restrict__ const x_i = x.row(i);
  int64_t const x_s1 = x.s1;
  Real const* __restrict__ const g_i = g.row(i);
  int64_t const g_s1 = g.s1;
  Real const* __restrict__ const s_i = s_hist.plane(i);
  int64_t const s_s1 = s_hist.s1;
  int64_t const s_s2 = s_hist.s2;
  Real const* __restrict__ const y_i = y_hist.plane(i);
  int64_t const y_s1 = y_hist.s1;
  int64_t const y_s2 = y_hist.s2;
  Real* __restrict__ const tx_i = trial_x.plane(i);
  int64_t const tx_s1 = trial_x.s1;
  int64_t const tx_s2 = trial_x.s2;
  Real* __restrict__ const alpha_i = alpha.row(i);
  int64_t const alpha_s1 = alpha.s1;

  Real a_lane = Real(0);
  bool any_rho = false;

  if constexpr (K > 0) {
    Real g_reg[K];
    Real x_reg[K];
    Real d_reg[K];
#pragma unroll
    for (int c = 0; c < K; ++c) {
      int const k = lane + c * 32;
      if (k < n_dofs) {
        g_reg[c] = g_i[k * g_s1];
        x_reg[c] = x_i[k * x_s1];
      } else {
        g_reg[c] = Real(0);
        x_reg[c] = Real(0);
      }
      d_reg[c] = g_reg[c];
    }

    for (int step = 1; step <= len; ++step) {
      int slot = head - step;
      if (slot < 0) slot += history;
      Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
      if (rho_s != Real(0)) {
        any_rho = true;
        Real const* __restrict__ const s_slot = s_i + slot * s_s1;
        Real const* __restrict__ const y_slot = y_i + slot * y_s1;
        Real acc = Real(0);
#pragma unroll
        for (int c = 0; c < K; ++c) {
          int const k = lane + c * 32;
          if (k < n_dofs) {
            acc += s_slot[k * s_s2] * d_reg[c];
          }
        }
        Real const a_s = rho_s * warp_reduce_sum(acc);
        if (lane == slot) a_lane = a_s;
#pragma unroll
        for (int c = 0; c < K; ++c) {
          int const k = lane + c * 32;
          if (k < n_dofs) {
            d_reg[c] -= a_s * y_slot[k * y_s2];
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
        Real const* __restrict__ const s_slot = s_i + slot * s_s1;
        Real const* __restrict__ const y_slot = y_i + slot * y_s1;
        Real acc = Real(0);
#pragma unroll
        for (int c = 0; c < K; ++c) {
          int const k = lane + c * 32;
          if (k < n_dofs) {
            acc += y_slot[k * y_s2] * d_reg[c];
          }
        }
        Real const b = rho_s * warp_reduce_sum(acc);
        Real const diff = __shfl_sync(0xffffffffu, a_lane, slot) - b;
#pragma unroll
        for (int c = 0; c < K; ++c) {
          int const k = lane + c * 32;
          if (k < n_dofs) {
            d_reg[c] += s_slot[k * s_s2] * diff;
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
      if (is_ring) {
        if (lane == 0) hist_state.at(1, i) = 0;
      } else {
        if (lane < history) rho_i[lane * rho_s1] = Real(0);
      }
    }

    Real const gmax = warp_reduce_max(local_gmax);
    Real const scale = (!any_rho) ? (shrink[i] / gmax) : Real(1);
    if (lane == 0) gd_out[i] = gdv;

    Real step = scale;
    for (int t = 0; t < n_trials; ++t) {
      if (lane == 0) alpha_i[t * alpha_s1] = step;
      Real* __restrict__ const tx_t = tx_i + t * tx_s1;
#pragma unroll
      for (int c = 0; c < K; ++c) {
        int const k = lane + c * 32;
        if (k < n_dofs) {
          tx_t[k * tx_s2] = x_reg[c] + step * d_reg[c];
        }
      }
      step *= Real(0.5);
    }
  } else {
    for (int k = lane; k < n_dofs; k += 32) {
      tx_i[k * tx_s2] = g_i[k * g_s1];
    }
    for (int step = 1; step <= len; ++step) {
      int slot = head - step;
      if (slot < 0) slot += history;
      Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
      if (rho_s != Real(0)) {
        any_rho = true;
        Real const* __restrict__ const s_slot = s_i + slot * s_s1;
        Real const* __restrict__ const y_slot = y_i + slot * y_s1;
        Real acc = Real(0);
        for (int k = lane; k < n_dofs; k += 32) {
          acc += s_slot[k * s_s2] * tx_i[k * tx_s2];
        }
        Real const a_s = rho_s * warp_reduce_sum(acc);
        if (lane == slot) a_lane = a_s;
        for (int k = lane; k < n_dofs; k += 32) {
          tx_i[k * tx_s2] -= a_s * y_slot[k * y_s2];
        }
      }
    }
    for (int k = lane; k < n_dofs; k += 32) {
      tx_i[k * tx_s2] *= gamma_i;
    }
    for (int step = len; step >= 1; --step) {
      int slot = head - step;
      if (slot < 0) slot += history;
      Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
      if (rho_s != Real(0)) {
        Real const* __restrict__ const s_slot = s_i + slot * s_s1;
        Real const* __restrict__ const y_slot = y_i + slot * y_s1;
        Real acc = Real(0);
        for (int k = lane; k < n_dofs; k += 32) {
          acc += y_slot[k * y_s2] * tx_i[k * tx_s2];
        }
        Real const b = rho_s * warp_reduce_sum(acc);
        Real const diff = __shfl_sync(0xffffffffu, a_lane, slot) - b;
        for (int k = lane; k < n_dofs; k += 32) {
          tx_i[k * tx_s2] += s_slot[k * s_s2] * diff;
        }
      }
    }
    Real gdv_acc = Real(0);
    Real local_gmax = Real(1);
    for (int k = lane; k < n_dofs; k += 32) {
      Real const gk = g_i[k * g_s1];
      Real const dk = -tx_i[k * tx_s2];
      tx_i[k * tx_s2] = dk;
      gdv_acc += gk * dk;
      Real const ag = std::abs(gk);
      if (ag > local_gmax) local_gmax = ag;
    }
    Real gdv = warp_reduce_sum(gdv_acc);
    if (gdv >= Real(0)) {
      gdv_acc = Real(0);
      for (int k = lane; k < n_dofs; k += 32) {
        Real const gk = g_i[k * g_s1];
        Real const dk = -gk;
        tx_i[k * tx_s2] = dk;
        gdv_acc += gk * dk;
      }
      gdv = warp_reduce_sum(gdv_acc);
      any_rho = false;
      if (is_ring) {
        if (lane == 0) hist_state.at(1, i) = 0;
      } else {
        if (lane < history) rho_i[lane * rho_s1] = Real(0);
      }
    }
    Real const gmax = warp_reduce_max(local_gmax);
    Real const scale = (!any_rho) ? (shrink[i] / gmax) : Real(1);
    if (lane == 0) gd_out[i] = gdv;

    for (int t = n_trials - 1; t >= 0; --t) {
      Real const step = scale_pow2_neg(scale, t);
      if (lane == 0) alpha_i[t * alpha_s1] = step;
      Real* __restrict__ const tx_t = tx_i + t * tx_s1;
      for (int k = lane; k < n_dofs; k += 32) {
        tx_t[k * tx_s2] = x_i[k * x_s1] + step * tx_i[k * tx_s2];
      }
    }
  }
}

template <typename Real, bool Ring>
__global__
__launch_bounds__(kLbfgsMaxBlockThreads) void lbfgs_update_warp_kernel(
    Strided2D<Real> x,
    Strided1D<Real> f,
    Strided2D<Real> g,
    Strided3D<Real> s_hist,
    Strided3D<Real> y_hist,
    Strided2D<Real> rho,
    Strided2D<int32_t> hist_state,
    Strided1D<Real> gamma,
    Strided1D<Real> shrink,
    Strided1D<Real> gd,
    Strided1D<int64_t> small,
    Strided1D<bool> active,
    Strided3D<Real> trial_x,
    Strided2D<Real> trial_f,
    Strided3D<Real> trial_g,
    Strided2D<Real> alpha,
    Real c1,
    Real atol,
    int64_t patience,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int64_t const pose =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (pose >= n_poses) return;
  int const i = static_cast<int>(pose);
  if (!active[i]) return;

  Real const* __restrict__ const tf_i = trial_f.row(i);
  int64_t const tf_s1 = trial_f.s1;
  Real const* __restrict__ const alpha_i = alpha.row(i);
  int64_t const alpha_s1 = alpha.s1;

  int first = -1;
  if (lane == 0) {
    Real const fi = f[i];
    Real const c1_gd = c1 * gd[i];
    for (int t = 0; t < n_trials && first < 0; ++t) {
      if (tf_i[t * tf_s1] <= fi + c1_gd * alpha_i[t * alpha_s1]) first = t;
    }
  }
  first = __shfl_sync(0xffffffffu, first, 0);

  Real* __restrict__ const rho_i = rho.row(i);
  int64_t const rho_s1 = rho.s1;

  if (first < 0) {
    if constexpr (Ring) {
      if (lane == 0) hist_state.at(1, i) = 0;
    } else {
      if (lane < history) rho_i[lane * rho_s1] = Real(0);
    }
    if (lane == 0) {
      shrink[i] = shrink[i] / Real(64);
      small[i] = 0;
    }
    return;
  }

  int const slot =
      (Ring && history > 0)
          ? ((int(hist_state.at(0, i)) % history + history) % history)
          : 0;

  Real* __restrict__ const x_i = x.row(i);
  int64_t const x_s1 = x.s1;
  Real* __restrict__ const g_i = g.row(i);
  int64_t const g_s1 = g.s1;
  Real const* __restrict__ const tx_first =
      trial_x.plane(i) + first * trial_x.s1;
  int64_t const tx_s2 = trial_x.s2;
  Real const* __restrict__ const tg_first =
      trial_g.plane(i) + first * trial_g.s1;
  int64_t const tg_s2 = trial_g.s2;
  Real* __restrict__ const s_i = s_hist.plane(i);
  int64_t const s_s1 = s_hist.s1;
  int64_t const s_s2 = s_hist.s2;
  Real* __restrict__ const y_i = y_hist.plane(i);
  int64_t const y_s1 = y_hist.s1;
  int64_t const y_s2 = y_hist.s2;

  Real sy_acc = Real(0), ss_acc = Real(0), yy_acc = Real(0);
  if constexpr (Ring) {
    Real* __restrict__ const s_slot = s_i + slot * s_s1;
    Real* __restrict__ const y_slot = y_i + slot * y_s1;
    for (int k = lane; k < n_dofs; k += 32) {
      Real const tx = tx_first[k * tx_s2];
      Real const tg = tg_first[k * tg_s2];
      Real const s = tx - x_i[k * x_s1];
      Real const y = tg - g_i[k * g_s1];
      sy_acc += s * y;
      ss_acc += s * s;
      yy_acc += y * y;
      if (history > 0) {
        s_slot[k * s_s2] = s;
        y_slot[k * y_s2] = y;
      }
      x_i[k * x_s1] = tx;
      g_i[k * g_s1] = tg;
    }
  } else {
    for (int k = lane; k < n_dofs; k += 32) {
      Real const tx = tx_first[k * tx_s2];
      Real const tg = tg_first[k * tg_s2];
      Real const s = tx - x_i[k * x_s1];
      Real const y = tg - g_i[k * g_s1];
      x_i[k * x_s1] = tx;
      g_i[k * g_s1] = tg;
      sy_acc += s * y;
      ss_acc += s * s;
      yy_acc += y * y;
      if (history > 0) {
        Real* __restrict__ s_col = s_i + k * s_s2;
        Real* __restrict__ y_col = y_i + k * y_s2;
        for (int j = 0; j + 1 < history; ++j) {
          s_col[j * s_s1] = s_col[(j + 1) * s_s1];
          y_col[j * y_s1] = y_col[(j + 1) * y_s1];
        }
        s_col[(history - 1) * s_s1] = s;
        y_col[(history - 1) * y_s1] = y;
      }
    }
  }

  Real const sy = warp_reduce_sum(sy_acc);
  Real const ss = warp_reduce_sum(ss_acc);
  Real const yy = warp_reduce_sum(yy_acc);

  bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
  Real const rho_val =
      useful ? Real(1) / (sy > Real(1e-30) ? sy : Real(1e-30)) : Real(0);

  if constexpr (!Ring) {
    if (history > 0) {
      Real const rho_next =
          (lane + 1 < history) ? rho_i[(lane + 1) * rho_s1] : Real(0);
      __syncwarp(0xffffffffu);
      if (lane + 1 < history) {
        rho_i[lane * rho_s1] = rho_next;
      } else if (lane == history - 1) {
        rho_i[lane * rho_s1] = rho_val;
      }
    }
  }

  if (lane == 0) {
    if constexpr (Ring) {
      if (history > 0) {
        rho_i[slot * rho_s1] = rho_val;
        hist_state.at(0, i) = (slot + 1 == history) ? 0 : (slot + 1);
        int const raw_len = int(hist_state.at(1, i));
        int const clamped =
            raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
        hist_state.at(1, i) = (clamped < history) ? (clamped + 1) : history;
      }
    }
    shrink[i] = Real(1);
    if (useful) {
      gamma[i] = sy / (yy > Real(1e-30) ? yy : Real(1e-30));
    }
    Real const new_f = tf_i[first * tf_s1];
    int64_t const next_small =
        std::abs(new_f - f[i]) <= atol ? (small[i] + 1) : 0;
    small[i] = next_small;
    f[i] = new_f;
    if (next_small >= patience) active[i] = false;
  }
}

template <typename Real>
void launch_lbfgs_direction_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    TView<Real, 1, tmol::Device::CUDA> gd_out,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    int n_trials) {
  int const n_poses = int(x.size(0));
  int const n_dofs = int(x.size(1));
  int const history = int(s_hist.size(1));
  if (n_poses <= 0 || n_trials <= 0) return;
  int const warps_per_block = lbfgs_warps_per_block(n_poses);
  int const threads = warps_per_block * 32;
  unsigned int const n_blocks = static_cast<unsigned int>(
      (int64_t(n_poses) + warps_per_block - 1) / warps_per_block);
  cudaStream_t stream = tmol::native::current_cuda_stream();
  auto launch = [&](auto k_tag) {
    constexpr int K = decltype(k_tag)::value;
    lbfgs_direction_warp_kernel<Real, K><<<n_blocks, threads, 0, stream>>>(
        make_strided(x),
        make_strided(g),
        make_strided(s_hist),
        make_strided(y_hist),
        make_strided(rho),
        make_strided(hist_state),
        make_strided(gamma),
        make_strided(shrink),
        make_strided(gd_out),
        make_strided(trial_x),
        make_strided(alpha),
        n_poses,
        n_dofs,
        history,
        n_trials);
  };
  if (n_dofs <= 32) {
    launch(std::integral_constant<int, 1>{});
  } else if (n_dofs <= 64) {
    launch(std::integral_constant<int, 2>{});
  } else if (n_dofs <= 128) {
    launch(std::integral_constant<int, 4>{});
  } else {
    launch(std::integral_constant<int, 0>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Real, bool Ring>
void launch_lbfgs_update_cuda(
    TView<Real, 2, tmol::Device::CUDA> x,
    TView<Real, 1, tmol::Device::CUDA> f,
    TView<Real, 2, tmol::Device::CUDA> g,
    TView<Real, 3, tmol::Device::CUDA> s_hist,
    TView<Real, 3, tmol::Device::CUDA> y_hist,
    TView<Real, 2, tmol::Device::CUDA> rho,
    TView<int32_t, 2, tmol::Device::CUDA> hist_state,
    TView<Real, 1, tmol::Device::CUDA> gamma,
    TView<Real, 1, tmol::Device::CUDA> shrink,
    TView<Real, 1, tmol::Device::CUDA> gd,
    TView<int64_t, 1, tmol::Device::CUDA> small,
    TView<bool, 1, tmol::Device::CUDA> active,
    TView<Real, 3, tmol::Device::CUDA> trial_x,
    TView<Real, 2, tmol::Device::CUDA> trial_f,
    TView<Real, 3, tmol::Device::CUDA> trial_g,
    TView<Real, 2, tmol::Device::CUDA> alpha,
    Real c1,
    Real atol,
    int64_t patience) {
  int const n_poses = int(x.size(0));
  int const n_dofs = int(x.size(1));
  int const history = int(s_hist.size(1));
  int const n_trials = int(trial_f.size(1));
  if (n_poses <= 0) return;
  int const warps_per_block = lbfgs_warps_per_block(n_poses);
  int const threads = warps_per_block * 32;
  unsigned int const n_blocks = static_cast<unsigned int>(
      (int64_t(n_poses) + warps_per_block - 1) / warps_per_block);
  cudaStream_t stream = tmol::native::current_cuda_stream();
  lbfgs_update_warp_kernel<Real, Ring><<<n_blocks, threads, 0, stream>>>(
      make_strided(x),
      make_strided(f),
      make_strided(g),
      make_strided(s_hist),
      make_strided(y_hist),
      make_strided(rho),
      make_strided(hist_state),
      make_strided(gamma),
      make_strided(shrink),
      make_strided(gd),
      make_strided(small),
      make_strided(active),
      make_strided(trial_x),
      make_strided(trial_f),
      make_strided(trial_g),
      make_strided(alpha),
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
    uint8_t* __restrict__ global_rejected,
    int64_t n) {
  extern __shared__ uint8_t s_rejected[];
  uint8_t* rejected = global_rejected ? global_rejected : s_rejected;
  int const tid = threadIdx.x;
  int const stride = blockDim.x;
  for (int64_t j = tid; j < n; j += stride) {
    kept[j] = false;
    rejected[j] = 0;
  }
  __syncthreads();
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

#define TMOL_DEFINE_CUDA_LBFGS(Real)                                         \
  template <>                                                                \
  std::tuple<                                                                \
      TPack<Real, 3, tmol::Device::CUDA>,                                    \
      TPack<Real, 2, tmol::Device::CUDA>,                                    \
      TPack<Real, 1, tmol::Device::CUDA>>                                    \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>:: \
      direction(                                                             \
          ContextManager&,                                                   \
          TView<Real, 2, tmol::Device::CUDA> x,                              \
          TView<Real, 2, tmol::Device::CUDA> g,                              \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                         \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                         \
          TView<Real, 2, tmol::Device::CUDA> rho,                            \
          TView<Real, 1, tmol::Device::CUDA> gamma,                          \
          TView<Real, 1, tmol::Device::CUDA> shrink,                         \
          int64_t n_trials) {                                                \
    int const n_poses = int(x.size(0));                                      \
    int const n_dofs = int(x.size(1));                                       \
    auto trial_x_t = TPack<Real, 3, tmol::Device::CUDA>::empty(              \
        {n_poses, int(n_trials), n_dofs});                                   \
    auto alpha_t =                                                           \
        TPack<Real, 2, tmol::Device::CUDA>::empty({n_poses, int(n_trials)}); \
    auto gd_t = TPack<Real, 1, tmol::Device::CUDA>::empty({n_poses});        \
    launch_lbfgs_direction_cuda<Real>(                                       \
        x,                                                                   \
        g,                                                                   \
        s_hist,                                                              \
        y_hist,                                                              \
        rho,                                                                 \
        TView<int32_t, 2, tmol::Device::CUDA>(),                             \
        gamma,                                                               \
        shrink,                                                              \
        gd_t.view,                                                           \
        trial_x_t.view,                                                      \
        alpha_t.view,                                                        \
        int(n_trials));                                                      \
    return {trial_x_t, alpha_t, gd_t};                                       \
  }                                                                          \
                                                                             \
  template <>                                                                \
  void                                                                       \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>:: \
      update(                                                                \
          ContextManager&,                                                   \
          TView<Real, 2, tmol::Device::CUDA> x,                              \
          TView<Real, 1, tmol::Device::CUDA> f,                              \
          TView<Real, 2, tmol::Device::CUDA> g,                              \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                         \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                         \
          TView<Real, 2, tmol::Device::CUDA> rho,                            \
          TView<Real, 1, tmol::Device::CUDA> gamma,                          \
          TView<Real, 1, tmol::Device::CUDA> shrink,                         \
          TView<int64_t, 1, tmol::Device::CUDA> small,                       \
          TView<bool, 1, tmol::Device::CUDA> active,                         \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                        \
          TView<Real, 2, tmol::Device::CUDA> trial_f,                        \
          TView<Real, 3, tmol::Device::CUDA> trial_g,                        \
          TView<Real, 2, tmol::Device::CUDA> alpha,                          \
          TView<Real, 1, tmol::Device::CUDA> gd,                             \
          Real c1,                                                           \
          Real atol,                                                         \
          int64_t patience) {                                                \
    launch_lbfgs_update_cuda<Real, false>(                                   \
        x,                                                                   \
        f,                                                                   \
        g,                                                                   \
        s_hist,                                                              \
        y_hist,                                                              \
        rho,                                                                 \
        TView<int32_t, 2, tmol::Device::CUDA>(),                             \
        gamma,                                                               \
        shrink,                                                              \
        gd,                                                                  \
        small,                                                               \
        active,                                                              \
        trial_x,                                                             \
        trial_f,                                                             \
        trial_g,                                                             \
        alpha,                                                               \
        c1,                                                                  \
        atol,                                                                \
        patience);                                                           \
  }                                                                          \
                                                                             \
  template <>                                                                \
  void                                                                       \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>:: \
      direction_ring(                                                        \
          ContextManager&,                                                   \
          TView<Real, 2, tmol::Device::CUDA> x,                              \
          TView<Real, 2, tmol::Device::CUDA> g,                              \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                         \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                         \
          TView<Real, 2, tmol::Device::CUDA> rho,                            \
          TView<int32_t, 2, tmol::Device::CUDA> hist_state,                  \
          TView<Real, 2, tmol::Device::CUDA> pose_scalars,                   \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                        \
          TView<Real, 2, tmol::Device::CUDA> alpha) {                        \
    launch_lbfgs_direction_cuda<Real>(                                       \
        x,                                                                   \
        g,                                                                   \
        s_hist,                                                              \
        y_hist,                                                              \
        rho,                                                                 \
        hist_state,                                                          \
        pose_scalars.slice_one(0, 1),                                        \
        pose_scalars.slice_one(0, 2),                                        \
        pose_scalars.slice_one(0, 3),                                        \
        trial_x,                                                             \
        alpha,                                                               \
        int(trial_x.size(1)));                                               \
  }                                                                          \
                                                                             \
  template <>                                                                \
  void                                                                       \
  LBFGSDispatch<score::common::DeviceOperations, tmol::Device::CUDA, Real>:: \
      update_ring(                                                           \
          ContextManager&,                                                   \
          TView<Real, 2, tmol::Device::CUDA> x,                              \
          TView<Real, 2, tmol::Device::CUDA> g,                              \
          TView<Real, 3, tmol::Device::CUDA> s_hist,                         \
          TView<Real, 3, tmol::Device::CUDA> y_hist,                         \
          TView<Real, 2, tmol::Device::CUDA> rho,                            \
          TView<int32_t, 2, tmol::Device::CUDA> hist_state,                  \
          TView<Real, 2, tmol::Device::CUDA> pose_scalars,                   \
          TView<int64_t, 1, tmol::Device::CUDA> small,                       \
          TView<bool, 1, tmol::Device::CUDA> active,                         \
          TView<Real, 3, tmol::Device::CUDA> trial_x,                        \
          TView<Real, 2, tmol::Device::CUDA> trial_f,                        \
          TView<Real, 3, tmol::Device::CUDA> trial_g,                        \
          TView<Real, 2, tmol::Device::CUDA> alpha,                          \
          Real c1,                                                           \
          Real atol,                                                         \
          int64_t patience) {                                                \
    launch_lbfgs_update_cuda<Real, true>(                                    \
        x,                                                                   \
        pose_scalars.slice_one(0, 0),                                        \
        g,                                                                   \
        s_hist,                                                              \
        y_hist,                                                              \
        rho,                                                                 \
        hist_state,                                                          \
        pose_scalars.slice_one(0, 1),                                        \
        pose_scalars.slice_one(0, 2),                                        \
        pose_scalars.slice_one(0, 3),                                        \
        small,                                                               \
        active,                                                              \
        trial_x,                                                             \
        trial_f,                                                             \
        trial_g,                                                             \
        alpha,                                                               \
        c1,                                                                  \
        atol,                                                                \
        patience);                                                           \
  }

TMOL_DEFINE_CUDA_LBFGS(float)
TMOL_DEFINE_CUDA_LBFGS(double)
#undef TMOL_DEFINE_CUDA_LBFGS

template <>
TPack<bool, 1, tmol::Device::CUDA>
DiversityDispatch<tmol::Device::CUDA>::greedy_diverse_mask(
    ContextManager&, TView<bool, 2, tmol::Device::CUDA> too_close) {
  int64_t const n = too_close.size(0);
  if (n == 0) {
    return TPack<bool, 1, tmol::Device::CUDA>::empty({0});
  }
  auto kept = TPack<bool, 1, tmol::Device::CUDA>::empty({n});
  cudaStream_t stream = tmol::native::current_cuda_stream();
  int const threads = (n <= 256) ? 256 : 1024;
  constexpr int64_t kMaxSharedBytes = 32768;
  if (n <= kMaxSharedBytes) {
    greedy_diverse_mask_kernel<<<1, threads, static_cast<size_t>(n), stream>>>(
        too_close.data(), kept.view.data(), nullptr, n);
  } else {
    auto rejected = TPack<uint8_t, 1, tmol::Device::CUDA>::empty({n});
    greedy_diverse_mask_kernel<<<1, threads, 0, stream>>>(
        too_close.data(), kept.view.data(), rejected.view.data(), n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return kept;
}

}  // namespace dock
}  // namespace tmol
