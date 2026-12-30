#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/dock/lbfgs_compiled.impl.hh>

namespace tmol::dock {

namespace {

constexpr int kLbfgsMaxWarpsPerBlock = 4;
constexpr int kLbfgsMaxBlockThreads = kLbfgsMaxWarpsPerBlock * 32;

template <typename T, size_t N>
struct Strided {
  T* __restrict__ data;
  int64_t s0;
  __device__ __forceinline__ T& operator[](int64_t i) const {
    return data[i * s0];
  }
};

template <typename T>
struct Strided<T, 2> {
  T* __restrict__ data;
  int64_t s0, s1;
  __device__ __forceinline__ T* row(int64_t i) const { return data + i * s0; }
  __device__ __forceinline__ T& at(int64_t i, int64_t j) const {
    return data[i * s0 + j * s1];
  }
};

template <typename T>
struct Strided<T, 3> {
  T* __restrict__ data;
  int64_t s0, s1, s2;
  __device__ __forceinline__ T* row(int64_t i) const { return data + i * s0; }
};

template <typename T, size_t N>
inline Strided<T, N> make_strided(TView<T, N, tmol::Device::CUDA> v) {
  if constexpr (N == 1)
    return {v.data(), v.stride(0)};
  else if constexpr (N == 2)
    return {v.data(), v.stride(0), v.stride(1)};
  else
    return {v.data(), v.stride(0), v.stride(1), v.stride(2)};
}

__device__ __forceinline__ int ring_slot(int raw, int history) {
  return history > 0 ? ((raw % history + history) % history) : 0;
}

__device__ __forceinline__ int clamp_len(int raw, int history) {
  return raw < 0 ? 0 : (raw > history ? history : raw);
}

template <typename Real>
__device__ __forceinline__ void warp_clear_history(
    bool is_ring,
    int lane,
    int i,
    int history,
    Strided<int32_t, 2> hs,
    Real* __restrict__ rho_i,
    int64_t rho_s1) {
  if (is_ring) {
    if (lane == 0) hs.at(1, i) = 0;
  } else if (lane < history) {
    rho_i[lane * rho_s1] = Real(0);
  }
}

template <bool IsMax, typename Real>
__device__ __forceinline__ Real warp_reduce(Real v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    Real const o = __shfl_down_sync(0xffffffffu, v, off);
    if constexpr (IsMax)
      v = o > v ? o : v;
    else
      v += o;
  }
  return __shfl_sync(0xffffffffu, v, 0);
}

template <typename Real>
__device__ __forceinline__ Real scale_pow2_neg(Real scale, int t) {
  if constexpr (std::is_same_v<Real, float>)
    return ldexpf(scale, -t);
  else
    return ldexp(scale, -t);
}

// Unified L-BFGS direction kernel for both legacy (hist_state.data == nullptr)
// and ring-buffer state. K in {1, 2, 4} keeps up to 32*K DOFs register-resident
// across the two-loop recursion; K == 0 handles arbitrary n_dofs using
// trial_x[i][0] as scratch.
template <typename Real, int K>
__global__
__launch_bounds__(kLbfgsMaxBlockThreads) void lbfgs_direction_warp_kernel(
    Strided<Real, 2> x,
    Strided<Real, 2> g,
    Strided<Real, 3> s_hist,
    Strided<Real, 3> y_hist,
    Strided<Real, 2> rho,
    Strided<int32_t, 2> hist_state,
    Strided<Real, 1> gamma,
    Strided<Real, 1> shrink,
    Strided<Real, 1> gd_out,
    Strided<Real, 3> trial_x,
    Strided<Real, 2> alpha,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int64_t const pose =
      int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (pose >= n_poses) return;
  int const i = int(pose);

  bool const is_ring = (hist_state.data != nullptr);
  Real* __restrict__ const rho_i = rho.row(i);
  Real const rho_lane = (lane < history) ? rho_i[lane * rho.s1] : Real(0);
  Real const gamma_i = gamma[i];

  int len = history, head = history;
  if (is_ring) {
    len = clamp_len(history > 0 ? int(hist_state.at(1, i)) : 0, history);
    head = history > 0 ? ring_slot(int(hist_state.at(0, i)), history) : 0;
  }

  Real const* __restrict__ const x_i = x.row(i);
  Real const* __restrict__ const g_i = g.row(i);
  Real const* __restrict__ const s_i = s_hist.row(i);
  Real const* __restrict__ const y_i = y_hist.row(i);
  Real* __restrict__ const tx_i = trial_x.row(i);
  Real* __restrict__ const alpha_i = alpha.row(i);

  uint32_t const n_dofs_u = static_cast<uint32_t>(n_dofs);
  Real a_lane = Real(0);
  bool any_rho = false;
  Real g_reg[K ? K : 1], x_reg[K ? K : 1], d_reg[K ? K : 1];

// Expand at the use site to preserve restrict aliasing in the scratch path.
#define TMOL_DOF_LOOP(...)                                                   \
  if constexpr (K > 0) {                                                     \
    _Pragma("unroll") for (int c = 0; c < K; ++c) {                          \
      int const k = lane + c * 32;                                           \
      if (k < n_dofs) {                                                      \
        Real& d = d_reg[c];                                                  \
        __VA_ARGS__;                                                         \
      }                                                                      \
    }                                                                        \
  } else {                                                                   \
    for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u) { \
      Real& d = tx_i[k * trial_x.s2];                                        \
      __VA_ARGS__;                                                           \
    }                                                                        \
  }

  if constexpr (K > 0) {
#pragma unroll
    for (int c = 0; c < K; ++c) {
      int const k = lane + c * 32;
      bool const in = k < n_dofs;
      g_reg[c] = in ? g_i[k * g.s1] : Real(0);
      x_reg[c] = in ? x_i[k * x.s1] : Real(0);
      d_reg[c] = g_reg[c];
    }
  } else {
    for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u)
      tx_i[k * trial_x.s2] = g_i[k * g.s1];
  }

  for (int step = 1; step <= len; ++step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      any_rho = true;
      Real const* __restrict__ const s_slot = s_i + slot * s_hist.s1;
      Real const* __restrict__ const y_slot = y_i + slot * y_hist.s1;
      Real acc = Real(0);
      TMOL_DOF_LOOP(acc += s_slot[k * s_hist.s2] * d)
      Real const a_s = rho_s * warp_reduce<false>(acc);
      if (lane == slot) a_lane = a_s;
      TMOL_DOF_LOOP(d -= a_s * y_slot[k * y_hist.s2])
    }
  }
  if constexpr (K > 0) {
#pragma unroll
    for (int c = 0; c < K; ++c) d_reg[c] *= gamma_i;
  } else {
    for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u)
      tx_i[k * trial_x.s2] *= gamma_i;
  }
  for (int step = len; step >= 1; --step) {
    int slot = head - step;
    if (slot < 0) slot += history;
    Real const rho_s = __shfl_sync(0xffffffffu, rho_lane, slot);
    if (rho_s != Real(0)) {
      Real const* __restrict__ const s_slot = s_i + slot * s_hist.s1;
      Real const* __restrict__ const y_slot = y_i + slot * y_hist.s1;
      Real acc = Real(0);
      TMOL_DOF_LOOP(acc += y_slot[k * y_hist.s2] * d)
      Real const b = rho_s * warp_reduce<false>(acc);
      Real const diff = __shfl_sync(0xffffffffu, a_lane, slot) - b;
      TMOL_DOF_LOOP(d += s_slot[k * s_hist.s2] * diff)
    }
  }
#undef TMOL_DOF_LOOP

#define TMOL_G_LOOP(...)                                                     \
  if constexpr (K > 0) {                                                     \
    _Pragma("unroll") for (int c = 0; c < K; ++c) {                          \
      Real& d = d_reg[c];                                                    \
      Real const gk = g_reg[c];                                              \
      __VA_ARGS__;                                                           \
    }                                                                        \
  } else {                                                                   \
    for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u) { \
      Real& d = tx_i[k * trial_x.s2];                                        \
      Real const gk = g_i[k * g.s1];                                         \
      __VA_ARGS__;                                                           \
    }                                                                        \
  }
  Real gdv_acc = Real(0), local_gmax = Real(1);
  TMOL_G_LOOP(
      Real const dk = -d; d = dk; gdv_acc += gk * dk;
      Real const ag = std::abs(gk);
      if (ag > local_gmax) local_gmax = ag)
  Real gdv = warp_reduce<false>(gdv_acc);
  if (gdv >= Real(0)) {
    gdv_acc = Real(0);
    TMOL_G_LOOP(Real const dk = -gk; d = dk; gdv_acc += gk * dk)
    gdv = warp_reduce<false>(gdv_acc);
    any_rho = false;
    warp_clear_history(is_ring, lane, i, history, hist_state, rho_i, rho.s1);
  }
#undef TMOL_G_LOOP

  Real const gmax = warp_reduce<true>(local_gmax);
  Real const scale = (!any_rho) ? (shrink[i] / gmax) : Real(1);
  if (lane == 0) gd_out[i] = gdv;
  if constexpr (K > 0) {
    Real step = scale;
    for (int t = 0; t < n_trials; ++t, step *= Real(0.5)) {
      if (lane == 0) alpha_i[t * alpha.s1] = step;
      Real* __restrict__ const tx_t = tx_i + t * trial_x.s1;
#pragma unroll
      for (int c = 0; c < K; ++c)
        if (int const k = lane + c * 32; k < n_dofs)
          tx_t[k * trial_x.s2] = x_reg[c] + step * d_reg[c];
    }
  } else {
    for (int t = n_trials - 1; t >= 0; --t) {
      Real const step = scale_pow2_neg(scale, t);
      if (lane == 0) alpha_i[t * alpha.s1] = step;
      Real* __restrict__ const tx_t = tx_i + t * trial_x.s1;
      for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u)
        tx_t[k * trial_x.s2] = x_i[k * x.s1] + step * tx_i[k * trial_x.s2];
    }
  }
}

template <typename Real, bool Ring>
__global__
__launch_bounds__(kLbfgsMaxBlockThreads) void lbfgs_update_warp_kernel(
    Strided<Real, 2> x,
    Strided<Real, 1> f,
    Strided<Real, 2> g,
    Strided<Real, 3> s_hist,
    Strided<Real, 3> y_hist,
    Strided<Real, 2> rho,
    Strided<int32_t, 2> hist_state,
    Strided<Real, 1> gamma,
    Strided<Real, 1> shrink,
    Strided<Real, 1> gd,
    Strided<int64_t, 1> small,
    Strided<bool, 1> active,
    Strided<Real, 3> trial_x,
    Strided<Real, 2> trial_f,
    Strided<Real, 3> trial_g,
    Strided<Real, 2> alpha,
    Real c1,
    Real atol,
    int64_t patience,
    int n_poses,
    int n_dofs,
    int history,
    int n_trials) {
  int const lane = threadIdx.x & 31;
  int64_t const pose =
      int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (pose >= n_poses) return;
  int const i = int(pose);
  if (!active[i]) return;

  Real const* __restrict__ const tf_i = trial_f.row(i);
  Real const* __restrict__ const alpha_i = alpha.row(i);
  int first = -1;
  if (lane == 0) {
    Real const fi = f[i], c1_gd = c1 * gd[i];
    for (int t = 0; t < n_trials && first < 0; ++t)
      if (tf_i[t * trial_f.s1] <= fi + c1_gd * alpha_i[t * alpha.s1]) first = t;
  }
  first = __shfl_sync(0xffffffffu, first, 0);

  Real* __restrict__ const rho_i = rho.row(i);
  if (first < 0) {
    warp_clear_history(Ring, lane, i, history, hist_state, rho_i, rho.s1);
    if (lane == 0) {
      shrink[i] = shrink[i] / Real(64);
      small[i] = 0;
    }
    return;
  }

  int const slot =
      (Ring && history > 0) ? ring_slot(int(hist_state.at(0, i)), history) : 0;
  Real* __restrict__ const x_i = x.row(i);
  Real* __restrict__ const g_i = g.row(i);
  Real const* __restrict__ const tx_first = trial_x.row(i) + first * trial_x.s1;
  Real const* __restrict__ const tg_first = trial_g.row(i) + first * trial_g.s1;
  Real* __restrict__ const s_i = s_hist.row(i);
  Real* __restrict__ const y_i = y_hist.row(i);
  Real* __restrict__ const s_slot = Ring ? (s_i + slot * s_hist.s1) : nullptr;
  Real* __restrict__ const y_slot = Ring ? (y_i + slot * y_hist.s1) : nullptr;

  uint32_t const n_dofs_u = n_dofs > 0 ? static_cast<uint32_t>(n_dofs) : 0u;
  Real sy_acc = Real(0), ss_acc = Real(0), yy_acc = Real(0);
  for (uint32_t k = static_cast<uint32_t>(lane); k < n_dofs_u; k += 32u) {
    Real const tx = tx_first[k * trial_x.s2], tg = tg_first[k * trial_g.s2];
    Real const s = tx - x_i[k * x.s1], y = tg - g_i[k * g.s1];
    x_i[k * x.s1] = tx;
    g_i[k * g.s1] = tg;
    sy_acc += s * y;
    ss_acc += s * s;
    yy_acc += y * y;
    if (history > 0) {
      if constexpr (Ring) {
        s_slot[k * s_hist.s2] = s;
        y_slot[k * y_hist.s2] = y;
      } else {
        Real* __restrict__ s_col = s_i + k * s_hist.s2;
        Real* __restrict__ y_col = y_i + k * y_hist.s2;
        for (int j = 0; j + 1 < history; ++j) {
          s_col[j * s_hist.s1] = s_col[(j + 1) * s_hist.s1];
          y_col[j * y_hist.s1] = y_col[(j + 1) * y_hist.s1];
        }
        s_col[(history - 1) * s_hist.s1] = s;
        y_col[(history - 1) * y_hist.s1] = y;
      }
    }
  }

  Real const sy = warp_reduce<false>(sy_acc), ss = warp_reduce<false>(ss_acc),
             yy = warp_reduce<false>(yy_acc);
  bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
  Real const rho_val =
      useful ? Real(1) / (sy > Real(1e-30) ? sy : Real(1e-30)) : Real(0);

  if constexpr (!Ring) {
    if (history > 0) {
      Real const rho_next =
          (lane + 1 < history) ? rho_i[(lane + 1) * rho.s1] : Real(0);
      __syncwarp(0xffffffffu);
      if (lane + 1 < history)
        rho_i[lane * rho.s1] = rho_next;
      else if (lane == history - 1)
        rho_i[lane * rho.s1] = rho_val;
    }
  }

  if (lane == 0) {
    if constexpr (Ring) {
      if (history > 0) {
        rho_i[slot * rho.s1] = rho_val;
        hist_state.at(0, i) = (slot + 1 == history) ? 0 : (slot + 1);
        int const clamped = clamp_len(int(hist_state.at(1, i)), history);
        hist_state.at(1, i) = (clamped < history) ? (clamped + 1) : history;
      }
    }
    shrink[i] = Real(1);
    if (useful) gamma[i] = sy / (yy > Real(1e-30) ? yy : Real(1e-30));
    Real const new_f = tf_i[first * trial_f.s1];
    int64_t const next_small =
        std::abs(new_f - f[i]) <= atol ? detail::saturating_inc(small[i]) : 0;
    small[i] = next_small;
    f[i] = new_f;
    if (next_small >= patience) active[i] = false;
  }
}

}  // namespace
namespace detail {
template <typename Real>
struct LbfgsBackend<score::common::DeviceOperations, Device::CUDA, Real> {
  static int allocation_size(int64_t n) { return int(n); }
  // Both layouts launch one warp per pose. Keep the ordered view pack in the
  // dispatch adapter, where the ring buffer's scalar slices are selected.
  template <LbfgsStep Step, class... Views>
  static void launch(
      ContextManager&,
      char const*,
      LbfgsLaunch<Real> cfg,
      TView<Real, 2, Device::CUDA> x,
      Views... views) {
    int const np = int(x.size(0)), nd = int(x.size(1)), h = int(cfg.history),
              nt = int(cfg.n_trials);
    if (np <= 0 || (Step == LbfgsStep::Direction && nt <= 0)) return;
    int const warps = np <= 256 ? 1 : (np <= 1024 ? 2 : kLbfgsMaxWarpsPerBlock);
    int const threads = warps * 32;
    auto const nb =
        static_cast<unsigned int>((int64_t(np) + warps - 1) / warps);
    cudaStream_t stream = tmol::native::current_cuda_stream();
    if constexpr (Step == LbfgsStep::Direction) {
// CUDA 12.4 cannot expand captured heterogeneous views in a lambda.
#define LAUNCH_DIR(K)                                               \
  lbfgs_direction_warp_kernel<Real, K><<<nb, threads, 0, stream>>>( \
      make_strided(x), make_strided(views)..., np, nd, h, nt)
      if (nd <= 32)
        LAUNCH_DIR(1);
      else if (nd <= 64)
        LAUNCH_DIR(2);
      else if (nd <= 128)
        LAUNCH_DIR(4);
      else
        LAUNCH_DIR(0);
#undef LAUNCH_DIR
    } else {
      lbfgs_update_warp_kernel<Real, Step == LbfgsStep::UpdateRing>
          <<<nb, threads, 0, stream>>>(
              make_strided(x),
              make_strided(views)...,
              cfg.c1,
              cfg.atol,
              cfg.patience,
              np,
              nd,
              h,
              nt);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
};
}  // namespace detail
namespace {
__global__ void greedy_diverse_mask_kernel(
    bool const* __restrict__ too_close,
    bool* __restrict__ kept,
    uint8_t* __restrict__ global_rejected,
    int64_t n) {
  extern __shared__ uint8_t s_rejected[];
  uint8_t* rejected = global_rejected ? global_rejected : s_rejected;
  int const tid = threadIdx.x, stride = blockDim.x;
  for (int64_t j = tid; j < n; j += stride) {
    kept[j] = false;
    rejected[j] = 0;
  }
  __syncthreads();
  for (int64_t i = 0; i < n; ++i) {
    if (rejected[i]) continue;
    if (tid == 0) kept[i] = true;
    bool const* row = too_close + i * n;
    for (int64_t j = i + 1 + tid; j < n; j += stride)
      if (!rejected[j] && row[j]) rejected[j] = 1;
    __syncthreads();
  }
}

}  // namespace

using score::common::DeviceOperations;
template struct LBFGSDispatch<DeviceOperations, Device::CUDA, float>;
template struct LBFGSDispatch<DeviceOperations, Device::CUDA, double>;

template <>
TPack<bool, 1, Device::CUDA>
DiversityDispatch<Device::CUDA>::greedy_diverse_mask(
    ContextManager&, TView<bool, 2, Device::CUDA> too_close) {
  int64_t const n = too_close.size(0);
  if (n == 0) return TPack<bool, 1, Device::CUDA>::empty({0});
  auto kept = TPack<bool, 1, Device::CUDA>::empty({n});
  bool const smem = n <= 32768;
  std::optional<TPack<uint8_t, 1, Device::CUDA>> rej;
  if (!smem) rej.emplace(TPack<uint8_t, 1, Device::CUDA>::empty({n}));
  auto stream = tmol::native::current_cuda_stream();
  greedy_diverse_mask_kernel<<<
      1,
      n <= 256 ? 256 : 1024,
      smem ? size_t(n) : 0,
      stream>>>(
      too_close.data(), kept.view.data(), smem ? nullptr : rej->view.data(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return kept;
}

}  // namespace tmol::dock
