#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <tmol/dock/lbfgs_compiled.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>

namespace tmol::dock {

namespace detail {
using score::common::checked_dispatch_size;

TMOL_HOST_DEVICE_FUNC int64_t saturating_inc(int64_t v) {
  return v < INT64_MAX ? v + 1 : v;
}

template <typename Real, tmol::Device D>
TMOL_DEVICE_FUNC inline void clear_lbfgs_history(
    bool is_ring,
    TView<int32_t, 2, D> hist_state,
    TView<Real, 2, D> rho,
    int i,
    int history) {
  if (is_ring) {
    hist_state[1][i] = 0;
  } else {
    for (int j = 0; j < history; ++j) rho[i][j] = 0;
  }
}

enum class LbfgsStep { Direction, Update, UpdateRing };

template <typename Real>
struct LbfgsLaunch {
  int64_t history, n_trials;
  Real c1 = 0, atol = 0;
  int64_t patience = 0;
};

#define TMOL_LBFGS_HISTORY                                                 \
  TView<Real, 2, D> g, TView<Real, 3, D> s_hist, TView<Real, 3, D> y_hist, \
      TView<Real, 2, D> rho
#define TMOL_LBFGS_HISTORY_ARGS g, s_hist, y_hist, rho
#define TMOL_LBFGS_TRIALS                                   \
  TView<int64_t, 1, D> small, TView<bool, 1, D> active,     \
      TView<Real, 3, D> trial_x, TView<Real, 2, D> trial_f, \
      TView<Real, 3, D> trial_g, TView<Real, 2, D> alpha
#define TMOL_LBFGS_TRIALS_ARGS small, active, trial_x, trial_f, trial_g, alpha
#define TMOL_LBFGS_TEMPLATE \
  template <template <Device> class DeviceDispatch, Device D, typename Real>
#define TMOL_LBFGS_RING_SCALARS                               \
  pose_scalars.slice_one(0, 1), pose_scalars.slice_one(0, 2), \
      pose_scalars.slice_one(0, 3)

TMOL_LBFGS_TEMPLATE
struct LbfgsBackend {
  static int allocation_size(int64_t n) {
    return checked_dispatch_size(n, "lbfgs_direction");
  }

  template <LbfgsStep Step>
  static void launch(
      ContextManager& mgr,
      char const* op_name,
      LbfgsLaunch<Real> config,
      TView<Real, 2, D> x,
      TMOL_LBFGS_HISTORY,
      TView<int32_t, 2, D> hist_state,
      TView<Real, 1, D> gamma,
      TView<Real, 1, D> shrink,
      TView<Real, 1, D> gd_out,
      TView<Real, 3, D> trial_x,
      TView<Real, 2, D> alpha) {
    int const n_poses = checked_dispatch_size(x.size(0), op_name);
    int const n_dofs = checked_dispatch_size(x.size(1), op_name);
    int const history = checked_dispatch_size(config.history, op_name);
    int const n_trials = checked_dispatch_size(config.n_trials, op_name);
    bool const is_ring = (hist_state.data() != nullptr);

    LAUNCH_BOX_32;
    DeviceDispatch<D>::template forall_independent<launch_t>(
        mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
          // d is built in the first trial slot, then scaled into every trial.
          auto d = [&](int k) -> Real& { return trial_x[i][0][k]; };
          Real a[MAX_HISTORY];
          int len = history;
          int head = history;
          if (is_ring) {
            int const raw_len = (history > 0) ? int(hist_state[1][i]) : 0;
            len = raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
            head = (history > 0)
                       ? ((int(hist_state[0][i]) % history + history) % history)
                       : 0;
          }
          for (int k = 0; k < n_dofs; ++k) d(k) = g[i][k];
          bool any_rho = false;
          for (int step = 1; step <= len; ++step) {
            int slot = head - step;
            if (slot < 0) slot += history;
            Real const rho_s = rho[i][slot];
            if (rho_s != Real(0)) {
              any_rho = true;
              Real dot = 0;
              for (int k = 0; k < n_dofs; ++k) dot += s_hist[i][slot][k] * d(k);
              a[slot] = rho_s * dot;
              for (int k = 0; k < n_dofs; ++k)
                d(k) -= a[slot] * y_hist[i][slot][k];
            }
          }
          Real const gamma_i = gamma[i];
          for (int k = 0; k < n_dofs; ++k) d(k) *= gamma_i;
          for (int step = len; step >= 1; --step) {
            int slot = head - step;
            if (slot < 0) slot += history;
            Real const rho_s = rho[i][slot];
            if (rho_s != Real(0)) {
              Real dot = 0;
              for (int k = 0; k < n_dofs; ++k) dot += y_hist[i][slot][k] * d(k);
              Real const b = rho_s * dot;
              for (int k = 0; k < n_dofs; ++k)
                d(k) += s_hist[i][slot][k] * (a[slot] - b);
            }
          }
          Real gdv = 0;
          for (int k = 0; k < n_dofs; ++k) {
            d(k) = -d(k);
            gdv += g[i][k] * d(k);
          }
          // Not a descent direction: steepest descent, and forget the
          // curvature.
          if (gdv >= 0) {
            gdv = 0;
            for (int k = 0; k < n_dofs; ++k) {
              d(k) = -g[i][k];
              gdv += g[i][k] * d(k);
            }
            any_rho = false;
            clear_lbfgs_history(is_ring, hist_state, rho, i, history);
          }
          Real gmax = 1;
          for (int k = 0; k < n_dofs; ++k) {
            gmax = std::max(gmax, std::abs(g[i][k]));
          }
          Real const scale = (!any_rho) ? shrink[i] / gmax : Real(1);
          gd_out[i] = gdv;
          // t = 0 last: it overwrites the direction held in its own slot.
          for (int t = n_trials - 1; t >= 0; --t) {
            Real const step = std::ldexp(scale, -t);
            alpha[i][t] = step;
            for (int k = 0; k < n_dofs; ++k) {
              trial_x[i][t][k] = x[i][k] + step * trial_x[i][0][k];
            }
          }
        });
  }

  template <LbfgsStep Step>
  static void launch(
      ContextManager& mgr,
      char const* op_name,
      LbfgsLaunch<Real> config,
      TView<Real, 2, D> x,
      TView<Real, 1, D> f,
      TMOL_LBFGS_HISTORY,
      TView<int32_t, 2, D> hist_state,
      TView<Real, 1, D> gamma,
      TView<Real, 1, D> shrink,
      TView<Real, 1, D> gd,
      TMOL_LBFGS_TRIALS) {
    Real const c1 = config.c1, atol = config.atol;
    int64_t const patience = config.patience;
    int const n_poses = checked_dispatch_size(x.size(0), op_name);
    int const n_dofs = checked_dispatch_size(x.size(1), op_name);
    int const history = checked_dispatch_size(config.history, op_name);
    int const n_trials = checked_dispatch_size(config.n_trials, op_name);
    bool const is_ring = (hist_state.data() != nullptr);

    LAUNCH_BOX_32;
    DeviceDispatch<D>::template forall_independent<launch_t>(
        mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
          if (!active[i]) return;
          Real const fi = f[i];
          Real const gdi = gd[i];
          int first = -1;
          for (int t = 0; t < n_trials && first < 0; ++t) {
            if (trial_f[i][t] <= fi + c1 * alpha[i][t] * gdi) first = t;
          }
          if (first < 0) {
            clear_lbfgs_history(is_ring, hist_state, rho, i, history);
            shrink[i] = shrink[i] / 64;
            small[i] = 0;
            return;
          }
          shrink[i] = 1;
          int const slot =
              (is_ring && history > 0)
                  ? ((int(hist_state[0][i]) % history + history) % history)
                  : 0;
          Real sy = 0, ss = 0, yy = 0;
          for (int k = 0; k < n_dofs; ++k) {
            Real const s = trial_x[i][first][k] - x[i][k];
            Real const y = trial_g[i][first][k] - g[i][k];
            sy += s * y;
            ss += s * s;
            yy += y * y;
            if (history > 0) {
              if (is_ring) {
                s_hist[i][slot][k] = s;
                y_hist[i][slot][k] = y;
              } else {
                for (int j = 0; j + 1 < history; ++j) {
                  s_hist[i][j][k] = s_hist[i][j + 1][k];
                  y_hist[i][j][k] = y_hist[i][j + 1][k];
                }
                s_hist[i][history - 1][k] = s;
                y_hist[i][history - 1][k] = y;
              }
            }
          }
          bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
          Real const rho_val =
              useful ? Real(1) / std::max(sy, Real(1e-30)) : Real(0);
          if (history > 0) {
            if (is_ring) {
              rho[i][slot] = rho_val;
              hist_state[0][i] = (slot + 1 == history) ? 0 : (slot + 1);
              int const raw_len = int(hist_state[1][i]);
              int const clamped =
                  raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
              hist_state[1][i] = (clamped < history) ? (clamped + 1) : history;
            } else {
              for (int j = 0; j + 1 < history; ++j) rho[i][j] = rho[i][j + 1];
              rho[i][history - 1] = rho_val;
            }
          }
          if (useful) gamma[i] = sy / std::max(yy, Real(1e-30));

          Real const new_f = trial_f[i][first];
          small[i] =
              std::abs(new_f - fi) <= atol ? saturating_inc(small[i]) : 0;
          for (int k = 0; k < n_dofs; ++k) {
            x[i][k] = trial_x[i][first][k];
            g[i][k] = trial_g[i][first][k];
          }
          f[i] = new_f;
          if (small[i] >= patience) active[i] = false;
        });
  }
};

}  // namespace detail

TMOL_LBFGS_TEMPLATE
std::tuple<TPack<Real, 3, D>, TPack<Real, 2, D>, TPack<Real, 1, D>>
LBFGSDispatch<DeviceDispatch, D, Real>::direction(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TMOL_LBFGS_HISTORY,
    TView<Real, 1, D> gamma,
    TView<Real, 1, D> shrink,
    int64_t n_trials) {
  int const n_poses = Backend::allocation_size(x.size(0));
  int const n_dofs = Backend::allocation_size(x.size(1));
  int const n_trials_i = Backend::allocation_size(n_trials);
  auto trial_x_t = TPack<Real, 3, D>::empty({n_poses, n_trials_i, n_dofs});
  auto alpha_t = TPack<Real, 2, D>::empty({n_poses, n_trials_i});
  auto gd_t = TPack<Real, 1, D>::empty({n_poses});
  Backend::template launch<detail::LbfgsStep::Direction>(
      mgr,
      "lbfgs_direction",
      {s_hist.size(1), n_trials},
      x,
      TMOL_LBFGS_HISTORY_ARGS,
      TView<int32_t, 2, D>(),
      gamma,
      shrink,
      gd_t.view,
      trial_x_t.view,
      alpha_t.view);
  return {trial_x_t, alpha_t, gd_t};
}

TMOL_LBFGS_TEMPLATE
void LBFGSDispatch<DeviceDispatch, D, Real>::update(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TView<Real, 1, D> f,
    TMOL_LBFGS_HISTORY,
    TView<Real, 1, D> gamma,
    TView<Real, 1, D> shrink,
    TMOL_LBFGS_TRIALS,
    TView<Real, 1, D> gd,
    Real c1,
    Real atol,
    int64_t patience) {
  Backend::template launch<detail::LbfgsStep::Update>(
      mgr,
      "lbfgs_update",
      {s_hist.size(1), trial_f.size(1), c1, atol, patience},
      x,
      f,
      TMOL_LBFGS_HISTORY_ARGS,
      TView<int32_t, 2, D>(),
      gamma,
      shrink,
      gd,
      TMOL_LBFGS_TRIALS_ARGS);
}

TMOL_LBFGS_TEMPLATE
void LBFGSDispatch<DeviceDispatch, D, Real>::direction_ring(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TMOL_LBFGS_HISTORY,
    TView<int32_t, 2, D> hist_state,
    TView<Real, 2, D> pose_scalars,
    TView<Real, 3, D> trial_x,
    TView<Real, 2, D> alpha) {
  Backend::template launch<detail::LbfgsStep::Direction>(
      mgr,
      "lbfgs_direction_ring",
      {s_hist.size(1), trial_x.size(1)},
      x,
      TMOL_LBFGS_HISTORY_ARGS,
      hist_state,
      TMOL_LBFGS_RING_SCALARS,
      trial_x,
      alpha);
}

TMOL_LBFGS_TEMPLATE
void LBFGSDispatch<DeviceDispatch, D, Real>::update_ring(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TMOL_LBFGS_HISTORY,
    TView<int32_t, 2, D> hist_state,
    TView<Real, 2, D> pose_scalars,
    TMOL_LBFGS_TRIALS,
    Real c1,
    Real atol,
    int64_t patience) {
  Backend::template launch<detail::LbfgsStep::UpdateRing>(
      mgr,
      "lbfgs_update_ring",
      {s_hist.size(1), trial_f.size(1), c1, atol, patience},
      x,
      pose_scalars.slice_one(0, 0),
      TMOL_LBFGS_HISTORY_ARGS,
      hist_state,
      TMOL_LBFGS_RING_SCALARS,
      TMOL_LBFGS_TRIALS_ARGS);
}

#undef TMOL_LBFGS_HISTORY
#undef TMOL_LBFGS_HISTORY_ARGS
#undef TMOL_LBFGS_TRIALS
#undef TMOL_LBFGS_TRIALS_ARGS
#undef TMOL_LBFGS_TEMPLATE
#undef TMOL_LBFGS_RING_SCALARS

}  // namespace tmol::dock
