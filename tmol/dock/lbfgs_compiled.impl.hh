#pragma once

#include <algorithm>
#include <cmath>

#include <tmol/dock/lbfgs_compiled.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>

namespace tmol {
namespace dock {

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real>
std::tuple<TPack<Real, 3, D>, TPack<Real, 2, D>, TPack<Real, 1, D>>
LBFGSDispatch<DeviceDispatch, D, Real>::direction(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TView<Real, 2, D> g,
    TView<Real, 3, D> s_hist,
    TView<Real, 3, D> y_hist,
    TView<Real, 2, D> rho,
    TView<Real, 1, D> gamma,
    TView<Real, 1, D> shrink,
    int64_t n_trials) {
  int const n_poses =
      score::common::checked_dispatch_size(x.size(0), "lbfgs_direction");
  int const n_dofs =
      score::common::checked_dispatch_size(x.size(1), "lbfgs_direction");
  int const history =
      score::common::checked_dispatch_size(s_hist.size(1), "lbfgs_direction");
  int const n_trials_i =
      score::common::checked_dispatch_size(n_trials, "lbfgs_direction");
  auto trial_x_t = TPack<Real, 3, D>::empty({n_poses, n_trials_i, n_dofs});
  auto alpha_t = TPack<Real, 2, D>::empty({n_poses, n_trials_i});
  auto gd_t = TPack<Real, 1, D>::empty({n_poses});
  auto trial_x = trial_x_t.view;
  auto alpha = alpha_t.view;
  auto gd_out = gd_t.view;

  LAUNCH_BOX_32;
  DeviceDispatch<D>::template forall_independent<launch_t>(
      mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
        // d is built in the first trial slot, then scaled into every trial.
        auto d = [&](int k) -> Real& { return trial_x[i][0][k]; };
        Real a[MAX_HISTORY];
        for (int k = 0; k < n_dofs; ++k) d(k) = g[i][k];
        for (int j = history - 1; j >= 0; --j) {
          Real dot = 0;
          for (int k = 0; k < n_dofs; ++k) dot += s_hist[i][j][k] * d(k);
          a[j] = rho[i][j] * dot;
          for (int k = 0; k < n_dofs; ++k) d(k) -= a[j] * y_hist[i][j][k];
        }
        for (int k = 0; k < n_dofs; ++k) d(k) *= gamma[i];
        for (int j = 0; j < history; ++j) {
          Real dot = 0;
          for (int k = 0; k < n_dofs; ++k) dot += y_hist[i][j][k] * d(k);
          Real const b = rho[i][j] * dot;
          for (int k = 0; k < n_dofs; ++k) d(k) += s_hist[i][j][k] * (a[j] - b);
        }
        Real gdv = 0;
        for (int k = 0; k < n_dofs; ++k) {
          d(k) = -d(k);
          gdv += g[i][k] * d(k);
        }
        // Not a descent direction: steepest descent, and forget the curvature.
        if (gdv >= 0) {
          gdv = 0;
          for (int k = 0; k < n_dofs; ++k) {
            d(k) = -g[i][k];
            gdv += g[i][k] * d(k);
          }
          for (int j = 0; j < history; ++j) rho[i][j] = 0;
        }
        bool fresh = true;
        for (int j = 0; j < history; ++j) fresh = fresh && rho[i][j] == 0;
        // Without curvature information the first step has unit length.
        Real gmax = 1;
        for (int k = 0; k < n_dofs; ++k) {
          gmax = std::max(gmax, std::abs(g[i][k]));
        }
        Real const scale = fresh ? shrink[i] / gmax : Real(1);
        gd_out[i] = gdv;
        // t = 0 last: it overwrites the direction held in its own slot.
        for (int t = n_trials_i - 1; t >= 0; --t) {
          Real const step = scale * std::pow(Real(0.5), Real(t));
          alpha[i][t] = step;
          for (int k = 0; k < n_dofs; ++k) {
            trial_x[i][t][k] = x[i][k] + step * trial_x[i][0][k];
          }
        }
      });
  return {trial_x_t, alpha_t, gd_t};
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real>
void LBFGSDispatch<DeviceDispatch, D, Real>::update(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TView<Real, 1, D> f,
    TView<Real, 2, D> g,
    TView<Real, 3, D> s_hist,
    TView<Real, 3, D> y_hist,
    TView<Real, 2, D> rho,
    TView<Real, 1, D> gamma,
    TView<Real, 1, D> shrink,
    TView<int64_t, 1, D> small,
    TView<bool, 1, D> active,
    TView<Real, 3, D> trial_x,
    TView<Real, 2, D> trial_f,
    TView<Real, 3, D> trial_g,
    TView<Real, 2, D> alpha,
    TView<Real, 1, D> gd,
    Real c1,
    Real atol,
    int64_t patience) {
  int const n_poses =
      score::common::checked_dispatch_size(x.size(0), "lbfgs_update");
  int const n_dofs =
      score::common::checked_dispatch_size(x.size(1), "lbfgs_update");
  int const history =
      score::common::checked_dispatch_size(s_hist.size(1), "lbfgs_update");
  int const n_trials =
      score::common::checked_dispatch_size(trial_f.size(1), "lbfgs_update");

  LAUNCH_BOX_32;
  DeviceDispatch<D>::template forall_independent<launch_t>(
      mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
        if (!active[i]) return;
        // Largest step satisfying sufficient decrease: what sequential
        // backtracking from the first trial would accept.
        int first = -1;
        for (int t = 0; t < n_trials && first < 0; ++t) {
          if (trial_f[i][t] <= f[i] + c1 * alpha[i][t] * gd[i]) first = t;
        }
        if (first < 0) {
          // No acceptable step: restart from steepest descent, with a smaller
          // step.
          for (int j = 0; j < history; ++j) rho[i][j] = 0;
          shrink[i] = shrink[i] / 64;
          small[i] = 0;
          return;
        }
        shrink[i] = 1;
        Real sy = 0, ss = 0, yy = 0;
        for (int k = 0; k < n_dofs; ++k) {
          Real const s = trial_x[i][first][k] - x[i][k];
          Real const y = trial_g[i][first][k] - g[i][k];
          sy += s * y;
          ss += s * s;
          yy += y * y;
          if (history > 0) {
            for (int j = 0; j + 1 < history; ++j) {
              s_hist[i][j][k] = s_hist[i][j + 1][k];
              y_hist[i][j][k] = y_hist[i][j + 1][k];
            }
            s_hist[i][history - 1][k] = s;
            y_hist[i][history - 1][k] = y;
          }
        }
        bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
        if (history > 0) {
          for (int j = 0; j + 1 < history; ++j) rho[i][j] = rho[i][j + 1];
          rho[i][history - 1] =
              useful ? Real(1) / std::max(sy, Real(1e-30)) : Real(0);
        }
        if (useful) gamma[i] = sy / std::max(yy, Real(1e-30));

        Real const new_f = trial_f[i][first];
        small[i] = std::abs(new_f - f[i]) <= atol ? small[i] + 1 : 0;
        for (int k = 0; k < n_dofs; ++k) {
          x[i][k] = trial_x[i][first][k];
          g[i][k] = trial_g[i][first][k];
        }
        f[i] = new_f;
        if (small[i] >= patience) active[i] = false;
      });
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real>
void LBFGSDispatch<DeviceDispatch, D, Real>::direction_ring(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TView<Real, 2, D> g,
    TView<Real, 3, D> s_hist,
    TView<Real, 3, D> y_hist,
    TView<Real, 2, D> rho,
    TView<int32_t, 2, D> hist_state,
    TView<Real, 2, D> pose_scalars,
    TView<Real, 3, D> trial_x,
    TView<Real, 2, D> alpha) {
  int const n_poses =
      score::common::checked_dispatch_size(x.size(0), "lbfgs_direction_ring");
  int const n_dofs =
      score::common::checked_dispatch_size(x.size(1), "lbfgs_direction_ring");
  int const history = score::common::checked_dispatch_size(
      s_hist.size(1), "lbfgs_direction_ring");
  int const n_trials_i = score::common::checked_dispatch_size(
      trial_x.size(1), "lbfgs_direction_ring");

  LAUNCH_BOX_32;
  DeviceDispatch<D>::template forall_independent<launch_t>(
      mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
        auto d = [&](int k) -> Real& { return trial_x[i][0][k]; };
        Real a[MAX_HISTORY];
        int const raw_len = (history > 0) ? int(hist_state[1][i]) : 0;
        int const len =
            raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
        int const head =
            (history > 0)
                ? ((int(hist_state[0][i]) % history + history) % history)
                : 0;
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
        Real const gamma_i = pose_scalars[1][i];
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
        if (gdv >= 0) {
          gdv = 0;
          for (int k = 0; k < n_dofs; ++k) {
            d(k) = -g[i][k];
            gdv += g[i][k] * d(k);
          }
          any_rho = false;
          hist_state[1][i] = 0;
        }
        bool const fresh = !any_rho;
        Real gmax = 1;
        for (int k = 0; k < n_dofs; ++k) {
          gmax = std::max(gmax, std::abs(g[i][k]));
        }
        Real const scale = fresh ? pose_scalars[2][i] / gmax : Real(1);
        pose_scalars[3][i] = gdv;
        for (int t = n_trials_i - 1; t >= 0; --t) {
          Real const step = scale * std::pow(Real(0.5), Real(t));
          alpha[i][t] = step;
          for (int k = 0; k < n_dofs; ++k) {
            trial_x[i][t][k] = x[i][k] + step * trial_x[i][0][k];
          }
        }
      });
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real>
void LBFGSDispatch<DeviceDispatch, D, Real>::update_ring(
    ContextManager& mgr,
    TView<Real, 2, D> x,
    TView<Real, 2, D> g,
    TView<Real, 3, D> s_hist,
    TView<Real, 3, D> y_hist,
    TView<Real, 2, D> rho,
    TView<int32_t, 2, D> hist_state,
    TView<Real, 2, D> pose_scalars,
    TView<int64_t, 1, D> small,
    TView<bool, 1, D> active,
    TView<Real, 3, D> trial_x,
    TView<Real, 2, D> trial_f,
    TView<Real, 3, D> trial_g,
    TView<Real, 2, D> alpha,
    Real c1,
    Real atol,
    int64_t patience) {
  int const n_poses =
      score::common::checked_dispatch_size(x.size(0), "lbfgs_update_ring");
  int const n_dofs =
      score::common::checked_dispatch_size(x.size(1), "lbfgs_update_ring");
  int const history =
      score::common::checked_dispatch_size(s_hist.size(1), "lbfgs_update_ring");
  int const n_trials = score::common::checked_dispatch_size(
      trial_f.size(1), "lbfgs_update_ring");

  LAUNCH_BOX_32;
  DeviceDispatch<D>::template forall_independent<launch_t>(
      mgr, n_poses, [=] TMOL_DEVICE_FUNC(int i) {
        if (!active[i]) return;
        Real const fi = pose_scalars[0][i];
        Real const gdi = pose_scalars[3][i];
        int first = -1;
        for (int t = 0; t < n_trials && first < 0; ++t) {
          if (trial_f[i][t] <= fi + c1 * alpha[i][t] * gdi) first = t;
        }
        if (first < 0) {
          hist_state[1][i] = 0;
          pose_scalars[2][i] = pose_scalars[2][i] / 64;
          small[i] = 0;
          return;
        }
        pose_scalars[2][i] = 1;
        int const slot =
            (history > 0)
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
            s_hist[i][slot][k] = s;
            y_hist[i][slot][k] = y;
          }
        }
        bool const useful = sy > Real(1e-10) * std::sqrt(ss) * std::sqrt(yy);
        if (history > 0) {
          rho[i][slot] = useful ? Real(1) / std::max(sy, Real(1e-30)) : Real(0);
          hist_state[0][i] = (slot + 1 == history) ? 0 : (slot + 1);
          int const raw_len = int(hist_state[1][i]);
          int const clamped =
              raw_len < 0 ? 0 : (raw_len > history ? history : raw_len);
          hist_state[1][i] = (clamped < history) ? (clamped + 1) : history;
        }
        if (useful) pose_scalars[1][i] = sy / std::max(yy, Real(1e-30));

        Real const new_f = trial_f[i][first];
        small[i] = std::abs(new_f - fi) <= atol ? small[i] + 1 : 0;
        for (int k = 0; k < n_dofs; ++k) {
          x[i][k] = trial_x[i][first][k];
          g[i][k] = trial_g[i][first][k];
        }
        pose_scalars[0][i] = new_f;
        if (small[i] >= patience) active[i] = false;
      });
}

}  // namespace dock
}  // namespace tmol
