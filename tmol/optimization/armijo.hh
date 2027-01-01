#pragma once

// Allocation-free scientific state transitions for segmented Armijo searches.
// Frameworks own objective evaluation, storage, and loop synchronization.
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>

namespace tmol::optimization {

template <typename Real>
TMOL_HOST_DEVICE_FUNC constexpr Real positive_minstep(Real minstep) {
  Real const floor_step =
      sizeof(Real) == sizeof(float) ? Real(FLT_MIN) : Real(DBL_MIN);
  return minstep > Real(0) ? minstep : floor_step;
}

constexpr int64_t LS_DONE = 0;
constexpr int64_t LS_INCREASE = 1;
constexpr int64_t LS_BACKTRACK = 2;
constexpr int64_t LS_FAILED = 3;

// One segment's accepted point and next search phase. Both the standalone
// transitions and the fused CUDA optimizer use these scalar decisions.
template <typename Real>
struct ArmijoPoint {
  Real step, value;
  int64_t status;

  TMOL_HOST_DEVICE_FUNC bool active() const {
    return status == LS_INCREASE || status == LS_BACKTRACK;
  }

  template <typename RealView, typename IntView, typename BoolView>
  TMOL_HOST_DEVICE_FUNC void store(
      int i,
      RealView accepted,
      RealView values,
      IntView phases,
      BoolView searching) const {
    accepted[i] = step;
    values[i] = value;
    phases[i] = status;
    searching[i] = active();
  }

  TMOL_HOST_DEVICE_FUNC Real trial(Real alpha, Real factor) const {
    return status == LS_INCREASE    ? alpha / factor
           : status == LS_BACKTRACK ? alpha * factor * factor
                                    : step;
  }

  TMOL_HOST_DEVICE_FUNC static ArmijoPoint classify(
      bool searching,
      Real alpha,
      Real phi,
      Real phi0,
      Real slope,
      Real sigma_inc,
      Real sigma_dec) {
    if (!searching) return {Real(0), phi0, LS_DONE};
    // Compare differences: adding a tiny decrease to a large phi0 can erase it.
    if (tmol::portable::math::isfinite(phi)) {
      Real const delta = phi - phi0;
      if (delta <= alpha * sigma_inc * slope) return {alpha, phi, LS_INCREASE};
      if (delta <= alpha * sigma_dec * slope) return {alpha, phi, LS_DONE};
    }
    return {Real(0), phi0, LS_BACKTRACK};
  }

  TMOL_HOST_DEVICE_FUNC bool update(
      Real alpha,
      Real phi,
      Real previous,
      Real phi0,
      Real slope,
      Real sigma_dec,
      Real minstep) {
    bool const finite = tmol::portable::math::isfinite(phi);
    if (status == LS_INCREASE) {
      status = LS_DONE;
      if (finite && phi < previous) *this = {alpha, phi, LS_DONE};
    } else if (status == LS_BACKTRACK) {
      bool const at_floor = !(alpha >= positive_minstep(minstep));
      if (finite
          && ((phi - phi0 <= alpha * sigma_dec * slope)
              || (at_floor && phi < phi0))) {
        *this = {alpha, phi, LS_DONE};
      } else if (at_floor) {
        *this = {Real(0), phi0, LS_FAILED};
        return true;
      }
    }
    return false;
  }
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real next_armijo_step(
    int64_t status,
    Real slope,
    Real accepted,
    Real start,
    bool searching,
    Real minstep) {
  if (!searching) return start;
  if (status != LS_FAILED) return accepted;
  Real const floor = positive_minstep(minstep);
  Real const magnitude = -slope < floor ? floor : -slope;
  Real const retry = Real(1) / sqrt(magnitude);
  return retry < Real(1) ? retry : Real(1);
}

template <
    template <Device> class DeviceDispatch,
    Device D,
    typename Real,
    typename Context,
    typename RealView,
    typename BoolView>
void launch_armijo_start(
    Context& mgr, BoolView searching, RealView alpha0, RealView alpha) {
  int const n_segments = alpha0.size(0);
  LAUNCH_BOX_128;
  DeviceDispatch<D>::template forall<launch_t>(
      mgr, n_segments, [=] TMOL_DEVICE_FUNC(int i) {
        alpha[i] = searching[i] ? alpha0[i] : Real(0);
      });
}

template <
    template <Device> class DeviceDispatch,
    Device D,
    typename Real,
    typename Context,
    typename RealView,
    typename BoolView,
    typename IntView>
void launch_armijo_classify(
    Context& mgr,
    BoolView searching,
    RealView alpha,
    RealView phi,
    RealView phi0,
    RealView derphi0,
    Real sigma_increase,
    Real sigma_decrease,
    RealView accepted,
    RealView phi_accepted,
    IntView status,
    BoolView active) {
  int const n_segments = alpha.size(0);
  LAUNCH_BOX_128;
  DeviceDispatch<D>::template forall<launch_t>(
      mgr, n_segments, [=] TMOL_DEVICE_FUNC(int i) {
        auto point = ArmijoPoint<Real>::classify(
            searching[i],
            alpha[i],
            phi[i],
            phi0[i],
            derphi0[i],
            sigma_increase,
            sigma_decrease);
        point.store(i, accepted, phi_accepted, status, active);
      });
}

template <
    template <Device> class DeviceDispatch,
    Device D,
    typename Real,
    typename Context,
    typename RealView,
    typename IntView>
void launch_armijo_trial(
    Context& mgr,
    IntView status,
    RealView alpha,
    RealView accepted,
    Real factor,
    RealView result) {
  int const n_segments = alpha.size(0);
  LAUNCH_BOX_128;
  DeviceDispatch<D>::template forall<launch_t>(
      mgr, n_segments, [=] TMOL_DEVICE_FUNC(int i) {
        ArmijoPoint<Real> point{accepted[i], Real(0), status[i]};
        result[i] = point.trial(alpha[i], factor);
      });
}

template <
    template <Device> class DeviceDispatch,
    Device D,
    typename Real,
    typename Context,
    typename RealView,
    typename BoolView,
    typename IntView>
void launch_armijo_update(
    Context& mgr,
    IntView status,
    RealView trial,
    RealView accepted,
    RealView phi_accepted,
    RealView phi,
    RealView phi_trial,
    RealView phi0,
    RealView derphi0,
    Real sigma_decrease,
    Real minstep,
    RealView next_accepted,
    RealView next_phi_accepted,
    IntView next_status,
    BoolView failed,
    BoolView active) {
  int const n_segments = trial.size(0);
  LAUNCH_BOX_128;
  DeviceDispatch<D>::template forall<launch_t>(
      mgr, n_segments, [=] TMOL_DEVICE_FUNC(int i) {
        ArmijoPoint<Real> point{accepted[i], phi_accepted[i], status[i]};
        failed[i] = point.update(
            trial[i],
            phi_trial[i],
            phi[i],
            phi0[i],
            derphi0[i],
            sigma_decrease,
            minstep);
        point.store(i, next_accepted, next_phi_accepted, next_status, active);
      });
}

template <
    template <Device> class DeviceDispatch,
    Device D,
    typename Real,
    typename Context,
    typename RealView,
    typename BoolView,
    typename IntView>
void launch_armijo_finalize(
    Context& mgr,
    IntView status,
    RealView derphi0,
    RealView accepted,
    RealView start,
    BoolView searching,
    Real minstep,
    RealView step,
    BoolView failed) {
  int const n_segments = accepted.size(0);
  LAUNCH_BOX_128;
  DeviceDispatch<D>::template forall<launch_t>(
      mgr, n_segments, [=] TMOL_DEVICE_FUNC(int i) {
        failed[i] = status[i] == LS_FAILED;
        step[i] = next_armijo_step(
            status[i],
            derphi0[i],
            accepted[i],
            start[i],
            searching[i],
            minstep);
      });
}

}  // namespace tmol::optimization
