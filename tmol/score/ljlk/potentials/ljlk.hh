#pragma once

#include <tmol/score/common/atom_pair.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/ljlk/potentials/common.hh>
#include <tmol/score/ljlk/potentials/lj.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

using common::AtomPairResult;

struct LJLKPotential {
  enum { channels = 3 };

  template <typename Real>
  using Params = common::PairInput<TMOL_DEVICE_REF(LJLKTypeParams<Real> const)>;

  template <bool Derivatives, typename Real>
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate_with_dist2(
      Real dist,
      Real dist2,
      int separation,
      Params<Real> p1,
      Params<Real> p2,
      LJGlobalParams<Real> global) {
    if (separation < 4 || dist >= global.max_dis) return {};
    Real const weight = connectivity_weight<Real>(separation);
    Real const sigma = lj_sigma<Real>(p1, p2, global);
    Real const epsilon = p1.lj_sqrt_wdepth * p2.lj_sqrt_wdepth;
    auto const lj = lj_score<Real>::template eval_with_sigma<Derivatives>(
        dist, weight, sigma, epsilon, global);
    bool const heavy = ((ljlk_flag_bits(p1.flags) | ljlk_flag_bits(p2.flags))
                        & LJLK_FLAG_IS_HYDROGEN)
                       == 0u;
    typename lk_isotropic_score<Real>::V_dV_t lk{Real(0), Real(0)};
    if (heavy) {
      lk = lk_isotropic_score<Real>::template eval_with_sigma<Derivatives>(
          dist, dist2, weight, sigma, p1, p2, global);
    }
    if constexpr (Derivatives) {
      return {
          {lj.Vatr, lj.Vrep, lk.V},
          {lj.dVatr_ddist, lj.dVrep_ddist, lk.dV_ddist}};
    } else {
      return {{lj.Vatr, lj.Vrep, lk.V}, {}};
    }
  }

  template <bool Derivatives, typename Real>
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate(
      Real dist,
      int separation,
      Params<Real> p1,
      Params<Real> p2,
      LJGlobalParams<Real> global) {
    return evaluate_with_dist2<Derivatives, Real>(
        dist, dist * dist, separation, p1, p2, global);
  }
};

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
