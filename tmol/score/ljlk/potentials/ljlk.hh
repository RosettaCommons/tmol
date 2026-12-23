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
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate(
      Real dist,
      int separation,
      Params<Real> p1,
      Params<Real> p2,
      LJGlobalParams<Real> global) {
    bool const heavy = ((ljlk_flag_bits(p1.flags) | ljlk_flag_bits(p2.flags))
                        & LJLK_FLAG_IS_HYDROGEN)
                       == 0u;
    if constexpr (Derivatives) {
      auto lj = lj_score<Real>::V_dV(dist, separation, p1, p2, global);
      typename lk_isotropic_score<Real>::V_dV_t lk{};
      if (heavy) {
        lk = lk_isotropic_score<Real>::V_dV(dist, separation, p1, p2, global);
      }
      return {
          {lj.Vatr, lj.Vrep, lk.V},
          {lj.dVatr_ddist, lj.dVrep_ddist, lk.dV_ddist}};
    } else {
      auto lj = lj_score<Real>::V(dist, separation, p1, p2, global);
      Real lk =
          heavy ? lk_isotropic_score<Real>::V(dist, separation, p1, p2, global)
                : Real(0);
      return {{lj[0], lj[1], lk}, {}};
    }
  }
};

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
