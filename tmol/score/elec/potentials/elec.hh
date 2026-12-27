#pragma once

#include <tmol/score/common/diamond_macros.hh>

#include <tmol/score/common/atom_pair.hh>
#include <tmol/score/elec/potentials/params_types.hh>
#include <tmol/score/elec/potentials/potentials.hh>

namespace tmol {
namespace score {
namespace elec {
namespace potentials {

using common::AtomPairResult;

struct ElecPotential {
  enum { channels = 1 };

  template <bool Derivatives, typename Real>
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate(
      Real dist,
      int separation,
      Real q1,
      Real q2,
      ElecGlobalParams<Real> global) {
    AtomPairResult<Real, channels> pair{};
    if constexpr (Derivatives) {
      tie(pair.energy[0], pair.derivative[0]) =
          elec_delec_ddist(dist, q1, q2, Real(separation), global);
    } else {
      pair.energy[0] = elec(dist, q1, q2, Real(separation), global);
    }
    return pair;
  }
};

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
