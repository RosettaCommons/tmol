#pragma once

#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace backbone_torsion {
namespace potentials {

using tmol::portable::Vec;

template <typename Real>
struct RamaTableParams {
  Real bbstarts[2];
  Real bbsteps[2];
};
template <typename Real>
Real tensor_lane(RamaTableParams<Real>);

}  // namespace potentials
}  // namespace backbone_torsion
}  // namespace score
}  // namespace tmol
