#pragma once

namespace tmol {
namespace score {
namespace backbone_torsion {
namespace potentials {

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
