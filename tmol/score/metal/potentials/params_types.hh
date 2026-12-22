#pragma once

namespace tmol {
namespace score {
namespace metal {
namespace potentials {

// one row per (metal block type, donor key)
template <typename Real>
struct MetalSiteParams {
  Real d0;
  Real well_depth;
  Real radial_sd;
  Real lateral_sd;
};
template <typename Real>
Real tensor_lane(MetalSiteParams<Real>);

// one row per (metal block type, fan atom pair)
template <typename Real>
struct MetalFanParams {
  Real l0;
  Real sd;
};
template <typename Real>
Real tensor_lane(MetalFanParams<Real>);

// one row per donor key: the smallest metal-donor-metal angle a bridge takes,
// and the width of the wall below it, both in radians
template <typename Real>
struct MetalBridgeParams {
  Real floor;
  Real width;
};
template <typename Real>
Real tensor_lane(MetalBridgeParams<Real>);

}  // namespace potentials
}  // namespace metal
}  // namespace score
}  // namespace tmol
