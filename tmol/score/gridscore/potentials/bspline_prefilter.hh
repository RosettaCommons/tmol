#pragma once

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

// In-place mirror-boundary cubic B-spline prefilter along the three spatial
// axes of a contiguous [batch, nx, ny, nz] float64 tensor.
template <template <tmol::Device> class DeviceOps, tmol::Device D>
struct BSplinePrefilterDispatch {
  static void prefilter_3d_inplace(
      ContextManager& mgr, TView<double, 4, D> data);
};

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
