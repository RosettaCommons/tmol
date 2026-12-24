#pragma once

#include <cstdint>
#include <tuple>

#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/gridscore/potentials/grid_interp_point.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

template <typename Real, int N>
using Vec = tmol::portable::Vec<Real, N>;

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
struct GridInterpDispatch {
  static auto forward_with_derivatives(
      ContextManager& mgr,
      TView<Real, 4, D> coefficients,
      TView<Vec<Real, 3>, 1, D> indices,
      TView<Int, 1, D> grid_indices,
      Real out_of_bounds_penalty)
      -> std::tuple<
          TPack<Real, 1, D>,
          TPack<Real, 2, D>,
          TPack<Real, 1, D>,
          TPack<Real, 2, D>>;
};

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Storage,
    typename Int>
struct GridInterpStorageDispatch {
  static auto forward_with_derivatives(
      ContextManager& mgr,
      TView<Storage, 4, D> coefficients,
      TView<Real, 1, D> scales,
      TView<Vec<Real, 3>, 1, D> indices,
      TView<Int, 1, D> grid_indices,
      Real out_of_bounds_penalty)
      -> std::tuple<
          TPack<Real, 1, D>,
          TPack<Real, 2, D>,
          TPack<Real, 1, D>,
          TPack<Real, 2, D>>;
};

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
