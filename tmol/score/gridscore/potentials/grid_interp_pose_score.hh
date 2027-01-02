#pragma once

#include <limits>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/grid_interp_point.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::gridscore::potentials {

// Caller owns the contiguous output views. A missing scale means identity.
template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage>
void interpolate_grid_points(
    ContextManager& mgr,
    TView<Storage, 4, D> coefficients,
    TView<tmol::portable::Vec<Real, 3>, 1, D> indices,
    TView<Int, 1, D> grid_indices,
    Real out_of_bounds_penalty,
    TView<Real, 1, D> scales,
    TView<Real, 1, D> values,
    TView<Real, 2, D> derivatives,
    TView<Real, 1, D> penalties,
    TView<Real, 2, D> penalty_derivatives) {
  int const n_points = indices.size(0);
  Int const nx = coefficients.size(1);
  Int const ny = coefficients.size(2);
  Int const nz = coefficients.size(3);
  Int const n_grids = coefficients.size(0);
  bool const has_scales = (scales.size(0) > 0);
  LAUNCH_BOX_128;
  auto interpolate_point = [=] TMOL_DEVICE_FUNC(int point) {
    int const int_dims[3] = {int(nx), int(ny), int(nz)};
    Real const position[3] = {
        indices[point][0], indices[point][1], indices[point][2]};
    Int const grid = grid_indices[point];
    auto const stencil =
        make_grid_stencil<Real>(position, int_dims, out_of_bounds_penalty);
    if (grid < 0 || grid >= n_grids || !stencil.valid) {
      Real const nan = std::numeric_limits<Real>::quiet_NaN();
      values[point] = nan;
      penalties[point] = nan;
      for (int axis = 0; axis < 3; ++axis) {
        derivatives[point][axis] = nan;
        penalty_derivatives[point][axis] = nan;
      }
      return;
    }
    Real value, gradient[3];
    contract_grid<D, Real>(coefficients, grid, stencil, value, gradient);
    if (has_scales) {
      Real const s = scales[grid];
      value *= s;
      gradient[0] *= s;
      gradient[1] *= s;
      gradient[2] *= s;
    }
    values[point] = value;
    penalties[point] = stencil.penalty;
    for (int axis = 0; axis < 3; ++axis) {
      derivatives[point][axis] = gradient[axis];
      penalty_derivatives[point][axis] = stencil.penalty_gradient[axis];
    }
  };
  DeviceOps<D>::template forall_independent<launch_t>(
      mgr, n_points, interpolate_point);
}

}  // namespace tmol::score::gridscore::potentials
