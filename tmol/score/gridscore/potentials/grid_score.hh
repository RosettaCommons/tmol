#pragma once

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
using GridVec = tmol::portable::Vec<Real, N>;

// Receptor-grid scoring of ligand poses. Storage defaults to Real with
// HasScales = false for unscaled float/double (and Metal) paths; low-precision
// storage (FP16 / BF16 / FP8-E4M3 with optional per-grid scales) instantiates
// with explicit Storage and HasScales = true.
template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage = Real,
    bool HasScales = false>
struct GridScoreDispatch {
  // Weighted fa_atr / fa_rep / fa_sol / fa_elec (+ the heavy-atom part of the
  // gridded LK-ball total when ``lk_ball`` is non-empty) and the out-of-bounds
  // penalty of every grid-scored atom: (energy [pose, grid atom], gradient
  // [pose, atom]) in Cartesian units; atoms off the grid get zero gradient.
  // One work item per (pose, grid atom), each with its own outputs.
  static auto atoms(
      ContextManager& mgr,
      TView<GridVec<Real, 3>, 2, D> coords,
      TView<Int, 1, D> grid_atoms,
      TView<Int, 2, D> atom_types,
      TView<Real, 2, D> charges,
      TView<Storage, 4, D> atr,
      TView<Storage, 4, D> rep,
      TView<Storage, 4, D> sol,
      TView<Storage, 4, D> elec,
      TView<Storage, 4, D> lk_ball,
      TView<Real, 1, D> origin,
      Real voxel_spacing,
      TView<Real, 1, D> weights,
      Real out_of_bounds_penalty,
      TView<Real, 1, D> atr_scale = {},
      TView<Real, 1, D> rep_scale = {},
      TView<Real, 1, D> sol_scale = {},
      TView<Real, 1, D> elec_scale = {},
      TView<Real, 1, D> lk_ball_scale = {})
      -> std::tuple<TPack<Real, 2, D>, TPack<GridVec<Real, 3>, 2, D>>;

  // Energy-only per-atom grid scoring: skips spline derivative contractions
  // and does not allocate or write coordinate gradients.
  static auto atoms_energy(
      ContextManager& mgr,
      TView<GridVec<Real, 3>, 2, D> coords,
      TView<Int, 1, D> grid_atoms,
      TView<Int, 2, D> atom_types,
      TView<Real, 2, D> charges,
      TView<Storage, 4, D> atr,
      TView<Storage, 4, D> rep,
      TView<Storage, 4, D> sol,
      TView<Storage, 4, D> elec,
      TView<Storage, 4, D> lk_ball,
      TView<Real, 1, D> origin,
      Real voxel_spacing,
      TView<Real, 1, D> weights,
      Real out_of_bounds_penalty,
      TView<Real, 1, D> atr_scale = {},
      TView<Real, 1, D> rep_scale = {},
      TView<Real, 1, D> sol_scale = {},
      TView<Real, 1, D> elec_scale = {},
      TView<Real, 1, D> lk_ball_scale = {}) -> TPack<Real, 2, D>;

  // Rosetta's gridded LK-ball water terms: builds each polar atom's waters,
  // samples the water and bridge grids there, takes the softmax / softmin
  // over the waters and propagates the gradient back to the atoms. Adds to
  // ``energy`` and ``gradient`` in place (atomically on CUDA, serially within
  // a pose on CPU). One work item per (pose, polar atom).
  static void waters(
      ContextManager& mgr,
      TView<GridVec<Real, 3>, 2, D> coords,
      TView<Int, 2, D> polar_atoms,
      TView<Int, 3, D> water_kinds,
      TView<Int, 4, D> water_atoms,
      TView<GridVec<Real, 3>, 3, D> water_params,
      TView<Int, 3, D> water_is_ring,
      TView<Int, 2, D> polar_types,
      TView<Storage, 4, D> water_grid,
      TView<Storage, 4, D> bridge_grid,
      TView<Real, 1, D> origin,
      Real voxel_spacing,
      Real water_distance,
      Real fade,
      bool bridge_enabled,
      TView<Real, 1, D> energy,
      TView<GridVec<Real, 3>, 2, D> gradient,
      float const* packed = nullptr,
      TView<Real, 1, D> water_scale = {},
      TView<Real, 1, D> bridge_scale = {});

  // Energy-only gridded LK-ball water terms: skips spline derivatives and
  // water-frame chain rule, adding only to ``energy`` in place.
  static void waters_energy(
      ContextManager& mgr,
      TView<GridVec<Real, 3>, 2, D> coords,
      TView<Int, 2, D> polar_atoms,
      TView<Int, 3, D> water_kinds,
      TView<Int, 4, D> water_atoms,
      TView<GridVec<Real, 3>, 3, D> water_params,
      TView<Int, 3, D> water_is_ring,
      TView<Int, 2, D> polar_types,
      TView<Storage, 4, D> water_grid,
      TView<Storage, 4, D> bridge_grid,
      TView<Real, 1, D> origin,
      Real voxel_spacing,
      Real water_distance,
      Real fade,
      bool bridge_enabled,
      TView<Real, 1, D> energy,
      float const* packed = nullptr,
      TView<Real, 1, D> water_scale = {},
      TView<Real, 1, D> bridge_scale = {});
};

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
