// Metal-only allocation and shader dispatch for the Torch adapter.
#include <optional>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/backends/metal/score/gridscore/potentials/grid_score_mps_kernels_source.h>
#include <tmol/score/gridscore/potentials/grid_score.hh>
#include <tmol/score/common/device_operations.hh>

namespace tmol::score::gridscore::potentials {

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
    bool HasScales,
    bool NeedGrad>
auto GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales, NeedGrad>::
    atoms(ContextManager& mgr, CtxT ctx) -> AtomResult {
  static_assert(D == tmol::Device::MPS);
  int const n_poses = ctx.coords.size(0), n_grid_atoms = ctx.grid_atoms.size(0);
  auto energy_t = TPack<Real, 2, D>::empty({n_poses, n_grid_atoms});
  ctx.energy = energy_t.view;
  ctx.n_items = n_poses * n_grid_atoms;
  ctx.n_grid_atoms = n_grid_atoms;
  ctx.n_types = ctx.atr.size(0);
  ctx.with_lk_ball = ctx.lk_ball.size(0) > 0;
  std::optional<TPack<GridVec<Real, 3>, 2, D>> gradient_t;
  if constexpr (NeedGrad) {
    gradient_t.emplace(
        TPack<GridVec<Real, 3>, 2, D>::zeros(
            {n_poses, int(ctx.coords.size(1))}));
    ctx.gradient = gradient_t->view;
  }
  common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kGridScoreMetalShaderSource),
      NeedGrad ? "grid_score_atoms_f32" : "grid_score_atoms_energy_f32",
      ctx,
      int64_t(n_poses) * n_grid_atoms,
      false);
  if constexpr (NeedGrad)
    return {energy_t, *gradient_t};
  else
    return energy_t;
}

template struct GridScoreDispatch<
    common::DeviceOperations,
    tmol::Device::MPS,
    float,
    int64_t>;
template struct GridScoreDispatch<
    common::DeviceOperations,
    tmol::Device::MPS,
    float,
    int64_t,
    float,
    false,
    false>;

}  // namespace tmol::score::gridscore::potentials
