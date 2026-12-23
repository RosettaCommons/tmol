#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/gen_coord.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/gridscore/potentials/grid_interp_point.hh>
#include <tmol/score/gridscore/potentials/grid_score.hh>
#include <tmol/score/gridscore/potentials/grid_score_ctx.hh>
#include <tmol/score/gridscore/potentials/grid_score_kernels.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/score/gridscore/potentials/grid_score_mps_kernels_source.h>
#endif
#include <tmol/score/lk_ball/potentials/water.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace grid_score_detail {

// Reused across the grid contraction and the chain rule. Donors only use
// the donor-H displacement and its length; their third atom can be -1.
template <typename Real>
struct WaterFrame {
  GridVec<Real, 3> a, b, c, ab, cb;
  Real length, squared_length;
};

// Position of one LK-ball water from the current ligand coordinates.
template <tmol::Device D, typename Real, typename Int>
TMOL_HOST_DEVICE_FUNC GridVec<Real, 3> water_position(
    TView<GridVec<Real, 3>, 2, D> const& coords,
    int pose,
    Int kind,
    Int a0,
    Int a1,
    Int a2,
    GridVec<Real, 3> const& params,
    bool ring,
    Real water_distance,
    WaterFrame<Real>& f) {
  using Real3 = GridVec<Real, 3>;
  f.a = coords[pose][a0];
  f.b = coords[pose][a1];
  if (kind == 1) {
    f.ab = f.b - f.a;
    f.squared_length = f.ab.squaredNorm();
    f.length = tmol::portable::math::sqrt(f.squared_length);
    return f.squared_length > 0 ? f.a + water_distance * (f.ab / f.length)
                                : f.a;
  }
  f.c = coords[pose][a2];
  if (ring) f.b = (f.b + f.c) / Real(2);
  f.ab = f.a - f.b;
  f.cb = f.c - f.b;
  f.length = f.ab.norm();
  Real3 const result = common::build_coordinate<Real>::V_from_axes(
      f.a,
      f.length == 0 ? f.ab : f.ab / f.length,
      f.cb,
      water_distance,
      params[1],
      params[2]);
  bool const finite = std::isfinite(result[0]) && std::isfinite(result[1])
                      && std::isfinite(result[2]);
  return finite ? result : f.a;
}

// Adds dE/d(water position) to the gradient of the atoms that built the water.
template <tmol::Device D, typename Real, typename Int>
TMOL_HOST_DEVICE_FUNC void propagate_water_gradient(
    WaterFrame<Real> const& f,
    TView<GridVec<Real, 3>, 2, D> gradient,
    int pose,
    Int kind,
    Int a0,
    Int a1,
    Int a2,
    GridVec<Real, 3> const& params,
    bool ring,
    Real water_distance,
    GridVec<Real, 3> const& dE_dW) {
  using Real3 = GridVec<Real, 3>;
  if (kind == 1) {
    auto const deriv =
        lk_ball::potentials::build_don_water<Real>::dV_from_frame(
            f.ab, f.squared_length, water_distance / f.length);
    common::accumulate<D, Real3>::add(gradient[pose][a0], deriv.dD * dE_dW);
    common::accumulate<D, Real3>::add(gradient[pose][a1], deriv.dH * dE_dW);
    return;
  }
  auto const deriv = common::build_coordinate<Real>::dV_from_frame(
      f.a,
      f.b,
      f.c,
      f.ab,
      f.cb,
      f.length,
      water_distance,
      params[1],
      params[2]);
  common::accumulate<D, Real3>::add(gradient[pose][a0], deriv.dp * dE_dW);
  if (ring) {
    common::accumulate<D, Real3>::add(
        gradient[pose][a1], Real(0.5) * deriv.dgp * dE_dW);
    common::accumulate<D, Real3>::add(
        gradient[pose][a2], Real(0.5) * deriv.dgp * dE_dW);
  } else {
    common::accumulate<D, Real3>::add(gradient[pose][a1], deriv.dgp * dE_dW);
  }
  common::accumulate<D, Real3>::add(gradient[pose][a2], deriv.dggp * dE_dW);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Storage,
    typename Int,
    bool HasScales>
void waters_impl(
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
    TView<Real, 1, D> water_scale,
    TView<Real, 1, D> bridge_scale,
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    Real water_distance,
    Real fade,
    bool bridge_enabled,
    TView<Real, 1, D> energy,
    TView<GridVec<Real, 3>, 2, D> gradient,
    float const* packed = nullptr) {
  using Real3 = GridVec<Real, 3>;
  int const n_poses = coords.size(0);
  int const n_tables = water_kinds.size(0);
  int const n_polar = polar_atoms.size(1);
  int const dims[3] = {
      int(water_grid.size(1)),
      int(water_grid.size(2)),
      int(water_grid.size(3))};
  bool const has_water_scale = HasScales && (water_scale.size(0) > 0);
  bool const has_bridge_scale = HasScales && (bridge_scale.size(0) > 0);

#ifdef __CUDACC__
  if constexpr (D == tmol::Device::CUDA) {
    // 1 water slot per thread; 4 consecutive lanes form a polar atom's water
    // group and reduce softmax/softmin via warp shuffles.
    LAUNCH_BOX_128;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_polar * 4, [=] TMOL_DEVICE_FUNC(int work) {
          int const polar_work = work >> 2;
          int const slot = work & 3;
          int const pose = polar_work % n_poses;
          int const polar = polar_work / n_poses;
          int const table = pose % n_tables;
          Real const scale = Real(1) / voxel_spacing;
          unsigned const mask = __activemask();

          Int const kind = water_kinds[table][polar][slot];
          bool const active = kind != 0;
          int any = active ? 1 : 0;
          any |= __shfl_xor_sync(mask, any, 1);
          any |= __shfl_xor_sync(mask, any, 2);
          if (!any) return;

          Int a0 = 0, a1 = 0, a2 = 0;
          WaterFrame<Real> frame;
          Real3 params;
          bool is_ring = false;
          Real value_water = Real(0);
          Real value_bridge = Real(0);
          Real sw0 = Real(0), sw1 = Real(0), sw2 = Real(0);
          Real sb0 = Real(0), sb1 = Real(0), sb2 = Real(0);

          if (active) {
            a0 = water_atoms[table][polar][slot][0];
            a1 = water_atoms[table][polar][slot][1];
            a2 = water_atoms[table][polar][slot][2];
            params = water_params[table][polar][slot];
            is_ring = water_is_ring[table][polar][slot] != 0;
            Real3 const water = water_position<D, Real, Int>(
                coords,
                pose,
                kind,
                a0,
                a1,
                a2,
                params,
                is_ring,
                water_distance,
                frame);
            Real position[3] = {
                (water[0] - origin[0]) / voxel_spacing,
                (water[1] - origin[1]) / voxel_spacing,
                (water[2] - origin[2]) / voxel_spacing};
            auto const stencil =
                make_grid_stencil<Real>(position, dims, Real(0));
            if (!stencil.valid) {
              Real const nan = std::numeric_limits<Real>::quiet_NaN();
              value_water = nan;
              value_bridge = nan;
              sw0 = sw1 = sw2 = nan;
              sb0 = sb1 = sb2 = nan;
            } else {
              int const ptype = int(polar_types[table][polar]);
              Real sw[3], sb[3];
              auto const* pair_data = packed;
              bool paired = false;
              if constexpr (!HasScales && std::is_same_v<Real, float>) {
                if (pair_data) {
                  auto const* plane =
                      reinterpret_cast<float2 const*>(pair_data)
                      + int64_t(ptype) * dims[0] * dims[1] * dims[2];
                  contract_grid_pair(
                      plane,
                      dims[1],
                      dims[2],
                      stencil,
                      value_water,
                      sw,
                      value_bridge,
                      sb);
                  paired = true;
                }
              }
              if (!paired) {
                contract_grid<D, Real>(
                    water_grid, ptype, stencil, value_water, sw);
              }
              if (has_water_scale) {
                Real const ws = water_scale[ptype];
                value_water *= ws;
                sw[0] *= ws;
                sw[1] *= ws;
                sw[2] *= ws;
              }
              sw0 = sw[0];
              sw1 = sw[1];
              sw2 = sw[2];
              if (bridge_enabled) {
                if (!paired)
                  contract_grid<D, Real>(
                      bridge_grid, ptype, stencil, value_bridge, sb);
                if (has_bridge_scale) {
                  Real const bs = bridge_scale[ptype];
                  value_bridge *= bs;
                  sb[0] *= bs;
                  sb[1] *= bs;
                  sb[2] *= bs;
                }
                sb0 = sb[0];
                sb1 = sb[1];
                sb2 = sb[2];
              }
            }
          }

          auto shfl_max4 = [mask](Real x) -> Real {
            Real y = __shfl_xor_sync(mask, x, 1);
            x = (x != x || y != y) ? std::numeric_limits<Real>::quiet_NaN()
                                   : (x > y ? x : y);
            y = __shfl_xor_sync(mask, x, 2);
            return (x != x || y != y) ? std::numeric_limits<Real>::quiet_NaN()
                                      : (x > y ? x : y);
          };
          auto shfl_sum4 = [mask](Real x) -> Real {
            x += __shfl_xor_sync(mask, x, 1);
            x += __shfl_xor_sync(mask, x, 2);
            return x;
          };

          Real const neg_inf = -std::numeric_limits<Real>::infinity();
          Real const w_scaled = active ? (value_water / fade) : neg_inf;
          Real const max_water = shfl_max4(w_scaled);
          Real const exp_water =
              active ? std::exp(w_scaled - max_water) : Real(0);
          Real const sum_water = shfl_sum4(exp_water);

          Real max_bridge = neg_inf;
          Real exp_bridge = Real(0);
          Real sum_bridge = Real(1);
          if (bridge_enabled) {
            Real const b_scaled = active ? (-value_bridge / fade) : neg_inf;
            max_bridge = shfl_max4(b_scaled);
            exp_bridge = active ? std::exp(b_scaled - max_bridge) : Real(0);
            sum_bridge = shfl_sum4(exp_bridge);
          }

          if (slot == 0) {
            Real polar_energy = fade * (max_water + std::log(sum_water));
            if (bridge_enabled) {
              polar_energy -= fade * (max_bridge + std::log(sum_bridge));
            }
            common::accumulate<D, Real>::add(energy[pose], polar_energy);
          }

          if (active) {
            Real const weight_water = exp_water / sum_water;
            Real const weight_bridge =
                bridge_enabled ? (exp_bridge / sum_bridge) : Real(0);
            Real3 dE_dW;
            dE_dW[0] = (weight_water * sw0 + weight_bridge * sb0) * scale;
            dE_dW[1] = (weight_water * sw1 + weight_bridge * sb1) * scale;
            dE_dW[2] = (weight_water * sw2 + weight_bridge * sb2) * scale;
            propagate_water_gradient<D, Real, Int>(
                frame,
                gradient,
                pose,
                kind,
                a0,
                a1,
                a2,
                params,
                is_ring,
                water_distance,
                dE_dW);
          }
        });
  } else {
#endif
    LAUNCH_BOX_32;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_polar, [=] TMOL_DEVICE_FUNC(int work) {
          int const pose = work / n_polar;
          int const polar = work % n_polar;
          int const table = pose % n_tables;
          Real const scale = Real(1) / voxel_spacing;
          {
            WaterFrame<Real> frames[4];
            bool active[4];
            bool any_water = false;
            Real value_water[4], value_bridge[4];
            Real slope_water[4][3], slope_bridge[4][3];
            for (int slot = 0; slot < 4; ++slot) {
              active[slot] = water_kinds[table][polar][slot] != 0;
              any_water = any_water || active[slot];
              if (!active[slot]) continue;
              Real3 const water = water_position<D, Real, Int>(
                  coords,
                  pose,
                  water_kinds[table][polar][slot],
                  water_atoms[table][polar][slot][0],
                  water_atoms[table][polar][slot][1],
                  water_atoms[table][polar][slot][2],
                  water_params[table][polar][slot],
                  water_is_ring[table][polar][slot] != 0,
                  water_distance,
                  frames[slot]);
              Real position[3];
              for (int axis = 0; axis < 3; ++axis) {
                position[axis] = (water[axis] - origin[axis]) / voxel_spacing;
              }
              auto const stencil =
                  make_grid_stencil<Real>(position, dims, Real(0));
              if (!stencil.valid) {
                Real const nan = std::numeric_limits<Real>::quiet_NaN();
                value_water[slot] = value_bridge[slot] = nan;
                for (int axis = 0; axis < 3; ++axis) {
                  slope_water[slot][axis] = slope_bridge[slot][axis] = nan;
                }
                continue;
              }
              int const ptype = int(polar_types[table][polar]);
              contract_grid<D, Real>(
                  water_grid,
                  ptype,
                  stencil,
                  value_water[slot],
                  slope_water[slot]);
              if (has_water_scale) {
                Real const ws = water_scale[ptype];
                value_water[slot] *= ws;
                for (int axis = 0; axis < 3; ++axis) {
                  slope_water[slot][axis] *= ws;
                }
              }
              if (bridge_enabled) {
                contract_grid<D, Real>(
                    bridge_grid,
                    ptype,
                    stencil,
                    value_bridge[slot],
                    slope_bridge[slot]);
                if (has_bridge_scale) {
                  Real const bs = bridge_scale[ptype];
                  value_bridge[slot] *= bs;
                  for (int axis = 0; axis < 3; ++axis) {
                    slope_bridge[slot][axis] *= bs;
                  }
                }
              } else {
                value_bridge[slot] = Real(0);
                slope_bridge[slot][0] = slope_bridge[slot][1] =
                    slope_bridge[slot][2] = Real(0);
              }
            }
            if (!any_water) return;

            Real max_water = -std::numeric_limits<Real>::infinity();
            Real max_bridge = -std::numeric_limits<Real>::infinity();
            for (int slot = 0; slot < 4; ++slot) {
              if (!active[slot]) continue;
              max_water = std::max(max_water, value_water[slot] / fade);
              if (bridge_enabled) {
                max_bridge = std::max(max_bridge, -value_bridge[slot] / fade);
              }
            }
            Real sum_water = 0, sum_bridge = 0;
            for (int slot = 0; slot < 4; ++slot) {
              if (!active[slot]) continue;
              sum_water += std::exp(value_water[slot] / fade - max_water);
              if (bridge_enabled) {
                sum_bridge += std::exp(-value_bridge[slot] / fade - max_bridge);
              }
            }
            Real polar_energy = fade * (max_water + std::log(sum_water));
            if (bridge_enabled) {
              polar_energy -= fade * (max_bridge + std::log(sum_bridge));
            }
            common::accumulate<D, Real>::add(energy[pose], polar_energy);

            for (int slot = 0; slot < 4; ++slot) {
              if (!active[slot]) continue;
              Real const weight_water =
                  std::exp(value_water[slot] / fade - max_water) / sum_water;
              Real const weight_bridge =
                  bridge_enabled
                      ? std::exp(-value_bridge[slot] / fade - max_bridge)
                            / sum_bridge
                      : Real(0);
              Real3 dE_dW;
              for (int axis = 0; axis < 3; ++axis) {
                dE_dW[axis] = (weight_water * slope_water[slot][axis]
                               + weight_bridge * slope_bridge[slot][axis])
                              * scale;
              }
              propagate_water_gradient<D, Real, Int>(
                  frames[slot],
                  gradient,
                  pose,
                  water_kinds[table][polar][slot],
                  water_atoms[table][polar][slot][0],
                  water_atoms[table][polar][slot][1],
                  water_atoms[table][polar][slot][2],
                  water_params[table][polar][slot],
                  water_is_ring[table][polar][slot] != 0,
                  water_distance,
                  dE_dW);
            }
          }
        });
#ifdef __CUDACC__
  }
#endif
}

}  // namespace grid_score_detail

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
auto GridScoreDispatch<DeviceOps, D, Real, Int>::atoms(
    ContextManager& mgr,
    TView<GridVec<Real, 3>, 2, D> coords,
    TView<Int, 1, D> grid_atoms,
    TView<Int, 2, D> atom_types,
    TView<Real, 2, D> charges,
    TView<Real, 4, D> atr,
    TView<Real, 4, D> rep,
    TView<Real, 4, D> sol,
    TView<Real, 4, D> elec,
    TView<Real, 4, D> lk_ball,
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    TView<Real, 1, D> weights,
    Real out_of_bounds_penalty)
    -> std::tuple<TPack<Real, 2, D>, TPack<GridVec<Real, 3>, 2, D>> {
  int const n_poses = coords.size(0);
  int const n_atoms = coords.size(1);
  int const n_grid_atoms = grid_atoms.size(0);
  int const n_types = atr.size(0);
  bool const with_lk_ball = lk_ball.size(0) > 0;
  auto energy_t = TPack<Real, 2, D>::empty({n_poses, n_grid_atoms});
  auto gradient_t = TPack<GridVec<Real, 3>, 2, D>::zeros({n_poses, n_atoms});
  auto energy = energy_t.view;
  auto gradient = gradient_t.view;

  GridScoreAtomsCtxT<common::TViewBinder<D>::template View, Real, Int> ctx;
  ctx.coords = coords;
  ctx.grid_atoms = grid_atoms;
  ctx.atom_types = atom_types;
  ctx.charges = charges;
  ctx.atr = atr;
  ctx.rep = rep;
  ctx.sol = sol;
  ctx.elec = elec;
  ctx.lk_ball = lk_ball;
  ctx.origin = origin;
  ctx.weights = weights;
  ctx.energy = energy;
  ctx.gradient = gradient;
  ctx.n_items = n_poses * n_grid_atoms;
  ctx.n_grid_atoms = n_grid_atoms;
  ctx.n_types = n_types;
  ctx.with_lk_ball = with_lk_ball;
  ctx.voxel_spacing = voxel_spacing;
  ctx.out_of_bounds_penalty = out_of_bounds_penalty;

  if (D == tmol::Device::MPS) {
    // Metal cannot launch a device lambda; the same body is reached through
    // a named entry, one thread per (pose, grid atom).
    common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kGridScoreMetalShaderSource),
        "grid_score_atoms_f32",
        ctx,
        int64_t(n_poses) * n_grid_atoms,
        false);
  } else {
    LAUNCH_BOX_128;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_grid_atoms, [ctx, n_poses] TMOL_DEVICE_FUNC(int work) {
          if constexpr (D == tmol::Device::CUDA) {
            int const pose = work % n_poses;
            int const g = work / n_poses;
            grid_score_atom_body_at<D, Real, Int>(ctx, pose, g);
          } else {
            grid_score_atom_body<D, Real, Int>(ctx, work);
          }
        });
  }
  return {energy_t, gradient_t};
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
void GridScoreDispatch<DeviceOps, D, Real, Int>::waters(
    ContextManager& mgr,
    TView<GridVec<Real, 3>, 2, D> coords,
    TView<Int, 2, D> polar_atoms,
    TView<Int, 3, D> water_kinds,
    TView<Int, 4, D> water_atoms,
    TView<GridVec<Real, 3>, 3, D> water_params,
    TView<Int, 3, D> water_is_ring,
    TView<Int, 2, D> polar_types,
    TView<Real, 4, D> water_grid,
    TView<Real, 4, D> bridge_grid,
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    Real water_distance,
    Real fade,
    bool bridge_enabled,
    TView<Real, 1, D> energy,
    TView<GridVec<Real, 3>, 2, D> gradient,
    float const* packed) {
  TView<Real, 1, D> empty_scale;
  grid_score_detail::waters_impl<DeviceOps, D, Real, Real, Int, false>(
      mgr,
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      empty_scale,
      empty_scale,
      origin,
      voxel_spacing,
      water_distance,
      fade,
      bridge_enabled,
      energy,
      gradient,
      packed);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Storage,
    typename Int>
auto GridScoreStorageDispatch<DeviceOps, D, Real, Storage, Int>::atoms(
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
    TView<Real, 1, D> atr_scale,
    TView<Real, 1, D> rep_scale,
    TView<Real, 1, D> sol_scale,
    TView<Real, 1, D> elec_scale,
    TView<Real, 1, D> lk_ball_scale,
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    TView<Real, 1, D> weights,
    Real out_of_bounds_penalty)
    -> std::tuple<TPack<Real, 2, D>, TPack<GridVec<Real, 3>, 2, D>> {
  int const n_poses = coords.size(0);
  int const n_atoms = coords.size(1);
  int const n_grid_atoms = grid_atoms.size(0);
  int const n_types = atr.size(0);
  bool const with_lk_ball = lk_ball.size(0) > 0;
  auto energy_t = TPack<Real, 2, D>::empty({n_poses, n_grid_atoms});
  auto gradient_t = TPack<GridVec<Real, 3>, 2, D>::zeros({n_poses, n_atoms});
  auto energy = energy_t.view;
  auto gradient = gradient_t.view;

  GridScoreAtomsStorageCtxT<
      common::TViewBinder<D>::template View,
      Real,
      Storage,
      Int>
      ctx;
  ctx.coords = coords;
  ctx.grid_atoms = grid_atoms;
  ctx.atom_types = atom_types;
  ctx.charges = charges;
  ctx.atr = atr;
  ctx.rep = rep;
  ctx.sol = sol;
  ctx.elec = elec;
  ctx.lk_ball = lk_ball;
  ctx.atr_scale = atr_scale;
  ctx.rep_scale = rep_scale;
  ctx.sol_scale = sol_scale;
  ctx.elec_scale = elec_scale;
  ctx.lk_ball_scale = lk_ball_scale;
  ctx.origin = origin;
  ctx.weights = weights;
  ctx.energy = energy;
  ctx.gradient = gradient;
  ctx.n_items = n_poses * n_grid_atoms;
  ctx.n_grid_atoms = n_grid_atoms;
  ctx.n_types = n_types;
  ctx.with_lk_ball = with_lk_ball;
  ctx.voxel_spacing = voxel_spacing;
  ctx.out_of_bounds_penalty = out_of_bounds_penalty;

  LAUNCH_BOX_128;
  DeviceOps<D>::template forall_grouped<launch_t>(
      mgr, n_poses, n_grid_atoms, [ctx, n_poses] TMOL_DEVICE_FUNC(int work) {
        if constexpr (D == tmol::Device::CUDA) {
          int const pose = work % n_poses;
          int const g = work / n_poses;
          grid_score_atom_body_at<D, Real, Int>(ctx, pose, g);
        } else {
          grid_score_atom_body<D, Real, Int>(ctx, work);
        }
      });
  return {energy_t, gradient_t};
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Storage,
    typename Int>
void GridScoreStorageDispatch<DeviceOps, D, Real, Storage, Int>::waters(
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
    TView<Real, 1, D> water_scale,
    TView<Real, 1, D> bridge_scale,
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    Real water_distance,
    Real fade,
    bool bridge_enabled,
    TView<Real, 1, D> energy,
    TView<GridVec<Real, 3>, 2, D> gradient) {
  grid_score_detail::waters_impl<DeviceOps, D, Real, Storage, Int, true>(
      mgr,
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      water_scale,
      bridge_scale,
      origin,
      voxel_spacing,
      water_distance,
      fade,
      bridge_enabled,
      energy,
      gradient);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
