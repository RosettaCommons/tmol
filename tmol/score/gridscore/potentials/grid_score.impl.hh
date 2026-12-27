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

template <tmol::Device D, typename Real, typename Storage, bool HasScales>
TMOL_HOST_DEVICE_FUNC void sample_water_slot(
    GridVec<Real, 3> const& water,
    TView<Real, 1, D> const& origin,
    Real voxel_spacing,
    int const dims[3],
    int ptype,
    TView<Storage, 4, D> const& water_grid,
    TView<Storage, 4, D> const& bridge_grid,
    TView<Real, 1, D> const& water_scale,
    TView<Real, 1, D> const& bridge_scale,
    bool has_water_scale,
    bool has_bridge_scale,
    bool bridge_enabled,
    float const* packed,
    Real& value_water,
    Real (&slope_water)[3],
    Real& value_bridge,
    Real (&slope_bridge)[3]) {
  Real const position[3] = {
      (water[0] - origin[0]) / voxel_spacing,
      (water[1] - origin[1]) / voxel_spacing,
      (water[2] - origin[2]) / voxel_spacing};
  auto const stencil = make_grid_stencil<Real>(position, dims, Real(0));
  if (!stencil.valid) {
    Real const nan = std::numeric_limits<Real>::quiet_NaN();
    value_water = value_bridge = nan;
    for (int axis = 0; axis < 3; ++axis) {
      slope_water[axis] = slope_bridge[axis] = nan;
    }
    return;
  }
  bool paired = false;
#if defined(__CUDA_ARCH__)
  if constexpr (
      D == tmol::Device::CUDA
      && std::is_same_v<Storage, float> && std::is_same_v<Real, float>) {
    if (packed) {
      auto const* plane = reinterpret_cast<float2 const*>(packed)
                          + int64_t(ptype) * dims[0] * dims[1] * dims[2];
      contract_grid_pair(
          plane,
          dims[0],
          dims[1],
          dims[2],
          stencil,
          value_water,
          slope_water,
          value_bridge,
          slope_bridge);
      paired = true;
    }
  }
#else
  (void)packed;
#endif
  if (!paired) {
    contract_grid<D, Real>(
        water_grid, ptype, stencil, value_water, slope_water);
  }
  if constexpr (HasScales) {
    if (has_water_scale) {
      Real const ws = water_scale[ptype];
      value_water *= ws;
      for (int axis = 0; axis < 3; ++axis) slope_water[axis] *= ws;
    }
  }
  if (bridge_enabled) {
    if (!paired) {
      contract_grid<D, Real>(
          bridge_grid, ptype, stencil, value_bridge, slope_bridge);
    }
    if constexpr (HasScales) {
      if (has_bridge_scale) {
        Real const bs = bridge_scale[ptype];
        value_bridge *= bs;
        for (int axis = 0; axis < 3; ++axis) slope_bridge[axis] *= bs;
      }
    }
  } else {
    value_bridge = Real(0);
    slope_bridge[0] = slope_bridge[1] = slope_bridge[2] = Real(0);
  }
}

template <tmol::Device D, typename Real, typename Storage, bool HasScales>
TMOL_HOST_DEVICE_FUNC void sample_water_slot_value(
    GridVec<Real, 3> const& water,
    TView<Real, 1, D> const& origin,
    Real voxel_spacing,
    int const dims[3],
    int ptype,
    TView<Storage, 4, D> const& water_grid,
    TView<Storage, 4, D> const& bridge_grid,
    TView<Real, 1, D> const& water_scale,
    TView<Real, 1, D> const& bridge_scale,
    bool has_water_scale,
    bool has_bridge_scale,
    bool bridge_enabled,
    float const* packed,
    Real& value_water,
    Real& value_bridge) {
  Real const position[3] = {
      (water[0] - origin[0]) / voxel_spacing,
      (water[1] - origin[1]) / voxel_spacing,
      (water[2] - origin[2]) / voxel_spacing};
  auto const stencil = make_grid_value_stencil<Real>(position, dims);
  if (!stencil.valid) {
    Real const nan = std::numeric_limits<Real>::quiet_NaN();
    value_water = value_bridge = nan;
    return;
  }
  bool paired = false;
#if defined(__CUDA_ARCH__)
  if constexpr (
      D == tmol::Device::CUDA
      && std::is_same_v<Storage, float> && std::is_same_v<Real, float>) {
    if (packed) {
      auto const* plane = reinterpret_cast<float2 const*>(packed)
                          + int64_t(ptype) * dims[0] * dims[1] * dims[2];
      contract_grid_pair_value(
          plane, dims[0], dims[1], dims[2], stencil, value_water, value_bridge);
      paired = true;
    }
  }
#else
  (void)packed;
#endif
  if (!paired) {
    value_water = contract_grid_value<D, Real>(water_grid, ptype, stencil);
  }
  if constexpr (HasScales) {
    if (has_water_scale) {
      value_water *= water_scale[ptype];
    }
  }
  if (bridge_enabled) {
    if (!paired) {
      value_bridge = contract_grid_value<D, Real>(bridge_grid, ptype, stencil);
    }
    if constexpr (HasScales) {
      if (has_bridge_scale) {
        value_bridge *= bridge_scale[ptype];
      }
    }
  } else {
    value_bridge = Real(0);
  }
}

template <
    bool NeedGrad,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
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
    TView<Real, 1, D> origin,
    Real voxel_spacing,
    Real water_distance,
    Real fade,
    bool bridge_enabled,
    TView<Real, 1, D> energy,
    TView<GridVec<Real, 3>, 2, D> gradient,
    float const* packed,
    TView<Real, 1, D> water_scale,
    TView<Real, 1, D> bridge_scale) {
  using Real3 = GridVec<Real, 3>;
  int const n_poses = coords.size(0);
  int const n_tables = water_kinds.size(0);
  int const n_polar = polar_atoms.size(1);
  int const n_water_types = water_grid.size(0);
  int const dims[3] = {
      int(water_grid.size(1)),
      int(water_grid.size(2)),
      int(water_grid.size(3))};
  bool const has_water_scale = HasScales && (water_scale.size(0) > 0);
  bool const has_bridge_scale = HasScales && (bridge_scale.size(0) > 0);
  (void)gradient;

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
          Int const ptype_raw = polar_types[table][polar];
          if (ptype_raw < 0 || ptype_raw >= n_water_types) return;
          int const ptype = int(ptype_raw);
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
          Real value_water = Real(0), value_bridge = Real(0);
          Real sw[3] = {Real(0), Real(0), Real(0)};
          Real sb[3] = {Real(0), Real(0), Real(0)};
          (void)origin;
          (void)voxel_spacing;
          (void)dims;
          (void)polar_types;
          (void)water_grid;
          (void)bridge_grid;
          (void)water_scale;
          (void)bridge_scale;
          (void)has_water_scale;
          (void)has_bridge_scale;
          (void)bridge_enabled;
          (void)packed;
          (void)gradient;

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
            if constexpr (NeedGrad) {
              sample_water_slot<D, Real, Storage, HasScales>(
                  water,
                  origin,
                  voxel_spacing,
                  dims,
                  ptype,
                  water_grid,
                  bridge_grid,
                  water_scale,
                  bridge_scale,
                  has_water_scale,
                  has_bridge_scale,
                  bridge_enabled,
                  packed,
                  value_water,
                  sw,
                  value_bridge,
                  sb);
            } else {
              sample_water_slot_value<D, Real, Storage, HasScales>(
                  water,
                  origin,
                  voxel_spacing,
                  dims,
                  ptype,
                  water_grid,
                  bridge_grid,
                  water_scale,
                  bridge_scale,
                  has_water_scale,
                  has_bridge_scale,
                  bridge_enabled,
                  packed,
                  value_water,
                  value_bridge);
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

          if constexpr (NeedGrad) {
            if (active) {
              Real const scale = Real(1) / voxel_spacing;
              Real const weight_water = exp_water / sum_water;
              Real const weight_bridge =
                  bridge_enabled ? (exp_bridge / sum_bridge) : Real(0);
              Real3 dE_dW;
              for (int axis = 0; axis < 3; ++axis) {
                dE_dW[axis] =
                    (weight_water * sw[axis] + weight_bridge * sb[axis])
                    * scale;
              }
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
          Int const ptype_raw = polar_types[table][polar];
          if (ptype_raw < 0 || ptype_raw >= n_water_types) return;
          int const ptype = int(ptype_raw);
          (void)origin;
          (void)voxel_spacing;
          (void)dims;
          (void)polar_types;
          (void)water_grid;
          (void)bridge_grid;
          (void)water_scale;
          (void)bridge_scale;
          (void)has_water_scale;
          (void)has_bridge_scale;
          (void)bridge_enabled;
          (void)gradient;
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
            if constexpr (NeedGrad) {
              sample_water_slot<D, Real, Storage, HasScales>(
                  water,
                  origin,
                  voxel_spacing,
                  dims,
                  ptype,
                  water_grid,
                  bridge_grid,
                  water_scale,
                  bridge_scale,
                  has_water_scale,
                  has_bridge_scale,
                  bridge_enabled,
                  nullptr,
                  value_water[slot],
                  slope_water[slot],
                  value_bridge[slot],
                  slope_bridge[slot]);
            } else {
              sample_water_slot_value<D, Real, Storage, HasScales>(
                  water,
                  origin,
                  voxel_spacing,
                  dims,
                  ptype,
                  water_grid,
                  bridge_grid,
                  water_scale,
                  bridge_scale,
                  has_water_scale,
                  has_bridge_scale,
                  bridge_enabled,
                  nullptr,
                  value_water[slot],
                  value_bridge[slot]);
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

          if constexpr (NeedGrad) {
            Real const scale = Real(1) / voxel_spacing;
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
    typename Int,
    typename Storage,
    bool HasScales>
auto GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales>::atoms(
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
    TView<Real, 1, D> atr_scale,
    TView<Real, 1, D> rep_scale,
    TView<Real, 1, D> sol_scale,
    TView<Real, 1, D> elec_scale,
    TView<Real, 1, D> lk_ball_scale)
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

  using CtxT = GridScoreAtomsCtxT<
      common::TViewBinder<D>::template View,
      Real,
      Int,
      Storage,
      HasScales>;
  CtxT ctx;
  ctx.coords = coords;
  ctx.grid_atoms = grid_atoms;
  ctx.atom_types = atom_types;
  ctx.charges = charges;
  ctx.atr = atr;
  ctx.rep = rep;
  ctx.sol = sol;
  ctx.elec = elec;
  ctx.lk_ball = lk_ball;
  if constexpr (HasScales) {
    ctx.scales.atr_scale = atr_scale;
    ctx.scales.rep_scale = rep_scale;
    ctx.scales.sol_scale = sol_scale;
    ctx.scales.elec_scale = elec_scale;
    ctx.scales.lk_ball_scale = lk_ball_scale;
  }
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

  if constexpr (D == tmol::Device::MPS && !HasScales) {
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
            grid_score_atom_body_at<D, Real, Int, CtxT, true>(ctx, pose, g);
          } else {
            grid_score_atom_body<D, Real, Int, CtxT, true>(ctx, work);
          }
        });
  }
  return {energy_t, gradient_t};
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
    bool HasScales>
auto GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales>::
    atoms_energy(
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
        TView<Real, 1, D> atr_scale,
        TView<Real, 1, D> rep_scale,
        TView<Real, 1, D> sol_scale,
        TView<Real, 1, D> elec_scale,
        TView<Real, 1, D> lk_ball_scale) -> TPack<Real, 2, D> {
  if constexpr (D == tmol::Device::MPS && !HasScales) {
    return std::get<0>(atoms(
        mgr,
        coords,
        grid_atoms,
        atom_types,
        charges,
        atr,
        rep,
        sol,
        elec,
        lk_ball,
        origin,
        voxel_spacing,
        weights,
        out_of_bounds_penalty,
        atr_scale,
        rep_scale,
        sol_scale,
        elec_scale,
        lk_ball_scale));
  } else {
    int const n_poses = coords.size(0);
    int const n_grid_atoms = grid_atoms.size(0);
    int const n_types = atr.size(0);
    bool const with_lk_ball = lk_ball.size(0) > 0;
    auto energy_t = TPack<Real, 2, D>::empty({n_poses, n_grid_atoms});
    auto energy = energy_t.view;

    using CtxT = GridScoreAtomsCtxT<
        common::TViewBinder<D>::template View,
        Real,
        Int,
        Storage,
        HasScales>;
    CtxT ctx;
    ctx.coords = coords;
    ctx.grid_atoms = grid_atoms;
    ctx.atom_types = atom_types;
    ctx.charges = charges;
    ctx.atr = atr;
    ctx.rep = rep;
    ctx.sol = sol;
    ctx.elec = elec;
    ctx.lk_ball = lk_ball;
    if constexpr (HasScales) {
      ctx.scales.atr_scale = atr_scale;
      ctx.scales.rep_scale = rep_scale;
      ctx.scales.sol_scale = sol_scale;
      ctx.scales.elec_scale = elec_scale;
      ctx.scales.lk_ball_scale = lk_ball_scale;
    }
    ctx.origin = origin;
    ctx.weights = weights;
    ctx.energy = energy;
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
            grid_score_atom_body_at<D, Real, Int, CtxT, false>(ctx, pose, g);
          } else {
            grid_score_atom_body<D, Real, Int, CtxT, false>(ctx, work);
          }
        });
    return energy_t;
  }
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
    bool HasScales>
void GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales>::waters(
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
    float const* packed,
    TView<Real, 1, D> water_scale,
    TView<Real, 1, D> bridge_scale) {
  grid_score_detail::
      waters_impl<true, DeviceOps, D, Real, Int, Storage, HasScales>(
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
          origin,
          voxel_spacing,
          water_distance,
          fade,
          bridge_enabled,
          energy,
          gradient,
          packed,
          water_scale,
          bridge_scale);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
    bool HasScales>
void GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales>::
    waters_energy(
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
        float const* packed,
        TView<Real, 1, D> water_scale,
        TView<Real, 1, D> bridge_scale) {
  TView<GridVec<Real, 3>, 2, D> no_gradient{};
  grid_score_detail::
      waters_impl<false, DeviceOps, D, Real, Int, Storage, HasScales>(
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
          origin,
          voxel_spacing,
          water_distance,
          fade,
          bridge_enabled,
          energy,
          no_gradient,
          packed,
          water_scale,
          bridge_scale);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
