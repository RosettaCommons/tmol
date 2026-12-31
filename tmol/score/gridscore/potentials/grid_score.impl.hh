#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/gen_coord.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/grid_interp_point.hh>
#include <tmol/score/gridscore/potentials/grid_score.hh>
#include <tmol/score/gridscore/potentials/grid_score_kernels.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/score/gridscore/potentials/grid_score_mps_kernels_source.h>
#endif
#include <tmol/score/lk_ball/potentials/water.hh>

namespace tmol::score::gridscore::potentials {

namespace grid_score_detail {

// Reused across the grid contraction and the chain rule. Donors only use
// the donor-H displacement and its length; their third atom can be -1.
template <typename Real, typename Int>
struct WaterFrame {
  using Real3 = GridVec<Real, 3>;
  Int kind, a0, a1, a2;
  Real3 params;
  bool ring;
  Real water_distance;
  Real3 a, b, c, ab, cb;
  Real length, squared_length;

  template <tmol::Device D>
  TMOL_HOST_DEVICE_FUNC Real3
  position(TView<Real3, 2, D> const& coords, int pose) {
    a = coords[pose][a0];
    b = coords[pose][a1];
    if (kind == 1) {
      ab = b - a;
      squared_length = ab.squaredNorm();
      length = tmol::portable::math::sqrt(squared_length);
      return squared_length > 0 ? a + water_distance * (ab / length) : a;
    }
    c = coords[pose][a2];
    if (ring) b = (b + c) / Real(2);
    ab = a - b;
    cb = c - b;
    length = ab.norm();
    Real3 const res = common::build_coordinate<Real>::V_from_axes(
        a,
        length == 0 ? ab : ab / length,
        cb,
        water_distance,
        params[1],
        params[2]);
    return (std::isfinite(res[0]) && std::isfinite(res[1])
            && std::isfinite(res[2]))
               ? res
               : a;
  }

  template <tmol::Device D>
  TMOL_HOST_DEVICE_FUNC void propagate(
      TView<Real3, 2, D> gradient, int pose, Real3 const& dE_dW) const {
    auto add = [&](Int atom, Real3 const& v) {
      common::accumulate<D, Real3>::add(gradient[pose][atom], v);
    };
    if (kind == 1) {
      auto const deriv =
          lk_ball::potentials::build_don_water<Real>::dV_from_frame(
              ab, squared_length, water_distance / length);
      add(a0, deriv.dD * dE_dW);
      add(a1, deriv.dH * dE_dW);
      return;
    }
    auto const deriv = common::build_coordinate<Real>::dV_from_frame(
        a, b, c, ab, cb, length, water_distance, params[1], params[2]);
    add(a0, deriv.dp * dE_dW);
    if (ring) {
      Real3 const half = Real(0.5) * deriv.dgp * dE_dW;
      add(a1, half);
      add(a2, half);
    } else {
      add(a1, deriv.dgp * dE_dW);
    }
    add(a2, deriv.dggp * dE_dW);
  }
};

template <typename Real>
struct SoftStat {
  Real max, sum;
};

template <
    tmol::Device D,
    typename Real,
    typename Storage,
    bool HasScales,
    bool NeedGrad>
struct WaterSampler {
  using Real3 = GridVec<Real, 3>;
  TView<Real, 1, D> origin;
  Real voxel_spacing;
  int dims[3];
  TView<Storage, 4, D> water_grid, bridge_grid;
  TView<Real, 1, D> water_scale, bridge_scale;
  bool has_water_scale, has_bridge_scale, bridge_enabled;
  float const* packed;

  TMOL_HOST_DEVICE_FUNC Real
  polar_energy(Real fade, SoftStat<Real> w, SoftStat<Real> b) const {
    Real result = fade * (w.max + std::log(w.sum));
    if (bridge_enabled) result -= fade * (b.max + std::log(b.sum));
    return result;
  }

  TMOL_HOST_DEVICE_FUNC void sample(
      Real3 const& water,
      int ptype,
      Real& vw,
      Real (&sw)[3],
      Real& vb,
      Real (&sb)[3]) const {
    Real const position[3] = {
        (water[0] - origin[0]) / voxel_spacing,
        (water[1] - origin[1]) / voxel_spacing,
        (water[2] - origin[2]) / voxel_spacing};
    auto const stencil =
        make_grid_stencil<Real, NeedGrad>(position, dims, Real(0));
    auto fill = [](Real v, Real& dst, Real(&slope)[3]) {
      dst = v;
      if constexpr (NeedGrad) slope[0] = slope[1] = slope[2] = v;
    };
    if (!stencil.valid) {
      Real const nan = std::numeric_limits<Real>::quiet_NaN();
      fill(nan, vw, sw);
      fill(nan, vb, sb);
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
            plane, dims[0], dims[1], dims[2], stencil, vw, sw, vb, sb);
        paired = true;
      }
    }
#else
    (void)packed;
#endif
    auto scale = [](Real factor, Real& val, Real(&sl)[3]) {
      val *= factor;
      if constexpr (NeedGrad)
        for (int axis = 0; axis < 3; ++axis) sl[axis] *= factor;
    };
    if (!paired) contract_grid<D, Real>(water_grid, ptype, stencil, vw, sw);
    if constexpr (HasScales)
      if (has_water_scale) scale(water_scale[ptype], vw, sw);
    if (bridge_enabled) {
      if (!paired) contract_grid<D, Real>(bridge_grid, ptype, stencil, vb, sb);
      if constexpr (HasScales)
        if (has_bridge_scale) scale(bridge_scale[ptype], vb, sb);
    } else {
      fill(Real(0), vb, sb);
    }
  }
  TMOL_HOST_DEVICE_FUNC Real3
  dE_dW(Real ww, Real exp_b, Real sum_b, Real const* sw, Real const* sb) const {
    Real const wb = bridge_enabled ? (exp_b / sum_b) : Real(0);
    Real const scale = Real(1) / voxel_spacing;
    return {
        (ww * sw[0] + wb * sb[0]) * scale,
        (ww * sw[1] + wb * sb[1]) * scale,
        (ww * sw[2] + wb * sb[2]) * scale};
  }
};

}  // namespace grid_score_detail
template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename Storage,
    bool HasScales,
    bool NeedGrad>
void GridScoreDispatch<DeviceOps, D, Real, Int, Storage, HasScales, NeedGrad>::
    waters(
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
  using namespace grid_score_detail;
  int const n_poses = coords.size(0), n_tables = water_kinds.size(0);
  int const n_polar = polar_atoms.size(1), n_water_types = water_grid.size(0);
  WaterSampler<D, Real, Storage, HasScales, NeedGrad> const sampler{
      origin,
      voxel_spacing,
      {int(water_grid.size(1)),
       int(water_grid.size(2)),
       int(water_grid.size(3))},
      water_grid,
      bridge_grid,
      water_scale,
      bridge_scale,
      HasScales && water_scale.size(0) > 0,
      HasScales && bridge_scale.size(0) > 0,
      bridge_enabled,
      D == tmol::Device::CUDA ? packed : nullptr};
  auto bind_frame =
      [=] TMOL_DEVICE_FUNC(
          WaterFrame<Real, Int>& f, int table, int polar, int slot, Int kind) {
        auto const a = water_atoms[table][polar][slot];
        f.kind = kind;
        f.a0 = a[0];
        f.a1 = a[1];
        f.a2 = a[2];
        f.params = water_params[table][polar][slot];
        f.ring = water_is_ring[table][polar][slot] != 0;
        f.water_distance = water_distance;
      };

#ifdef __CUDACC__
  if constexpr (D == tmol::Device::CUDA) {
    // 1 water slot per thread; 4 consecutive lanes form a polar atom's water
    // group and reduce softmax/softmin via warp shuffles.
    LAUNCH_BOX_128;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_polar * 4, [=] TMOL_DEVICE_FUNC(int work) {
          int const polar_work = work >> 2, slot = work & 3;
          int const pose = polar_work % n_poses, polar = polar_work / n_poses;
          int const table = pose % n_tables;
          Int const ptype_raw = polar_types[table][polar];
          if (ptype_raw < 0 || ptype_raw >= n_water_types) return;
          unsigned const mask = __activemask();
          Int const kind = water_kinds[table][polar][slot];
          bool const active = kind != 0;
          int any = active ? 1 : 0;
          any |= __shfl_xor_sync(mask, any, 1);
          any |= __shfl_xor_sync(mask, any, 2);
          if (!any) return;

          WaterFrame<Real, Int> frame;
          Real vw = Real(0), vb = Real(0);
          Real sw[3] = {Real(0), Real(0), Real(0)};
          Real sb[3] = {Real(0), Real(0), Real(0)};
          (void)gradient;  // NVCC requires capture outside if constexpr.
          if (active) {
            bind_frame(frame, table, polar, slot, kind);
            sampler.sample(
                frame.position(coords, pose), int(ptype_raw), vw, sw, vb, sb);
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
          Real const w_scaled = active ? (vw / fade) : neg_inf;
          Real const max_w = shfl_max4(w_scaled);
          Real const exp_w = active ? std::exp(w_scaled - max_w) : Real(0);
          Real const sum_w = shfl_sum4(exp_w);
          Real max_b = neg_inf, exp_b = Real(0), sum_b = Real(1);
          if (sampler.bridge_enabled) {
            Real const b_scaled = active ? (-vb / fade) : neg_inf;
            max_b = shfl_max4(b_scaled);
            exp_b = active ? std::exp(b_scaled - max_b) : Real(0);
            sum_b = shfl_sum4(exp_b);
          }
          if (slot == 0)
            common::accumulate<D, Real>::add(
                energy[pose],
                sampler.polar_energy(fade, {max_w, sum_w}, {max_b, sum_b}));
          if constexpr (NeedGrad)
            if (active)
              frame.propagate(
                  gradient,
                  pose,
                  sampler.dE_dW(exp_w / sum_w, exp_b, sum_b, sw, sb));
        });
  } else {
#endif
    LAUNCH_BOX_32;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_polar, [=] TMOL_DEVICE_FUNC(int work) {
          int const pose = work / n_polar, polar = work % n_polar;
          int const table = pose % n_tables;
          Int const ptype_raw = polar_types[table][polar];
          if (ptype_raw < 0 || ptype_raw >= n_water_types) return;
          WaterFrame<Real, Int> frames[4];
          Real vw[4], vb[4], sw[4][3], sb[4][3];
          (void)gradient;
          bool active[4], any_water = false;
          for (int slot = 0; slot < 4; ++slot) {
            Int const kind = water_kinds[table][polar][slot];
            active[slot] = kind != 0;
            any_water = any_water || active[slot];
            if (!active[slot]) continue;
            bind_frame(frames[slot], table, polar, slot, kind);
            sampler.sample(
                frames[slot].position(coords, pose),
                int(ptype_raw),
                vw[slot],
                sw[slot],
                vb[slot],
                sb[slot]);
          }
          if (!any_water) return;

          Real const neg_inf = -std::numeric_limits<Real>::infinity();
          auto soft_reduce = [&](bool is_bridge,
                                 Real(&exps)[4]) -> SoftStat<Real> {
            Real mx = neg_inf, sum = Real(0);
            for (int slot = 0; slot < 4; ++slot)
              if (active[slot])
                mx = std::max(mx, (is_bridge ? -vb[slot] : vw[slot]) / fade);
            for (int slot = 0; slot < 4; ++slot)
              if (active[slot]) {
                exps[slot] =
                    std::exp((is_bridge ? -vb[slot] : vw[slot]) / fade - mx);
                sum += exps[slot];
              }
            return {mx, sum};
          };

          Real exp_w[4], exp_b[4];
          auto const w = soft_reduce(false, exp_w);
          auto const b = sampler.bridge_enabled
                             ? soft_reduce(true, exp_b)
                             : SoftStat<Real>{neg_inf, Real(0)};
          common::accumulate<D, Real>::add(
              energy[pose], sampler.polar_energy(fade, w, b));
          if constexpr (NeedGrad)
            for (int slot = 0; slot < 4; ++slot)
              if (active[slot])
                frames[slot].propagate(
                    gradient,
                    pose,
                    sampler.dE_dW(
                        exp_w[slot] / w.sum,
                        sampler.bridge_enabled ? exp_b[slot] : Real(0),
                        b.sum,
                        sw[slot],
                        sb[slot]));
        });
#ifdef __CUDACC__
  }
#endif
}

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
  constexpr bool metal = D == tmol::Device::MPS && !HasScales;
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
  if constexpr (metal) {
    common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kGridScoreMetalShaderSource),
        NeedGrad ? "grid_score_atoms_f32" : "grid_score_atoms_energy_f32",
        ctx,
        int64_t(n_poses) * n_grid_atoms,
        false);
  } else {
    LAUNCH_BOX_128;
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_grid_atoms, [ctx, n_poses] TMOL_DEVICE_FUNC(int work) {
          if constexpr (D == tmol::Device::CUDA)
            grid_score_atom_body_at<D, Real, Int, CtxT, NeedGrad>(
                ctx, work % n_poses, work / n_poses);
          else
            grid_score_atom_body<D, Real, Int, CtxT, NeedGrad>(ctx, work);
        });
  }
  if constexpr (NeedGrad)
    return {energy_t, *gradient_t};
  else
    return energy_t;
}
}  // namespace tmol::score::gridscore::potentials
