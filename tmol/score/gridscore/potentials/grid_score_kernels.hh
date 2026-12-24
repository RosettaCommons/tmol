#pragma once

// Body of the per-atom grid-scoring kernel.
//
// Separate from grid_score.impl.hh -- which holds the host launchers and so
// reaches the torch tensor layer -- so that a Metal translation unit can
// include just the kernel. The body takes its state as a context, so the CPU
// and CUDA builds (TView-backed) and the Metal entry (MetalView-backed) run
// the same source.

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/gridscore/potentials/grid_interp_point.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

// Weighted fa_atr / fa_rep / fa_sol / fa_elec (+ the heavy-atom part of the
// gridded LK-ball total) and the out-of-bounds penalty of one grid-scored
// atom of one pose, with its Cartesian gradient. ``work`` indexes
// (pose, grid atom); every work item owns its outputs.
template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC void grid_score_atom_body_at(
    TMOL_THREAD Ctx const& ctx, int pose, int g) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  namespace math = tmol::portable::math;

  int const table = pose % int(ctx.atom_types.size(0));
  Real const voxel_spacing = ctx.voxel_spacing;
  Real const scale = Real(1) / voxel_spacing;
  Int const atom = ctx.grid_atoms[g];
  Int const type = ctx.atom_types[table][g];
  int const dims[3] = {
      int(ctx.atr.size(1)), int(ctx.atr.size(2)), int(ctx.atr.size(3))};

  // An absent atom scores nothing; its coordinate is never read.
  if (type == -1) {
    ctx.energy[pose][g] = Real(0);
    Real3 zero;
    zero[0] = Real(0);
    zero[1] = Real(0);
    zero[2] = Real(0);
    ctx.gradient[pose][atom] = zero;
    return;
  }

  Real3 const xyz = ctx.coords[pose][atom];
  Real position[3];
  for (int axis = 0; axis < 3; ++axis) {
    position[axis] = (xyz[axis] - ctx.origin[axis]) / voxel_spacing;
  }
  GridStencil<Real> const stencil =
      make_grid_stencil<Real>(position, dims, ctx.out_of_bounds_penalty);
  if (!stencil.valid || type < 0 || type >= ctx.n_types) {
    Real const nan = math::quiet_nan<Real>();
    ctx.energy[pose][g] = nan;
    Real3 bad;
    bad[0] = nan;
    bad[1] = nan;
    bad[2] = nan;
    ctx.gradient[pose][atom] = bad;
    return;
  }
  Real const charge = ctx.charges[table][g];
  int const t = int(type);
  bool const with_lk = ctx.with_lk_ball;
  Real w0 = ctx.weights[0];
  Real const w1 = ctx.weights[1];
  Real w2 = ctx.weights[2];
  Real w3_charge = ctx.weights[3] * charge;
  Real w_lk = Real(1);
  Real rep_scale = Real(1);
  if constexpr (Ctx::has_scales) {
    if (ctx.scales.atr_scale.size(0) > 0) w0 *= ctx.scales.atr_scale[t];
    if (ctx.scales.rep_scale.size(0) > 0) rep_scale = ctx.scales.rep_scale[t];
    if (ctx.scales.sol_scale.size(0) > 0) w2 *= ctx.scales.sol_scale[t];
    if (ctx.scales.elec_scale.size(0) > 0)
      w3_charge *= ctx.scales.elec_scale[0];
    if (with_lk && ctx.scales.lk_ball_scale.size(0) > 0) {
      w_lk = ctx.scales.lk_ball_scale[t];
    }
  }

  // Fuse linear channels (w0*atr + w2*sol + w3*charge*elec [+ lk_ball]) and
  // nonlinear rep into a single 3-stage separable contraction (z -> y -> x).
  // B-spline contraction is linear, so combining linear channels before the
  // contraction reduces 5 contractions to 2 while sharing stencil coordinates.
  int const ix0 = stencil.index[0][0], ix1 = stencil.index[0][1],
            ix2 = stencil.index[0][2], ix3 = stencil.index[0][3];
  int const iy0 = stencil.index[1][0], iy1 = stencil.index[1][1],
            iy2 = stencil.index[1][2], iy3 = stencil.index[1][3];
  int const iz0 = stencil.index[2][0], iz1 = stencil.index[2][1],
            iz2 = stencil.index[2][2], iz3 = stencil.index[2][3];
  Real const wx0 = stencil.weight[0][0], wx1 = stencil.weight[0][1],
             wx2 = stencil.weight[0][2], wx3 = stencil.weight[0][3];
  Real const wy0 = stencil.weight[1][0], wy1 = stencil.weight[1][1],
             wy2 = stencil.weight[1][2], wy3 = stencil.weight[1][3];
  Real const wz0 = stencil.weight[2][0], wz1 = stencil.weight[2][1],
             wz2 = stencil.weight[2][2], wz3 = stencil.weight[2][3];
  Real const dwx0 = stencil.weight_derivative[0][0],
             dwx1 = stencil.weight_derivative[0][1],
             dwx2 = stencil.weight_derivative[0][2],
             dwx3 = stencil.weight_derivative[0][3];
  Real const dwy0 = stencil.weight_derivative[1][0],
             dwy1 = stencil.weight_derivative[1][1],
             dwy2 = stencil.weight_derivative[1][2],
             dwy3 = stencil.weight_derivative[1][3];
  Real const dwz0 = stencil.weight_derivative[2][0],
             dwz1 = stencil.weight_derivative[2][1],
             dwz2 = stencil.weight_derivative[2][2],
             dwz3 = stencil.weight_derivative[2][3];

  Real v_lin = Real(0), gx_lin = Real(0), gy_lin = Real(0), gz_lin = Real(0);
  Real v_rep = Real(0), gx_rep = Real(0), gy_rep = Real(0), gz_rep = Real(0);

#if defined(__CUDA_ARCH__)
  // Only the channel base can exceed the host-checked 3D index range.
  int64_t const plane_offset = int64_t(t) * dims[0] * dims[1] * dims[2];
  auto const* __restrict__ atr_p = ctx.atr.data() + plane_offset;
  auto const* __restrict__ sol_p = ctx.sol.data() + plane_offset;
  auto const* __restrict__ elec_p = ctx.elec.data();
  auto const* __restrict__ rep_p = ctx.rep.data() + plane_offset;
  auto const* __restrict__ lk_p =
      with_lk ? ctx.lk_ball.data() + plane_offset : nullptr;
  int const ny = dims[1];
  int const nz = dims[2];
#endif

#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int const ix = select4(i, ix0, ix1, ix2, ix3);
#if defined(__CUDA_ARCH__)
    int const x_base = ix * ny;
#endif
    Real cy_lin = Real(0), dy_lin = Real(0), dz_lin = Real(0);
    Real cy_rep = Real(0), dy_rep = Real(0), dz_rep = Real(0);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int j = 0; j < 4; ++j) {
      int const iy = select4(j, iy0, iy1, iy2, iy3);

      Real l0, l1, l2, l3;
      Real rp0, rp1, rp2, rp3;
#if defined(__CUDA_ARCH__)
      int const row_off = (x_base + iy) * nz;
      int const o0 = row_off + iz0;
      int const o1 = row_off + iz1;
      int const o2 = row_off + iz2;
      int const o3 = row_off + iz3;
      l0 = w0 * ldg_grid_coeff<Real>(atr_p + o0);
      l1 = w0 * ldg_grid_coeff<Real>(atr_p + o1);
      l2 = w0 * ldg_grid_coeff<Real>(atr_p + o2);
      l3 = w0 * ldg_grid_coeff<Real>(atr_p + o3);

      l0 += w2 * ldg_grid_coeff<Real>(sol_p + o0);
      l1 += w2 * ldg_grid_coeff<Real>(sol_p + o1);
      l2 += w2 * ldg_grid_coeff<Real>(sol_p + o2);
      l3 += w2 * ldg_grid_coeff<Real>(sol_p + o3);

      l0 += w3_charge * ldg_grid_coeff<Real>(elec_p + o0);
      l1 += w3_charge * ldg_grid_coeff<Real>(elec_p + o1);
      l2 += w3_charge * ldg_grid_coeff<Real>(elec_p + o2);
      l3 += w3_charge * ldg_grid_coeff<Real>(elec_p + o3);

      if (with_lk) {
        if constexpr (Ctx::has_scales) {
          l0 += w_lk * ldg_grid_coeff<Real>(lk_p + o0);
          l1 += w_lk * ldg_grid_coeff<Real>(lk_p + o1);
          l2 += w_lk * ldg_grid_coeff<Real>(lk_p + o2);
          l3 += w_lk * ldg_grid_coeff<Real>(lk_p + o3);
        } else {
          l0 += ldg_grid_coeff<Real>(lk_p + o0);
          l1 += ldg_grid_coeff<Real>(lk_p + o1);
          l2 += ldg_grid_coeff<Real>(lk_p + o2);
          l3 += ldg_grid_coeff<Real>(lk_p + o3);
        }
      }

      rp0 = ldg_grid_coeff<Real>(rep_p + o0);
      rp1 = ldg_grid_coeff<Real>(rep_p + o1);
      rp2 = ldg_grid_coeff<Real>(rep_p + o2);
      rp3 = ldg_grid_coeff<Real>(rep_p + o3);
#else
      {
        auto const r = ctx.atr[t][ix][iy];
        l0 = w0 * load_grid_coeff<Real>(r[iz0]);
        l1 = w0 * load_grid_coeff<Real>(r[iz1]);
        l2 = w0 * load_grid_coeff<Real>(r[iz2]);
        l3 = w0 * load_grid_coeff<Real>(r[iz3]);
      }
      {
        auto const r = ctx.sol[t][ix][iy];
        l0 += w2 * load_grid_coeff<Real>(r[iz0]);
        l1 += w2 * load_grid_coeff<Real>(r[iz1]);
        l2 += w2 * load_grid_coeff<Real>(r[iz2]);
        l3 += w2 * load_grid_coeff<Real>(r[iz3]);
      }
      {
        auto const r = ctx.elec[0][ix][iy];
        l0 += w3_charge * load_grid_coeff<Real>(r[iz0]);
        l1 += w3_charge * load_grid_coeff<Real>(r[iz1]);
        l2 += w3_charge * load_grid_coeff<Real>(r[iz2]);
        l3 += w3_charge * load_grid_coeff<Real>(r[iz3]);
      }
      if (with_lk) {
        auto const r = ctx.lk_ball[t][ix][iy];
        if constexpr (Ctx::has_scales) {
          l0 += w_lk * load_grid_coeff<Real>(r[iz0]);
          l1 += w_lk * load_grid_coeff<Real>(r[iz1]);
          l2 += w_lk * load_grid_coeff<Real>(r[iz2]);
          l3 += w_lk * load_grid_coeff<Real>(r[iz3]);
        } else {
          l0 += load_grid_coeff<Real>(r[iz0]);
          l1 += load_grid_coeff<Real>(r[iz1]);
          l2 += load_grid_coeff<Real>(r[iz2]);
          l3 += load_grid_coeff<Real>(r[iz3]);
        }
      }

      {
        auto const r = ctx.rep[t][ix][iy];
        rp0 = load_grid_coeff<Real>(r[iz0]);
        rp1 = load_grid_coeff<Real>(r[iz1]);
        rp2 = load_grid_coeff<Real>(r[iz2]);
        rp3 = load_grid_coeff<Real>(r[iz3]);
      }
#endif

      Real const cz_lin = wz0 * l0 + wz1 * l1 + wz2 * l2 + wz3 * l3;
      Real const dz_lin_ij = dwz0 * l0 + dwz1 * l1 + dwz2 * l2 + dwz3 * l3;

      Real const cz_rep = wz0 * rp0 + wz1 * rp1 + wz2 * rp2 + wz3 * rp3;
      Real const dz_rep_ij = dwz0 * rp0 + dwz1 * rp1 + dwz2 * rp2 + dwz3 * rp3;

      Real const wy_j = select4(j, wy0, wy1, wy2, wy3);
      Real const dwy_j = select4(j, dwy0, dwy1, dwy2, dwy3);
      cy_lin += wy_j * cz_lin;
      dy_lin += dwy_j * cz_lin;
      dz_lin += wy_j * dz_lin_ij;
      cy_rep += wy_j * cz_rep;
      dy_rep += dwy_j * cz_rep;
      dz_rep += wy_j * dz_rep_ij;
    }
    Real const wx_i = select4(i, wx0, wx1, wx2, wx3);
    Real const dwx_i = select4(i, dwx0, dwx1, dwx2, dwx3);
    v_lin += wx_i * cy_lin;
    gx_lin += dwx_i * cy_lin;
    gy_lin += wx_i * dy_lin;
    gz_lin += wx_i * dz_lin;
    v_rep += wx_i * cy_rep;
    gx_rep += dwx_i * cy_rep;
    gy_rep += wx_i * dy_rep;
    gz_rep += wx_i * dz_rep;
  }

  if constexpr (Ctx::has_scales) {
    v_rep *= rep_scale;
    gx_rep *= rep_scale;
    gy_rep *= rep_scale;
    gz_rep *= rep_scale;
  }

  if (stencil.outside[0]) {
    gx_lin = Real(0);
    gx_rep = Real(0);
  }
  if (stencil.outside[1]) {
    gy_lin = Real(0);
    gy_rep = Real(0);
  }
  if (stencil.outside[2]) {
    gz_lin = Real(0);
    gz_rep = Real(0);
  }

  // fa_rep is stored transformed (rep^-4 - 1): chain rule via 4 multiplies.
  Real const inv_rep = Real(1) / v_rep;
  Real const inv_rep2 = inv_rep * inv_rep;
  Real const inv_rep4 = inv_rep2 * inv_rep2;
  Real const w1_rep_slope = w1 * Real(-4) * inv_rep4 * inv_rep;

  ctx.energy[pose][g] = v_lin + w1 * (inv_rep4 - Real(1)) + stencil.penalty;
  Real3 grad;
  grad[0] =
      scale * (gx_lin + w1_rep_slope * gx_rep + stencil.penalty_gradient[0]);
  grad[1] =
      scale * (gy_lin + w1_rep_slope * gy_rep + stencil.penalty_gradient[1]);
  grad[2] =
      scale * (gz_lin + w1_rep_slope * gz_rep + stencil.penalty_gradient[2]);
  ctx.gradient[pose][atom] = grad;
}

template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC void grid_score_atom_body(
    TMOL_THREAD Ctx const& ctx, int work) {
  int const pose = work / ctx.n_grid_atoms;
  int const g = work % ctx.n_grid_atoms;
  grid_score_atom_body_at<D, Real, Int>(ctx, pose, g);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
