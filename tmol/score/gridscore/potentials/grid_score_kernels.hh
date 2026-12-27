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
template <
    tmol::Device D,
    typename Real,
    typename Int,
    typename Ctx,
    bool NeedGrad = true>
TMOL_HOST_DEVICE_FUNC void grid_score_atom_body_at(
    TMOL_THREAD Ctx const& ctx, int pose, int g) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  namespace math = tmol::portable::math;

  int const table = pose % int(ctx.atom_types.size(0));
  Real const voxel_spacing = ctx.voxel_spacing;
  Int const atom = ctx.grid_atoms[g];
  Int const type = ctx.atom_types[table][g];
  int const dims[3] = {
      int(ctx.atr.size(1)), int(ctx.atr.size(2)), int(ctx.atr.size(3))};

  int const n_atoms = int(ctx.coords.size(1));
  bool const atom_in_bounds = atom >= 0 && atom < n_atoms;

  // An absent atom scores nothing; its coordinate is never read.
  if (type == -1) {
    ctx.energy[pose][g] = Real(0);
    if constexpr (NeedGrad) {
      if (atom_in_bounds) {
        Real3 zero;
        zero[0] = Real(0);
        zero[1] = Real(0);
        zero[2] = Real(0);
        ctx.gradient[pose][atom] = zero;
      }
    }
    return;
  }

  if (!atom_in_bounds) {
    ctx.energy[pose][g] = math::quiet_nan<Real>();
    return;
  }

  Real3 const xyz = ctx.coords[pose][atom];
  Real position[3];
  Real const max_index = Real(1 << 30);
  bool valid = type >= 0 && type < ctx.n_types;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    position[axis] = (xyz[axis] - ctx.origin[axis]) / voxel_spacing;
    valid = valid && math::isfinite(position[axis])
            && math::abs(position[axis]) <= max_index;
  }
  if (!valid) {
    Real const nan = math::quiet_nan<Real>();
    ctx.energy[pose][g] = nan;
    if constexpr (NeedGrad) {
      Real3 bad;
      bad[0] = nan;
      bad[1] = nan;
      bad[2] = nan;
      ctx.gradient[pose][atom] = bad;
    }
    return;
  }

  int first[3];
  Real frac[3];
  int outside_mask = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    Real idx = position[axis];
    Real const upper = Real(dims[axis] - 1);
    if (idx < Real(0)) {
      outside_mask |= (1 << axis);
      idx = Real(0);
    } else if (idx > upper) {
      outside_mask |= (1 << axis);
      idx = upper;
    }
    Real const f = math::floor(idx - Real(1));
    frac[axis] = idx - f - Real(1);
    first[axis] = static_cast<int>(f);
  }

  Real const frac_x = frac[0];
  Real const frac_y = frac[1];
  Real wz[4];
  Real dwz[4];
  if constexpr (NeedGrad) {
    cubic_bspline_weights_and_derivatives(frac[2], wz, dwz);
  } else {
    cubic_bspline_weights(frac[2], wz);
    dwz[0] = dwz[1] = dwz[2] = dwz[3] = Real(0);
  }

  Real const charge = ctx.charges[table][g];
  int const t = int(type);
  bool const with_lk = ctx.with_lk_ball;
  Real w0 = ctx.weights[0];
  Real w2 = ctx.weights[2];
  Real w3_charge = ctx.weights[3] * charge;
  Real w_lk = Real(1);
  if constexpr (Ctx::has_scales) {
    if (ctx.scales.atr_scale.size(0) > 0) w0 *= ctx.scales.atr_scale[t];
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
  int const nx = dims[0];
  int const ny = dims[1];
  int const nz = dims[2];
  bool const z_contig = (first[2] >= 0 && first[2] + 3 < nz);
#if !defined(__CUDA_ARCH__)
  int const iz0 = z_contig ? first[2] : mirror_stencil_tap(first[2], nz);
  int const iz1 = z_contig ? (iz0 + 1) : mirror_stencil_tap(first[2] + 1, nz);
  int const iz2 = z_contig ? (iz0 + 2) : mirror_stencil_tap(first[2] + 2, nz);
  int const iz3 = z_contig ? (iz0 + 3) : mirror_stencil_tap(first[2] + 3, nz);
#endif

  Real const wz0 = wz[0], wz1 = wz[1], wz2 = wz[2], wz3 = wz[3];
  Real const dwz0 = dwz[0], dwz1 = dwz[1], dwz2 = dwz[2], dwz3 = dwz[3];

  Real v_lin = Real(0), gx_lin = Real(0), gy_lin = Real(0), gz_lin = Real(0);
  Real v_rep = Real(0), gx_rep = Real(0), gy_rep = Real(0), gz_rep = Real(0);

#if defined(__CUDA_ARCH__)
  // Only the channel base can exceed the host-checked 3D index range.
  int64_t const plane_offset = int64_t(t) * nx * ny * nz;
  auto const* __restrict__ atr_p = ctx.atr.data() + plane_offset;
  auto const* __restrict__ sol_p = ctx.sol.data() + plane_offset;
  auto const* __restrict__ elec_p = ctx.elec.data();
  auto const* __restrict__ rep_p = ctx.rep.data() + plane_offset;
  auto const* __restrict__ lk_p =
      with_lk ? ctx.lk_ball.data() + plane_offset : nullptr;
#endif

#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int const ix = mirror_stencil_tap(first[0] + i, nx);
#if defined(__CUDA_ARCH__)
    int const x_base = ix * ny;
#endif
    Real cy_lin = Real(0), dy_lin = Real(0), dz_lin = Real(0);
    Real cy_rep = Real(0), dy_rep = Real(0), dz_rep = Real(0);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int j = 0; j < 4; ++j) {
      int const iy = mirror_stencil_tap(first[1] + j, ny);
      Real l0, l1, l2, l3;
      Real rp0, rp1, rp2, rp3;
#if defined(__CUDA_ARCH__)
      uint32_t const row_off = uint32_t((x_base + iy) * nz);
      Real c0, c1, c2, c3;
      ldg_grid_row4<Real>(
          atr_p + row_off, z_contig, first[2], nz, c0, c1, c2, c3);
      l0 = w0 * c0;
      l1 = w0 * c1;
      l2 = w0 * c2;
      l3 = w0 * c3;
      ldg_grid_row4<Real>(
          sol_p + row_off, z_contig, first[2], nz, c0, c1, c2, c3);
      l0 += w2 * c0;
      l1 += w2 * c1;
      l2 += w2 * c2;
      l3 += w2 * c3;
      ldg_grid_row4<Real>(
          elec_p + row_off, z_contig, first[2], nz, c0, c1, c2, c3);
      l0 += w3_charge * c0;
      l1 += w3_charge * c1;
      l2 += w3_charge * c2;
      l3 += w3_charge * c3;
      if (with_lk) {
        ldg_grid_row4<Real>(
            lk_p + row_off, z_contig, first[2], nz, c0, c1, c2, c3);
        if constexpr (Ctx::has_scales) {
          l0 += w_lk * c0;
          l1 += w_lk * c1;
          l2 += w_lk * c2;
          l3 += w_lk * c3;
        } else {
          l0 += c0;
          l1 += c1;
          l2 += c2;
          l3 += c3;
        }
      }
      ldg_grid_row4<Real>(
          rep_p + row_off, z_contig, first[2], nz, rp0, rp1, rp2, rp3);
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
      Real const cz_rep = wz0 * rp0 + wz1 * rp1 + wz2 * rp2 + wz3 * rp3;

      if constexpr (NeedGrad) {
        Real const dz_lin_ij = dwz0 * l0 + dwz1 * l1 + dwz2 * l2 + dwz3 * l3;
        Real const dz_rep_ij =
            dwz0 * rp0 + dwz1 * rp1 + dwz2 * rp2 + dwz3 * rp3;
        Real wy_j, dwy_j;
        cubic_bspline_weight_and_deriv_tap(frac_y, j, wy_j, dwy_j);
        cy_lin += wy_j * cz_lin;
        dy_lin += dwy_j * cz_lin;
        dz_lin += wy_j * dz_lin_ij;
        cy_rep += wy_j * cz_rep;
        dy_rep += dwy_j * cz_rep;
        dz_rep += wy_j * dz_rep_ij;
      } else {
        Real const wy_j = cubic_bspline_weight_tap(frac_y, j);
        cy_lin += wy_j * cz_lin;
        cy_rep += wy_j * cz_rep;
      }
    }
    if constexpr (NeedGrad) {
      Real wx_i, dwx_i;
      cubic_bspline_weight_and_deriv_tap(frac_x, i, wx_i, dwx_i);
      v_lin += wx_i * cy_lin;
      gx_lin += dwx_i * cy_lin;
      gy_lin += wx_i * dy_lin;
      gz_lin += wx_i * dz_lin;
      v_rep += wx_i * cy_rep;
      gx_rep += dwx_i * cy_rep;
      gy_rep += wx_i * dy_rep;
      gz_rep += wx_i * dz_rep;
    } else {
      Real const wx_i = cubic_bspline_weight_tap(frac_x, i);
      v_lin += wx_i * cy_lin;
      v_rep += wx_i * cy_rep;
    }
  }

  if constexpr (Ctx::has_scales) {
    if (ctx.scales.rep_scale.size(0) > 0) {
      Real const rep_scale = ctx.scales.rep_scale[t];
      v_rep *= rep_scale;
      if constexpr (NeedGrad) {
        gx_rep *= rep_scale;
        gy_rep *= rep_scale;
        gz_rep *= rep_scale;
      }
    }
  }

  Real penalty = Real(0);
  Real pgrad0 = Real(0), pgrad1 = Real(0), pgrad2 = Real(0);
  if (outside_mask != 0) {
    Real3 const xyz_o = ctx.coords[pose][atom];
    Real const oob = ctx.out_of_bounds_penalty;
    if (outside_mask & 1) {
      Real const p = (xyz_o[0] - ctx.origin[0]) / voxel_spacing;
      Real const u = Real(nx - 1);
      Real const off = p < Real(0) ? p : (p - u);
      penalty += oob * off * off;
      if constexpr (NeedGrad) {
        pgrad0 = Real(2) * oob * off;
        gx_lin = Real(0);
        gx_rep = Real(0);
      }
    }
    if (outside_mask & 2) {
      Real const p = (xyz_o[1] - ctx.origin[1]) / voxel_spacing;
      Real const u = Real(ny - 1);
      Real const off = p < Real(0) ? p : (p - u);
      penalty += oob * off * off;
      if constexpr (NeedGrad) {
        pgrad1 = Real(2) * oob * off;
        gy_lin = Real(0);
        gy_rep = Real(0);
      }
    }
    if (outside_mask & 4) {
      Real const p = (xyz_o[2] - ctx.origin[2]) / voxel_spacing;
      Real const u = Real(nz - 1);
      Real const off = p < Real(0) ? p : (p - u);
      penalty += oob * off * off;
      if constexpr (NeedGrad) {
        pgrad2 = Real(2) * oob * off;
        gz_lin = Real(0);
        gz_rep = Real(0);
      }
    }
  }

  // fa_rep is stored transformed (rep^-4 - 1): chain rule via 4 multiplies.
  Real const w1 = ctx.weights[1];
  Real const inv_rep = Real(1) / v_rep;
  Real const inv_rep2 = inv_rep * inv_rep;
  Real const inv_rep4 = inv_rep2 * inv_rep2;

  ctx.energy[pose][g] = v_lin + w1 * (inv_rep4 - Real(1)) + penalty;
  if constexpr (NeedGrad) {
    Real const scale = Real(1) / voxel_spacing;
    Real const w1_rep_slope = w1 * Real(-4) * inv_rep4 * inv_rep;
    Real3 grad;
    grad[0] = scale * (gx_lin + w1_rep_slope * gx_rep + pgrad0);
    grad[1] = scale * (gy_lin + w1_rep_slope * gy_rep + pgrad1);
    grad[2] = scale * (gz_lin + w1_rep_slope * gz_rep + pgrad2);
    ctx.gradient[pose][atom] = grad;
  }
}

template <
    tmol::Device D,
    typename Real,
    typename Int,
    typename Ctx,
    bool NeedGrad = true>
TMOL_HOST_DEVICE_FUNC void grid_score_atom_body(
    TMOL_THREAD Ctx const& ctx, int work) {
  int const pose = work / ctx.n_grid_atoms;
  int const g = work % ctx.n_grid_atoms;
  grid_score_atom_body_at<D, Real, Int, Ctx, NeedGrad>(ctx, pose, g);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
