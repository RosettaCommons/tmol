#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/grid_build.hh>
#include <tmol/score/ljlk/potentials/lj.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

#ifdef __CUDACC__
#include <tmol/kernels/ops.hh>
#endif

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace grid_build_detail {

using tmol::score::ljlk::potentials::LJGlobalParams;
using tmol::score::ljlk::potentials::LJLKTypeParams;

template <typename Real>
TMOL_HOST_DEVICE_FUNC double cell_coord_floor(
    Real coord, Real origin, Real width) {
  return std::floor(
      (static_cast<double>(coord) - static_cast<double>(origin))
      / static_cast<double>(width));
}

TMOL_HOST_DEVICE_FUNC int64_t clamp_cell_lo(double f, int64_t dim) {
  if (std::isnan(f) || f <= 1.0) return 0;
  // 2^63 is exact in IEEE-754 double; any value >= 2^63 exceeds INT64_MAX
  // >= dim.
  constexpr double kTwoTo63 = 9223372036854775808.0;
  if (f >= kTwoTo63) return dim;
  int64_t const lo = static_cast<int64_t>(f) - 1;
  return lo < 0 ? 0 : (lo > dim ? dim : lo);
}

TMOL_HOST_DEVICE_FUNC int64_t clamp_cell_hi(double f, int64_t dim) {
  if (std::isnan(f)) return dim - 1;
  if (f < -1.0) return -1;
  constexpr double kTwoTo63 = 9223372036854775808.0;
  if (f >= kTwoTo63) return dim - 1;
  int64_t const iv = static_cast<int64_t>(f);
  if (iv >= dim - 1) return dim - 1;
  int64_t const hi = iv + 1;
  return hi < -1 ? -1 : hi;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real
ramp_fraction(Real delta, Real width, Real inv_width) {
  if (delta < Real(0)) return Real(1);
  if (delta >= width) return Real(0);
  Real const scaled = delta * inv_width;
  Real const shoulder = Real(1) - scaled * scaled;
  return shoulder * shoulder;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void dist_and_inv_dist(
    Real dist2, Real& dist, Real& inv_dist) {
  if (dist2 > std::numeric_limits<Real>::min()) {
#ifdef __CUDA_ARCH__
    inv_dist = rsqrt(dist2);
    dist = dist2 * inv_dist;
#else
    dist = std::sqrt(dist2);
    inv_dist = Real(1) / dist;
#endif
  } else if (dist2 > Real(0)) {
    dist = std::sqrt(dist2);
    inv_dist = Real(1) / dist;
  } else {
    dist = Real(0);
    inv_dist = Real(0);
  }
}

// Both the hard and bridge fractions use the nearest receptor water.
// Only water slots marked finite in `mask` are visited.
template <tmol::Device D, typename Real>
TMOL_HOST_DEVICE_FUNC Real nearest_water_d2_masked(
    TView<Real, 3, D> const& waters,
    int64_t slot,
    uint8_t mask,
    Real x,
    Real y,
    Real z) {
  Real best = std::numeric_limits<Real>::infinity();
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((mask & (uint8_t(1) << w)) == 0) continue;
    Real const dx = x - waters[slot][w][0];
    Real const dy = y - waters[slot][w][1];
    Real const dz = z - waters[slot][w][2];
    Real const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best) best = d2;
  }
  return best;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real directional_lk(
    Real distance,
    LJLKTypeParams<Real> const& desolvated,
    LJLKTypeParams<Real> const& occluding,
    LJGlobalParams<Real> const& global) {
  Real const sigma = tmol::score::ljlk::potentials::lj_sigma<Real>(
      desolvated, occluding, global);
  return tmol::score::ljlk::potentials::lk_isotropic_pair<Real>::V(
      distance,
      Real(5),
      sigma,
      desolvated.lj_radius,
      occluding.lk_volume,
      desolvated.lk_coeff,
      desolvated.lk_inv_lambda2,
      global.max_dis,
      ((tmol::score::ljlk::potentials::ljlk_flag_bits(desolvated.flags)
        & tmol::score::ljlk::potentials::ljlk_flag_bits(occluding.flags))
       & tmol::score::ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
          != 0u);
}

// Cubic Hermite polynomial on s = (dmax - dist) / span in [0, 1], fading to 0
// with zero slope at s == 0 (dist == dmax). Factored around s to avoid
// catastrophic cancellation near the cutoff and halve knot storage.
template <typename Real>
struct CubicPoly {
  Real p0, k1;

  TMOL_HOST_DEVICE_FUNC static CubicPoly to_zero(
      Real p0, Real dpdx0, Real span) {
    Real const dp0 = dpdx0 * span;
    return {p0, Real(2) * p0 + dp0};
  }

  TMOL_HOST_DEVICE_FUNC Real eval_from_end(Real s) const {
    if (s <= Real(0)) return Real(0);
    return (s * s) * (p0 + (Real(1) - s) * k1);
  }

  TMOL_HOST_DEVICE_FUNC Real
  eval_from_end_pre(Real s2, Real one_minus_s) const {
    return s2 * (p0 + one_minus_s * k1);
  }
};

// Cubic Hermite polynomial on t in [0, 1] with zero initial slope (c1 == 0).
template <typename Real>
struct ClosePoly {
  Real c0, c2, c3;

  TMOL_HOST_DEVICE_FUNC static ClosePoly from_endpoints(
      Real p0, Real p1, Real dpdx1, Real span) {
    Real const dp1 = dpdx1 * span;
    return {
        p0,
        -dp1 - Real(3) * p0 + Real(3) * p1,
        dp1 + Real(2) * p0 - Real(2) * p1};
  }

  TMOL_HOST_DEVICE_FUNC Real eval(Real t) const {
    return c0 + (t * t) * (c2 + t * c3);
  }
};

// Compact per-probe metadata read from L1 cache instead of consuming per-thread
// registers across the entire tile.
template <typename Real>
struct ProbeInfo {
  Real lj_radius;
  Real lk_coeff;
  Real lk_inv_lambda2;
  Real lk_volume;
  Real d2_low;
  Real is_polar;
};

template <typename Real>
auto tensor_lane(ProbeInfo<Real>) -> Real;

// Exact LJ + combined isotropic LK spline parameters per (receptor type,
// probe).
template <typename Real>
struct IsoKnots {
  Real sigma, epsilon;
  Real d_lin, lj_lin_v, lj_lin_dv;
  Real cpoly_dmin, lj_inv_far;
  CubicPoly<Real> lj_far;

  Real lk_low, lk_high, lk_inv_close;
  CubicPoly<Real> fwd_far;
  ClosePoly<Real> fwd_close;
};

template <typename Real>
auto tensor_lane(IsoKnots<Real>) -> Real;

// Exact LJ + split forward/reverse LK + water/bridge knots per (receptor type,
// probe).
template <typename Real>
struct FullKnots {
  Real sigma, epsilon;
  Real d_lin, lj_lin_v, lj_lin_dv;
  Real cpoly_dmin, lj_inv_far;
  CubicPoly<Real> lj_far;

  Real lk_low, lk_high, lk_inv_close;
  CubicPoly<Real> fwd_far, rev_far;
  ClosePoly<Real> fwd_close, rev_close;
  Real water_term, bridge_term;
};

template <typename Real>
auto tensor_lane(FullKnots<Real>) -> Real;

template <typename Real>
struct FarIsoKnots {
  CubicPoly<Real> lj_far;
  CubicPoly<Real> fwd_far;
};

template <typename Real>
auto tensor_lane(FarIsoKnots<Real>) -> Real;

template <typename Real>
struct FarFullKnots {
  CubicPoly<Real> lj_far;
  CubicPoly<Real> fwd_far;
  CubicPoly<Real> rev_far;
  Real water_term, bridge_term;
};

template <typename Real>
auto tensor_lane(FarFullKnots<Real>) -> Real;

template <typename Real>
struct IsoSums {
  Real atr, rep, sol;
};

template <typename Real>
struct CoreFullSums {
  Real atr, rep, sol, ball;
};

template <typename Real>
struct FullSums {
  Real atr, rep, sol, ball, water, bridge;
};

#ifdef __CUDACC__

struct EmptySmem {};

// Spatial 4x4x4 voxel-block CUDA kernel:
// 1. All 64 threads cooperatively scan the block's neighbor cells once and
//    compact atoms within max_dis of the block bounding box into shared memory.
// 2. Per-voxel distance pre-culling uses block-relative FP32 coordinates before
//    exact FP64 evaluation, avoiding slow FP64 ops on rejected atoms.
// 3. All 32 lanes of a warp visit the same compacted atom simultaneously, so
//    receptor metadata, waters, and transposed knots[rtype][probe] broadcast
//    from L1 cache with zero divergence across rtype.
// 4. Dynamic shared-memory per-probe accumulators sized to the active probe
//    count (and polar probe count for water/bridge) eliminate FP64 register
//    spills while keeping smem compact so L1 cache and occupancy stay high.
// 5. A dedicated far-region (dist > lk_far) loop reads compact FarKnots (32 B
//    iso / 64 B full) to handle the ~58% outer shell with 2 FMAs per cubic.
template <
    bool BuildLKBall,
    typename Real,
    typename Int,
    typename KnotsT,
    typename FarKnotsT,
    int TileSize>
__global__ void grid_build_cuda_kernel(
    TView<Real, 2, tmol::Device::CUDA> sorted_coords,
    TView<Int, 1, tmol::Device::CUDA> sorted_types,
    TView<Real, 1, tmol::Device::CUDA> sorted_charges,
    TView<Real, 3, tmol::Device::CUDA> sorted_waters,
    TView<uint8_t, 1, tmol::Device::CUDA> sorted_water_mask,
    TView<ProbeInfo<Real>, 1, tmol::Device::CUDA> probe_info,
    TView<LJLKTypeParams<Real>, 1, tmol::Device::CUDA> type_params,
    TView<KnotsT, 2, tmol::Device::CUDA> knots,
    TView<FarKnotsT, 2, tmol::Device::CUDA> far_knots,
    TView<uint8_t, 1, tmol::Device::CUDA> far_simple,
    LJGlobalParams<Real> lj_global,
    tmol::score::elec::potentials::ElecGlobalParams<Real> elec_global,
    GridBuildLKWeights<Real> lk_weights,
    TView<Int, 1, tmol::Device::CUDA> cell_offsets,
    TView<Real, 1, tmol::Device::CUDA> cell_origin,
    TView<Int, 1, tmol::Device::CUDA> cell_dims,
    TView<Real, 1, tmol::Device::CUDA> grid_origin,
    Int n_x,
    Int n_y,
    Int n_z,
    Int tiles_y,
    Int tiles_z,
    Int tile_base,
    Real voxel_spacing,
    int tile_stride,
    int polar_stride,
    TView<Real, 2, tmol::Device::CUDA> atr,
    TView<Real, 2, tmol::Device::CUDA> rep,
    TView<Real, 2, tmol::Device::CUDA> sol,
    TView<Real, 2, tmol::Device::CUDA> lk_ball,
    TView<Real, 2, tmol::Device::CUDA> lk_water,
    TView<Real, 2, tmol::Device::CUDA> lk_bridge,
    TView<Real, 1, tmol::Device::CUDA> elec) {
  constexpr int kBlockThreads = 64;
  constexpr int kSmemCap = 96;

  __shared__ Real smem_x[kSmemCap];
  __shared__ Real smem_y[kSmemCap];
  __shared__ Real smem_z[kSmemCap];
  __shared__ float smem_rx[kSmemCap];
  __shared__ float smem_ry[kSmemCap];
  __shared__ float smem_rz[kSmemCap];
  __shared__ Real smem_q[kSmemCap];
  __shared__ int32_t smem_rtype[kSmemCap];
  __shared__ std::conditional_t<BuildLKBall, int32_t[kSmemCap], EmptySmem>
      smem_slot;
  __shared__ std::conditional_t<BuildLKBall, uint8_t[kSmemCap], EmptySmem>
      smem_wmask;
  __shared__ int smem_warp_cnt[2][2];
  extern __shared__ unsigned char dyn_smem_raw[];
  Real* const dyn_acc = reinterpret_cast<Real*>(dyn_smem_raw);

  int const tid = static_cast<int>(threadIdx.x);
  int const lx = tid >> 4;
  int const ly = (tid >> 2) & 3;
  int const lz = tid & 3;

  Int const block_idx = static_cast<Int>(blockIdx.x);
  Int const bx_tile = block_idx / (tiles_y * tiles_z);
  Int const by_tile = (block_idx / tiles_z) % tiles_y;
  Int const bz_tile = block_idx % tiles_z;
  Int const first = (tile_base + static_cast<Int>(blockIdx.y)) * TileSize;
  Int const n_probes = probe_info.size(0);
  int const count = static_cast<int>(
      n_probes - first < TileSize ? (n_probes - first) : Int(TileSize));

  Int const x0 = bx_tile * 4;
  Int const y0 = by_tile * 4;
  Int const z0 = bz_tile * 4;
  Int const x = x0 + lx;
  Int const y = y0 + ly;
  Int const z = z0 + lz;
  bool const active = (x < n_x && y < n_y && z < n_z);
  Int const voxel = active ? ((x * n_y + y) * n_z + z) : Int(0);

  Real const gx0 = grid_origin[0];
  Real const gy0 = grid_origin[1];
  Real const gz0 = grid_origin[2];
  Real const bx0 = gx0 + voxel_spacing * x0;
  Real const by0 = gy0 + voxel_spacing * y0;
  Real const bz0 = gz0 + voxel_spacing * z0;
  Real const vx = gx0 + voxel_spacing * x;
  Real const vy = gy0 + voxel_spacing * y;
  Real const vz = gz0 + voxel_spacing * z;

  Int const x1 = x0 + 3 < n_x - 1 ? (x0 + 3) : (n_x - 1);
  Int const y1 = y0 + 3 < n_y - 1 ? (y0 + 3) : (n_y - 1);
  Int const z1 = z0 + 3 < n_z - 1 ? (z0 + 3) : (n_z - 1);
  Real const bx1 = gx0 + voxel_spacing * x1;
  Real const by1 = gy0 + voxel_spacing * y1;
  Real const bz1 = gz0 + voxel_spacing * z1;
  Real const bx_hi_r = bx1 - bx0;
  Real const by_hi_r = by1 - by0;
  Real const bz_hi_r = bz1 - bz0;

  float const fvx = static_cast<float>(vx - bx0);
  float const fvy = static_cast<float>(vy - by0);
  float const fvz = static_cast<float>(vz - bz0);

  Real const max_dis = lj_global.max_dis > elec_global.max_dis
                           ? lj_global.max_dis
                           : elec_global.max_dis;
  bool const has_cell_width = max_dis > Real(0) && std::isfinite(max_dis);
  Real const lj_max2 = lj_global.max_dis >= Real(0)
                           ? lj_global.max_dis * lj_global.max_dis
                           : Real(-1);
  Real const elec_max2 = elec_global.max_dis >= Real(0)
                             ? elec_global.max_dis * elec_global.max_dis
                             : Real(-1);
  int64_t const n_indices = sorted_coords.size(0);
  Int const n_types = type_params.size(0);
  Real const lk_far = lj_global.max_dis - Real(1.5);
  Real const inv_lk_far = Real(1) / Real(1.5);
  constexpr Real ramp_width = 3.709;
  constexpr Real inv_ramp_width = Real(1) / ramp_width;
  constexpr Real overlap_gap = 0.5;
  constexpr Real overlap_width = 2.6;
  constexpr Real inv_overlap_width = Real(1) / overlap_width;

  Real elec_sum = Real(0);

  Real* const acc_atr = dyn_acc + tid;
  Real* const acc_rep = acc_atr + tile_stride * kBlockThreads;
  Real* const acc_sol = acc_rep + tile_stride * kBlockThreads;
  Real* const acc_ball =
      BuildLKBall ? (acc_sol + tile_stride * kBlockThreads) : nullptr;
  Real* const acc_water =
      BuildLKBall ? (acc_ball + tile_stride * kBlockThreads) : nullptr;
  Real* const acc_bridge =
      BuildLKBall ? (acc_water + polar_stride * kBlockThreads) : nullptr;

  for (int p = 0; p < count; ++p) {
    int const off = p * kBlockThreads;
    acc_atr[off] = Real(0);
    acc_rep[off] = Real(0);
    acc_sol[off] = Real(0);
    if constexpr (BuildLKBall) {
      acc_ball[off] = Real(0);
      acc_water[off] = Real(0);
      acc_bridge[off] = Real(0);
    }
  }

  uint32_t tile_polar_mask = 0u;
  if constexpr (BuildLKBall) {
    for (int p = 0; p < count; ++p) {
      if (probe_info[first + p].is_polar != Real(0)) {
        tile_polar_mask |= (1u << p);
      }
    }
  }
  bool const tile_has_polar = (tile_polar_mask != 0u);
  bool const bridge_active = BuildLKBall
                             && (lk_weights.bridge != Real(0)
                                 || lk_weights.bridge_uncoupled != Real(0));

  float const max_extent = fmaxf(
      static_cast<float>(bx_hi_r),
      fmaxf(static_cast<float>(by_hi_r), static_cast<float>(bz_hi_r)));
  float const f32_pad =
      1e-2f + 1e-5f * (max_extent + static_cast<float>(max_dis));
  float const max_dis_pad = static_cast<float>(max_dis) + f32_pad;
  float const max_dis_pad2 = max_dis_pad * max_dis_pad;
  bool const f32_cull_ok = std::isfinite(max_dis_pad2);
  Real const box_margin = max_dis + static_cast<Real>(f32_pad);

  auto process_batch = [&](int n_atoms) {
    for (int a = 0; a < n_atoms; ++a) {
      float const fdx = fvx - smem_rx[a];
      float const fdy = fvy - smem_ry[a];
      float const fdz = fvz - smem_rz[a];
      float const fdist2 = fdx * fdx + fdy * fdy + fdz * fdz;
      bool const pass =
          active
          && (!f32_cull_ok || fdist2 <= max_dis_pad2 || !std::isfinite(fdist2));
      if (!__any_sync(0xffffffffu, pass)) continue;

      bool score_elec = false;
      bool score_lj = false;
      Real dist2 = Real(0);
      Real dist = Real(0);
      Real inv_dist = Real(0);
      if (pass) {
        Real const dx = vx - smem_x[a];
        Real const dy = vy - smem_y[a];
        Real const dz = vz - smem_z[a];
        dist2 = dx * dx + dy * dy + dz * dz;
        if (std::isfinite(dist2)) {
          score_elec = (first == 0) && (dist2 <= elec_max2);
          score_lj = dist2 <= lj_max2;
          if (score_elec || score_lj) {
            dist_and_inv_dist<Real>(dist2, dist, inv_dist);
          }
        } else {
          Real const ax = std::abs(dx);
          Real const ay = std::abs(dy);
          Real const az = std::abs(dz);
          Real const m = ax > ay ? (ax > az ? ax : az) : (ay > az ? ay : az);
          if (m > Real(0) && std::isfinite(m)) {
            Real const sx = dx / m;
            Real const sy = dy / m;
            Real const sz = dz / m;
            dist = m * std::sqrt(sx * sx + sy * sy + sz * sz);
            inv_dist = dist > Real(0) ? Real(1) / dist : Real(0);
            score_elec = (first == 0) && (dist <= elec_global.max_dis);
            score_lj = dist <= lj_global.max_dis;
          }
        }
        if (score_elec) {
          Real const q = smem_q[a];
          if (q != Real(0)) {
            Real const elec_dist =
                (dist > elec_global.max_dis
                 || (std::isfinite(dist2) && dist2 == elec_max2))
                    ? elec_global.max_dis
                    : dist;
            elec_sum += tmol::score::elec::potentials::elec<Real>(
                elec_dist, Real(1), q, Real(5), elec_global);
          }
        }
      }

      if (!__any_sync(0xffffffffu, score_lj)) continue;

      int32_t const rtype = smem_rtype[a];
      if (rtype < 0 || rtype >= n_types) continue;
      auto const receptor = type_params[rtype];
      bool const rec_has_lk =
          receptor.lk_coeff != Real(0) || receptor.lk_volume != Real(0);

      Real water_d2 = std::numeric_limits<Real>::infinity();
      bool has_waters = false;
      if constexpr (BuildLKBall) {
        uint8_t const wmask = smem_wmask[a];
        if (wmask != 0) {
          int64_t const slot = smem_slot[a];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if ((wmask & (uint8_t(1) << w)) == 0) continue;
            Real const wx = sorted_waters[slot][w][0];
            Real const wy = sorted_waters[slot][w][1];
            Real const wz = sorted_waters[slot][w][2];
            if (score_lj) {
              Real const dwx = vx - wx;
              Real const dwy = vy - wy;
              Real const dwz = vz - wz;
              Real const d2 = dwx * dwx + dwy * dwy + dwz * dwz;
              if (d2 < water_d2) water_d2 = d2;
            }
          }
          has_waters = score_lj && std::isfinite(water_d2);
        }
      }

      if (!score_lj) continue;

      if (dist > lj_global.max_dis
          || (std::isfinite(dist2) && dist2 == lj_max2)) {
        dist = lj_global.max_dis;
      }
      bool const in_lk_far = dist > lk_far;
      Real const s_lk_far =
          in_lk_far ? (lj_global.max_dis - dist) * inv_lk_far : Real(0);
      Real const s_lk_far2 = s_lk_far * s_lk_far;
      Real const one_minus_s = Real(1) - s_lk_far;

      Real water_fraction = Real(0);
      Real bridge_fraction = Real(0);
      if constexpr (BuildLKBall) {
        if (tile_has_polar) {
          if (rec_has_lk) {
            Real const rr = Real(1.4) + receptor.lj_radius;
            Real const rec_d2_low =
                rr * rr > ramp_width ? (rr * rr - ramp_width) : Real(0);
            water_fraction = ramp_fraction<Real>(
                dist2 - rec_d2_low, ramp_width, inv_ramp_width);
          }
          if (has_waters && bridge_active) {
            bridge_fraction = ramp_fraction<Real>(
                water_d2 - overlap_gap, overlap_width, inv_overlap_width);
          }
        }
      }

      if (in_lk_far && far_simple[rtype] != 0) {
        if constexpr (!BuildLKBall) {
#pragma unroll 1
          for (int p = 0; p < count; ++p) {
            int const off = p * kBlockThreads;
            auto const fk = far_knots[rtype][first + p];
            acc_atr[off] += fk.lj_far.eval_from_end_pre(s_lk_far2, one_minus_s);
            if (rec_has_lk) {
              acc_sol[off] +=
                  fk.fwd_far.eval_from_end_pre(s_lk_far2, one_minus_s);
            }
          }
        } else {
#pragma unroll 1
          for (int p = 0; p < count; ++p) {
            int const off = p * kBlockThreads;
            Int const probe_idx = first + p;
            auto const fk = far_knots[rtype][probe_idx];
            acc_atr[off] += fk.lj_far.eval_from_end_pre(s_lk_far2, one_minus_s);
            bool const is_polar = (tile_polar_mask & (1u << p)) != 0u;
            if (rec_has_lk) {
              Real const fasol1 =
                  fk.fwd_far.eval_from_end_pre(s_lk_far2, one_minus_s);
              Real const fasol2 =
                  fk.rev_far.eval_from_end_pre(s_lk_far2, one_minus_s);
              acc_sol[off] += fasol1 + fasol2;
              if (has_waters && fasol2 != Real(0)) {
                Real const hard_fraction = ramp_fraction<Real>(
                    water_d2 - probe_info[probe_idx].d2_low,
                    ramp_width,
                    inv_ramp_width);
                acc_ball[off] +=
                    (lk_weights.ball * hard_fraction + lk_weights.iso) * fasol2;
              }
              if (is_polar) {
                acc_ball[off] += lk_weights.iso * fasol1;
                if (water_fraction != Real(0)) {
                  acc_water[off] += fk.water_term * water_fraction;
                }
                if (bridge_fraction != Real(0)) {
                  acc_bridge[off] += fk.bridge_term * bridge_fraction;
                }
              }
            } else if (bridge_fraction != Real(0) && is_polar) {
              acc_bridge[off] += fk.bridge_term * bridge_fraction;
            }
          }
        }
        continue;
      }

      Real const inv_dist2 = inv_dist * inv_dist;
      bool rec_desolv_ready = false;
      Real rec_desolv_unit = Real(0);
      auto get_rec_desolv = [&]() -> Real {
        if (!rec_desolv_ready) {
          rec_desolv_ready = true;
          if (receptor.lk_coeff != Real(0) && dist > Real(0)) {
            Real const delta = dist - receptor.lj_radius;
            rec_desolv_unit = receptor.lk_coeff * inv_dist2
                              * tmol::portable::math::fast_exp(
                                  -delta * delta * receptor.lk_inv_lambda2);
          }
        }
        return rec_desolv_unit;
      };

      bool has_cached_exp = false;
      Real cached_rad = Real(0);
      Real cached_inv_l2 = Real(0);
      Real cached_exp = Real(0);
      auto get_probe_exp = [&](Real rad, Real inv_l2) -> Real {
        if (!has_cached_exp || rad != cached_rad || inv_l2 != cached_inv_l2) {
          Real const delta = dist - rad;
          cached_rad = rad;
          cached_inv_l2 = inv_l2;
          cached_exp = tmol::portable::math::fast_exp(-delta * delta * inv_l2);
          has_cached_exp = true;
        }
        return cached_exp;
      };

#pragma unroll 1
      for (int p = 0; p < count; ++p) {
        int const off = p * kBlockThreads;
        Int const probe_idx = first + p;
        auto const& k = knots[rtype][probe_idx];

        Real v_atr;
        if (dist > k.cpoly_dmin) {
          if (k.cpoly_dmin == lk_far) {
            v_atr = k.lj_far.eval_from_end_pre(s_lk_far2, one_minus_s);
          } else {
            Real const s = (lj_global.max_dis - dist) * k.lj_inv_far;
            v_atr = k.lj_far.eval_from_end(s);
          }
        } else if (dist > k.d_lin && dist > Real(0)) {
          Real const sd = k.sigma * inv_dist;
          Real const sd2 = sd * sd;
          Real const sd6 = sd2 * sd2 * sd2;
          v_atr = k.epsilon * (sd6 * sd6 - Real(2) * sd6);
        } else {
          v_atr = k.lj_lin_v + k.lj_lin_dv * (dist - k.d_lin);
        }
        if (dist < k.sigma) {
          acc_rep[off] += v_atr + k.epsilon;
          acc_atr[off] -= k.epsilon;
        } else {
          acc_atr[off] += v_atr;
        }

        if constexpr (!BuildLKBall) {
          if (rec_has_lk) {
            auto const pi = probe_info[probe_idx];
            if (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0)) {
              if (in_lk_far) {
                acc_sol[off] +=
                    k.fwd_far.eval_from_end_pre(s_lk_far2, one_minus_s);
              } else if (dist > k.lk_high) {
                Real s = Real(0);
                if (pi.lk_coeff != Real(0) && receptor.lk_volume != Real(0)) {
                  s += receptor.lk_volume * pi.lk_coeff * inv_dist2
                       * get_probe_exp(pi.lj_radius, pi.lk_inv_lambda2);
                }
                if (pi.lk_volume != Real(0)) {
                  s += pi.lk_volume * get_rec_desolv();
                }
                acc_sol[off] += s;
              } else if (dist > k.lk_low) {
                Real const t = (dist - k.lk_low) * k.lk_inv_close;
                acc_sol[off] += k.fwd_close.eval(t);
              } else {
                acc_sol[off] += k.fwd_close.c0;
              }
            }
          }
        } else {
          bool const is_polar = (tile_polar_mask & (1u << p)) != 0u;
          if (rec_has_lk) {
            auto const pi = probe_info[probe_idx];
            if (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0)) {
              Real fasol1, fasol2;
              if (in_lk_far) {
                fasol1 = k.fwd_far.eval_from_end_pre(s_lk_far2, one_minus_s);
                fasol2 = k.rev_far.eval_from_end_pre(s_lk_far2, one_minus_s);
              } else if (dist > k.lk_high) {
                if (pi.lk_coeff != Real(0) && receptor.lk_volume != Real(0)) {
                  fasol1 = receptor.lk_volume * pi.lk_coeff * inv_dist2
                           * get_probe_exp(pi.lj_radius, pi.lk_inv_lambda2);
                } else {
                  fasol1 = Real(0);
                }
                fasol2 = pi.lk_volume != Real(0)
                             ? pi.lk_volume * get_rec_desolv()
                             : Real(0);
              } else if (dist > k.lk_low) {
                Real const t = (dist - k.lk_low) * k.lk_inv_close;
                fasol1 = k.fwd_close.eval(t);
                fasol2 = k.rev_close.eval(t);
              } else {
                fasol1 = k.fwd_close.c0;
                fasol2 = k.rev_close.c0;
              }
              acc_sol[off] += fasol1 + fasol2;

              if (has_waters && fasol2 != Real(0)) {
                Real const hard_fraction = ramp_fraction<Real>(
                    water_d2 - pi.d2_low, ramp_width, inv_ramp_width);
                acc_ball[off] +=
                    (lk_weights.ball * hard_fraction + lk_weights.iso) * fasol2;
              }
              if (is_polar) {
                acc_ball[off] += lk_weights.iso * fasol1;
                if (water_fraction != Real(0)) {
                  acc_water[off] += k.water_term * water_fraction;
                }
                if (bridge_fraction != Real(0)) {
                  acc_bridge[off] += k.bridge_term * bridge_fraction;
                }
              }
            } else if (bridge_fraction != Real(0) && is_polar) {
              acc_bridge[off] += k.bridge_term * bridge_fraction;
            }
          } else if (bridge_fraction != Real(0) && is_polar) {
            acc_bridge[off] += k.bridge_term * bridge_fraction;
          }
        }
      }
    }
  };

  // Compute uniform neighbor cell bounds for the entire 4x4x4 voxel block.
  int64_t i0 = 0, i1 = -1, j0 = 0, j1 = -1, k0 = 0, k1 = -1;
  int64_t dy = 0, dz = 0;
  if (has_cell_width && n_indices > 0) {
    double const fx0 = cell_coord_floor(bx0, cell_origin[0], max_dis);
    double const fy0 = cell_coord_floor(by0, cell_origin[1], max_dis);
    double const fz0 = cell_coord_floor(bz0, cell_origin[2], max_dis);
    double const fx1 = cell_coord_floor(bx1, cell_origin[0], max_dis);
    double const fy1 = cell_coord_floor(by1, cell_origin[1], max_dis);
    double const fz1 = cell_coord_floor(bz1, cell_origin[2], max_dis);
    int64_t const dx = cell_dims[0];
    dy = cell_dims[1];
    dz = cell_dims[2];
    int64_t const n_offsets = cell_offsets.size(0);
    if (dx > 0 && dy > 0 && dz > 0 && n_offsets >= 2 && dx <= n_offsets - 1
        && dy <= (n_offsets - 1) / dx && dz <= (n_offsets - 1) / (dx * dy)) {
      i0 = clamp_cell_lo(fx0, dx);
      i1 = clamp_cell_hi(fx1, dx);
      j0 = clamp_cell_lo(fy0, dy);
      j1 = clamp_cell_hi(fy1, dy);
      k0 = clamp_cell_lo(fz0, dz);
      k1 = clamp_cell_hi(fz1, dz);
    }
  }

  if (i0 <= i1 && j0 <= j1 && k0 <= k1) {
    int const warp = tid >> 5;
    int const lane = tid & 31;
    unsigned const lane_mask = (1u << lane) - 1u;
    int buf_count = 0;
    int parity = 0;
    for (int64_t i = i0; i <= i1; ++i) {
      for (int64_t j = j0; j <= j1; ++j) {
        int64_t const row = (i * dy + j) * dz;
        int64_t const start = cell_offsets[row + k0];
        int64_t const stop = cell_offsets[row + k1 + 1];
        if (start < 0 || stop < start || stop > n_indices) continue;
        for (int64_t base = start; base < stop; base += kBlockThreads) {
          int64_t const slot = base + tid;
          bool keep = false;
          Real ax = Real(0), ay = Real(0), az = Real(0);
          float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
          if (slot < stop) {
            ax = sorted_coords[slot][0];
            ay = sorted_coords[slot][1];
            az = sorted_coords[slot][2];
            if (!f32_cull_ok) {
              keep = true;
            } else {
              Real const drx = ax - bx0;
              Real const dry = ay - by0;
              Real const drz = az - bz0;
              if (std::isfinite(drx) && std::isfinite(dry)
                  && std::isfinite(drz)) {
                Real const cx =
                    drx < Real(0) ? Real(0) : (drx > bx_hi_r ? bx_hi_r : drx);
                Real const cy =
                    dry < Real(0) ? Real(0) : (dry > by_hi_r ? by_hi_r : dry);
                Real const cz =
                    drz < Real(0) ? Real(0) : (drz > bz_hi_r ? bz_hi_r : drz);
                Real const ddx = drx - cx;
                Real const ddy = dry - cy;
                Real const ddz = drz - cz;
                if (std::abs(ddx) <= box_margin && std::abs(ddy) <= box_margin
                    && std::abs(ddz) <= box_margin) {
                  float const fdx = static_cast<float>(ddx);
                  float const fdy = static_cast<float>(ddy);
                  float const fdz = static_cast<float>(ddz);
                  float const d2 = fdx * fdx + fdy * fdy + fdz * fdz;
                  if (d2 <= max_dis_pad2 || !std::isfinite(d2)) {
                    keep = true;
                    rfx = static_cast<float>(drx);
                    rfy = static_cast<float>(dry);
                    rfz = static_cast<float>(drz);
                  }
                }
              } else {
                keep = true;
              }
            }
          }
          unsigned const ballot = __ballot_sync(0xffffffffu, keep);
          if (lane == 0) {
            smem_warp_cnt[parity][warp] = __popc(ballot);
          }
          __syncthreads();
          int const c0 = smem_warp_cnt[parity][0];
          int const c1 = smem_warp_cnt[parity][1];
          parity ^= 1;
          int const added = c0 + c1;
          if (keep) {
            int const dst =
                buf_count + (warp == 0 ? 0 : c0) + __popc(ballot & lane_mask);
            smem_x[dst] = ax;
            smem_y[dst] = ay;
            smem_z[dst] = az;
            smem_rx[dst] = rfx;
            smem_ry[dst] = rfy;
            smem_rz[dst] = rfz;
            smem_q[dst] = sorted_charges[slot];
            int64_t const rtype64 = sorted_types[slot];
            smem_rtype[dst] =
                (rtype64 >= 0 && rtype64 < n_types
                 && rtype64 <= std::numeric_limits<int32_t>::max())
                    ? static_cast<int32_t>(rtype64)
                    : -1;
            if constexpr (BuildLKBall) {
              smem_slot[dst] = static_cast<int32_t>(slot);
              smem_wmask[dst] = sorted_water_mask[slot];
            }
          }
          buf_count += added;
          if (buf_count + kBlockThreads > kSmemCap) {
            __syncthreads();
            process_batch(buf_count);
            buf_count = 0;
            __syncthreads();
          }
        }
      }
    }
    if (buf_count > 0) {
      __syncthreads();
      process_batch(buf_count);
    }
  }

  if (!active) return;

  if (first == 0) elec[voxel] = elec_sum;
#pragma unroll 1
  for (int p = 0; p < count; ++p) {
    int const off = p * kBlockThreads;
    Int const probe = first + p;
    Real const rep_sum = acc_rep[off];
    atr[probe][voxel] = acc_atr[off];
    rep[probe][voxel] = rep_sum == Real(0)
                            ? Real(1)
                            : Real(1) / std::sqrt(std::sqrt(rep_sum + Real(1)));
    sol[probe][voxel] = acc_sol[off];
    if constexpr (BuildLKBall) {
      lk_ball[probe][voxel] = acc_ball[off];
      lk_water[probe][voxel] = acc_water[off];
      lk_bridge[probe][voxel] = acc_bridge[off];
    }
  }
}

#endif

template <
    bool BuildLKBall,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename KnotsT,
    typename FarKnotsT>
void launch_grid_tiles(
    ContextManager& mgr,
    TView<Real, 2, D> sorted_coords,
    TView<Int, 1, D> sorted_types,
    TView<Real, 1, D> sorted_charges,
    TView<Real, 3, D> sorted_waters,
    TView<uint8_t, 1, D> sorted_water_mask,
    TView<ProbeInfo<Real>, 1, D> probe_info,
    TView<LJLKTypeParams<Real>, 1, D> type_params,
    TView<KnotsT, 2, D> knots,
    TView<FarKnotsT, 2, D> far_knots,
    TView<uint8_t, 1, D> far_simple,
    LJGlobalParams<Real> lj_global,
    tmol::score::elec::potentials::ElecGlobalParams<Real> elec_global,
    GridBuildLKWeights<Real> lk_weights,
    TView<Int, 1, D> cell_offsets,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Real, 1, D> grid_origin,
    Int n_x,
    Int n_y,
    Int n_z,
    Real voxel_spacing,
    TView<Real, 2, D> atr,
    TView<Real, 2, D> rep,
    TView<Real, 2, D> sol,
    TView<Real, 2, D> lk_ball,
    TView<Real, 2, D> lk_water,
    TView<Real, 2, D> lk_bridge,
    TView<Real, 1, D> elec) {
  (void)mgr;
  (void)far_knots;
  (void)far_simple;
  Int const n_probes = probe_info.size(0);
  if (n_x <= 0 || n_y <= 0 || n_z <= 0 || n_probes <= 0) return;

#ifdef __CUDACC__
  if constexpr (D == tmol::Device::CUDA) {
    constexpr int kTileSize = BuildLKBall ? 13 : 16;
    Int const tiles_x = (n_x + 3) / 4;
    Int const tiles_y = (n_y + 3) / 4;
    Int const tiles_z = (n_z + 3) / 4;
    Int const n_tiles = (n_probes + kTileSize - 1) / kTileSize;
    int const tile_stride =
        static_cast<int>(n_probes < kTileSize ? n_probes : Int(kTileSize));
    int const polar_stride = tile_stride;
    size_t const dyn_smem_bytes =
        static_cast<size_t>(
            BuildLKBall ? (4 * tile_stride + 2 * polar_stride)
                        : (3 * tile_stride))
        * 64 * sizeof(Real);
    int64_t const n_blocks_x =
        static_cast<int64_t>(tiles_x) * tiles_y * tiles_z;
    unsigned int const grid_x = static_cast<unsigned int>(
        common::checked_dispatch_size(n_blocks_x, "grid voxel tiles"));
    auto stream_scope = DeviceOps<tmol::Device::CUDA>::torch_stream();
    cudaStream_t stream = tmol::kernels::detail::tu_cuda_stream();
    constexpr Int kMaxGridY = 65535;
    for (Int tile_base = 0; tile_base < n_tiles; tile_base += kMaxGridY) {
      unsigned int const grid_y = static_cast<unsigned int>(
          std::min<Int>(n_tiles - tile_base, kMaxGridY));
      dim3 const grid(grid_x, grid_y, 1u);
      grid_build_cuda_kernel<
          BuildLKBall,
          Real,
          Int,
          KnotsT,
          FarKnotsT,
          kTileSize><<<grid, 64, dyn_smem_bytes, stream>>>(
          sorted_coords,
          sorted_types,
          sorted_charges,
          sorted_waters,
          sorted_water_mask,
          probe_info,
          type_params,
          knots,
          far_knots,
          far_simple,
          lj_global,
          elec_global,
          lk_weights,
          cell_offsets,
          cell_origin,
          cell_dims,
          grid_origin,
          n_x,
          n_y,
          n_z,
          tiles_y,
          tiles_z,
          tile_base,
          voxel_spacing,
          tile_stride,
          polar_stride,
          atr,
          rep,
          sol,
          lk_ball,
          lk_water,
          lk_bridge,
          elec);
      tmol::kernels::detail::check_cuda(cudaGetLastError());
    }
    return;
  }
#endif

  if constexpr (D == tmol::Device::CPU) {
    Real const max_dis = std::max(lj_global.max_dis, elec_global.max_dis);
    bool const has_cell_width = max_dis > Real(0) && std::isfinite(max_dis);
    Real const max_dis2 = has_cell_width ? max_dis * max_dis : Real(-1);
    Real const lj_max2 = lj_global.max_dis >= Real(0)
                             ? lj_global.max_dis * lj_global.max_dis
                             : Real(-1);
    Real const elec_max2 = elec_global.max_dis >= Real(0)
                               ? elec_global.max_dis * elec_global.max_dis
                               : Real(-1);
    int64_t const n_indices = sorted_coords.size(0);
    Int const n_types = type_params.size(0);
    Real const lk_far = lj_global.max_dis - Real(1.5);
    Real const inv_lk_far = Real(1) / Real(1.5);
    constexpr Real ramp_width = 3.709;
    constexpr Real inv_ramp_width = Real(1) / ramp_width;
    constexpr Real overlap_gap = 0.5;
    constexpr Real overlap_width = 2.6;
    constexpr Real inv_overlap_width = Real(1) / overlap_width;

    bool any_polar = false;
    if constexpr (BuildLKBall) {
      for (Int p = 0; p < n_probes; ++p) {
        if (probe_info[p].is_polar != Real(0)) {
          any_polar = true;
          break;
        }
      }
    }
    bool const bridge_active = BuildLKBall
                               && (lk_weights.bridge != Real(0)
                                   || lk_weights.bridge_uncoupled != Real(0));

    int64_t const cdx = cell_dims[0];
    int64_t const cdy = cell_dims[1];
    int64_t const cdz = cell_dims[2];
    int64_t const n_offsets = cell_offsets.size(0);
    bool const valid_cell_grid =
        has_cell_width && n_indices > 0 && cdx > 0 && cdy > 0 && cdz > 0
        && n_offsets >= 2 && cdx <= n_offsets - 1
        && cdy <= (n_offsets - 1) / cdx && cdz <= (n_offsets - 1) / (cdx * cdy);

    int64_t k0 = 0, k1 = -1;
    if (valid_cell_grid) {
      double const fz0 =
          cell_coord_floor(grid_origin[2], cell_origin[2], max_dis);
      double const fz1 = cell_coord_floor(
          static_cast<Real>(grid_origin[2] + voxel_spacing * (n_z - 1)),
          cell_origin[2],
          max_dis);
      k0 = clamp_cell_lo(fz0, cdz);
      k1 = clamp_cell_hi(fz1, cdz);
    }

    using SumsT =
        std::conditional_t<BuildLKBall, FullSums<Real>, IsoSums<Real>>;
    Real const inv_spacing = Real(1) / voxel_spacing;
    bool const has_inv_spacing = std::isfinite(inv_spacing);
    Real const gx0 = grid_origin[0];
    Real const gy0 = grid_origin[1];
    Real const gz0 = grid_origin[2];
    Real const vz_end = gz0 + voxel_spacing * (n_z - 1);
    Real const z_max_mag = std::max(std::abs(gz0), std::abs(vz_end));
    Real const z_ulp = std::abs(
        std::nextafter(z_max_mag, std::numeric_limits<Real>::infinity())
        - z_max_mag);
    Real const max_dis2_ulp =
        std::nextafter(max_dis2, std::numeric_limits<Real>::infinity())
        - max_dis2;

    Int const n_cols = n_x * n_y;
    DeviceOps<tmol::Device::CPU>::foreach_independent_range(
        static_cast<int>(n_cols), [&](int b, int e) {
          std::vector<SumsT> col_sums(static_cast<size_t>(n_probes * n_z));
          std::vector<Real> col_elec(static_cast<size_t>(n_z));

          constexpr int kZChunk = 64;
          Int hit_z[kZChunk];
          Real hit_dist[kZChunk];
          Real hit_inv_dist[kZChunk];
          Real hit_inv_dist2[kZChunk];
          Real hit_s_far2[kZChunk];
          Real hit_one_minus_s[kZChunk];
          Real hit_water_d2[kZChunk];
          Real hit_water_frac[kZChunk];
          Real hit_bridge_frac[kZChunk];
          Real hit_rec_desolv[kZChunk];
          Real cached_pexp[kZChunk];
          uint8_t hit_flags[kZChunk];  // bit0: in_lk_far, bit1: has_waters

          for (int col = b; col < e; ++col) {
            Int const x = col / n_y;
            Int const y = col - x * n_y;
            Real const vx = gx0 + voxel_spacing * x;
            Real const vy = gy0 + voxel_spacing * y;

            std::fill(col_sums.begin(), col_sums.end(), SumsT{});
            std::fill(col_elec.begin(), col_elec.end(), Real(0));

            if (k0 <= k1) {
              double const fx = cell_coord_floor(vx, cell_origin[0], max_dis);
              double const fy = cell_coord_floor(vy, cell_origin[1], max_dis);
              if (std::isfinite(fx) && std::isfinite(fy)) {
                int64_t const i0 = clamp_cell_lo(fx, cdx);
                int64_t const i1 = clamp_cell_hi(fx, cdx);
                int64_t const j0 = clamp_cell_lo(fy, cdy);
                int64_t const j1 = clamp_cell_hi(fy, cdy);

                for (int64_t i = i0; i <= i1; ++i) {
                  for (int64_t j = j0; j <= j1; ++j) {
                    int64_t const row = (i * cdy + j) * cdz;
                    int64_t const start = cell_offsets[row + k0];
                    int64_t const stop = cell_offsets[row + k1 + 1];
                    if (start < 0 || stop < start || stop > n_indices) continue;

                    for (int64_t slot = start; slot < stop; ++slot) {
                      Real const ax = sorted_coords[slot][0];
                      Real const ay = sorted_coords[slot][1];
                      Real const az = sorted_coords[slot][2];
                      Real const dx = vx - ax;
                      Real const dy_r = vy - ay;
                      Real const dxy2 = dx * dx + dy_r * dy_r;

                      Int z_lo = 0;
                      Int z_hi = n_z - 1;
                      if (std::isfinite(dxy2)) {
                        if (dxy2 > max_dis2) continue;
                        Real const rem2 = std::max(Real(0), max_dis2 - dxy2)
                                          + Real(2) * max_dis2_ulp;
                        Real const dz_max = std::sqrt(rem2);
                        Real const dz_pad = dz_max + Real(2) * z_ulp;
                        if (std::isfinite(dz_pad)) {
                          if (az + dz_pad < gz0 || az - dz_pad > vz_end) {
                            continue;
                          }
                          if (has_inv_spacing) {
                            Real const lo_f =
                                std::floor((az - dz_pad - gz0) * inv_spacing)
                                - Real(1);
                            Real const hi_f =
                                std::ceil((az + dz_pad - gz0) * inv_spacing)
                                + Real(1);
                            if (std::isfinite(lo_f) && std::isfinite(hi_f)) {
                              if (hi_f < Real(0)
                                  || lo_f >= static_cast<Real>(n_z)) {
                                continue;
                              }
                              z_lo = lo_f > Real(0) ? static_cast<Int>(lo_f)
                                                    : Int(0);
                              z_hi = hi_f < static_cast<Real>(n_z - 1)
                                         ? static_cast<Int>(hi_f)
                                         : (n_z - 1);
                            }
                          }
                        }
                      } else if (!std::isfinite(dx) || !std::isfinite(dy_r)) {
                        continue;
                      }

                      Real const q = sorted_charges[slot];
                      Int const rtype = sorted_types[slot];
                      bool const valid_rtype = (rtype >= 0 && rtype < n_types);
                      LJLKTypeParams<Real> receptor{};
                      bool rec_has_lk = false;
                      Real rec_d2_low = Real(0);
                      uint8_t wmask = 0;
                      if (valid_rtype) {
                        receptor = type_params[rtype];
                        rec_has_lk = receptor.lk_coeff != Real(0)
                                     || receptor.lk_volume != Real(0);
                        if constexpr (BuildLKBall) {
                          wmask = sorted_water_mask[slot];
                          if (any_polar && rec_has_lk) {
                            Real const rr = Real(1.4) + receptor.lj_radius;
                            rec_d2_low =
                                std::max(Real(0), rr * rr - ramp_width);
                          }
                        }
                      }

                      for (Int zb = z_lo; zb <= z_hi; zb += kZChunk) {
                        Int const ze = std::min<Int>(zb + kZChunk - 1, z_hi);
                        int n_hits = 0;
                        bool any_need_rec_desolv = false;
                        for (Int z = zb; z <= ze; ++z) {
                          Real const vz = gz0 + voxel_spacing * z;
                          Real const dz_r = vz - az;
                          Real const dist2 = dxy2 + dz_r * dz_r;
                          bool score_elec = false;
                          bool score_lj = false;
                          Real dist = Real(0), inv_dist = Real(0);
                          if (std::isfinite(dist2)) {
                            score_elec = dist2 <= elec_max2;
                            score_lj = dist2 <= lj_max2;
                            if (!score_elec && !score_lj) continue;
                            dist_and_inv_dist<Real>(dist2, dist, inv_dist);
                          } else {
                            Real const abx = std::abs(dx);
                            Real const aby = std::abs(dy_r);
                            Real const abz = std::abs(dz_r);
                            Real const m = std::max(abx, std::max(aby, abz));
                            if (!(m > Real(0)) || !std::isfinite(m)) continue;
                            Real const sx = dx / m;
                            Real const sy = dy_r / m;
                            Real const sz = dz_r / m;
                            dist = m * std::sqrt(sx * sx + sy * sy + sz * sz);
                            inv_dist =
                                dist > Real(0) ? Real(1) / dist : Real(0);
                            score_elec = dist <= elec_global.max_dis;
                            score_lj = dist <= lj_global.max_dis;
                            if (!score_elec && !score_lj) continue;
                          }

                          if (score_elec && q != Real(0)) {
                            Real const elec_dist = (dist > elec_global.max_dis
                                                    || (std::isfinite(dist2)
                                                        && dist2 == elec_max2))
                                                       ? elec_global.max_dis
                                                       : dist;
                            col_elec[z] +=
                                tmol::score::elec::potentials::elec<Real>(
                                    elec_dist,
                                    Real(1),
                                    q,
                                    Real(5),
                                    elec_global);
                          }
                          if (!score_lj || !valid_rtype) continue;

                          if (dist > lj_global.max_dis
                              || (std::isfinite(dist2) && dist2 == lj_max2)) {
                            dist = lj_global.max_dis;
                          }
                          int const h = n_hits++;
                          hit_z[h] = z;
                          hit_dist[h] = dist;
                          hit_inv_dist[h] = inv_dist;
                          Real const inv_d2 = inv_dist * inv_dist;
                          hit_inv_dist2[h] = inv_d2;
                          bool const in_far = dist > lk_far;
                          uint8_t flags = in_far ? uint8_t(1) : uint8_t(0);
                          if (in_far) {
                            Real const s =
                                (lj_global.max_dis - dist) * inv_lk_far;
                            hit_s_far2[h] = s * s;
                            hit_one_minus_s[h] = Real(1) - s;
                          } else if (
                              rec_has_lk && receptor.lk_coeff != Real(0)) {
                            any_need_rec_desolv = true;
                          }
                          if constexpr (BuildLKBall) {
                            Real wd2 = Real(0);
                            bool has_w = false;
                            if (wmask != 0) {
                              wd2 = nearest_water_d2_masked<D, Real>(
                                  sorted_waters, slot, wmask, vx, vy, vz);
                              has_w = std::isfinite(wd2);
                              if (has_w) flags |= uint8_t(2);
                            }
                            hit_water_d2[h] = wd2;
                            Real wf = Real(0), bf = Real(0);
                            if (any_polar) {
                              if (rec_has_lk) {
                                wf = ramp_fraction<Real>(
                                    dist2 - rec_d2_low,
                                    ramp_width,
                                    inv_ramp_width);
                              }
                              if (has_w && bridge_active) {
                                bf = ramp_fraction<Real>(
                                    wd2 - overlap_gap,
                                    overlap_width,
                                    inv_overlap_width);
                              }
                            }
                            hit_water_frac[h] = wf;
                            hit_bridge_frac[h] = bf;
                          }
                          hit_flags[h] = flags;
                        }

                        if (n_hits == 0) continue;

                        if (any_need_rec_desolv) {
                          for (int h = 0; h < n_hits; ++h) {
                            if ((hit_flags[h] & uint8_t(1)) == 0
                                && hit_dist[h] > Real(0)) {
                              Real const delta =
                                  hit_dist[h] - receptor.lj_radius;
                              hit_rec_desolv[h] =
                                  receptor.lk_coeff * hit_inv_dist2[h]
                                  * tmol::portable::math::fast_exp(
                                      -delta * delta * receptor.lk_inv_lambda2);
                            } else {
                              hit_rec_desolv[h] = Real(0);
                            }
                          }
                        } else {
                          for (int h = 0; h < n_hits; ++h) {
                            hit_rec_desolv[h] = Real(0);
                          }
                        }

                        bool has_cached_pexp = false;
                        Real cached_rad = Real(0);
                        Real cached_inv_l2 = Real(0);

                        for (Int p = 0; p < n_probes; ++p) {
                          auto const& k = knots[rtype][p];
                          auto const pi = probe_info[p];
                          SumsT* const p_sums = col_sums.data() + p * n_z;
                          bool const probe_has_lk =
                              rec_has_lk
                              && (pi.lk_coeff != Real(0)
                                  || pi.lk_volume != Real(0));
                          bool const need_pexp =
                              probe_has_lk && pi.lk_coeff != Real(0)
                              && receptor.lk_volume != Real(0);
                          bool pexp_ready_for_probe =
                              has_cached_pexp && pi.lj_radius == cached_rad
                              && pi.lk_inv_lambda2 == cached_inv_l2;

                          for (int h = 0; h < n_hits; ++h) {
                            Int const z = hit_z[h];
                            Real const dist = hit_dist[h];
                            Real const inv_dist = hit_inv_dist[h];
                            bool const in_lk_far =
                                (hit_flags[h] & uint8_t(1)) != 0;

                            Real v_atr;
                            if (dist > k.cpoly_dmin) {
                              if (k.cpoly_dmin == lk_far) {
                                v_atr = k.lj_far.eval_from_end_pre(
                                    hit_s_far2[h], hit_one_minus_s[h]);
                              } else {
                                Real const s =
                                    (lj_global.max_dis - dist) * k.lj_inv_far;
                                v_atr = k.lj_far.eval_from_end(s);
                              }
                            } else if (dist > k.d_lin && dist > Real(0)) {
                              Real const sd = k.sigma * inv_dist;
                              Real const sd2 = sd * sd;
                              Real const sd6 = sd2 * sd2 * sd2;
                              v_atr = k.epsilon * (sd6 * sd6 - Real(2) * sd6);
                            } else {
                              v_atr =
                                  k.lj_lin_v + k.lj_lin_dv * (dist - k.d_lin);
                            }
                            if (dist < k.sigma) {
                              p_sums[z].rep += v_atr + k.epsilon;
                              p_sums[z].atr -= k.epsilon;
                            } else {
                              p_sums[z].atr += v_atr;
                            }

                            if constexpr (!BuildLKBall) {
                              if (probe_has_lk) {
                                if (in_lk_far) {
                                  p_sums[z].sol += k.fwd_far.eval_from_end_pre(
                                      hit_s_far2[h], hit_one_minus_s[h]);
                                } else if (dist > k.lk_high) {
                                  Real s = Real(0);
                                  if (need_pexp) {
                                    if (!pexp_ready_for_probe) {
                                      for (int hh = 0; hh < n_hits; ++hh) {
                                        if ((hit_flags[hh] & uint8_t(1)) == 0) {
                                          Real const delta =
                                              hit_dist[hh] - pi.lj_radius;
                                          cached_pexp[hh] =
                                              tmol::portable::math::fast_exp(
                                                  -delta * delta
                                                  * pi.lk_inv_lambda2);
                                        }
                                      }
                                      cached_rad = pi.lj_radius;
                                      cached_inv_l2 = pi.lk_inv_lambda2;
                                      has_cached_pexp = true;
                                      pexp_ready_for_probe = true;
                                    }
                                    s += receptor.lk_volume * pi.lk_coeff
                                         * hit_inv_dist2[h] * cached_pexp[h];
                                  }
                                  if (pi.lk_volume != Real(0)) {
                                    s += pi.lk_volume * hit_rec_desolv[h];
                                  }
                                  p_sums[z].sol += s;
                                } else if (dist > k.lk_low) {
                                  Real const t =
                                      (dist - k.lk_low) * k.lk_inv_close;
                                  p_sums[z].sol += k.fwd_close.eval(t);
                                } else {
                                  p_sums[z].sol += k.fwd_close.c0;
                                }
                              }
                            } else {
                              if (probe_has_lk) {
                                Real fasol1, fasol2;
                                if (in_lk_far) {
                                  fasol1 = k.fwd_far.eval_from_end_pre(
                                      hit_s_far2[h], hit_one_minus_s[h]);
                                  fasol2 = k.rev_far.eval_from_end_pre(
                                      hit_s_far2[h], hit_one_minus_s[h]);
                                } else if (dist > k.lk_high) {
                                  if (need_pexp) {
                                    if (!pexp_ready_for_probe) {
                                      for (int hh = 0; hh < n_hits; ++hh) {
                                        if ((hit_flags[hh] & uint8_t(1)) == 0) {
                                          Real const delta =
                                              hit_dist[hh] - pi.lj_radius;
                                          cached_pexp[hh] =
                                              tmol::portable::math::fast_exp(
                                                  -delta * delta
                                                  * pi.lk_inv_lambda2);
                                        }
                                      }
                                      cached_rad = pi.lj_radius;
                                      cached_inv_l2 = pi.lk_inv_lambda2;
                                      has_cached_pexp = true;
                                      pexp_ready_for_probe = true;
                                    }
                                    fasol1 = receptor.lk_volume * pi.lk_coeff
                                             * hit_inv_dist2[h]
                                             * cached_pexp[h];
                                  } else {
                                    fasol1 = Real(0);
                                  }
                                  fasol2 =
                                      pi.lk_volume != Real(0)
                                          ? pi.lk_volume * hit_rec_desolv[h]
                                          : Real(0);
                                } else if (dist > k.lk_low) {
                                  Real const t =
                                      (dist - k.lk_low) * k.lk_inv_close;
                                  fasol1 = k.fwd_close.eval(t);
                                  fasol2 = k.rev_close.eval(t);
                                } else {
                                  fasol1 = k.fwd_close.c0;
                                  fasol2 = k.rev_close.c0;
                                }
                                p_sums[z].sol += fasol1 + fasol2;

                                bool const has_w =
                                    (hit_flags[h] & uint8_t(2)) != 0;
                                if (has_w && fasol2 != Real(0)) {
                                  Real const hard_fraction =
                                      ramp_fraction<Real>(
                                          hit_water_d2[h] - pi.d2_low,
                                          ramp_width,
                                          inv_ramp_width);
                                  p_sums[z].ball +=
                                      (lk_weights.ball * hard_fraction
                                       + lk_weights.iso)
                                      * fasol2;
                                }
                                if (pi.is_polar != Real(0)) {
                                  p_sums[z].ball += lk_weights.iso * fasol1;
                                  if (hit_water_frac[h] != Real(0)) {
                                    p_sums[z].water +=
                                        k.water_term * hit_water_frac[h];
                                  }
                                  if (hit_bridge_frac[h] != Real(0)) {
                                    p_sums[z].bridge +=
                                        k.bridge_term * hit_bridge_frac[h];
                                  }
                                }
                              } else if (
                                  hit_bridge_frac[h] != Real(0)
                                  && pi.is_polar != Real(0)) {
                                p_sums[z].bridge +=
                                    k.bridge_term * hit_bridge_frac[h];
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            Int const base_voxel = (x * n_y + y) * n_z;
            for (Int z = 0; z < n_z; ++z) {
              elec[base_voxel + z] = col_elec[z];
            }
            for (Int p = 0; p < n_probes; ++p) {
              SumsT const* const p_sums = col_sums.data() + p * n_z;
              for (Int z = 0; z < n_z; ++z) {
                Int const voxel = base_voxel + z;
                atr[p][voxel] = p_sums[z].atr;
                rep[p][voxel] =
                    p_sums[z].rep == Real(0)
                        ? Real(1)
                        : Real(1)
                              / std::sqrt(std::sqrt(p_sums[z].rep + Real(1)));
                sol[p][voxel] = p_sums[z].sol;
                if constexpr (BuildLKBall) {
                  lk_ball[p][voxel] = p_sums[z].ball;
                  lk_water[p][voxel] = p_sums[z].water;
                  lk_bridge[p][voxel] = p_sums[z].bridge;
                }
              }
            }
          }
        });
  }
}

template <
    bool BuildLKBall,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
TPack<std::conditional_t<BuildLKBall, FullKnots<Real>, IsoKnots<Real>>, 2, D>
prepare_knots(
    ContextManager& mgr,
    TView<Int, 1, D> probe_types,
    TView<LJLKTypeParams<Real>, 1, D> type_params,
    LJGlobalParams<Real> lj_global,
    GridBuildLKWeights<Real> lk_weights) {
  using KnotsT =
      std::conditional_t<BuildLKBall, FullKnots<Real>, IsoKnots<Real>>;
  Int const n_probes = probe_types.size(0);
  Int const n_types = type_params.size(0);
  constexpr Real heavy_water = 2.65;
  Real const water_water = heavy_water * 4 * Real(1.4142135623730951) / 3;

  LAUNCH_BOX_128;

  auto const n_pairs =
      common::checked_dispatch_product(n_probes, n_types, "grid type pairs");
  auto knots_t = TPack<KnotsT, 2, D>::empty({n_types, n_probes});
  auto knots = knots_t.view;
  auto prepare = [=] TMOL_DEVICE_FUNC(int item) {
    (void)heavy_water;
    (void)water_water;
    (void)lk_weights;
    using namespace tmol::score::ljlk::potentials;
    Int const t = item / n_probes;
    Int const p = item % n_probes;
    Int const pt = probe_types[p];
    if (pt < 0 || pt >= n_types) {
      knots[t][p] = KnotsT{};
      return;
    }
    auto const a = type_params[pt];
    auto const b = type_params[t];

    Real const cpoly_dmax = lj_global.max_dis;
    Real const spline_start = cpoly_dmax - Real(1.5);
    Real const sigma = lj_sigma<Real>(a, b, lj_global);
    Real const epsilon = a.lj_sqrt_wdepth * b.lj_sqrt_wdepth;
    Real const d_lin = sigma * lj_global.lj_dlin_sigma_factor;
    Real const cpoly_dmin =
        sigma > spline_start
            ? (sigma > cpoly_dmax - Real(0.1) ? cpoly_dmax - Real(0.1) : sigma)
            : spline_start;
    typename vdw<Real>::dV_t const vdw_far =
        cpoly_dmin != Real(0) ? vdw<Real>::V_dV(cpoly_dmin, sigma, epsilon)
                              : typename vdw<Real>::dV_t{Real(0), Real(0)};
    typename vdw<Real>::dV_t const vdw_lin =
        d_lin != Real(0) ? vdw<Real>::V_dV(d_lin, sigma, epsilon)
                         : typename vdw<Real>::dV_t{Real(0), Real(0)};
    Real const lj_far_span = cpoly_dmax - cpoly_dmin;
    Real const lj_inv_far =
        lj_far_span > Real(0) ? Real(1) / lj_far_span : Real(0);

    bool const carbon_pair = (ljlk_flag_bits(a.flags) & ljlk_flag_bits(b.flags)
                              & LJLK_FLAG_IS_CARBON_LK)
                             != 0u;
    lk_close_range<Real> const close(sigma, carbon_pair);
    Real const close_span = close.upper - close.lower;
    Real const lk_inv_close =
        close_span > Real(0) ? Real(1) / close_span : Real(0);

    using F = f_desolv<Real>;
    auto eval_v = [](Real d, auto const& i, auto const& j) -> Real {
      if (d == Real(0) || !std::isfinite(d) || i.lk_coeff == Real(0)
          || j.lk_volume == Real(0))
        return Real(0);
      return F::V_precomputed(
          d, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
    };
    auto eval_vdv = [](Real d, auto const& i, auto const& j) ->
        typename F::V_dV_t {
          if (d == Real(0) || !std::isfinite(d) || i.lk_coeff == Real(0)
              || j.lk_volume == Real(0))
            return {Real(0), Real(0)};
          return F::V_dV_precomputed(
              d, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
        };

    Real const f_min_ab = eval_v(close.minimum, a, b);
    Real const f_min_ba = eval_v(close.minimum, b, a);
    auto const f_near_ab = eval_vdv(close.upper, a, b);
    auto const f_near_ba = eval_vdv(close.upper, b, a);
    auto const f_far_ab = eval_vdv(spline_start, a, b);
    auto const f_far_ba = eval_vdv(spline_start, b, a);

    KnotsT pk{};
    pk.sigma = sigma;
    pk.epsilon = epsilon;
    pk.d_lin = d_lin;
    pk.lj_lin_v = vdw_lin.V;
    pk.lj_lin_dv = vdw_lin.dV_ddist;
    pk.cpoly_dmin = cpoly_dmin;
    pk.lj_inv_far = lj_inv_far;
    pk.lj_far =
        CubicPoly<Real>::to_zero(vdw_far.V, vdw_far.dV_ddist, lj_far_span);

    pk.lk_low = close.lower;
    pk.lk_high = close.upper;
    pk.lk_inv_close = lk_inv_close;
    if constexpr (BuildLKBall) {
      pk.fwd_far =
          CubicPoly<Real>::to_zero(f_far_ab.V, f_far_ab.dV_ddist, Real(1.5));
      pk.rev_far =
          CubicPoly<Real>::to_zero(f_far_ba.V, f_far_ba.dV_ddist, Real(1.5));
      pk.fwd_close = ClosePoly<Real>::from_endpoints(
          f_min_ab, f_near_ab.V, f_near_ab.dV_ddist, close_span);
      pk.rev_close = ClosePoly<Real>::from_endpoints(
          f_min_ba, f_near_ba.V, f_near_ba.dV_ddist, close_span);
      pk.water_term =
          lk_weights.ball * directional_lk(heavy_water, a, b, lj_global);
      pk.bridge_term = lk_weights.bridge
                           * (directional_lk(water_water, a, b, lj_global)
                              + directional_lk(water_water, b, a, lj_global))
                       + lk_weights.bridge_uncoupled;
    } else {
      pk.fwd_far = CubicPoly<Real>::to_zero(
          f_far_ab.V + f_far_ba.V,
          f_far_ab.dV_ddist + f_far_ba.dV_ddist,
          Real(1.5));
      pk.fwd_close = ClosePoly<Real>::from_endpoints(
          f_min_ab + f_min_ba,
          f_near_ab.V + f_near_ba.V,
          f_near_ab.dV_ddist + f_near_ba.dV_ddist,
          close_span);
    }
    knots[t][p] = pk;
  };
  DeviceOps<D>::template forall_independent<launch_t>(mgr, n_pairs, prepare);
  return knots_t;
}

template <
    bool BuildLKBall,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename KnotsT>
std::pair<
    TPack<
        std::conditional_t<BuildLKBall, FarFullKnots<Real>, FarIsoKnots<Real>>,
        2,
        D>,
    TPack<uint8_t, 1, D>>
prepare_far_knots(ContextManager& mgr, TView<KnotsT, 2, D> knots, Real lk_far) {
  LAUNCH_BOX_128;
  using FarKnotsT =
      std::conditional_t<BuildLKBall, FarFullKnots<Real>, FarIsoKnots<Real>>;
  Int const n_types = knots.size(0);
  Int const n_probes = knots.size(1);
  auto far_knots_t = TPack<FarKnotsT, 2, D>::empty({n_types, n_probes});
  auto far_knots = far_knots_t.view;
  auto far_simple_t = TPack<uint8_t, 1, D>::empty({n_types});
  auto far_simple = far_simple_t.view;
  auto compute = [=] TMOL_DEVICE_FUNC(int t) {
    uint8_t ok = (lk_far > Real(0)) ? uint8_t(1) : uint8_t(0);
    for (Int p = 0; p < n_probes; ++p) {
      auto const& k = knots[t][p];
      if (!(k.cpoly_dmin == lk_far && k.sigma <= lk_far)) {
        ok = 0;
      }
      FarKnotsT fk{};
      fk.lj_far = k.lj_far;
      fk.fwd_far = k.fwd_far;
      if constexpr (BuildLKBall) {
        fk.rev_far = k.rev_far;
        fk.water_term = k.water_term;
        fk.bridge_term = k.bridge_term;
      }
      far_knots[t][p] = fk;
    }
    far_simple[t] = ok;
  };
  DeviceOps<D>::template forall_independent<launch_t>(
      mgr, common::checked_dispatch_size(n_types, "grid far simple"), compute);
  return {std::move(far_knots_t), std::move(far_simple_t)};
}

}  // namespace grid_build_detail

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
void GridBuildDispatch<DeviceOps, D, Real, Int>::build(
    ContextManager& mgr,
    TView<Real, 2, D> receptor_coords,
    TView<Int, 1, D> receptor_types,
    TView<Real, 1, D> receptor_charges,
    TView<Real, 3, D> receptor_waters,
    TView<Int, 1, D> probe_types,
    TView<tmol::score::ljlk::potentials::LJLKTypeParams<Real>, 1, D>
        type_params,
    tmol::score::ljlk::potentials::LJGlobalParams<Real> lj_global,
    tmol::score::elec::potentials::ElecGlobalParams<Real> elec_global,
    GridBuildLKWeights<Real> lk_weights,
    TView<Int, 1, D> cell_offsets,
    TView<Int, 1, D> cell_indices,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Real, 1, D> grid_origin,
    Int n_x,
    Int n_y,
    Int n_z,
    Real voxel_spacing,
    bool build_lk_ball,
    TView<Real, 2, D> atr,
    TView<Real, 2, D> rep,
    TView<Real, 2, D> sol,
    TView<Real, 2, D> lk_ball,
    TView<Real, 2, D> lk_water,
    TView<Real, 2, D> lk_bridge,
    TView<Real, 1, D> elec) {
  using namespace grid_build_detail;

  Int const n_probes = probe_types.size(0);
  Int const n_indices = cell_indices.size(0);
  constexpr Real ramp_width = 3.709;

  LAUNCH_BOX_128;

  // Compact per-probe metadata table.
  Int const n_types = type_params.size(0);
  auto probe_info_t = TPack<ProbeInfo<Real>, 1, D>::empty({n_probes});
  auto probe_info = probe_info_t.view;
  auto prep_probes = [=] TMOL_DEVICE_FUNC(int p) {
    Int const pt = probe_types[p];
    if (pt < 0 || pt >= n_types) {
      probe_info[p] = ProbeInfo<Real>{};
      return;
    }
    auto const tp = type_params[pt];
    Real const r = Real(1.4) + tp.lj_radius;
    bool const polar =
        (tmol::score::ljlk::potentials::ljlk_flag_bits(tp.flags)
         & (tmol::score::ljlk::potentials::LJLK_FLAG_IS_DONOR
            | tmol::score::ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
        != 0u;
    probe_info[p] = {
        tp.lj_radius,
        tp.lk_coeff,
        tp.lk_inv_lambda2,
        tp.lk_volume,
        std::max(Real(0), r * r - ramp_width),
        polar ? Real(1) : Real(0)};
  };
  DeviceOps<D>::template forall_independent<launch_t>(
      mgr, common::checked_dispatch_size(n_probes, "grid probes"), prep_probes);

  // Reorder receptor atom arrays into contiguous CSR cell order and precompute
  // finite-water slot bitmasks so inner loops avoid indirect gathers and skip
  // receptor_waters reads for nonpolar atoms.
  int const n_indices_dispatch =
      n_indices > 0
          ? common::checked_dispatch_size(n_indices, "grid cell atoms")
          : 0;
  auto sorted_coords_t = TPack<Real, 2, D>::empty({n_indices, 3});
  auto sorted_types_t = TPack<Int, 1, D>::empty({n_indices});
  auto sorted_charges_t = TPack<Real, 1, D>::empty({n_indices});
  auto sorted_waters_t =
      TPack<Real, 3, D>::empty({build_lk_ball ? n_indices : Int(0), 4, 3});
  auto sorted_water_mask_t =
      TPack<uint8_t, 1, D>::empty({build_lk_ball ? n_indices : Int(0)});
  auto sorted_coords = sorted_coords_t.view;
  auto sorted_types = sorted_types_t.view;
  auto sorted_charges = sorted_charges_t.view;
  auto sorted_waters = sorted_waters_t.view;
  auto sorted_water_mask = sorted_water_mask_t.view;
  if (n_indices > 0) {
    Int const n_receptor = receptor_coords.size(0);
    auto reorder_atoms = [=] TMOL_DEVICE_FUNC(int slot) {
      Int const atom = cell_indices[slot];
      if (atom < 0 || atom >= n_receptor) {
        Real const nan = std::numeric_limits<Real>::quiet_NaN();
        sorted_coords[slot][0] = nan;
        sorted_coords[slot][1] = nan;
        sorted_coords[slot][2] = nan;
        sorted_types[slot] = -1;
        sorted_charges[slot] = Real(0);
        if (build_lk_ball) sorted_water_mask[slot] = 0;
        return;
      }
      sorted_coords[slot][0] = receptor_coords[atom][0];
      sorted_coords[slot][1] = receptor_coords[atom][1];
      sorted_coords[slot][2] = receptor_coords[atom][2];
      sorted_types[slot] = receptor_types[atom];
      sorted_charges[slot] = receptor_charges[atom];
      if (build_lk_ball) {
        uint8_t mask = 0;
        for (int w = 0; w < 4; ++w) {
          Real const wx = receptor_waters[atom][w][0];
          Real const wy = receptor_waters[atom][w][1];
          Real const wz = receptor_waters[atom][w][2];
          sorted_waters[slot][w][0] = wx;
          sorted_waters[slot][w][1] = wy;
          sorted_waters[slot][w][2] = wz;
          if (std::isfinite(wx) && std::isfinite(wy) && std::isfinite(wz)) {
            mask |= static_cast<uint8_t>(1u << w);
          }
        }
        sorted_water_mask[slot] = mask;
      }
    };
    DeviceOps<D>::template forall_independent<launch_t>(
        mgr, n_indices_dispatch, reorder_atoms);
  }

  auto run_tiles = [&](auto lk_ball_tag) {
    constexpr bool BuildLKBall = decltype(lk_ball_tag)::value;
    using FarKnotsT =
        std::conditional_t<BuildLKBall, FarFullKnots<Real>, FarIsoKnots<Real>>;
    auto knots_t = prepare_knots<BuildLKBall, DeviceOps, D, Real, Int>(
        mgr, probe_types, type_params, lj_global, lk_weights);
    auto [far_knots_t, far_simple_t] = [&]() {
      if constexpr (D == tmol::Device::CUDA) {
        return prepare_far_knots<BuildLKBall, DeviceOps, D, Real, Int>(
            mgr, knots_t.view, lj_global.max_dis - Real(1.5));
      } else {
        return std::pair{
            TPack<FarKnotsT, 2, D>::empty({0, 0}),
            TPack<uint8_t, 1, D>::empty({0})};
      }
    }();
    launch_grid_tiles<BuildLKBall, DeviceOps, D, Real, Int>(
        mgr,
        sorted_coords,
        sorted_types,
        sorted_charges,
        sorted_waters,
        sorted_water_mask,
        probe_info,
        type_params,
        knots_t.view,
        far_knots_t.view,
        far_simple_t.view,
        lj_global,
        elec_global,
        lk_weights,
        cell_offsets,
        cell_origin,
        cell_dims,
        grid_origin,
        n_x,
        n_y,
        n_z,
        voxel_spacing,
        atr,
        rep,
        sol,
        lk_ball,
        lk_water,
        lk_bridge,
        elec);
  };
  if (build_lk_ball) {
    run_tiles(std::true_type{});
  } else {
    run_tiles(std::false_type{});
  }
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
