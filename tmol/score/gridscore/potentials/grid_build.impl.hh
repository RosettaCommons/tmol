#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/grid_build.hh>
#include <tmol/score/ljlk/potentials/lj.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace grid_build_detail {

using tmol::score::ljlk::potentials::LJGlobalParams;
using tmol::score::ljlk::potentials::LJLKTypeParams;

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
    Real const* xyz) {
  Real best = std::numeric_limits<Real>::infinity();
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((mask & (uint8_t(1) << w)) == 0) continue;
    Real const dx = xyz[0] - waters[slot][w][0];
    Real const dy = xyz[1] - waters[slot][w][1];
    Real const dz = xyz[2] - waters[slot][w][2];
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

// Exact LJ + combined isotropic LK spline parameters per (probe, receptor
// type).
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

// Exact LJ + split forward/reverse LK + water/bridge knots per (probe, receptor
// type).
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
struct IsoSums {
  Real atr, rep, sol;
};

template <typename Real>
struct FullSums {
  Real atr, rep, sol, ball, water, bridge;
};

template <tmol::Device D, typename Real, typename Int>
TMOL_HOST_DEVICE_FUNC void voxel_xyz(
    TView<Real, 1, D> const& origin,
    Real spacing,
    Int n_y,
    Int n_z,
    Int voxel,
    Real* xyz) {
  xyz[0] = origin[0] + spacing * (voxel / (n_y * n_z));
  xyz[1] = origin[1] + spacing * ((voxel / n_z) % n_y);
  xyz[2] = origin[2] + spacing * (voxel % n_z);
}

// Calls visit(slot) for every CSR slot in the 27 cells around (x, y, z).
template <tmol::Device D, typename Real, typename Int, typename Visit>
TMOL_HOST_DEVICE_FUNC void for_neighbor_slots(
    Real x,
    Real y,
    Real z,
    Real cell_width,
    TView<Real, 1, D> const& cell_origin,
    TView<Int, 1, D> const& cell_dims,
    TView<Int, 1, D> const& cell_offsets,
    int64_t n_indices,
    Visit visit) {
  Real const fx = std::floor((x - cell_origin[0]) / cell_width);
  Real const fy = std::floor((y - cell_origin[1]) / cell_width);
  Real const fz = std::floor((z - cell_origin[2]) / cell_width);
  if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) return;
  int64_t const dx = cell_dims[0];
  int64_t const dy = cell_dims[1];
  int64_t const dz = cell_dims[2];
  int64_t const n_offsets = cell_offsets.size(0);
  if (dx <= 0 || dy <= 0 || dz <= 0 || n_offsets < 2) return;
  if (dx > n_offsets - 1 || dy > (n_offsets - 1) / dx
      || dz > (n_offsets - 1) / (dx * dy)) {
    return;
  }
  if (fx < Real(-1) || fx > static_cast<Real>(dx) || fy < Real(-1)
      || fy > static_cast<Real>(dy) || fz < Real(-1)
      || fz > static_cast<Real>(dz)) {
    return;
  }
  int64_t const cx = static_cast<int64_t>(fx);
  int64_t const cy = static_cast<int64_t>(fy);
  int64_t const cz = static_cast<int64_t>(fz);
  int64_t const k0 = std::max<int64_t>(cz - 1, 0);
  int64_t const k1 = std::min<int64_t>(cz + 1, dz - 1);
  if (k0 > k1) return;
  int64_t const i0 = std::max<int64_t>(cx - 1, 0);
  int64_t const i1 = std::min<int64_t>(cx + 1, dx - 1);
  int64_t const j0 = std::max<int64_t>(cy - 1, 0);
  int64_t const j1 = std::min<int64_t>(cy + 1, dy - 1);
  for (int64_t i = i0; i <= i1; ++i) {
    for (int64_t j = j0; j <= j1; ++j) {
      // Neighboring z cells are contiguous in CSR. One interval visits the
      // same atoms in the same order and prunes an empty row in two reads.
      int64_t const row = (i * dy + j) * dz;
      int64_t const start = cell_offsets[row + k0];
      int64_t const stop = cell_offsets[row + k1 + 1];
      if (start < 0 || stop < start || stop > n_indices) continue;
      for (int64_t slot = start; slot < stop; ++slot) {
        visit(slot);
      }
    }
  }
}

template <
    bool BuildLKBall,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    typename KnotsT>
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
  Int const n_voxels = n_x * n_y * n_z;
  Int const n_probes = probe_info.size(0);
  Real const max_dis = std::max(lj_global.max_dis, elec_global.max_dis);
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

  LAUNCH_BOX_128;

  // One work item per (voxel, tile of probes). Keeping probe metadata in L1
  // cache amortizes neighbor traversal, rsqrt, water lookup, and receptor
  // desolvation across probes in each tile.
  constexpr Int tile_size = D == tmol::Device::CUDA ? (BuildLKBall ? 5 : 8) : 8;
  Int const n_tiles = (n_probes + tile_size - 1) / tile_size;
  constexpr int bx = 2, by = 4, bz = 4;
  static_assert(bx * by * bz == 32);
  Int const tiles_x = (n_x - 1) / bx + 1;
  Int const tiles_y = (n_y - 1) / by + 1;
  Int const tiles_z = (n_z - 1) / bz + 1;
  Int const padded = tiles_x * tiles_y * tiles_z * 32 * n_tiles;
  bool const spatial = D == tmol::Device::CUDA
                       && padded <= std::numeric_limits<int>::max() - 127;

  using SumsT = std::conditional_t<BuildLKBall, FullSums<Real>, IsoSums<Real>>;

  auto tile_sums = [=] TMOL_DEVICE_FUNC(int work) {
    (void)probe_info;
    (void)sorted_waters;
    (void)sorted_water_mask;
    (void)lk_ball;
    (void)lk_water;
    (void)lk_bridge;
    (void)ramp_width;
    (void)inv_ramp_width;
    (void)overlap_gap;
    (void)overlap_width;
    (void)inv_overlap_width;
    Int voxel, first;
    if (spatial) {
      int const warp = work / 32, lane = work % 32;
      first = (warp % n_tiles) * tile_size;
      Int const box = warp / n_tiles;
      Int const z = (box % tiles_z) * bz + lane % bz;
      Int const y = (box / tiles_z % tiles_y) * by + (lane / bz) % by;
      Int const x = (box / (tiles_z * tiles_y)) * bx + lane / (bz * by);
      if (x >= n_x || y >= n_y || z >= n_z) return;
      voxel = (x * n_y + y) * n_z + z;
    } else {
      voxel = work % n_voxels;
      first = (work / n_voxels) * tile_size;
    }
    Int const count = std::min<Int>(tile_size, n_probes - first);
    Real xyz[3];
    voxel_xyz<D, Real, Int>(grid_origin, voxel_spacing, n_y, n_z, voxel, xyz);
    SumsT sums[tile_size] = {};
    bool tile_has_polar = false;
    if constexpr (BuildLKBall) {
      for (int p = 0; p < count; ++p) {
        if (probe_info[first + p].is_polar != Real(0)) {
          tile_has_polar = true;
          break;
        }
      }
    }
    bool const bridge_active = BuildLKBall
                               && (lk_weights.bridge != Real(0)
                                   || lk_weights.bridge_uncoupled != Real(0));

    Real elec_sum = 0;
    if (has_cell_width) {
      for_neighbor_slots<D, Real, Int>(
          xyz[0],
          xyz[1],
          xyz[2],
          max_dis,
          cell_origin,
          cell_dims,
          cell_offsets,
          n_indices,
          [&](int64_t slot) {
            Real const dx = xyz[0] - sorted_coords[slot][0];
            Real const dy = xyz[1] - sorted_coords[slot][1];
            Real const dz = xyz[2] - sorted_coords[slot][2];
            Real const dist2 = dx * dx + dy * dy + dz * dz;
            bool score_elec = first == 0 && dist2 <= elec_max2;
            bool score_lj = dist2 <= lj_max2;
            if (!score_elec && !score_lj) return;
            Real dist, inv_dist;
            if (std::isfinite(dist2)) {
              dist_and_inv_dist<Real>(dist2, dist, inv_dist);
            } else {
              Real const ax = std::abs(dx);
              Real const ay = std::abs(dy);
              Real const az = std::abs(dz);
              Real const m = std::max(ax, std::max(ay, az));
              if (!(m > Real(0)) || !std::isfinite(m)) return;
              Real const sx = dx / m;
              Real const sy = dy / m;
              Real const sz = dz / m;
              dist = m * std::sqrt(sx * sx + sy * sy + sz * sz);
              inv_dist = dist > Real(0) ? Real(1) / dist : Real(0);
              score_elec = first == 0 && dist <= elec_global.max_dis;
              score_lj = dist <= lj_global.max_dis;
              if (!score_elec && !score_lj) return;
            }
            if (score_elec) {
              Real const elec_dist =
                  (dist > elec_global.max_dis
                   || (std::isfinite(dist2) && dist2 == elec_max2))
                      ? elec_global.max_dis
                      : dist;
              Real const q = sorted_charges[slot];
              if (q != Real(0)) {
                elec_sum += tmol::score::elec::potentials::elec<Real>(
                    elec_dist, Real(1), q, Real(5), elec_global);
              }
            }
            if (!score_lj) return;
            if (dist > lj_global.max_dis
                || (std::isfinite(dist2) && dist2 == lj_max2)) {
              dist = lj_global.max_dis;
            }
            Int const rtype = sorted_types[slot];
            if (rtype < 0 || rtype >= n_types) return;
            auto const receptor = type_params[rtype];
            bool const rec_has_lk =
                receptor.lk_coeff != Real(0) || receptor.lk_volume != Real(0);
            Real const inv_dist2 = inv_dist * inv_dist;
            bool const in_lk_far = dist > lk_far;
            Real const s_lk_far =
                in_lk_far ? (lj_global.max_dis - dist) * inv_lk_far : Real(0);

            Real water_d2 = Real(0);
            bool has_waters = false;
            Real water_fraction = Real(0);
            Real bridge_fraction = Real(0);
            if constexpr (BuildLKBall) {
              uint8_t const wmask = sorted_water_mask[slot];
              if (wmask != 0) {
                water_d2 = nearest_water_d2_masked<D, Real>(
                    sorted_waters, slot, wmask, xyz);
                has_waters = std::isfinite(water_d2);
              }
              if (tile_has_polar) {
                if (rec_has_lk) {
                  Real const rr = Real(1.4) + receptor.lj_radius;
                  Real const rec_d2_low =
                      std::max(Real(0), rr * rr - ramp_width);
                  water_fraction = ramp_fraction<Real>(
                      dist2 - rec_d2_low, ramp_width, inv_ramp_width);
                }
                if (has_waters && bridge_active) {
                  bridge_fraction = ramp_fraction<Real>(
                      water_d2 - overlap_gap, overlap_width, inv_overlap_width);
                }
              }
            }

            // Compute receptor desolvation exp() at most once per neighbor atom
            // across all probes in the tile.
            bool rec_desolv_ready = false;
            Real rec_desolv_unit = Real(0);
            auto get_rec_desolv = [&]() -> Real {
              if (!rec_desolv_ready) {
                rec_desolv_ready = true;
                if (receptor.lk_coeff != Real(0) && dist > Real(0)) {
                  Real const delta = dist - receptor.lj_radius;
                  rec_desolv_unit =
                      receptor.lk_coeff * inv_dist2
                      * tmol::portable::math::fast_exp(
                          -delta * delta * receptor.lk_inv_lambda2);
                }
              }
              return rec_desolv_unit;
            };

            // Cache probe Gaussian exp() across adjacent probes sharing
            // (lj_radius, lk_inv_lambda2) (e.g., sorted nitrogen/oxygen types).
            bool has_cached_exp = false;
            Real cached_rad = Real(0);
            Real cached_inv_l2 = Real(0);
            Real cached_exp = Real(0);
            auto get_probe_exp = [&](Real rad, Real inv_l2) -> Real {
              if (!has_cached_exp || rad != cached_rad
                  || inv_l2 != cached_inv_l2) {
                Real const delta = dist - rad;
                cached_rad = rad;
                cached_inv_l2 = inv_l2;
                cached_exp =
                    tmol::portable::math::fast_exp(-delta * delta * inv_l2);
                has_cached_exp = true;
              }
              return cached_exp;
            };

#pragma unroll
            for (int p = 0; p < tile_size; ++p) {
              if (p >= count) break;
              Int const probe_idx = first + p;
              auto const& k = knots[probe_idx][rtype];

              // Exact LJ energy from precomputed knots.
              Real v_atr;
              if (dist > k.cpoly_dmin) {
                Real const s = (lj_global.max_dis - dist) * k.lj_inv_far;
                v_atr = k.lj_far.eval_from_end(s);
              } else if (dist > k.d_lin && dist > Real(0)) {
                Real const sd = k.sigma * inv_dist;
                Real const sd2 = sd * sd;
                Real const sd6 = sd2 * sd2 * sd2;
                v_atr = k.epsilon * (sd6 * sd6 - Real(2) * sd6);
              } else {
                v_atr = k.lj_lin_v + k.lj_lin_dv * (dist - k.d_lin);
              }
              if (dist < k.sigma) {
                sums[p].rep += v_atr + k.epsilon;
                sums[p].atr -= k.epsilon;
              } else {
                sums[p].atr += v_atr;
              }

              // Exact LK / LK-ball energy from precomputed knots.
              if constexpr (!BuildLKBall) {
                if (rec_has_lk) {
                  auto const pi = probe_info[probe_idx];
                  if (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0)) {
                    if (in_lk_far) {
                      sums[p].sol += k.fwd_far.eval_from_end(s_lk_far);
                    } else if (dist > k.lk_high) {
                      Real s = Real(0);
                      if (pi.lk_coeff != Real(0)
                          && receptor.lk_volume != Real(0)) {
                        s += receptor.lk_volume * pi.lk_coeff * inv_dist2
                             * get_probe_exp(pi.lj_radius, pi.lk_inv_lambda2);
                      }
                      if (pi.lk_volume != Real(0)) {
                        s += pi.lk_volume * get_rec_desolv();
                      }
                      sums[p].sol += s;
                    } else if (dist > k.lk_low) {
                      Real const t = (dist - k.lk_low) * k.lk_inv_close;
                      sums[p].sol += k.fwd_close.eval(t);
                    } else {
                      sums[p].sol += k.fwd_close.c0;
                    }
                  }
                }
              } else {
                if (rec_has_lk) {
                  auto const pi = probe_info[probe_idx];
                  if (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0)) {
                    Real fasol1, fasol2;
                    if (in_lk_far) {
                      fasol1 = k.fwd_far.eval_from_end(s_lk_far);
                      fasol2 = k.rev_far.eval_from_end(s_lk_far);
                    } else if (dist > k.lk_high) {
                      if (pi.lk_coeff != Real(0)
                          && receptor.lk_volume != Real(0)) {
                        fasol1 =
                            receptor.lk_volume * pi.lk_coeff * inv_dist2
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
                    sums[p].sol += fasol1 + fasol2;

                    if (has_waters && fasol2 != Real(0)) {
                      Real const hard_fraction = ramp_fraction<Real>(
                          water_d2 - pi.d2_low, ramp_width, inv_ramp_width);
                      sums[p].ball +=
                          (lk_weights.ball * hard_fraction + lk_weights.iso)
                          * fasol2;
                    }
                    if (pi.is_polar != Real(0)) {
                      sums[p].ball += lk_weights.iso * fasol1;
                      if (water_fraction != Real(0)) {
                        sums[p].water += k.water_term * water_fraction;
                      }
                      if (bridge_fraction != Real(0)) {
                        sums[p].bridge += k.bridge_term * bridge_fraction;
                      }
                    }
                  } else if (
                      bridge_fraction != Real(0) && pi.is_polar != Real(0)) {
                    sums[p].bridge += k.bridge_term * bridge_fraction;
                  }
                } else if (bridge_fraction != Real(0)) {
                  auto const pi = probe_info[probe_idx];
                  if (pi.is_polar != Real(0)) {
                    sums[p].bridge += k.bridge_term * bridge_fraction;
                  }
                }
              }
            }
          });
    }
    if (first == 0) elec[voxel] = elec_sum;
#pragma unroll
    for (int p = 0; p < tile_size; ++p) {
      if (p >= count) break;
      Int const probe = first + p;
      atr[probe][voxel] = sums[p].atr;
      rep[probe][voxel] =
          sums[p].rep == Real(0)
              ? Real(1)
              : Real(1) / std::sqrt(std::sqrt(sums[p].rep + Real(1)));
      sol[probe][voxel] = sums[p].sol;
      if constexpr (BuildLKBall) {
        lk_ball[probe][voxel] = sums[p].ball;
        lk_water[probe][voxel] = sums[p].water;
        lk_bridge[probe][voxel] = sums[p].bridge;
      }
    }
  };
  DeviceOps<D>::template forall_independent<launch_t>(
      mgr, spatial ? padded : n_voxels * n_tiles, tile_sums);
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
  auto knots_t = TPack<KnotsT, 2, D>::empty({n_probes, n_types});
  auto knots = knots_t.view;
  auto prepare = [=] TMOL_DEVICE_FUNC(int item) {
    (void)heavy_water;
    (void)water_water;
    (void)lk_weights;
    using namespace tmol::score::ljlk::potentials;
    Int const p = item / n_types;
    Int const t = item % n_types;
    Int const pt = probe_types[p];
    if (pt < 0 || pt >= n_types) {
      knots[p][t] = KnotsT{};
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
    knots[p][t] = pk;
  };
  DeviceOps<D>::template forall_independent<launch_t>(mgr, n_pairs, prepare);
  return knots_t;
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
        mgr,
        common::checked_dispatch_size(n_indices, "grid cell atoms"),
        reorder_atoms);
  }

  auto run_tiles = [&](auto lk_ball_tag) {
    constexpr bool BuildLKBall = decltype(lk_ball_tag)::value;
    auto knots_t = prepare_knots<BuildLKBall, DeviceOps, D, Real, Int>(
        mgr, probe_types, type_params, lj_global, lk_weights);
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
