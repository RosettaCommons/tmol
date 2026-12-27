#pragma once

// Shared CPU, CUDA and Metal sphere and neighbor kernels.

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/sphere_overlap_ctx.hh>
#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/reduce_ops.hh>

namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {

// One workgroup per rotamer. Pose scoring has one rotamer per block.
// The context maps the result to [pose, block, :] or [rotamer, :].
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename launch_t,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC void compute_sphere_body(
    TMOL_THREAD Ctx const& ctx, int cta, WorkgroupLane<D> lane = {}) {
  CTA_LAUNCH_T_PARAMS;

  int const block_type = ctx.block_type_ind_for_rot[cta];
  int const coord_offset = ctx.rot_coord_offset[cta];

  if (block_type < 0) return;
  int const n_atoms = ctx.block_type_n_atoms[block_type];

  tmol::portable::Vec<Real, 3> local_coords{0, 0, 0};
  bool const store_aabb = ctx.has_aabb();
  Real const finite_max = tmol::portable::math::finite_max<Real>();
  tmol::portable::Vec<Real, 3> local_bmin{finite_max, finite_max, finite_max};
  tmol::portable::Vec<Real, 3> local_bmax{
      -finite_max, -finite_max, -finite_max};
  TMOL_THREAD_PTR(tmol::portable::Vec<Real, 3>) local_bmin_p = &local_bmin;
  TMOL_THREAD_PTR(tmol::portable::Vec<Real, 3>) local_bmax_p = &local_bmax;
  // CUDA forbids by-reference capture in an extended __device__ lambda, so
  // the thread-local accumulators are reached through pointers captured by
  // value. Each thread has its own copy of the enclosing frame.
  TMOL_THREAD_PTR(tmol::portable::Vec<Real, 3>) local_coords_p = &local_coords;
  auto per_thread_com = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
    for (int i = tid; i < n_atoms; i += nt) {
      auto ci = ctx.rot_coords[coord_offset + i];
      for (int j = 0; j < 3; ++j) {
        (*local_coords_p)[j] += ci[j];
        if (store_aabb) {
          if (ci[j] < (*local_bmin_p)[j]) (*local_bmin_p)[j] = ci[j];
          if (ci[j] > (*local_bmax_p)[j]) (*local_bmax_p)[j] = ci[j];
        }
      }
    }
    for (int j = 0; j < 3; ++j) {
      (*local_coords_p)[j] /= n_atoms;
    }
  });
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(per_thread_com, lane);

  DeviceDispatch<D>::synchronize_workgroup(lane);
  tmol::portable::Vec<Real, 3> com =
      DeviceDispatch<D>::template shuffle_reduce_and_broadcast_in_workgroup<nt>(
          local_coords, tmol::portable::plus_t<Real>(), lane);

  Real d2max(0);
  TMOL_THREAD_PTR(Real) d2max_p = &d2max;
  auto per_thread_dist_to_com = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
    for (int i = tid; i < n_atoms; i += nt) {
      auto ci = ctx.rot_coords[coord_offset + i];
      Real d2 =
          ((ci[0] - com[0]) * (ci[0] - com[0])
           + (ci[1] - com[1]) * (ci[1] - com[1])
           + (ci[2] - com[2]) * (ci[2] - com[2]));
      if (d2 > *d2max_p) {
        *d2max_p = d2;
      }
    }
  });
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(
      per_thread_dist_to_com, lane);

  // Only the output lane needs the radius and AABB. CPU workgroups have one
  // lane.
  if constexpr (D != tmol::Device::CPU) {
    d2max = DeviceDispatch<D>::template shuffle_reduce_in_workgroup<nt>(
        d2max, tmol::portable::maximum_t<Real>(), lane);
    if (store_aabb) {
      for (int j = 0; j < 3; ++j) {
        local_bmin[j] =
            DeviceDispatch<D>::template shuffle_reduce_in_workgroup<nt>(
                local_bmin[j], tmol::portable::minimum_t<Real>(), lane);
        local_bmax[j] =
            DeviceDispatch<D>::template shuffle_reduce_in_workgroup<nt>(
                local_bmax[j], tmol::portable::maximum_t<Real>(), lane);
      }
    }
  }
  auto write_sphere = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
    if (tid != 0) return;
    auto out = ctx.sphere(cta);
    for (int j = 0; j < 3; ++j) out[j] = com[j];
    out[3] = tmol::portable::math::sqrt(d2max);
    if (store_aabb) {
      bool const valid = n_atoms > 0 && tmol::portable::math::isfinite(com[0])
                         && tmol::portable::math::isfinite(com[1])
                         && tmol::portable::math::isfinite(com[2]);
      Real const nan_v = tmol::portable::math::quiet_nan<Real>();
      for (int j = 0; j < 3; ++j) {
        out[4 + j] = valid ? local_bmin[j] : nan_v;
        out[7 + j] = valid ? local_bmax[j] : nan_v;
      }
    }
  });
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(write_sphere, lane);
}

// Whether candidate (pose, upper-triangle block pair) belongs in the compact
// block-neighbor list: both blocks present, not both frozen, and bounding
// spheres within reach. Same test as detect_compact_block_neighbors.
template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC bool block_pair_is_neighbor(
    TMOL_THREAD Ctx const& ctx, int candidate) {
  int const pose_ind = candidate / ctx.n_pairs;
  auto pair = common::upper_triangle_inds_from_linear_index(
      candidate % ctx.n_pairs, ctx.max_n_blocks + 1);
  int const block_ind1 = common::get<0>(pair);
  int const block_ind2 = common::get<1>(pair) - 1;

  if (ctx.pose_stack_block_type[pose_ind][block_ind1] < 0) return false;
  if (ctx.pose_stack_block_type[pose_ind][block_ind2] < 0) return false;
  if (ctx.movable_blocks.size(0) != 0
      && ctx.movable_blocks[pose_ind][block_ind1] == 0
      && ctx.movable_blocks[pose_ind][block_ind2] == 0) {
    return false;
  }

  Real sphere1[4];
  Real sphere2[4];
  for (int i = 0; i < 4; ++i) {
    sphere1[i] = ctx.block_spheres[pose_ind][block_ind1][i];
    sphere2[i] = ctx.block_spheres[pose_ind][block_ind2][i];
  }
  Real const d2 =
      ((sphere1[0] - sphere2[0]) * (sphere1[0] - sphere2[0])
       + (sphere1[1] - sphere2[1]) * (sphere1[1] - sphere2[1])
       + (sphere1[2] - sphere2[2]) * (sphere1[2] - sphere2[2]));
  Real const threshold = sphere1[3] + sphere2[3] + ctx.reach;
  return d2 < threshold * threshold;
}

// Largest value the dispatch index type can hold, without <limits>, which
// Metal has no standard library for.
template <typename Int>
TMOL_HOST_DEVICE_FUNC Int sphere_overlap_int_max() {
  return Int(~(Int(1) << (sizeof(Int) * 8 - 1)));
}

// A block's bounding sphere from the spheres of the rotamers that can occupy
// it. One thread per (pose, block) avoids races between rotamers.
template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC void compute_block_spheres_from_rot_body(
    TMOL_THREAD Ctx const& ctx, int index) {
  int const pose = index / ctx.max_n_blocks;
  int const block = index % ctx.max_n_blocks;
  int const n_rots = ctx.n_rots_for_block[pose][block];
  if (n_rots <= 0) return;
  int const rot_start = ctx.rot_offset_for_block[pose][block];
  if (rot_start < 0) return;

  Real cx = 0, cy = 0, cz = 0;
  for (int r = 0; r < n_rots; ++r) {
    cx += ctx.rot_spheres[rot_start + r][0];
    cy += ctx.rot_spheres[rot_start + r][1];
    cz += ctx.rot_spheres[rot_start + r][2];
  }
  cx /= n_rots;
  cy /= n_rots;
  cz /= n_rots;

  Real rmax = 0;
  for (int r = 0; r < n_rots; ++r) {
    Real dx = ctx.rot_spheres[rot_start + r][0] - cx;
    Real dy = ctx.rot_spheres[rot_start + r][1] - cy;
    Real dz = ctx.rot_spheres[rot_start + r][2] - cz;
    Real d = tmol::portable::math::sqrt(dx * dx + dy * dy + dz * dz)
             + ctx.rot_spheres[rot_start + r][3];
    if (d > rmax) rmax = d;
  }

  ctx.block_spheres[pose][block][0] = cx;
  ctx.block_spheres[pose][block][1] = cy;
  ctx.block_spheres[pose][block][2] = cz;
  ctx.block_spheres[pose][block][3] = rmax;
  if (ctx.rot_spheres.size(1) >= 10 && ctx.block_spheres.size(2) >= 10) {
    Real const finite_max = tmol::portable::math::finite_max<Real>();
    Real bmin0 = finite_max, bmin1 = finite_max, bmin2 = finite_max;
    Real bmax0 = -finite_max, bmax1 = -finite_max, bmax2 = -finite_max;
    bool valid = true;
    for (int r = 0; r < n_rots; ++r) {
      Real const lo0 = ctx.rot_spheres[rot_start + r][4];
      Real const lo1 = ctx.rot_spheres[rot_start + r][5];
      Real const lo2 = ctx.rot_spheres[rot_start + r][6];
      Real const hi0 = ctx.rot_spheres[rot_start + r][7];
      Real const hi1 = ctx.rot_spheres[rot_start + r][8];
      Real const hi2 = ctx.rot_spheres[rot_start + r][9];
      if (!(tmol::portable::math::isfinite(lo0)
            && tmol::portable::math::isfinite(lo1)
            && tmol::portable::math::isfinite(lo2)
            && tmol::portable::math::isfinite(hi0)
            && tmol::portable::math::isfinite(hi1)
            && tmol::portable::math::isfinite(hi2))) {
        valid = false;
        break;
      }
      if (lo0 < bmin0) bmin0 = lo0;
      if (lo1 < bmin1) bmin1 = lo1;
      if (lo2 < bmin2) bmin2 = lo2;
      if (hi0 > bmax0) bmax0 = hi0;
      if (hi1 > bmax1) bmax1 = hi1;
      if (hi2 > bmax2) bmax2 = hi2;
    }
    Real const nan_v = tmol::portable::math::quiet_nan<Real>();
    ctx.block_spheres[pose][block][4] = valid ? bmin0 : nan_v;
    ctx.block_spheres[pose][block][5] = valid ? bmin1 : nan_v;
    ctx.block_spheres[pose][block][6] = valid ? bmin2 : nan_v;
    ctx.block_spheres[pose][block][7] = valid ? bmax0 : nan_v;
    ctx.block_spheres[pose][block][8] = valid ? bmax1 : nan_v;
    ctx.block_spheres[pose][block][9] = valid ? bmax2 : nan_v;
  }
}

namespace detail {

// Two-pass count-then-fill rotamer dispatch (rot_pair_body<false> followed by
// rot_pair_body<true>) must evaluate every floating-point predicate identically
// across passes even when loop nesting differs (nr2 > 32 on CUDA). Under CUDA
// --use_fast_math / -fmad=true, explicit round-to-nearest intrinsics prevent
// NVCC from fusing or reordering FMAs differently between passes. On CPU and
// Metal these lower to ordinary inline arithmetic matching CUDA's non-FMA
// evaluation order.
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_add(Real a, Real b) {
#ifdef __CUDA_ARCH__
  if constexpr (sizeof(Real) == sizeof(float)) {
    return __fadd_rn(a, b);
  } else {
    return __dadd_rn(a, b);
  }
#else
  return a + b;
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_sub(Real a, Real b) {
#ifdef __CUDA_ARCH__
  if constexpr (sizeof(Real) == sizeof(float)) {
    return __fsub_rn(a, b);
  } else {
    return __dsub_rn(a, b);
  }
#else
  return a - b;
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_mul(Real a, Real b) {
#ifdef __CUDA_ARCH__
  if constexpr (sizeof(Real) == sizeof(float)) {
    return __fmul_rn(a, b);
  } else {
    return __dmul_rn(a, b);
  }
#else
  Real r = a * b;
#if !defined(__METAL_VERSION__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__x86_64__) || defined(__SSE2__)
  asm("" : "+x"(r));
#elif defined(__aarch64__)
  asm("" : "+w"(r));
#endif
#endif
  return r;
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_div(Real a, Real b) {
#ifdef __CUDA_ARCH__
  if constexpr (sizeof(Real) == sizeof(float)) {
    return __fdiv_rn(a, b);
  } else {
    return __ddiv_rn(a, b);
  }
#else
  return a / b;
#endif
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_sum_sq3(Real a, Real b, Real c) {
  return strict_add(
      strict_add(strict_mul(a, a), strict_mul(b, b)), strict_mul(c, c));
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool spheres_within_reach(
    Real x1,
    Real y1,
    Real z1,
    Real rad1,
    Real x2,
    Real y2,
    Real z2,
    Real rad2,
    Real reach) {
  Real const dx = strict_sub(x1, x2);
  Real const dy = strict_sub(y1, y2);
  Real const dz = strict_sub(z1, z2);
  Real const threshold = strict_add(strict_add(rad1, rad2), reach);
  return strict_sum_sq3(dx, dy, dz) < strict_mul(threshold, threshold);
}

}  // namespace detail

// Conservative Euclidean gap test between two AABBs for positive reach.
// Never prunes pairs whose exact gap is strictly below reach, including at
// FP32/FP64 rounding boundaries, CUDA --use_fast_math flush-to-zero on
// subnormals, subnormal reach*reach, and large-coordinate overflow.
template <typename Real>
TMOL_HOST_DEVICE_FUNC bool aabb_gap_within_reach(
    Real min1x,
    Real min1y,
    Real min1z,
    Real max1x,
    Real max1y,
    Real max1z,
    Real min2x,
    Real min2y,
    Real min2z,
    Real max2x,
    Real max2y,
    Real max2z,
    Real reach) {
  Real const xa = detail::strict_sub(min1x, max2x);
  Real const xb = detail::strict_sub(min2x, max1x);
  Real const gx = xa > Real(0) ? xa : (xb > Real(0) ? xb : Real(0));
  Real const ya = detail::strict_sub(min1y, max2y);
  Real const yb = detail::strict_sub(min2y, max1y);
  Real const gy = ya > Real(0) ? ya : (yb > Real(0) ? yb : Real(0));
  Real const za = detail::strict_sub(min1z, max2z);
  Real const zb = detail::strict_sub(min2z, max1z);
  Real const gz = za > Real(0) ? za : (zb > Real(0) ? zb : Real(0));
  Real const min_normal = tmol::portable::math::min_normal<Real>();
  Real const finite_max = tmol::portable::math::finite_max<Real>();
  Real const slack = Real(1) + Real(8) * tmol::portable::math::epsilon<Real>();
  // Under IEEE-754 or FTZ subtraction, fl(b - a) <= (b - a)*(1 + eps) +
  // min_normal. By the Euclidean triangle inequality, adding 2 * min_normal (>
  // sqrt(3) * min_normal) keeps both per-axis and L2 tests conservative across
  // all finite coordinates.
  Real const axis_tol = detail::strict_add(
      detail::strict_mul(reach, slack),
      detail::strict_mul(Real(2), min_normal));
  if (!(axis_tol < finite_max * Real(0.5))) return true;
  if (gx > axis_tol || gy > axis_tol || gz > axis_tol) return false;
  Real const tol2 = detail::strict_mul(axis_tol, axis_tol);
  if (tol2 >= min_normal && tol2 < finite_max * Real(0.5)) {
    return detail::strict_sum_sq3(gx, gy, gz) <= tol2;
  }
  Real const sx = detail::strict_div(gx, axis_tol);
  Real const sy = detail::strict_div(gy, axis_tol);
  Real const sz = detail::strict_div(gz, axis_tol);
  return detail::strict_sum_sq3(sx, sy, sz) <= slack;
}

// Whether two rotamers' bounding spheres (and AABBs, when present) reach each
// other.
template <typename RotSpheresView, typename Real>
TMOL_HOST_DEVICE_FUNC bool rot_spheres_overlap_view(
    TMOL_THREAD RotSpheresView const& rot_spheres,
    int rot1,
    int rot2,
    Real reach) {
  if (!detail::spheres_within_reach(
          rot_spheres[rot1][0],
          rot_spheres[rot1][1],
          rot_spheres[rot1][2],
          rot_spheres[rot1][3],
          rot_spheres[rot2][0],
          rot_spheres[rot2][1],
          rot_spheres[rot2][2],
          rot_spheres[rot2][3],
          reach)) {
    return false;
  }
  if (rot_spheres.size(1) >= 10 && reach > Real(0)) {
    return aabb_gap_within_reach(
        rot_spheres[rot1][4],
        rot_spheres[rot1][5],
        rot_spheres[rot1][6],
        rot_spheres[rot1][7],
        rot_spheres[rot1][8],
        rot_spheres[rot1][9],
        rot_spheres[rot2][4],
        rot_spheres[rot2][5],
        rot_spheres[rot2][6],
        rot_spheres[rot2][7],
        rot_spheres[rot2][8],
        rot_spheres[rot2][9],
        reach);
  }
  return true;
}

// Shared prologue of the count and fill passes: resolve a linear candidate
// index into the pose and the two blocks of a packed upper-triangle pair, and
// read the per-block rotamer ranges. Returns false when the candidate is dead.
template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC bool rot_pair_candidate_blocks(
    TMOL_THREAD Ctx const& ctx,
    int candidate,
    TMOL_THREAD int& pose,
    TMOL_THREAD int& b1,
    TMOL_THREAD int& b2) {
  int const global_candidate = ctx.candidate_begin + candidate;
  pose = global_candidate / ctx.block_pairs_per_pose;
  auto pair = common::upper_triangle_inds_from_linear_index(
      global_candidate % ctx.block_pairs_per_pose, ctx.max_n_blocks + 1);
  b1 = common::get<0>(pair);
  b2 = common::get<1>(pair) - 1;
  return ctx.pose_stack_block_type[pose][b1] >= 0
         && ctx.pose_stack_block_type[pose][b2] >= 0;
}

// Both passes visit pairs in row-major order. On CUDA a warp owns a block
// pair. Each ballot gives the tile count and the exclusive rank of each hit,
// so the fill pass needs no atomics and emits exactly the scalar ordering.
template <bool Fill, tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC void rot_pair_body(
    TMOL_THREAD Ctx const& ctx, int candidate) {
  if constexpr (Fill) {
    if (ctx.pair_counts[candidate] == 0) return;
  }
  int pose, b1, b2;
  if (!rot_pair_candidate_blocks<D, Real, Int>(ctx, candidate, pose, b1, b2))
    return;
  if constexpr (!Fill) {
    if (!rot_spheres_overlap_view(ctx.block_spheres[pose], b1, b2, ctx.reach))
      return;
  }
  int const nr1 = ctx.n_rots_for_block[pose][b1];
  int const nr2 = ctx.n_rots_for_block[pose][b2];
  int const off1 = ctx.rot_offset_for_block[pose][b1];
  int const off2 = ctx.rot_offset_for_block[pose][b2];
  if (nr1 <= 0 || nr2 <= 0 || off1 < 0 || off2 < 0) return;
  int const g1 = ctx.lockstep_group_for_block[pose][b1];
  int const g2 = ctx.lockstep_group_for_block[pose][b2];

#ifdef __CUDA_ARCH__
  int const lane = int(threadIdx.x & 31u);
  constexpr int width = 32;
#else
  constexpr int lane = 0, width = 1;
#endif
  int64_t count = 0;
  if (b1 == b2 || (g1 >= 0 && g1 == g2)) {
    count = nr1 < nr2 ? nr1 : nr2;
    if constexpr (Fill) {
      for (int64_t i = lane; i < count; i += width) {
        int const out = ctx.pair_offsets[candidate] + i;
        ctx.indices[0][out] = pose;
        ctx.indices[1][out] = off1 + i;
        ctx.indices[2][out] = off2 + i;
      }
    }
  } else {
    bool const use_aabb = ctx.rot_spheres.size(1) >= 10 && ctx.reach > Real(0);
    if constexpr (!Fill) {
      for (int64_t begin = 0; begin < nr2; begin += width) {
        int const j = int(begin) + lane;
        bool const active = j < nr2;
        Real x2 = Real(0), y2 = Real(0), z2 = Real(0), rad2 = Real(0);
        Real min2x = Real(0), min2y = Real(0), min2z = Real(0);
        Real max2x = Real(0), max2y = Real(0), max2z = Real(0);
        if (active) {
          int const r2 = off2 + j;
          x2 = ctx.rot_spheres[r2][0];
          y2 = ctx.rot_spheres[r2][1];
          z2 = ctx.rot_spheres[r2][2];
          rad2 = ctx.rot_spheres[r2][3];
          if (use_aabb) {
            min2x = ctx.rot_spheres[r2][4];
            min2y = ctx.rot_spheres[r2][5];
            min2z = ctx.rot_spheres[r2][6];
            max2x = ctx.rot_spheres[r2][7];
            max2y = ctx.rot_spheres[r2][8];
            max2z = ctx.rot_spheres[r2][9];
          }
        }
        for (int i = 0; i < nr1; ++i) {
          int const r1 = off1 + i;
          Real const x1 = ctx.rot_spheres[r1][0];
          Real const y1 = ctx.rot_spheres[r1][1];
          Real const z1 = ctx.rot_spheres[r1][2];
          Real const rad1 = ctx.rot_spheres[r1][3];
          bool hit = false;
          if (active) {
            hit = detail::spheres_within_reach(
                x1, y1, z1, rad1, x2, y2, z2, rad2, ctx.reach);
          }
#ifdef __CUDA_ARCH__
          if (use_aabb && __any_sync(0xffffffffu, hit)) {
            Real const min1x = ctx.rot_spheres[r1][4];
            Real const min1y = ctx.rot_spheres[r1][5];
            Real const min1z = ctx.rot_spheres[r1][6];
            Real const max1x = ctx.rot_spheres[r1][7];
            Real const max1y = ctx.rot_spheres[r1][8];
            Real const max1z = ctx.rot_spheres[r1][9];
            if (hit) {
              hit = aabb_gap_within_reach(
                  min1x,
                  min1y,
                  min1z,
                  max1x,
                  max1y,
                  max1z,
                  min2x,
                  min2y,
                  min2z,
                  max2x,
                  max2y,
                  max2z,
                  ctx.reach);
            }
          }
          count += __popc(__ballot_sync(0xffffffffu, hit));
#else
          if (hit && use_aabb) {
            hit = aabb_gap_within_reach(
                ctx.rot_spheres[r1][4],
                ctx.rot_spheres[r1][5],
                ctx.rot_spheres[r1][6],
                ctx.rot_spheres[r1][7],
                ctx.rot_spheres[r1][8],
                ctx.rot_spheres[r1][9],
                min2x,
                min2y,
                min2z,
                max2x,
                max2y,
                max2z,
                ctx.reach);
          }
          count += hit;
#endif
        }
      }
    } else if (nr2 <= width) {
      int const j = lane;
      bool const active = j < nr2;
      Real x2 = Real(0), y2 = Real(0), z2 = Real(0), rad2 = Real(0);
      Real min2x = Real(0), min2y = Real(0), min2z = Real(0);
      Real max2x = Real(0), max2y = Real(0), max2z = Real(0);
      if (active) {
        int const r2 = off2 + j;
        x2 = ctx.rot_spheres[r2][0];
        y2 = ctx.rot_spheres[r2][1];
        z2 = ctx.rot_spheres[r2][2];
        rad2 = ctx.rot_spheres[r2][3];
        if (use_aabb) {
          min2x = ctx.rot_spheres[r2][4];
          min2y = ctx.rot_spheres[r2][5];
          min2z = ctx.rot_spheres[r2][6];
          max2x = ctx.rot_spheres[r2][7];
          max2y = ctx.rot_spheres[r2][8];
          max2z = ctx.rot_spheres[r2][9];
        }
      }
      int const base_out = ctx.pair_offsets[candidate];
      for (int i = 0; i < nr1; ++i) {
        int const r1 = off1 + i;
        Real const x1 = ctx.rot_spheres[r1][0];
        Real const y1 = ctx.rot_spheres[r1][1];
        Real const z1 = ctx.rot_spheres[r1][2];
        Real const rad1 = ctx.rot_spheres[r1][3];
        bool hit = false;
        if (active) {
          hit = detail::spheres_within_reach(
              x1, y1, z1, rad1, x2, y2, z2, rad2, ctx.reach);
        }
#ifdef __CUDA_ARCH__
        if (use_aabb && __any_sync(0xffffffffu, hit)) {
          Real const min1x = ctx.rot_spheres[r1][4];
          Real const min1y = ctx.rot_spheres[r1][5];
          Real const min1z = ctx.rot_spheres[r1][6];
          Real const max1x = ctx.rot_spheres[r1][7];
          Real const max1y = ctx.rot_spheres[r1][8];
          Real const max1z = ctx.rot_spheres[r1][9];
          if (hit) {
            hit = aabb_gap_within_reach(
                min1x,
                min1y,
                min1z,
                max1x,
                max1y,
                max1z,
                min2x,
                min2y,
                min2z,
                max2x,
                max2y,
                max2z,
                ctx.reach);
          }
        }
        unsigned const mask = __ballot_sync(0xffffffffu, hit);
        int const rank = __popc(mask & ((1u << lane) - 1));
        int const hits = __popc(mask);
#else
        if (hit && use_aabb) {
          hit = aabb_gap_within_reach(
              ctx.rot_spheres[r1][4],
              ctx.rot_spheres[r1][5],
              ctx.rot_spheres[r1][6],
              ctx.rot_spheres[r1][7],
              ctx.rot_spheres[r1][8],
              ctx.rot_spheres[r1][9],
              min2x,
              min2y,
              min2z,
              max2x,
              max2y,
              max2z,
              ctx.reach);
        }
        int const rank = 0, hits = hit;
#endif
        if (hit) {
          int const out = base_out + int(count) + rank;
          ctx.indices[0][out] = pose;
          ctx.indices[1][out] = r1;
          ctx.indices[2][out] = off2 + j;
        }
        count += hits;
      }
    } else {
      int const base_out = ctx.pair_offsets[candidate];
      for (int i = 0; i < nr1; ++i) {
        int const r1 = off1 + i;
        Real const x1 = ctx.rot_spheres[r1][0];
        Real const y1 = ctx.rot_spheres[r1][1];
        Real const z1 = ctx.rot_spheres[r1][2];
        Real const rad1 = ctx.rot_spheres[r1][3];
        bool loaded_aabb1 = false;
        Real min1x = Real(0), min1y = Real(0), min1z = Real(0);
        Real max1x = Real(0), max1y = Real(0), max1z = Real(0);
        for (int64_t begin = 0; begin < nr2; begin += width) {
          int const j = int(begin) + lane;
          bool hit = false;
          if (j < nr2) {
            int const r2 = off2 + j;
            hit = detail::spheres_within_reach(
                x1,
                y1,
                z1,
                rad1,
                ctx.rot_spheres[r2][0],
                ctx.rot_spheres[r2][1],
                ctx.rot_spheres[r2][2],
                ctx.rot_spheres[r2][3],
                ctx.reach);
          }
#ifdef __CUDA_ARCH__
          if (use_aabb && __any_sync(0xffffffffu, hit)) {
            if (!loaded_aabb1) {
              min1x = ctx.rot_spheres[r1][4];
              min1y = ctx.rot_spheres[r1][5];
              min1z = ctx.rot_spheres[r1][6];
              max1x = ctx.rot_spheres[r1][7];
              max1y = ctx.rot_spheres[r1][8];
              max1z = ctx.rot_spheres[r1][9];
              loaded_aabb1 = true;
            }
            if (hit) {
              int const r2 = off2 + j;
              hit = aabb_gap_within_reach(
                  min1x,
                  min1y,
                  min1z,
                  max1x,
                  max1y,
                  max1z,
                  ctx.rot_spheres[r2][4],
                  ctx.rot_spheres[r2][5],
                  ctx.rot_spheres[r2][6],
                  ctx.rot_spheres[r2][7],
                  ctx.rot_spheres[r2][8],
                  ctx.rot_spheres[r2][9],
                  ctx.reach);
            }
          }
          unsigned const mask = __ballot_sync(0xffffffffu, hit);
          int const rank = __popc(mask & ((1u << lane) - 1));
          int const hits = __popc(mask);
#else
          if (hit && use_aabb) {
            if (!loaded_aabb1) {
              min1x = ctx.rot_spheres[r1][4];
              min1y = ctx.rot_spheres[r1][5];
              min1z = ctx.rot_spheres[r1][6];
              max1x = ctx.rot_spheres[r1][7];
              max1y = ctx.rot_spheres[r1][8];
              max1z = ctx.rot_spheres[r1][9];
              loaded_aabb1 = true;
            }
            int const r2 = off2 + j;
            hit = aabb_gap_within_reach(
                min1x,
                min1y,
                min1z,
                max1x,
                max1y,
                max1z,
                ctx.rot_spheres[r2][4],
                ctx.rot_spheres[r2][5],
                ctx.rot_spheres[r2][6],
                ctx.rot_spheres[r2][7],
                ctx.rot_spheres[r2][8],
                ctx.rot_spheres[r2][9],
                ctx.reach);
          }
          int const rank = 0, hits = hit;
#endif
          if (hit) {
            int const out = base_out + int(count) + rank;
            ctx.indices[0][out] = pose;
            ctx.indices[1][out] = r1;
            ctx.indices[2][out] = off2 + j;
          }
          count += hits;
        }
      }
    }
  }
  if constexpr (!Fill) {
    if (lane != 0) return;
    if (count > int64_t(sphere_overlap_int_max<Int>())) {
      ctx.pair_count_overflow[0] = 1;
      return;
    }
    ctx.pair_counts[candidate] = Int(count);
  }
}

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
