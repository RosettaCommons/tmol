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

#if !TMOL_PORTABLE_METAL
#include <atomic>
#endif

namespace tmol {
namespace score {
namespace common {
namespace sphere_overlap {

namespace math = tmol::portable::math;
using tmol::portable::Vec;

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
  int64_t const coord_offset = ctx.rot_coord_offset[cta];

  if (block_type < 0) return;
  int const n_atoms = ctx.block_type_n_atoms[block_type];

  Vec<Real, 3> local_coords{0, 0, 0};
  bool const store_aabb = ctx.has_aabb();
  Real const finite_max = math::finite_max<Real>();
  Vec<Real, 3> local_bmin{finite_max, finite_max, finite_max};
  Vec<Real, 3> local_bmax{-finite_max, -finite_max, -finite_max};
  // CUDA forbids by-reference capture in an extended __device__ lambda, so
  // the thread-local accumulators are reached through pointers captured by
  // value. Each thread has its own copy of the enclosing frame.
  TMOL_THREAD_PTR(Vec<Real, 3>) local_bmin_p = &local_bmin;
  TMOL_THREAD_PTR(Vec<Real, 3>) local_bmax_p = &local_bmax;
  TMOL_THREAD_PTR(Vec<Real, 3>) local_coords_p = &local_coords;
  auto per_thread_com = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
    for (int64_t i = tid; i < n_atoms; i += nt) {
      auto ci = ctx.rot_coords[coord_offset + i];
      for (int j = 0; j < 3; ++j) {
        (*local_coords_p)[j] += ci[j];
        if (store_aabb) {
          if (ci[j] < (*local_bmin_p)[j]) (*local_bmin_p)[j] = ci[j];
          if (ci[j] > (*local_bmax_p)[j]) (*local_bmax_p)[j] = ci[j];
        }
      }
    }
    for (int j = 0; j < 3; ++j) (*local_coords_p)[j] /= n_atoms;
  });
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(per_thread_com, lane);

  DeviceDispatch<D>::synchronize_workgroup(lane);
  Vec<Real, 3> com =
      DeviceDispatch<D>::template shuffle_reduce_and_broadcast_in_workgroup<nt>(
          local_coords, tmol::portable::plus_t<Real>(), lane);

  Real d2max(0);
  TMOL_THREAD_PTR(Real) d2max_p = &d2max;
  auto per_thread_dist_to_com = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
    for (int64_t i = tid; i < n_atoms; i += nt) {
      auto ci = ctx.rot_coords[coord_offset + i];
      Real d2 =
          ((ci[0] - com[0]) * (ci[0] - com[0])
           + (ci[1] - com[1]) * (ci[1] - com[1])
           + (ci[2] - com[2]) * (ci[2] - com[2]));
      if (d2 > *d2max_p) *d2max_p = d2;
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
    out[3] = math::sqrt(d2max);
    if (store_aabb) {
      bool const valid = n_atoms > 0 && math::isfinite(com[0])
                         && math::isfinite(com[1]) && math::isfinite(com[2]);
      Real const nan_v = math::quiet_nan<Real>();
      for (int j = 0; j < 3; ++j) {
        out[4 + j] = valid ? local_bmin[j] : nan_v;
        out[7 + j] = valid ? local_bmax[j] : nan_v;
      }
    }
  });
  DeviceDispatch<D>::template for_each_in_workgroup<nt>(write_sphere, lane);
}

template <typename Ctx>
TMOL_HOST_DEVICE_FUNC bool decode_upper_triangle_blocks(
    TMOL_THREAD Ctx const& ctx,
    int64_t global_candidate,
    int64_t n_pairs,
    TMOL_THREAD int& pose,
    TMOL_THREAD int& b1,
    TMOL_THREAD int& b2) {
  pose = int(global_candidate / n_pairs);
  auto const pair = common::upper_triangle_inds_from_linear_index(
      global_candidate % n_pairs, int64_t(ctx.max_n_blocks) + 1);
  b1 = common::get<0>(pair);
  b2 = common::get<1>(pair) - 1;
  return ctx.pose_stack_block_type[pose][b1] >= 0
         && ctx.pose_stack_block_type[pose][b2] >= 0;
}

template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC bool rot_pair_candidate_blocks(
    TMOL_THREAD Ctx const& ctx,
    int candidate,
    TMOL_THREAD int& pose,
    TMOL_THREAD int& b1,
    TMOL_THREAD int& b2) {
  return decode_upper_triangle_blocks(
      ctx,
      ctx.candidate_begin + candidate,
      ctx.block_pairs_per_pose,
      pose,
      b1,
      b2);
}

// Whether candidate (pose, upper-triangle block pair) belongs in the compact
// block-neighbor list: both blocks present, not both frozen, and bounding
// spheres within reach. Same test as detect_compact_block_neighbors.
template <tmol::Device D, typename Real, typename Int, typename Ctx>
TMOL_HOST_DEVICE_FUNC bool block_pair_is_neighbor(
    TMOL_THREAD Ctx const& ctx, int candidate) {
  int pose_ind, block_ind1, block_ind2;
  if (!decode_upper_triangle_blocks(
          ctx, candidate, ctx.n_pairs, pose_ind, block_ind1, block_ind2)) {
    return false;
  }
  if (ctx.movable_blocks.size(0) != 0
      && ctx.movable_blocks[pose_ind][block_ind1] == 0
      && ctx.movable_blocks[pose_ind][block_ind2] == 0) {
    return false;
  }

  Real sphere1[4], sphere2[4];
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
    Real const dx = ctx.rot_spheres[rot_start + r][0] - cx;
    Real const dy = ctx.rot_spheres[rot_start + r][1] - cy;
    Real const dz = ctx.rot_spheres[rot_start + r][2] - cz;
    Real const d = math::sqrt(dx * dx + dy * dy + dz * dz)
                   + ctx.rot_spheres[rot_start + r][3];
    if (d > rmax) rmax = d;
  }

  ctx.block_spheres[pose][block][0] = cx;
  ctx.block_spheres[pose][block][1] = cy;
  ctx.block_spheres[pose][block][2] = cz;
  ctx.block_spheres[pose][block][3] = rmax;
  if (ctx.rot_spheres.size(1) >= 10 && ctx.block_spheres.size(2) >= 10) {
    Real const finite_max = math::finite_max<Real>();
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
      if (!(math::isfinite(lo0) && math::isfinite(lo1) && math::isfinite(lo2)
            && math::isfinite(hi0) && math::isfinite(hi1)
            && math::isfinite(hi2))) {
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
    Real const nan_v = math::quiet_nan<Real>();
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
#ifdef __CUDA_ARCH__
#define TMOL_STRICT_BINOP(NAME, FOP, DOP, OP)                      \
  template <typename Real>                                         \
  TMOL_HOST_DEVICE_FUNC Real strict_##NAME(Real a, Real b) {       \
    if constexpr (sizeof(Real) == sizeof(float)) return FOP(a, b); \
    return DOP(a, b);                                              \
  }
#else
#define TMOL_STRICT_BINOP(NAME, FOP, DOP, OP)                \
  template <typename Real>                                   \
  TMOL_HOST_DEVICE_FUNC Real strict_##NAME(Real a, Real b) { \
    return a OP b;                                           \
  }
#endif
TMOL_STRICT_BINOP(add, __fadd_rn, __dadd_rn, +)
TMOL_STRICT_BINOP(sub, __fsub_rn, __dsub_rn, -)
TMOL_STRICT_BINOP(div, __fdiv_rn, __ddiv_rn, /)
#undef TMOL_STRICT_BINOP

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real strict_mul(Real a, Real b) {
#ifdef __CUDA_ARCH__
  if constexpr (sizeof(Real) == sizeof(float)) return __fmul_rn(a, b);
  return __dmul_rn(a, b);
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
TMOL_HOST_DEVICE_FUNC Real strict_sum_sq3(Real a, Real b, Real c) {
  return strict_add(
      strict_add(strict_mul(a, a), strict_mul(b, b)), strict_mul(c, c));
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real
strict_axis_gap(Real min1, Real max1, Real min2, Real max2) {
  Real const a = strict_sub(min1, max2), b = strict_sub(min2, max1);
  return a > Real(0) ? a : (b > Real(0) ? b : Real(0));
}

template <typename Real>
struct Sphere4 {
  Real x, y, z, r;

  template <typename View>
  TMOL_HOST_DEVICE_FUNC static Sphere4 load(
      TMOL_THREAD View const& v, int idx) {
    return {Real(v[idx][0]), Real(v[idx][1]), Real(v[idx][2]), Real(v[idx][3])};
  }

  TMOL_HOST_DEVICE_FUNC bool within(Sphere4 o, Real reach) const {
    Real const thr = strict_add(strict_add(r, o.r), reach);
    return strict_sum_sq3(
               strict_sub(x, o.x), strict_sub(y, o.y), strict_sub(z, o.z))
           < strict_mul(thr, thr);
  }
};

template <typename Flag>
TMOL_HOST_DEVICE_FUNC void mark_pair_count_overflow(TMOL_DEVICE_REF(Flag)
                                                        flag) {
#if TMOL_PORTABLE_METAL
  metal::atomic_store_explicit(
      reinterpret_cast<device metal::atomic_uint*>(&flag),
      1u,
      metal::memory_order_relaxed);
#elif defined(__CUDA_ARCH__)
  if constexpr (sizeof(Flag) == sizeof(unsigned long long)) {
    atomicExch(reinterpret_cast<unsigned long long*>(&flag), 1ULL);
  } else {
    atomicExch(reinterpret_cast<unsigned int*>(&flag), 1u);
  }
#elif defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<Flag>(flag).store(Flag(1), std::memory_order_relaxed);
#elif defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(&flag, Flag(1), __ATOMIC_RELAXED);
#else
  flag = Flag(1);
#endif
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
  Real const gx = detail::strict_axis_gap(min1x, max1x, min2x, max2x);
  Real const gy = detail::strict_axis_gap(min1y, max1y, min2y, max2y);
  Real const gz = detail::strict_axis_gap(min1z, max1z, min2z, max2z);
  Real const min_normal = math::min_normal<Real>();
  Real const finite_max = math::finite_max<Real>();
  Real const slack = Real(1) + Real(8) * math::epsilon<Real>();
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
  return detail::strict_sum_sq3(
             detail::strict_div(gx, axis_tol),
             detail::strict_div(gy, axis_tol),
             detail::strict_div(gz, axis_tol))
         <= slack;
}

template <typename Real>
struct RotamerBounds {
  Real minx, miny, minz, maxx, maxy, maxz;

  template <typename View>
  TMOL_HOST_DEVICE_FUNC void load_view(TMOL_THREAD View const& v, int r) {
    minx = Real(v[r][4]);
    miny = Real(v[r][5]);
    minz = Real(v[r][6]);
    maxx = Real(v[r][7]);
    maxy = Real(v[r][8]);
    maxz = Real(v[r][9]);
  }

  template <typename Ctx>
  TMOL_HOST_DEVICE_FUNC void load(TMOL_THREAD Ctx const& ctx, int r) {
    load_view(ctx.rot_spheres, r);
  }

  TMOL_HOST_DEVICE_FUNC bool within(
      TMOL_THREAD RotamerBounds const& o, Real reach) const {
    return aabb_gap_within_reach(
        minx,
        miny,
        minz,
        maxx,
        maxy,
        maxz,
        o.minx,
        o.miny,
        o.minz,
        o.maxx,
        o.maxy,
        o.maxz,
        reach);
  }
};

// Whether two rotamers' bounding spheres (and AABBs, when present) reach each
// other.
template <typename RotSpheresView, typename Real>
TMOL_HOST_DEVICE_FUNC bool rot_spheres_overlap_view(
    TMOL_THREAD RotSpheresView const& rot_spheres,
    int rot1,
    int rot2,
    Real reach) {
  auto const s1 = detail::Sphere4<Real>::load(rot_spheres, rot1);
  auto const s2 = detail::Sphere4<Real>::load(rot_spheres, rot2);
  if (!s1.within(s2, reach)) return false;
  if (rot_spheres.size(1) >= 10 && reach > Real(0)) {
    RotamerBounds<Real> b1, b2;
    b1.load_view(rot_spheres, rot1);
    b2.load_view(rot_spheres, rot2);
    return b1.within(b2, reach);
  }
  return true;
}

TMOL_HOST_DEVICE_FUNC bool any_sphere_hit(bool hit) {
#ifdef __CUDA_ARCH__
  return __any_sync(0xffffffffu, hit);
#else
  return hit;
#endif
}

template <bool Fill, typename Ctx>
TMOL_HOST_DEVICE_FUNC void emit_rot_hits(
    TMOL_THREAD Ctx const& ctx,
    int pose,
    int r1,
    int off2,
    int j,
    int base_out,
    int lane,
    bool hit,
    TMOL_THREAD int64_t& count) {
#ifdef __CUDA_ARCH__
  unsigned const mask = __ballot_sync(0xffffffffu, hit);
  int const hits = __popc(mask);
#else
  (void)lane;
  int const hits = hit;
#endif
  if constexpr (Fill) {
    if (hit) {
#ifdef __CUDA_ARCH__
      int const rank = __popc(mask & ((1u << lane) - 1));
#else
      int const rank = 0;
#endif
      int const out = base_out + int(count) + rank;
      ctx.indices[0][out] = pose;
      ctx.indices[1][out] = r1;
      ctx.indices[2][out] = off2 + j;
    }
  } else {
    (void)ctx;
    (void)pose;
    (void)r1;
    (void)off2;
    (void)j;
    (void)base_out;
  }
  count += hits;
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
    using S4 = detail::Sphere4<Real>;
    bool const use_aabb = ctx.rot_spheres.size(1) >= 10 && ctx.reach > Real(0);
    if (!Fill || nr2 <= width) {
      int const base_out = Fill ? ctx.pair_offsets[candidate] : 0;
      for (int64_t begin = 0; begin < nr2; begin += width) {
        int const j = int(begin) + lane;
        bool const active = j < nr2;
        S4 s2{Real(0), Real(0), Real(0), Real(0)};
        RotamerBounds<Real> right{};
        if (active) {
          int const r2 = off2 + j;
          s2 = S4::load(ctx.rot_spheres, r2);
          if (use_aabb) right.load(ctx, r2);
        }
        for (int i = 0; i < nr1; ++i) {
          int const r1 = off1 + i;
          S4 const s1 = S4::load(ctx.rot_spheres, r1);
          bool hit = active && s1.within(s2, ctx.reach);
          if (use_aabb && any_sphere_hit(hit)) {
            RotamerBounds<Real> left;
            left.load(ctx, r1);
            if (hit) hit = left.within(right, ctx.reach);
          }
          emit_rot_hits<Fill>(
              ctx, pose, r1, off2, j, base_out, lane, hit, count);
        }
      }
    } else if constexpr (Fill) {
      int const base_out = ctx.pair_offsets[candidate];
      for (int i = 0; i < nr1; ++i) {
        int const r1 = off1 + i;
        S4 const s1 = S4::load(ctx.rot_spheres, r1);
        bool loaded_aabb1 = false;
        RotamerBounds<Real> left;
        for (int64_t begin = 0; begin < nr2; begin += width) {
          int const j = int(begin) + lane;
          bool hit =
              j < nr2
              && s1.within(S4::load(ctx.rot_spheres, off2 + j), ctx.reach);
          if (use_aabb && any_sphere_hit(hit)) {
            if (!loaded_aabb1) {
              left.load(ctx, r1);
              loaded_aabb1 = true;
            }
            if (hit) {
              RotamerBounds<Real> right;
              right.load(ctx, off2 + j);
              hit = left.within(right, ctx.reach);
            }
          }
          emit_rot_hits<true>(
              ctx, pose, r1, off2, j, base_out, lane, hit, count);
        }
      }
    }
  }
  if constexpr (!Fill) {
    if (lane != 0) return;
    if (count > int64_t(sphere_overlap_int_max<Int>())) {
      detail::mark_pair_count_overflow(ctx.pair_count_overflow[0]);
      return;
    }
    ctx.pair_counts[candidate] = Int(count);
  }
}

}  // namespace sphere_overlap
}  // namespace common
}  // namespace score
}  // namespace tmol
