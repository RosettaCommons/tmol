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

namespace tmol::score::gridscore::potentials {

namespace grid_build_detail {

using tmol::score::elec::potentials::ElecGlobalParams;
using tmol::score::ljlk::potentials::LJGlobalParams;
using tmol::score::ljlk::potentials::LJLKTypeParams;

// 2^63 is exact in IEEE-754 double; any value >= 2^63 exceeds INT64_MAX >= dim.
constexpr double kTwoTo63 = 9223372036854775808.0;

template <typename T>
struct V3 {
  T x, y, z;

  TMOL_HOST_DEVICE_FUNC V3 operator-(V3 o) const {
    return {x - o.x, y - o.y, z - o.z};
  }
  TMOL_HOST_DEVICE_FUNC T dot() const { return x * x + y * y + z * z; }
  TMOL_HOST_DEVICE_FUNC bool isfinite() const {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
  }
  template <typename U>
  TMOL_HOST_DEVICE_FUNC V3<U> cast() const {
    return {static_cast<U>(x), static_cast<U>(y), static_cast<U>(z)};
  }
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC double cell_coord_floor(
    Real coord, Real origin, Real width) {
  return std::floor(
      (static_cast<double>(coord) - static_cast<double>(origin))
      / static_cast<double>(width));
}

TMOL_HOST_DEVICE_FUNC int64_t clamp_cell_lo(double f, int64_t dim) {
  if (std::isnan(f) || f <= 1.0) return 0;
  if (f >= kTwoTo63) return dim;
  int64_t const lo = static_cast<int64_t>(f) - 1;
  return lo < 0 ? 0 : (lo > dim ? dim : lo);
}

TMOL_HOST_DEVICE_FUNC int64_t clamp_cell_hi(double f, int64_t dim) {
  if (std::isnan(f)) return dim - 1;
  if (f < -1.0) return -1;
  if (f >= kTwoTo63) return dim - 1;
  int64_t const iv = static_cast<int64_t>(f);
  if (iv >= dim - 1) return dim - 1;
  int64_t const hi = iv + 1;
  return hi < -1 ? -1 : hi;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real clamp_box(Real d, Real hi) {
  return d < Real(0) ? Real(0) : (d > hi ? hi : d);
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
TMOL_HOST_DEVICE_FUNC Real lk_d2_low(Real lj_radius) {
  constexpr Real ramp_width = 3.709;
  Real const r = Real(1.4) + lj_radius;
  return std::max(Real(0), r * r - ramp_width);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_gaussian(Real dist, Real radius, Real inv_l2) {
  Real const delta = dist - radius;
  return tmol::portable::math::fast_exp(-delta * delta * inv_l2);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real
rec_desolv_term(Real dist, Real inv_dist, LJLKTypeParams<Real> const& rec) {
  return rec.lk_coeff * (inv_dist * inv_dist)
         * lk_gaussian(dist, rec.lj_radius, rec.lk_inv_lambda2);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void dist_and_inv_dist(
    Real dist2, Real& dist, Real& inv_dist) {
#ifdef __CUDA_ARCH__
  if (dist2 > std::numeric_limits<Real>::min()) {
    inv_dist = rsqrt(dist2);
    dist = dist2 * inv_dist;
    return;
  }
#endif
  if (dist2 > Real(0)) {
    dist = std::sqrt(dist2);
    inv_dist = Real(1) / dist;
  } else {
    dist = inv_dist = Real(0);
  }
}

// Both the hard and bridge fractions use the nearest receptor water.
// Only water slots marked finite in `mask` are visited.
template <tmol::Device D, typename Real>
TMOL_HOST_DEVICE_FUNC Real nearest_water_d2_masked(
    TView<Real, 3, D> const& waters, int64_t slot, uint8_t mask, V3<Real> v) {
  Real best = std::numeric_limits<Real>::infinity();
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int w = 0; w < 4; ++w) {
    if ((mask & (uint8_t(1) << w)) == 0) continue;
    V3<Real> const p{
        waters[slot][w][0], waters[slot][w][1], waters[slot][w][2]};
    Real const d2 = (v - p).dot();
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
  using namespace tmol::score::ljlk::potentials;
  Real const sigma = lj_sigma<Real>(desolvated, occluding, global);
  bool const carbon =
      ((ljlk_flag_bits(desolvated.flags) & ljlk_flag_bits(occluding.flags))
       & LJLK_FLAG_IS_CARBON_LK)
      != 0u;
  return lk_isotropic_pair<Real>::V(
      distance,
      Real(5),
      sigma,
      desolvated.lj_radius,
      occluding.lk_volume,
      desolvated.lk_coeff,
      desolvated.lk_inv_lambda2,
      global.max_dis,
      carbon);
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
    return s <= Real(0) ? Real(0) : (s * s) * (p0 + (Real(1) - s) * k1);
  }
  TMOL_HOST_DEVICE_FUNC Real eval_pre(Real s2, Real one_minus_s) const {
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
  Real lj_radius, lk_coeff, lk_inv_lambda2, lk_volume, d2_low, is_polar;
};
template <typename Real>
auto tensor_lane(ProbeInfo<Real>) -> Real;

// Exact LJ + isotropic LK spline parameters per (receptor type, probe).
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

template <typename Real>
struct FullKnots : IsoKnots<Real> {
  CubicPoly<Real> rev_far;
  ClosePoly<Real> rev_close;
  Real water_term, bridge_term;
};
template <typename Real>
auto tensor_lane(FullKnots<Real>) -> Real;

template <typename Real>
struct FarIsoKnots {
  CubicPoly<Real> lj_far, fwd_far;
};
template <typename Real>
auto tensor_lane(FarIsoKnots<Real>) -> Real;

template <typename Real>
struct FarFullKnots : FarIsoKnots<Real> {
  CubicPoly<Real> rev_far;
  Real water_term, bridge_term;
};
template <typename Real>
auto tensor_lane(FarFullKnots<Real>) -> Real;

template <bool BuildLKBall, typename Real>
using Knots = std::conditional_t<BuildLKBall, FullKnots<Real>, IsoKnots<Real>>;
template <bool BuildLKBall, typename Real>
using FarKnots =
    std::conditional_t<BuildLKBall, FarFullKnots<Real>, FarIsoKnots<Real>>;

template <typename Real>
struct IsoSums {
  Real atr, rep, sol;
};
template <typename Real>
struct FullSums : IsoSums<Real> {
  Real ball, water, bridge;
};

template <tmol::Device D, typename Real, typename Int>
struct SortedAtoms {
  TView<Real, 2, D> coords;
  TView<Int, 1, D> types;
  TView<Real, 1, D> charges;
  TView<Real, 3, D> waters;
  TView<uint8_t, 1, D> water_mask;
};

template <tmol::Device D, typename Real, typename Int>
struct CellGrid {
  TView<Int, 1, D> offsets;
  TView<Real, 1, D> origin;
  TView<Int, 1, D> dims;

  TMOL_HOST_DEVICE_FUNC bool bounds(
      bool has_cell_width,
      int64_t n_indices,
      int64_t& dx,
      int64_t& dy,
      int64_t& dz) const {
    if (!has_cell_width || n_indices <= 0) return false;
    dx = dims[0];
    dy = dims[1];
    dz = dims[2];
    int64_t const n = offsets.size(0) - 1;
    return dx > 0 && dy > 0 && dz > 0 && n >= 1 && dx <= n && dy <= n / dx
           && dz <= n / (dx * dy);
  }
};

template <typename Real>
struct GridParams {
  LJGlobalParams<Real> lj;
  ElecGlobalParams<Real> elec;
  GridBuildLKWeights<Real> lk_weights;
};

template <tmol::Device D, typename Real>
struct GridOutputs {
  TView<Real, 2, D> atr, rep, sol, lk_ball, lk_water, lk_bridge;
  TView<Real, 1, D> elec;
};

template <typename Real>
struct Cutoffs {
  Real lj, elec;
  Real lj2 = lj >= Real(0) ? lj * lj : Real(-1);
  Real elec2 = elec >= Real(0) ? elec * elec : Real(-1);
};

template <typename Real>
struct PairDistance {
  Real dist, inv_dist;
  bool score_lj;
};

template <tmol::Device D, typename Real, typename Elec>
TMOL_HOST_DEVICE_FUNC PairDistance<Real> score_distance(
    V3<Real> d,
    Real dist2,
    Cutoffs<Real> const& c,
    Elec const& global,
    bool first,
    Real q,
    Real& sum) {
  Real dist = Real(0), inv_dist = Real(0);
  bool score_elec, score_lj;
  if (std::isfinite(dist2)) {
    score_elec = first && dist2 <= c.elec2;
    score_lj = dist2 <= c.lj2;
    if (!score_elec && !score_lj) return {};
    dist_and_inv_dist<Real>(dist2, dist, inv_dist);
  } else {
    Real const ax = std::abs(d.x), ay = std::abs(d.y), az = std::abs(d.z);
    Real const m = D == tmol::Device::CPU ? std::max(ax, std::max(ay, az))
                   : ax > ay              ? (ax > az ? ax : az)
                                          : (ay > az ? ay : az);
    if (!(m > Real(0)) || !std::isfinite(m)) return {};
    V3<Real> const s{d.x / m, d.y / m, d.z / m};
    dist = m * std::sqrt(s.dot());
    inv_dist = dist > Real(0) ? Real(1) / dist : Real(0);
    score_elec = first && dist <= c.elec;
    score_lj = dist <= c.lj;
  }
  if (score_elec && q != Real(0)) {
    Real const ed = dist > c.elec || (std::isfinite(dist2) && dist2 == c.elec2)
                        ? c.elec
                        : dist;
    sum += tmol::score::elec::potentials::elec<Real>(
        ed, Real(1), q, Real(5), global);
  }
  if (dist > c.lj || (std::isfinite(dist2) && dist2 == c.lj2)) dist = c.lj;
  return {dist, inv_dist, score_lj};
}

template <typename Real>
struct FarSpline {
  Real s2, one_minus_s;

  TMOL_HOST_DEVICE_FUNC Real eval(CubicPoly<Real> const& poly) const {
    return poly.eval_pre(s2, one_minus_s);
  }
};

template <typename Real>
struct WaterContact {
  Real d2, water, bridge;

  TMOL_HOST_DEVICE_FUNC bool has_water() const { return std::isfinite(d2); }

  TMOL_HOST_DEVICE_FUNC void set_fractions(
      bool polar, bool rec_has_lk, bool bridge_active, Real dist2, Real low) {
    constexpr Real width = 3.709, overlap = 2.6;
    if (!polar) return;
    if (rec_has_lk)
      water = ramp_fraction<Real>(dist2 - low, width, Real(1) / width);
    if (has_water() && bridge_active)
      bridge = ramp_fraction<Real>(d2 - Real(0.5), overlap, Real(1) / overlap);
  }
};

template <typename Real>
struct PairEval {
  Real dist, inv_dist;
  FarSpline<Real> spline;
  bool far;
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real grid_rep(Real rep) {
  return rep == Real(0) ? Real(1)
                        : Real(1) / std::sqrt(std::sqrt(rep + Real(1)));
}

template <typename Real, typename K>
TMOL_HOST_DEVICE_FUNC void accumulate_lj(
    K const& k,
    PairEval<Real> ev,
    Real max_dis,
    Real lk_far,
    Real& atr,
    Real& rep) {
  Real v_atr;
  if (ev.dist > k.cpoly_dmin) {
    v_atr = k.cpoly_dmin == lk_far
                ? ev.spline.eval(k.lj_far)
                : k.lj_far.eval_from_end((max_dis - ev.dist) * k.lj_inv_far);
  } else if (ev.dist > k.d_lin && ev.dist > Real(0)) {
    Real const sd = k.sigma * ev.inv_dist;
    Real const sd2 = sd * sd;
    Real const sd6 = sd2 * sd2 * sd2;
    v_atr = k.epsilon * (sd6 * sd6 - Real(2) * sd6);
  } else {
    v_atr = k.lj_lin_v + k.lj_lin_dv * (ev.dist - k.d_lin);
  }
  if (ev.dist < k.sigma) {
    rep += v_atr + k.epsilon;
    atr -= k.epsilon;
  } else {
    atr += v_atr;
  }
}

template <typename Real>
struct Solvation {
  Real forward, reverse;
};

template <bool Full, typename Real, typename K>
TMOL_HOST_DEVICE_FUNC Solvation<Real> far_solvation(
    K const& k, FarSpline<Real> const& spline) {
  Solvation<Real> v{};
  v.forward = spline.eval(k.fwd_far);
  if constexpr (Full) v.reverse = spline.eval(k.rev_far);
  return v;
}

template <bool Full, typename Real, typename K, typename Exp, typename Desolv>
TMOL_HOST_DEVICE_FUNC Solvation<Real> solvation(
    K const& k,
    ProbeInfo<Real> const& pi,
    Real volume,
    PairEval<Real> ev,
    Exp const& probe_exp,
    Desolv const& rec_desolv) {
  Solvation<Real> v{};
  if (ev.far) return far_solvation<Full>(k, ev.spline);
  if (ev.dist > k.lk_high) {
    Real const inv_dist2 = ev.inv_dist * ev.inv_dist;
    if (pi.lk_coeff != Real(0) && volume != Real(0)) {
      Real const term = volume * pi.lk_coeff * inv_dist2
                        * probe_exp(pi.lj_radius, pi.lk_inv_lambda2);
      if constexpr (Full)
        v.forward = term;
      else
        v.forward += term;
    }
    if (pi.lk_volume != Real(0)) {
      Real const term = pi.lk_volume * rec_desolv();
      if constexpr (Full)
        v.reverse = term;
      else
        v.forward += term;
    }
  } else if (ev.dist > k.lk_low) {
    Real const t = (ev.dist - k.lk_low) * k.lk_inv_close;
    v.forward = k.fwd_close.eval(t);
    if constexpr (Full) v.reverse = k.rev_close.eval(t);
  } else {
    v.forward = k.fwd_close.c0;
    if constexpr (Full) v.reverse = k.rev_close.c0;
  }
  return v;
}

template <typename Real, typename K>
TMOL_HOST_DEVICE_FUNC void accumulate_ball(
    K const& k,
    GridBuildLKWeights<Real> const& weights,
    Solvation<Real> v,
    bool is_polar,
    WaterContact<Real> const& contact,
    Real d2_low,
    Real& sol,
    Real& ball,
    Real& water,
    Real& bridge) {
  sol += v.forward + v.reverse;
  constexpr Real width = 3.709;
  if (contact.has_water() && v.reverse != Real(0)) {
    Real const hard =
        ramp_fraction<Real>(contact.d2 - d2_low, width, Real(1) / width);
    ball += (weights.ball * hard + weights.iso) * v.reverse;
  }
  if (is_polar) {
    ball += weights.iso * v.forward;
    if (contact.water != Real(0)) water += k.water_term * contact.water;
    if (contact.bridge != Real(0)) bridge += k.bridge_term * contact.bridge;
  }
}

#ifdef __CUDACC__

struct EmptySmem {};

template <typename Real, typename Int>
struct CudaGridGeom {
  TView<Real, 1, tmol::Device::CUDA> origin;
  Int n_x, n_y, n_z, tiles_y, tiles_z, tile_base;
  Real voxel_spacing;
  int tile_stride;

  TMOL_HOST_DEVICE_FUNC V3<Int> block_xyz(Int block_idx) const {
    return {
        (block_idx / (tiles_y * tiles_z)) * 4,
        ((block_idx / tiles_z) % tiles_y) * 4,
        (block_idx % tiles_z) * 4};
  }
};

// Spatial 4x4x4 voxel-block CUDA kernel:
// 1. All 64 threads cooperatively scan the block's neighbor cells once and
//    compact atoms within max_dis of the block bounding box into shared memory.
// 2. Per-voxel distance pre-culling uses block-relative FP32 coordinates before
//    exact FP64 evaluation, avoiding slow FP64 ops on rejected atoms.
// 3. All 32 lanes of a warp visit the same compacted atom simultaneously, so
//    receptor metadata, waters, and transposed knots[rtype][probe] broadcast
//    from L1 cache with zero divergence across rtype.
// 4. Dynamic shared-memory per-probe accumulators sized to the active probe
//    count eliminate FP64 register spills while keeping smem compact.
// 5. A dedicated far-region (dist > lk_far) loop reads compact FarKnots (32 B
//    iso / 64 B full) to handle the ~58% outer shell with 2 FMAs per cubic.
template <
    bool BuildLKBall,
    typename Real,
    typename Int,
    int TileSize,
    typename KnotsT,
    typename FarKnotsT>
__global__ void grid_build_cuda_kernel(
    SortedAtoms<tmol::Device::CUDA, Real, Int> atoms,
    TView<ProbeInfo<Real>, 1, tmol::Device::CUDA> probe_info,
    TView<LJLKTypeParams<Real>, 1, tmol::Device::CUDA> type_params,
    TView<KnotsT, 2, tmol::Device::CUDA> knots,
    TView<FarKnotsT, 2, tmol::Device::CUDA> far_knots,
    TView<uint8_t, 1, tmol::Device::CUDA> far_simple,
    GridParams<Real> params,
    CellGrid<tmol::Device::CUDA, Real, Int> cells,
    CudaGridGeom<Real, Int> geom,
    GridOutputs<tmol::Device::CUDA, Real> out) {
  constexpr int kBlockThreads = 64, kSmemCap = 96;

  __shared__ Real smem_x[kSmemCap], smem_y[kSmemCap], smem_z[kSmemCap];
  __shared__ float smem_rx[kSmemCap], smem_ry[kSmemCap], smem_rz[kSmemCap];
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
  V3<Int> const bxyz = geom.block_xyz(static_cast<Int>(blockIdx.x));
  auto tile_first = [&]() -> Int {
    return (geom.tile_base + static_cast<Int>(blockIdx.y)) * TileSize;
  };
  auto tile_count = [&](Int first) -> int {
    Int const rem = probe_info.size(0) - first;
    return static_cast<int>(rem < TileSize ? rem : Int(TileSize));
  };

  Int const x = bxyz.x + (tid >> 4), y = bxyz.y + ((tid >> 2) & 3),
            z = bxyz.z + (tid & 3);
  bool const active = (x < geom.n_x && y < geom.n_y && z < geom.n_z);

  Real const sp = geom.voxel_spacing;
  V3<Real> const g0{geom.origin[0], geom.origin[1], geom.origin[2]};
  V3<Real> const b0{g0.x + sp * bxyz.x, g0.y + sp * bxyz.y, g0.z + sp * bxyz.z};
  V3<Real> const v{g0.x + sp * x, g0.y + sp * y, g0.z + sp * z};
  auto block_b1 = [&]() -> V3<Real> {
    V3<Int> const o = geom.block_xyz(static_cast<Int>(blockIdx.x));
    Int const x1 = o.x + 3 < geom.n_x - 1 ? (o.x + 3) : (geom.n_x - 1);
    Int const y1 = o.y + 3 < geom.n_y - 1 ? (o.y + 3) : (geom.n_y - 1);
    Int const z1 = o.z + 3 < geom.n_z - 1 ? (o.z + 3) : (geom.n_z - 1);
    return {
        geom.origin[0] + geom.voxel_spacing * x1,
        geom.origin[1] + geom.voxel_spacing * y1,
        geom.origin[2] + geom.voxel_spacing * z1};
  };
  V3<Real> const b1 = block_b1();
  V3<Real> const bhi_init = b1 - b0;

  Real const max_dis = params.lj.max_dis > params.elec.max_dis
                           ? params.lj.max_dis
                           : params.elec.max_dis;
  bool const has_cell_width = max_dis > Real(0) && std::isfinite(max_dis);
  Real elec_sum = Real(0);

  auto acc = [&](int chan, int p) -> Real& {
    return dyn_acc[(chan * geom.tile_stride + p) * kBlockThreads + tid];
  };

  uint32_t tile_polar_mask = 0u;
  {
    Int const first = tile_first();
    int const count = tile_count(first);
    for (int p = 0; p < count; ++p) {
      acc(0, p) = acc(1, p) = acc(2, p) = Real(0);
      if constexpr (BuildLKBall) {
        acc(3, p) = acc(4, p) = acc(5, p) = Real(0);
        if (probe_info[first + p].is_polar != Real(0))
          tile_polar_mask |= (1u << p);
      }
    }
  }

  float const max_extent = fmaxf(
      static_cast<float>(bhi_init.x),
      fmaxf(static_cast<float>(bhi_init.y), static_cast<float>(bhi_init.z)));
  float const f32_pad =
      1e-2f + 1e-5f * (max_extent + static_cast<float>(max_dis));
  float const max_dis_pad = static_cast<float>(max_dis) + f32_pad;
  float const max_dis_pad2 = max_dis_pad * max_dis_pad;
  bool const f32_cull_ok = std::isfinite(max_dis_pad2);
  Real const box_margin = max_dis + static_cast<Real>(f32_pad);

  // Compute uniform neighbor cell bounds for the entire 4x4x4 voxel block.
  int64_t i0 = 0, i1 = -1, j0 = 0, j1 = -1, k0 = 0, k1 = -1;
  int64_t dx = 0, dy = 0, dz = 0;
  if (cells.bounds(has_cell_width, atoms.coords.size(0), dx, dy, dz)) {
    i0 = clamp_cell_lo(cell_coord_floor(b0.x, cells.origin[0], max_dis), dx);
    i1 = clamp_cell_hi(cell_coord_floor(b1.x, cells.origin[0], max_dis), dx);
    j0 = clamp_cell_lo(cell_coord_floor(b0.y, cells.origin[1], max_dis), dy);
    j1 = clamp_cell_hi(cell_coord_floor(b1.y, cells.origin[1], max_dis), dy);
    k0 = clamp_cell_lo(cell_coord_floor(b0.z, cells.origin[2], max_dis), dz);
    k1 = clamp_cell_hi(cell_coord_floor(b1.z, cells.origin[2], max_dis), dz);
  }

  if (i0 <= i1 && j0 <= j1 && k0 <= k1) {
    int buf_count = 0, parity = 0;
    int64_t i = i0, j = j0, base = 0, stop = 0;
    for (;;) {
      V3<Real> const bhi = block_b1() - b0;
      while (buf_count + kBlockThreads <= kSmemCap) {
        if (base >= stop) {
          if (i > i1) break;
          int64_t const row = (i * dy + j) * dz;
          int64_t const s0 = cells.offsets[row + k0];
          int64_t const s1 = cells.offsets[row + k1 + 1];
          if (++j > j1) {
            j = j0;
            ++i;
          }
          if (s0 < 0 || s1 < s0 || s1 > atoms.coords.size(0)) continue;
          base = s0;
          stop = s1;
          continue;
        }
        int64_t const slot = base + tid;
        base += kBlockThreads;
        bool keep = false;
        V3<Real> a{Real(0), Real(0), Real(0)};
        V3<float> rf{0.0f, 0.0f, 0.0f};
        if (slot < stop) {
          a = {
              atoms.coords[slot][0],
              atoms.coords[slot][1],
              atoms.coords[slot][2]};
          if (!f32_cull_ok) {
            keep = true;
          } else {
            V3<Real> const dr = a - b0;
            if (dr.isfinite()) {
              V3<Real> const dd{
                  dr.x - clamp_box(dr.x, bhi.x),
                  dr.y - clamp_box(dr.y, bhi.y),
                  dr.z - clamp_box(dr.z, bhi.z)};
              if (std::abs(dd.x) <= box_margin && std::abs(dd.y) <= box_margin
                  && std::abs(dd.z) <= box_margin) {
                float const d2 = dd.template cast<float>().dot();
                if (d2 <= max_dis_pad2 || !std::isfinite(d2)) {
                  keep = true;
                  rf = dr.template cast<float>();
                }
              }
            } else {
              keep = true;
            }
          }
        }
        int const warp = tid >> 5, lane = tid & 31;
        unsigned const ballot = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) smem_warp_cnt[parity][warp] = __popc(ballot);
        __syncthreads();
        int const c0 = smem_warp_cnt[parity][0];
        int const added = c0 + smem_warp_cnt[parity][1];
        parity ^= 1;
        if (keep) {
          int const dst = buf_count + (warp == 0 ? 0 : c0)
                          + __popc(ballot & ((1u << lane) - 1u));
          smem_x[dst] = a.x;
          smem_y[dst] = a.y;
          smem_z[dst] = a.z;
          smem_rx[dst] = rf.x;
          smem_ry[dst] = rf.y;
          smem_rz[dst] = rf.z;
          smem_q[dst] = atoms.charges[slot];
          int64_t const rtype64 = atoms.types[slot];
          smem_rtype[dst] = (rtype64 >= 0 && rtype64 < type_params.size(0)
                             && rtype64 <= std::numeric_limits<int32_t>::max())
                                ? static_cast<int32_t>(rtype64)
                                : -1;
          if constexpr (BuildLKBall) {
            smem_slot[dst] = static_cast<int32_t>(slot);
            smem_wmask[dst] = atoms.water_mask[slot];
          }
        }
        buf_count += added;
      }
      if (buf_count == 0) break;
      __syncthreads();
      Int const first = tile_first();
      int const count = tile_count(first);
      int const cstep = geom.tile_stride * kBlockThreads;
      Cutoffs<Real> const cuts{params.lj.max_dis, params.elec.max_dis};
      Real const lk_far = params.lj.max_dis - Real(1.5);
      constexpr Real inv_lk_far = Real(1) / Real(1.5);
      for (int a = 0; a < buf_count; ++a) {
        float const fdist2 = ((v - b0).template cast<float>()
                              - V3<float>{smem_rx[a], smem_ry[a], smem_rz[a]})
                                 .dot();
        bool const pass = active
                          && (!f32_cull_ok || fdist2 <= max_dis_pad2
                              || !std::isfinite(fdist2));
        if (!__any_sync(0xffffffffu, pass)) continue;

        PairDistance<Real> pair{};
        Real dist2 = Real(0);
        if (pass) {
          V3<Real> const d = v - V3<Real>{smem_x[a], smem_y[a], smem_z[a]};
          dist2 = d.dot();
          pair = score_distance<tmol::Device::CUDA>(
              d, dist2, cuts, params.elec, first == 0, smem_q[a], elec_sum);
        }
        if (!__any_sync(0xffffffffu, pair.score_lj)) continue;

        int32_t const rtype = smem_rtype[a];
        if (rtype < 0 || rtype >= type_params.size(0)) continue;
        auto const receptor = type_params[rtype];
        bool const rec_has_lk =
            receptor.lk_coeff != Real(0) || receptor.lk_volume != Real(0);

        WaterContact<Real> contact{
            std::numeric_limits<Real>::infinity(), Real(0), Real(0)};
        if constexpr (BuildLKBall) {
          uint8_t const wmask = smem_wmask[a];
          if (wmask != 0 && pair.score_lj)
            contact.d2 = nearest_water_d2_masked<tmol::Device::CUDA, Real>(
                atoms.waters, smem_slot[a], wmask, v);
        }
        if (!pair.score_lj) continue;

        bool const in_far = pair.dist > lk_far;
        Real const s_far =
            in_far ? (params.lj.max_dis - pair.dist) * inv_lk_far : Real(0);
        FarSpline<Real> const spline{s_far * s_far, Real(1) - s_far};

        if constexpr (BuildLKBall) {
          bool const tile_has_polar = (tile_polar_mask != 0u);
          bool const bridge_active =
              params.lk_weights.bridge != Real(0)
              || params.lk_weights.bridge_uncoupled != Real(0);
          Real rec_d2_low = Real(0);
          if (tile_has_polar && rec_has_lk) {
            constexpr Real ramp_width = 3.709;
            Real const rr = Real(1.4) + receptor.lj_radius;
            rec_d2_low =
                rr * rr > ramp_width ? (rr * rr - ramp_width) : Real(0);
          }
          contact.set_fractions(
              tile_has_polar, rec_has_lk, bridge_active, dist2, rec_d2_low);
        }

        ProbeInfo<Real> const* const pi_base = probe_info.data() + first;
        auto add_sol = [&](auto const& k, int p, int off, Solvation<Real> sv) {
          if constexpr (BuildLKBall)
            accumulate_ball(
                k,
                params.lk_weights,
                sv,
                (tile_polar_mask & (1u << p)) != 0u,
                contact,
                pi_base[p].d2_low,
                dyn_acc[off + 2 * cstep],
                dyn_acc[off + 3 * cstep],
                dyn_acc[off + 4 * cstep],
                dyn_acc[off + 5 * cstep]);
          else
            dyn_acc[off + 2 * cstep] += sv.forward;
        };
        if (in_far && far_simple[rtype] != 0) {
          FarKnotsT const* const fk_base =
              far_knots.data() + rtype * far_knots.stride(0) + first;
#pragma unroll 1
          for (int p = 0; p < count; ++p) {
            int const off = p * kBlockThreads + tid;
            auto const fk = fk_base[p];
            dyn_acc[off] += spline.eval(fk.lj_far);
            if (rec_has_lk) {
              add_sol(fk, p, off, far_solvation<BuildLKBall>(fk, spline));
            } else if constexpr (BuildLKBall) {
              if (contact.bridge != Real(0) && (tile_polar_mask & (1u << p)))
                dyn_acc[off + 5 * cstep] += fk.bridge_term * contact.bridge;
            }
          }
          continue;
        }

        PairEval<Real> const ev{pair.dist, pair.inv_dist, spline, in_far};
        bool rec_desolv_ready = false, has_cached_exp = false;
        Real rec_desolv_unit = Real(0);
        Real cached_rad = Real(0), cached_inv_l2 = Real(0),
             cached_exp = Real(0);
        auto get_rec_desolv = [&]() -> Real {
          if (!rec_desolv_ready) {
            rec_desolv_ready = true;
            if (receptor.lk_coeff != Real(0) && ev.dist > Real(0))
              rec_desolv_unit = rec_desolv_term(ev.dist, ev.inv_dist, receptor);
          }
          return rec_desolv_unit;
        };
        auto get_probe_exp = [&](Real rad, Real inv_l2) -> Real {
          if (!has_cached_exp || rad != cached_rad || inv_l2 != cached_inv_l2) {
            cached_rad = rad;
            cached_inv_l2 = inv_l2;
            cached_exp = lk_gaussian(ev.dist, rad, inv_l2);
            has_cached_exp = true;
          }
          return cached_exp;
        };

        KnotsT const* const k_base =
            knots.data() + rtype * knots.stride(0) + first;
#pragma unroll 1
        for (int p = 0; p < count; ++p) {
          int const off = p * kBlockThreads + tid;
          auto const& k = k_base[p];
          accumulate_lj(
              k,
              ev,
              params.lj.max_dis,
              lk_far,
              dyn_acc[off],
              dyn_acc[off + cstep]);
          if (rec_has_lk) {
            auto const pi = pi_base[p];
            if (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0)) {
              add_sol(
                  k,
                  p,
                  off,
                  solvation<BuildLKBall>(
                      k,
                      pi,
                      receptor.lk_volume,
                      ev,
                      get_probe_exp,
                      get_rec_desolv));
              continue;
            }
          }
          if constexpr (BuildLKBall) {
            if (contact.bridge != Real(0) && (tile_polar_mask & (1u << p)))
              dyn_acc[off + 5 * cstep] += k.bridge_term * contact.bridge;
          }
        }
      }
      buf_count = 0;
      __syncthreads();
    }
  }

  if (!active) return;

  V3<Int> const o = geom.block_xyz(static_cast<Int>(blockIdx.x));
  Int const ox = o.x + (tid >> 4), oy = o.y + ((tid >> 2) & 3),
            oz = o.z + (tid & 3);
  Int const voxel = (ox * geom.n_y + oy) * geom.n_z + oz;
  Int const first = tile_first();
  int const count = tile_count(first);
  if (first == 0) out.elec[voxel] = elec_sum;
#pragma unroll 1
  for (int p = 0; p < count; ++p) {
    Int const probe = first + p;
    out.atr[probe][voxel] = acc(0, p);
    out.rep[probe][voxel] = grid_rep(acc(1, p));
    out.sol[probe][voxel] = acc(2, p);
    if constexpr (BuildLKBall) {
      out.lk_ball[probe][voxel] = acc(3, p);
      out.lk_water[probe][voxel] = acc(4, p);
      out.lk_bridge[probe][voxel] = acc(5, p);
    }
  }
}

#endif

template <
    bool BuildLKBall,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
TPack<Knots<BuildLKBall, Real>, 2, D> prepare_knots(
    ContextManager& mgr,
    TView<Int, 1, D> probe_types,
    TView<LJLKTypeParams<Real>, 1, D> type_params,
    LJGlobalParams<Real> lj_global,
    GridBuildLKWeights<Real> lk_weights) {
  using KnotsT = Knots<BuildLKBall, Real>;
  Int const n_probes = probe_types.size(0), n_types = type_params.size(0);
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
    Int const t = item / n_probes, p = item % n_probes;
    Int const pt = probe_types[p];
    if (pt < 0 || pt >= n_types) {
      knots[t][p] = KnotsT{};
      return;
    }
    auto const a = type_params[pt], b = type_params[t];
    Real const cpoly_dmax = lj_global.max_dis;
    Real const spline_start = cpoly_dmax - Real(1.5);
    Real const sigma = lj_sigma<Real>(a, b, lj_global);
    Real const epsilon = a.lj_sqrt_wdepth * b.lj_sqrt_wdepth;
    Real const d_lin = sigma * lj_global.lj_dlin_sigma_factor;
    Real const cpoly_dmin =
        sigma > spline_start
            ? (sigma > cpoly_dmax - Real(0.1) ? cpoly_dmax - Real(0.1) : sigma)
            : spline_start;
    auto eval_vdw = [&](Real d) -> typename vdw<Real>::dV_t {
      return d != Real(0) ? vdw<Real>::V_dV(d, sigma, epsilon)
                          : typename vdw<Real>::dV_t{Real(0), Real(0)};
    };
    auto const vdw_far = eval_vdw(cpoly_dmin), vdw_lin = eval_vdw(d_lin);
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
    auto valid_f = [](Real d, auto const& i, auto const& j) {
      return d != Real(0) && std::isfinite(d) && i.lk_coeff != Real(0)
             && j.lk_volume != Real(0);
    };
    auto eval_v = [&](Real d, auto const& i, auto const& j) -> Real {
      if (!valid_f(d, i, j)) return Real(0);
      return F::V_precomputed(
          d, i.lj_radius, i.lk_coeff, i.lk_inv_lambda2, j.lk_volume);
    };
    auto eval_vdv = [&](Real d, auto const& i, auto const& j) {
      if (!valid_f(d, i, j)) return typename F::V_dV_t{Real(0), Real(0)};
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
    static_cast<IsoKnots<Real>&>(pk) = {
        sigma,
        epsilon,
        d_lin,
        vdw_lin.V,
        vdw_lin.dV_ddist,
        cpoly_dmin,
        lj_inv_far,
        CubicPoly<Real>::to_zero(vdw_far.V, vdw_far.dV_ddist, lj_far_span),
        close.lower,
        close.upper,
        lk_inv_close,
        {},
        {}};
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
std::pair<TPack<FarKnots<BuildLKBall, Real>, 2, D>, TPack<uint8_t, 1, D>>
prepare_far_knots(ContextManager& mgr, TView<KnotsT, 2, D> knots, Real lk_far) {
  LAUNCH_BOX_128;
  using FarKnotsT = FarKnots<BuildLKBall, Real>;
  Int const n_types = knots.size(0), n_probes = knots.size(1);
  auto far_knots_t = TPack<FarKnotsT, 2, D>::empty({n_types, n_probes});
  auto far_simple_t = TPack<uint8_t, 1, D>::empty({n_types});
  auto far_knots = far_knots_t.view;
  auto far_simple = far_simple_t.view;
  auto compute = [=] TMOL_DEVICE_FUNC(int t) {
    uint8_t ok = (lk_far > Real(0)) ? uint8_t(1) : uint8_t(0);
    for (Int p = 0; p < n_probes; ++p) {
      auto const& k = knots[t][p];
      if (!(k.cpoly_dmin == lk_far && k.sigma <= lk_far)) ok = 0;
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
  Int const n_types = type_params.size(0);

  LAUNCH_BOX_128;

  // Compact per-probe metadata table.
  auto probe_info_t = TPack<ProbeInfo<Real>, 1, D>::empty({n_probes});
  auto probe_info = probe_info_t.view;
  auto prep_probes = [=] TMOL_DEVICE_FUNC(int p) {
    Int const pt = probe_types[p];
    if (pt < 0 || pt >= n_types) {
      probe_info[p] = ProbeInfo<Real>{};
      return;
    }
    auto const tp = type_params[pt];
    using namespace tmol::score::ljlk::potentials;
    bool const polar = (ljlk_flag_bits(tp.flags)
                        & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
                       != 0u;
    probe_info[p] = {
        tp.lj_radius,
        tp.lk_coeff,
        tp.lk_inv_lambda2,
        tp.lk_volume,
        lk_d2_low(tp.lj_radius),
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
  Int const n_water_slots = build_lk_ball ? n_indices : Int(0);
  auto sorted_coords_t = TPack<Real, 2, D>::empty({n_indices, 3});
  auto sorted_types_t = TPack<Int, 1, D>::empty({n_indices});
  auto sorted_charges_t = TPack<Real, 1, D>::empty({n_indices});
  auto sorted_waters_t = TPack<Real, 3, D>::empty({n_water_slots, 4, 3});
  auto sorted_water_mask_t = TPack<uint8_t, 1, D>::empty({n_water_slots});
  SortedAtoms<D, Real, Int> const atoms{
      sorted_coords_t.view,
      sorted_types_t.view,
      sorted_charges_t.view,
      sorted_waters_t.view,
      sorted_water_mask_t.view};
  if (n_indices > 0) {
    Int const n_receptor = receptor_coords.size(0);
    auto reorder_atoms = [=] TMOL_DEVICE_FUNC(int slot) {
      Int const atom = cell_indices[slot];
      if (atom < 0 || atom >= n_receptor) {
        Real const nan = std::numeric_limits<Real>::quiet_NaN();
        for (int c = 0; c < 3; ++c) atoms.coords[slot][c] = nan;
        atoms.types[slot] = -1;
        atoms.charges[slot] = Real(0);
        if (build_lk_ball) atoms.water_mask[slot] = 0;
        return;
      }
      for (int c = 0; c < 3; ++c)
        atoms.coords[slot][c] = receptor_coords[atom][c];
      atoms.types[slot] = receptor_types[atom];
      atoms.charges[slot] = receptor_charges[atom];
      if (build_lk_ball) {
        uint8_t mask = 0;
        for (int w = 0; w < 4; ++w) {
          V3<Real> const p{
              receptor_waters[atom][w][0],
              receptor_waters[atom][w][1],
              receptor_waters[atom][w][2]};
          atoms.waters[slot][w][0] = p.x;
          atoms.waters[slot][w][1] = p.y;
          atoms.waters[slot][w][2] = p.z;
          if (p.isfinite()) mask |= static_cast<uint8_t>(1u << w);
        }
        atoms.water_mask[slot] = mask;
      }
    };
    DeviceOps<D>::template forall_independent<launch_t>(
        mgr, n_indices_dispatch, reorder_atoms);
  }

  CellGrid<D, Real, Int> const cells{cell_offsets, cell_origin, cell_dims};
  GridParams<Real> const params{lj_global, elec_global, lk_weights};
  GridOutputs<D, Real> const out{
      atr, rep, sol, lk_ball, lk_water, lk_bridge, elec};

  auto run_tiles = [&](auto lk_ball_tag) {
    constexpr bool BuildLKBall = decltype(lk_ball_tag)::value;
    auto knots_t = prepare_knots<BuildLKBall, DeviceOps, D, Real, Int>(
        mgr, probe_types, type_params, lj_global, lk_weights);
    auto knots = knots_t.view;
    if (n_x <= 0 || n_y <= 0 || n_z <= 0 || n_probes <= 0) return;
#ifdef __CUDACC__
    if constexpr (D == tmol::Device::CUDA) {
      auto far = prepare_far_knots<BuildLKBall, DeviceOps, D, Real, Int>(
          mgr, knots, lj_global.max_dis - Real(1.5));
      constexpr int kTileSize = BuildLKBall ? 13 : 16;
      Int const tiles_x = (n_x + 3) / 4, tiles_y = (n_y + 3) / 4;
      Int const tiles_z = (n_z + 3) / 4;
      Int const n_tiles = (n_probes + kTileSize - 1) / kTileSize;
      int const tile_stride =
          static_cast<int>(n_probes < kTileSize ? n_probes : Int(kTileSize));
      size_t const dyn_smem_bytes =
          static_cast<size_t>((BuildLKBall ? 6 : 3) * tile_stride) * 64
          * sizeof(Real);
      unsigned int const grid_x =
          static_cast<unsigned int>(common::checked_dispatch_size(
              static_cast<int64_t>(tiles_x) * tiles_y * tiles_z,
              "grid voxel tiles"));
      auto stream_scope = DeviceOps<tmol::Device::CUDA>::torch_stream();
      cudaStream_t stream = tmol::kernels::detail::tu_cuda_stream();
      constexpr Int kMaxGridY = 65535;
      for (Int tile_base = 0; tile_base < n_tiles; tile_base += kMaxGridY) {
        dim3 const grid(
            grid_x,
            static_cast<unsigned int>(
                std::min<Int>(n_tiles - tile_base, kMaxGridY)),
            1u);
        CudaGridGeom<Real, Int> const geom{
            grid_origin,
            n_x,
            n_y,
            n_z,
            tiles_y,
            tiles_z,
            tile_base,
            voxel_spacing,
            tile_stride};
        grid_build_cuda_kernel<BuildLKBall, Real, Int, kTileSize>
            <<<grid, 64, dyn_smem_bytes, stream>>>(
                atoms,
                probe_info,
                type_params,
                knots,
                far.first.view,
                far.second.view,
                params,
                cells,
                geom,
                out);
        tmol::kernels::detail::check_cuda(cudaGetLastError());
      }
      return;
    }
#endif

    if constexpr (D == tmol::Device::CPU) {
      Real const max_dis = std::max(lj_global.max_dis, elec_global.max_dis);
      bool const has_cell_width = max_dis > Real(0) && std::isfinite(max_dis);
      Real const max_dis2 = has_cell_width ? max_dis * max_dis : Real(-1);
      Cutoffs<Real> const cuts{lj_global.max_dis, elec_global.max_dis};
      Real const lk_far = lj_global.max_dis - Real(1.5);
      Real const inv_lk_far = Real(1) / Real(1.5);

      bool any_polar = false;
      if constexpr (BuildLKBall) {
        for (Int p = 0; p < n_probes && !any_polar; ++p)
          any_polar = probe_info[p].is_polar != Real(0);
      }
      bool const bridge_active = BuildLKBall
                                 && (lk_weights.bridge != Real(0)
                                     || lk_weights.bridge_uncoupled != Real(0));

      int64_t cdx = 0, cdy = 0, cdz = 0;
      int64_t k0 = 0, k1 = -1;
      if (cells.bounds(has_cell_width, n_indices, cdx, cdy, cdz)) {
        k0 = clamp_cell_lo(
            cell_coord_floor(grid_origin[2], cell_origin[2], max_dis), cdz);
        k1 = clamp_cell_hi(
            cell_coord_floor(
                static_cast<Real>(grid_origin[2] + voxel_spacing * (n_z - 1)),
                cell_origin[2],
                max_dis),
            cdz);
      }

      using SumsT =
          std::conditional_t<BuildLKBall, FullSums<Real>, IsoSums<Real>>;
      Real const inv_spacing = Real(1) / voxel_spacing;
      bool const has_inv_spacing = std::isfinite(inv_spacing);
      Real const gx0 = grid_origin[0], gy0 = grid_origin[1];
      Real const gz0 = grid_origin[2];
      Real const vz_end = gz0 + voxel_spacing * (n_z - 1);
      Real const z_max_mag = std::max(std::abs(gz0), std::abs(vz_end));
      Real const z_ulp = std::abs(
          std::nextafter(z_max_mag, std::numeric_limits<Real>::infinity())
          - z_max_mag);
      Real const max_dis2_ulp =
          std::nextafter(max_dis2, std::numeric_limits<Real>::infinity())
          - max_dis2;

      DeviceOps<tmol::Device::CPU>::foreach_independent_range(
          static_cast<int>(n_x * n_y), [&](int b, int e) {
            std::vector<SumsT> col_sums(static_cast<size_t>(n_probes * n_z));
            std::vector<Real> col_elec(static_cast<size_t>(n_z));

            constexpr int kZChunk = 64;
            Int hit_z[kZChunk];
            PairEval<Real> hits[kZChunk];
            WaterContact<Real> hit_contacts[kZChunk];
            Real hit_rec_desolv[kZChunk], cached_pexp[kZChunk];

            for (int col = b; col < e; ++col) {
              Int const x = col / n_y, y = col - x * n_y;
              Real const vx = gx0 + voxel_spacing * x;
              Real const vy = gy0 + voxel_spacing * y;

              std::fill(col_sums.begin(), col_sums.end(), SumsT{});
              std::fill(col_elec.begin(), col_elec.end(), Real(0));

              auto process_slot = [&](int64_t slot) {
                Real const ax = atoms.coords[slot][0];
                Real const ay = atoms.coords[slot][1];
                Real const az = atoms.coords[slot][2];
                Real const dx = vx - ax, dy_r = vy - ay;
                Real const dxy2 = dx * dx + dy_r * dy_r;

                Int z_lo = 0, z_hi = n_z - 1;
                if (std::isfinite(dxy2)) {
                  if (dxy2 > max_dis2) return;
                  Real const rem2 = std::max(Real(0), max_dis2 - dxy2)
                                    + Real(2) * max_dis2_ulp;
                  Real const dz_pad = std::sqrt(rem2) + Real(2) * z_ulp;
                  if (std::isfinite(dz_pad)) {
                    if (az + dz_pad < gz0 || az - dz_pad > vz_end) return;
                    if (has_inv_spacing) {
                      Real const lo_f =
                          std::floor((az - dz_pad - gz0) * inv_spacing)
                          - Real(1);
                      Real const hi_f =
                          std::ceil((az + dz_pad - gz0) * inv_spacing)
                          + Real(1);
                      if (std::isfinite(lo_f) && std::isfinite(hi_f)) {
                        if (hi_f < Real(0) || lo_f >= static_cast<Real>(n_z))
                          return;
                        z_lo = lo_f > Real(0) ? static_cast<Int>(lo_f) : Int(0);
                        z_hi = hi_f < static_cast<Real>(n_z - 1)
                                   ? static_cast<Int>(hi_f)
                                   : (n_z - 1);
                      }
                    }
                  }
                } else if (!std::isfinite(dx) || !std::isfinite(dy_r)) {
                  return;
                }

                Real const q = atoms.charges[slot];
                Int const rtype = atoms.types[slot];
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
                    wmask = atoms.water_mask[slot];
                    if (any_polar && rec_has_lk)
                      rec_d2_low = lk_d2_low(receptor.lj_radius);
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
                    auto const [dist, inv_dist, score_lj] = score_distance<D>(
                        {dx, dy_r, dz_r},
                        dist2,
                        cuts,
                        elec_global,
                        true,
                        q,
                        col_elec[z]);
                    if (!score_lj || !valid_rtype) continue;
                    int const h = n_hits++;
                    hit_z[h] = z;
                    auto& ev = hits[h];
                    ev = {dist, inv_dist, {}, dist > lk_far};
                    if (ev.far) {
                      Real const s = (lj_global.max_dis - dist) * inv_lk_far;
                      ev.spline = {s * s, Real(1) - s};
                    } else if (rec_has_lk && receptor.lk_coeff != Real(0)) {
                      any_need_rec_desolv = true;
                    }
                    if constexpr (BuildLKBall) {
                      auto& contact = hit_contacts[h];
                      contact = {
                          std::numeric_limits<Real>::infinity(),
                          Real(0),
                          Real(0)};
                      if (wmask != 0)
                        contact.d2 = nearest_water_d2_masked<D, Real>(
                            atoms.waters, slot, wmask, {vx, vy, vz});
                      contact.set_fractions(
                          any_polar,
                          rec_has_lk,
                          bridge_active,
                          dist2,
                          rec_d2_low);
                    }
                  }

                  if (n_hits == 0) continue;

                  if (any_need_rec_desolv) {
                    for (int h = 0; h < n_hits; ++h)
                      hit_rec_desolv[h] =
                          (!hits[h].far && hits[h].dist > Real(0))
                              ? rec_desolv_term(
                                    hits[h].dist, hits[h].inv_dist, receptor)
                              : Real(0);
                  } else {
                    std::fill_n(hit_rec_desolv, n_hits, Real(0));
                  }

                  bool has_cached_pexp = false;
                  Real cached_rad = Real(0), cached_inv_l2 = Real(0);

                  for (Int p = 0; p < n_probes; ++p) {
                    auto const& k = knots[rtype][p];
                    auto const pi = probe_info[p];
                    SumsT* const p_sums = col_sums.data() + p * n_z;
                    bool const probe_has_lk =
                        rec_has_lk
                        && (pi.lk_coeff != Real(0) || pi.lk_volume != Real(0));
                    bool pexp_ready = has_cached_pexp
                                      && pi.lj_radius == cached_rad
                                      && pi.lk_inv_lambda2 == cached_inv_l2;

                    auto prepare_probe_exp = [&] {
                      if (!pexp_ready) {
                        for (int hh = 0; hh < n_hits; ++hh) {
                          if (!hits[hh].far)
                            cached_pexp[hh] = lk_gaussian(
                                hits[hh].dist, pi.lj_radius, pi.lk_inv_lambda2);
                        }
                        cached_rad = pi.lj_radius;
                        cached_inv_l2 = pi.lk_inv_lambda2;
                        has_cached_pexp = pexp_ready = true;
                      }
                    };

                    for (int h = 0; h < n_hits; ++h) {
                      auto const& ev = hits[h];
                      auto& sums = p_sums[hit_z[h]];
                      accumulate_lj(
                          k, ev, lj_global.max_dis, lk_far, sums.atr, sums.rep);
                      if (probe_has_lk) {
                        auto const sv = solvation<BuildLKBall>(
                            k,
                            pi,
                            receptor.lk_volume,
                            ev,
                            [&](Real, Real) {
                              prepare_probe_exp();
                              return cached_pexp[h];
                            },
                            [&] { return hit_rec_desolv[h]; });
                        if constexpr (BuildLKBall)
                          accumulate_ball(
                              k,
                              lk_weights,
                              sv,
                              pi.is_polar != Real(0),
                              hit_contacts[h],
                              pi.d2_low,
                              sums.sol,
                              sums.ball,
                              sums.water,
                              sums.bridge);
                        else
                          sums.sol += sv.forward;
                      } else if constexpr (BuildLKBall) {
                        if (hit_contacts[h].bridge != Real(0)
                            && pi.is_polar != Real(0))
                          sums.bridge += k.bridge_term * hit_contacts[h].bridge;
                      }
                    }
                  }
                }
              };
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
                      if (start < 0 || stop < start || stop > n_indices)
                        continue;
                      for (int64_t slot = start; slot < stop; ++slot)
                        process_slot(slot);
                    }
                  }
                }
              }

              Int const base_voxel = (x * n_y + y) * n_z;
              for (Int z = 0; z < n_z; ++z) elec[base_voxel + z] = col_elec[z];
              for (Int p = 0; p < n_probes; ++p) {
                SumsT const* const p_sums = col_sums.data() + p * n_z;
                for (Int z = 0; z < n_z; ++z) {
                  Int const voxel = base_voxel + z;
                  atr[p][voxel] = p_sums[z].atr;
                  rep[p][voxel] = grid_rep(p_sums[z].rep);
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
  };
  if (build_lk_ball)
    run_tiles(std::true_type{});
  else
    run_tiles(std::false_type{});
}

}  // namespace tmol::score::gridscore::potentials
