#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/sphere_overlap_kernels.hh>
#include <tmol/score/common/tview_binder.hh>

// Recompute from current coordinates; callers own sphere/neighbor buffers of
// size 1 + poses * blocks * (blocks + 1) / 2 (entry 0 is active hit count).
namespace tmol::score::common::sphere_overlap {
using tmol::portable::Vec;

template <Device D, typename Real, typename Int>
using BlockSpheresCtx =
    BlockSpheresCtxT<TViewBinder<D>::template View, Real, Int>;

template <typename Int, Device D>
inline void check_writable_neighbor_view(
    TView<Int, 1, D> view, int64_t min_size = 1) {
  if (view.size(0) < min_size)
    throw std::runtime_error(
        "compact block-neighbor buffer capacity is smaller than hit count");
  if (view.size(0) > 1 && view.stride(0) == 0)
    throw std::invalid_argument(
        "compact block-neighbor buffer must not have zero stride");
}

template <template <Device> class Ops, typename Int>
inline void fill_neighbor_tail(
    TView<Int, 1, Device::CPU> dst,
    int64_t total,
    ContextManager* mgr = nullptr) {
  int64_t const s = total + 1, tail = dst.size(0) - s;
  if (tail <= 0) return;
  if (dst.stride(0) != 1) {
    for (int64_t i = s; i < dst.size(0); ++i) dst[i] = Int(-1);
    return;
  }
  constexpr int64_t kC = 262144;
  if (!mgr || tail <= kC)
    return void(std::memset(dst.data() + s, 0xff, size_t(tail) * sizeof(Int)));
  LAUNCH_BOX_32;
  Ops<Device::CPU>::template foreach_pose_workgroup<launch_t>(
      *mgr, int((tail + kC - 1) / kC), 1, [&](int c) {
        int64_t const o = int64_t(c) * kC;
        std::memset(
            dst.data() + s + o,
            0xff,
            size_t(std::min(kC, tail - o)) * sizeof(Int));
      });
}

template <template <Device> class Ops, Device D, typename Int>
inline void fill_device_neighbor_tail(
    ContextManager& mgr, TView<Int, 1, D> neighbors) {
  int64_t const cap = neighbors.size(0);
  if (cap <= 1) return;
  LAUNCH_BOX_128;
  int const nb = int(std::min<int64_t>((cap + 126) / 128, 1024));
  auto fill = ([=] TMOL_DEVICE_FUNC(int cta) {
    CTA_LAUNCH_T_PARAMS;
    int64_t const s = (neighbors[0] > 0 ? int64_t(neighbors[0]) : 0) + 1;
    auto body = ([&] TMOL_DEVICE_FUNC(int tid) {
      for (int64_t i = s + int64_t(cta) * nt + tid; i < cap;
           i += int64_t(nb) * nt)
        neighbors[i] = Int(-1);
    });
    Ops<D>::template for_each_in_workgroup<nt>(body);
  });
  Ops<D>::template foreach_workgroup<launch_t>(mgr, nb, fill);
}

template <template <Device> class Ops, typename Int, typename PrepareOut>
inline TView<Int, 1, Device::CPU> finalize_neighbor_output(
    PrepareOut&& prepare_out, int64_t total, ContextManager* mgr = nullptr) {
  auto dst = prepare_out(total);
  check_writable_neighbor_view(dst, total + 1);
  dst[0] = static_cast<Int>(total);
  fill_neighbor_tail<Ops, Int>(dst, total, mgr);
  return dst;
}

template <typename V, typename Real>
inline bool self_sphere_hit(V const& sp, Real reach) {
  Real const d = (sp[0] - sp[0]) + (sp[1] - sp[1]) + (sp[2] - sp[2]),
             t = sp[3] + sp[3] + reach;
  return !(d >= t * t);
}

template <
    template <Device> class Ops,
    typename Int,
    typename Pred,
    typename Out>
inline void write_single_block_neighbors(
    int n_poses,
    Pred&& is_hit,
    Out&& prepare_out,
    bool fixed = false,
    ContextManager* mgr = nullptr) {
  int64_t total = 0, out_i = 1;
  if (fixed) {
    auto dst = prepare_out(n_poses);
    if (dst.size(0) > n_poses) {
      check_writable_neighbor_view(dst, n_poses + 1);
      for (int p = 0; p < n_poses; ++p)
        if (is_hit(p)) dst[out_i++] = static_cast<Int>(p);
      dst[0] = static_cast<Int>(out_i - 1);
      return fill_neighbor_tail<Ops, Int>(dst, out_i - 1, mgr);
    }
  }
  for (int p = 0; p < n_poses; ++p) total += is_hit(p) ? 1 : 0;
  auto dst = finalize_neighbor_output<Ops, Int>(prepare_out, total, mgr);
  for (int p = 0; total > 0 && p < n_poses; ++p)
    if (is_hit(p)) dst[out_i++] = static_cast<Int>(p);
}

template <typename View>
inline bool view3_storage_disjoint(View const& v, int64_t d2) {
  int64_t dims[3] = {v.size(0), v.size(1), d2}, mag[3] = {};
  int k = 0;
  for (int i = 0; i < 3; ++i) {
    if (dims[i] <= 1) continue;
    int64_t const s = v.stride(i);
    if (s == 0 || s == std::numeric_limits<int64_t>::min()) return false;
    dims[k] = dims[i], mag[k++] = s < 0 ? -s : s;
  }
  for (int i = 0; i < k; ++i)
    for (int j = i + 1; j < k; ++j)
      if (mag[j] < mag[i])
        std::swap(mag[i], mag[j]), std::swap(dims[i], dims[j]);
  int64_t span = 1;
  for (int i = 0; i < k; ++i) {
    if (mag[i] < span) return false;
    if (dims[i] - 1 > (std::numeric_limits<int64_t>::max() - span) / mag[i])
      return i + 1 == k;
    span += (dims[i] - 1) * mag[i];
  }
  return true;
}

struct NeighborDims {
  int n_poses, max_n_blocks, n_pairs, n_candidates, capacity;
};

template <typename Int, Device D>
inline NeighborDims checked_neighbor_dims(TView<Int, 2, D> btype) {
  char const* op = "block-neighbor candidates";
  int const np = common::checked_dispatch_size(btype.size(0), op),
            nb = common::checked_dispatch_size(btype.size(1), op),
            npairs = common::checked_triangular_size(nb, true, op),
            ncand = common::checked_dispatch_product(np, npairs, op),
            cap = common::checked_dispatch_size(int64_t(ncand) + 1, op);
  return {np, nb, npairs, ncand, cap};
}

template <typename Ctx>
inline int64_t checked_sphere_rot_n_atoms(
    Ctx const& ctx, int i, int64_t n_poses, int64_t max_n_blocks) {
  int64_t const bt = ctx.block_type_ind_for_rot[i];
  if (bt == -1) return -1;
  if (bt < -1 || bt >= ctx.block_type_n_atoms.size(0))
    throw std::invalid_argument("block_type_ind_for_rot out of range");
  int64_t const n_atoms = ctx.block_type_n_atoms[bt],
                off = ctx.rot_coord_offset[i],
                n_coords = ctx.rot_coords.size(0), p = ctx.pose_ind_for_rot[i],
                b = ctx.block_ind_for_rot[i];
  if (n_atoms < 0)
    throw std::invalid_argument("block n_atoms must be non-negative");
  if (off < 0 || off > n_coords || n_atoms > n_coords - off)
    throw std::invalid_argument("rotamer coordinate offset out of range");
  if (p < 0 || p >= n_poses || b < 0 || b >= max_n_blocks)
    throw std::invalid_argument("block sphere destination index out of range");
  return n_atoms;
}

template <typename Ctx>
inline int checked_sphere_rot_count(Ctx const& ctx) {
  int const n =
      checked_dispatch_size(ctx.block_ind_for_rot.size(0), "block spheres");
  if (ctx.rot_coord_offset.size(0) != n || ctx.pose_ind_for_rot.size(0) != n
      || ctx.block_type_ind_for_rot.size(0) != n)
    throw std::invalid_argument("block sphere metadata length mismatch");
  return n;
}

template <typename Int>
TMOL_HOST_DEVICE_FUNC Int
tri_candidate_id(int64_t pose_base, int64_t max_n_blocks, int lo, int hi) {
  return static_cast<Int>(
      pose_base + int64_t(lo) * (2 * max_n_blocks + 1 - lo) / 2 + (hi - lo));
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    bool ResetCount = false>
void launch_block_spheres(
    ContextManager& mgr,
    BlockSpheresCtx<D, Real, Int> const& ctx,
    Int* count_to_reset = nullptr) {
  LAUNCH_BOX_128_OCC(4);
  using WG = WarpGroupConfig<D, launch_t>;
  if constexpr (D == Device::CPU) {
    int const n = checked_sphere_rot_count(ctx);
    if constexpr (ResetCount)
      if (n > 0 && count_to_reset != nullptr) count_to_reset[0] = 0;
    if (n <= 0) return;
    bool const has_aabb = ctx.has_aabb();
    int64_t const np = ctx.block_spheres.size(0),
                  nb = ctx.block_spheres.size(1), wc = has_aabb ? 10 : 4;
    bool canon = np > 0 && nb > 0
                 && nb <= std::numeric_limits<int64_t>::max() / np
                 && int64_t(n) == np * nb,
         live = false, all1 = !has_aabb;
    for (int i = 0; i < n; ++i) {
      int64_t const na = checked_sphere_rot_n_atoms(ctx, i, np, nb);
      if (na < 0) continue;
      live = true, all1 &= na == 1;
      canon &=
          int64_t(ctx.pose_ind_for_rot[i]) * nb + ctx.block_ind_for_rot[i] == i;
    }
    if (live && ctx.block_spheres.size(2) < wc)
      throw std::invalid_argument("block_spheres width is too small");
    auto run = [&](auto&& fn) {
      if (canon && n >= 256 && view3_storage_disjoint(ctx.block_spheres, wc))
        Ops<D>::template foreach_independent_warp_workgroup<launch_t>(
            mgr, n, fn);
      else
        Ops<D>::template foreach_warp_workgroup<launch_t>(mgr, n, fn);
    };
    if (all1)
      run([&](int cta) {
        if (ctx.block_type_ind_for_rot[cta] < 0) return;
        auto const ci = ctx.rot_coords[ctx.rot_coord_offset[cta]];
        auto out = ctx.sphere(cta);
        for (int a = 0; a < 3; ++a) out[a] = ci[a] + Real(0);
        out[3] = Real(0);
      });
    else
      run([&](int cta) {
        LAUNCH_BOX_32;
        compute_sphere_body<Ops, D, Real, launch_t>(ctx, cta, WG::lane());
      });
    return;
  }
  int const n =
      checked_dispatch_size(ctx.block_ind_for_rot.size(0), "block spheres");
  auto compute_spheres = ([=] TMOL_DEVICE_FUNC(int cta) {
    LAUNCH_BOX_32;
    CTA_LAUNCH_T_PARAMS;
    auto const lane = WG::lane();
    // Define outside constexpr so NVCC captures the pointer cleanly.
    auto reset_count = ([=] TMOL_DEVICE_FUNC(int tid) {
      if (cta == 0 && tid == 0) count_to_reset[0] = 0;
    });
    if constexpr (ResetCount)
      Ops<D>::template for_each_in_workgroup<nt>(reset_count, lane);
    compute_sphere_body<Ops, D, Real, launch_t>(ctx, cta, lane);
  });
  Ops<D>::template foreach_warp_workgroup<launch_t>(mgr, n, compute_spheres);
}

template <
    template <Device> class Ops,
    typename Real,
    typename Int,
    typename Out>
void run_cpu_single_block_neighbors(
    BlockSpheresCtx<Device::CPU, Real, Int> ctx,
    TView<Int, 2, Device::CPU> pose_stack_block_type,
    TView<Int, 2, Device::CPU> movable_blocks,
    Real reach,
    Out&& prepare_out) {
  int const np = checked_neighbor_dims(pose_stack_block_type).n_poses,
            n = checked_sphere_rot_count(ctx);
  bool const filt = movable_blocks.size(0) != 0,
             def_hit = !(Real(0) >= reach * reach);
  auto active = [&](int p) {
    return pose_stack_block_type[p][0] >= 0
           && (!filt || movable_blocks[p][0] != 0);
  };
  std::vector<uint8_t> hit(size_t(np), 0);
  for (int p = 0; def_hit && p < np; ++p) hit[p] = active(p);
  Real sp[4] = {};
  int64_t sz[3] = {np, 1, 4}, st[3] = {0, 0, 1};
  ctx.block_spheres = TView<Real, 3, Device::CPU>(sp, sz, st);
  for (int i = 0; i < n; ++i) {
    int64_t const na = checked_sphere_rot_n_atoms(ctx, i, np, 1);
    int const p = na < 0 ? -1 : int(ctx.pose_ind_for_rot[i]);
    if (p < 0 || !active(p)) continue;
    if (na == 1 && def_hit)
      hit[p] = 1;
    else {
      LAUNCH_BOX_32;
      compute_sphere_body<Ops, Device::CPU, Real, launch_t>(ctx, i);
      hit[p] = self_sphere_hit(sp, reach);
    }
  }
  write_single_block_neighbors<Ops, Int>(
      np, [&](int p) { return hit[p] != 0; }, prepare_out);
}

template <typename V, typename Real>
TMOL_HOST_DEVICE_FUNC bool sphere_aabb_hit(V const& v, int i, int j, Real r) {
  RotamerBounds<Real> a, b;
  a.load_view(v, i), b.load_view(v, j);
  return a.within(b, r);
}

template <
    template <Device> class Ops,
    typename Real,
    typename Int,
    typename Out>
void run_cpu_compact_block_neighbors(
    ContextManager& mgr,
    TView<Int, 2, Device::CPU> pose_stack_block_type,
    TView<Real, 3, Device::CPU> block_spheres,
    TView<Int, 2, Device::CPU> movable_blocks,
    Real reach,
    Out&& prepare_out,
    bool fixed_out = false) {
  auto const d = checked_neighbor_dims(pose_stack_block_type);
  int const np = d.n_poses, nb = d.max_n_blocks, n_pairs = d.n_pairs;
  bool const filt = movable_blocks.size(0) != 0,
             use_aabb = block_spheres.size(2) >= 10 && reach > Real(0);
  if (np == 0 || nb == 0)
    return void(finalize_neighbor_output<Ops, Int>(prepare_out, 0, &mgr));
  if (nb == 1)
    return write_single_block_neighbors<Ops, Int>(
        np,
        [&](int p) {
          return pose_stack_block_type[p][0] >= 0
                 && (!filt || movable_blocks[p][0] != 0)
                 && self_sphere_hit(block_spheres[p][0], reach)
                 && (!use_aabb
                     || sphere_aabb_hit(block_spheres[p], 0, 0, reach));
        },
        prepare_out,
        fixed_out,
        &mgr);

  struct PoseBuf {
    std::vector<Int> hits;
    std::vector<uint64_t> bits;
    std::vector<uint16_t> blks;
  };
  int64_t const inline_limit = std::max<int64_t>(16384, (4LL << 20) / np);

  auto build_pose = [&](int pi,
                        PoseBuf* pb,
                        TView<Int, 1, Device::CPU>* dst_view,
                        int64_t dst_off) -> int64_t {
    struct BlockItem {
      Real c[3], r;
      double lo;
      uint16_t block;
      uint8_t movable;
    };
    BlockItem stack_items[64];
    std::vector<BlockItem> heap_items(nb > 64 ? size_t(nb) : 0);
    BlockItem* items = nb > 64 ? heap_items.data() : stack_items;
    int n_valid = 0;
    Real const inf_r = std::numeric_limits<Real>::infinity();
    Real lo_c[3] = {inf_r, inf_r, inf_r}, hi_c[3] = {-inf_r, -inf_r, -inf_r};
    double max_r = 0.0;
    bool finite_ok = true, has_neg_r = false, any_mob = !filt;
    for (int b = 0; b < nb; ++b) {
      if (pose_stack_block_type[pi][b] < 0) continue;
      auto const sp = block_spheres[pi][b];
      Real const x = sp[0], y = sp[1], z = sp[2], r = sp[3];
      uint8_t const mob = (!filt || movable_blocks[pi][b] != 0);
      any_mob |= (mob != 0);
      items[n_valid++] = {{x, y, z}, r, 0.0, static_cast<uint16_t>(b), mob};
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)
          && std::isfinite(r)) {
        for (int a = 0; a < 3; ++a)
          lo_c[a] = std::min(lo_c[a], sp[a]),
          hi_c[a] = std::max(hi_c[a], sp[a]);
        has_neg_r |= r < Real(0), max_r = std::max(max_r, double(r));
      } else
        finite_ok = false;
    }
    size_t const nv = size_t(n_valid);
    if (n_valid == 0 || !any_mob) return 0;

    int64_t const pose_base = int64_t(pi) * n_pairs;
    std::vector<Int>* out = pb ? &pb->hits : nullptr;
    int64_t hit_count = 0;
    bool sorted = true, overflowed = !out;
    Int prev = Int(-1);
    auto emit = [&](int lo, int hi) {
      if (!dst_view && overflowed) return void(++hit_count);
      Int const id = tri_candidate_id<Int>(pose_base, nb, lo, hi);
      if (hit_count > 0 && id < prev) sorted = false;
      prev = id;
      if (dst_view)
        (*dst_view)[dst_off + hit_count] = id;
      else if (hit_count < inline_limit)
        out->push_back(id);
      else
        std::vector<Int>().swap(*out), overflowed = true;
      ++hit_count;
    };

    double const d_reach = double(reach), max_dist = 2.0 * max_r + d_reach,
                 spans[3] = {
                     double(hi_c[0]) - double(lo_c[0]),
                     double(hi_c[1]) - double(lo_c[1]),
                     double(hi_c[2]) - double(lo_c[2])};
    bool const base_sweep = (reach < Real(0) || has_neg_r) && np == 1
                            && n_valid >= 150 && finite_ok;
    if (!base_sweep
        && (n_valid < 48 || !finite_ok || has_neg_r || !std::isfinite(d_reach)
            || reach < Real(0))) {
      for (int i = 0; i < n_valid; ++i)
        for (int j = i; j < n_valid; ++j) {
          auto const &a = items[i], &b = items[j];
          if (filt && !a.movable && !b.movable) continue;
          Real const dx = a.c[0] - b.c[0], dy = a.c[1] - b.c[1],
                     dz = a.c[2] - b.c[2], t = a.r + b.r + reach;
          if (!(dx * dx + dy * dy + dz * dz >= t * t)
              && (!use_aabb
                  || sphere_aabb_hit(
                      block_spheres[pi], a.block, b.block, reach)))
            emit(a.block, b.block);
        }
      return hit_count;
    }
    if (!base_sweep && max_dist == 0.0) return 0;

    double const safe_dist = max_dist * (1.0 + 1e-5) + 1e-5,
                 max_span = std::max({spans[0], spans[1], spans[2]});
    bool const use_bits =
        pb && !dst_view && !base_sweep && std::isfinite(max_dist)
        && max_dist <= 1e15 && std::isfinite(max_span)
        && max_span < 3.0 * safe_dist
        && int64_t(np) * ((int64_t(n_valid) * n_valid) >> 6) <= (8LL << 20);
    int axis = 0;
    double const er = 8.0 * double(std::numeric_limits<Real>::epsilon()),
                 ed = 8.0 * std::numeric_limits<double>::epsilon();
    if (!use_bits) {
      if (base_sweep) {
        for (int a = 1; a < 3; ++a)
          if (hi_c[a] - lo_c[a] > hi_c[axis] - lo_c[axis]) axis = a;
      } else {
        constexpr int kS = 251;
        int const ns = std::min(n_valid, kS);
        int64_t best_ov = int64_t(ns) * ns;
        double best_sp = -1.0, s_lo[kS], s_hi[kS], s_c[kS];
        for (int a = 0; a < 3; ++a) {
          for (int s = 0; s < ns; ++s) {
            int const k =
                n_valid <= kS
                    ? s
                    : int((uint64_t(s + 1) * 0x9e3779b97f4a7c15ULL >> 32) % nv);
            double const c = double(items[k].c[a]), r = double(items[k].r);
            s_c[s] = c, s_lo[s] = c - r, s_hi[s] = c + r + d_reach;
          }
          std::sort(s_c, s_c + ns), std::sort(s_lo, s_lo + ns),
              std::sort(s_hi, s_hi + ns);
          int64_t ov = 0;
          for (int i = 0, j = 0; i < ns; ++i) {
            while (j < ns && s_hi[j] < s_lo[i]) ++j;
            if (i > j) ov += i - j;
          }
          double const sp = s_c[(ns - 1) * 9 / 10] - s_c[ns / 10];
          if (ov < best_ov || (ov == best_ov && sp > best_sp))
            best_ov = ov, best_sp = sp, axis = a;
        }
        if (best_sp == 0.0 && best_ov == int64_t(ns) * (ns - 1) / 2)
          for (int a = 1; a < 3; ++a)
            if (spans[a] > spans[axis]) axis = a;
      }
      for (int i = 0; i < n_valid; ++i) {
        double const c = double(items[i].c[axis]), r = double(items[i].r),
                     lb =
                         base_sweep ? c : c - r * (1.0 + er) - ed * std::abs(c);
        items[i].lo = std::isfinite(lb) ? lb : -double(inf_r);
      }
      std::sort(items, items + n_valid, [](auto const& l, auto const& r) {
        return l.lo < r.lo || (l.lo == r.lo && l.block < r.block);
      });
    }

    std::vector<Real> px(nv), py(nv), pz(nv), pr(nv),
        suffix_r(base_sweep ? nv : 0);
    std::vector<double> plo(use_bits ? 0 : nv);
    std::vector<uint8_t> pmob(filt ? nv : 0), hb(nv);
    bool const dense_blks = n_valid == nb;
    if (use_bits && !dense_blks) pb->blks.resize(nv);
    size_t nwords = 0;
    for (int i = 0; i < n_valid; ++i) {
      px[i] = items[i].c[0], py[i] = items[i].c[1], pz[i] = items[i].c[2];
      pr[i] = items[i].r;
      if (filt) pmob[i] = items[i].movable;
      if (use_bits) {
        if (!dense_blks) pb->blks[i] = items[i].block;
        nwords += size_t((n_valid - i + 63) >> 6);
      } else
        plo[i] = items[i].lo;
    }
    auto eval_row = [&](int i, int m) {
      Real const ax = px[i], ay = py[i], az = pz[i], ar = pr[i],
                 *bx = px.data() + i, *by = py.data() + i, *bz = pz.data() + i,
                 *br = pr.data() + i;
      uint8_t* __restrict__ h = hb.data();
      for (int k = 0; k < m; ++k) {
        Real const dx = ax - bx[k], dy = ay - by[k], dz = az - bz[k],
                   t = ar + br[k] + reach;
        h[k] = (dx * dx + dy * dy + dz * dz < t * t) ? 1u : 0u;
      }
      if (filt && !pmob[i])
        for (int k = 0; k < m; ++k) h[k] &= pmob[i + k];
      for (int k = 0; use_aabb && k < m; ++k)
        if (h[k]
            && !sphere_aabb_hit(
                block_spheres[pi], items[i].block, items[i + k].block, reach))
          h[k] = 0;
    };

    if (use_bits) {
      pb->bits.resize(nwords);
      uint64_t* wp = pb->bits.data();
      int64_t cnt = 0;
      for (int i = 0; i < n_valid; ++i) {
        int const m = n_valid - i;
        eval_row(i, m);
        for (int k = 0; k < m; k += 64) {
          uint64_t w = 0;
          for (int b = 0, lim = std::min(64, m - k); b < lim; ++b)
            w |= uint64_t(hb[k + b]) << b;
          cnt += __builtin_popcountll(w), *wp++ = w;
        }
      }
      if (cnt == 0) pb->bits = {}, pb->blks = {};
      return cnt;
    }

    if (!dst_view && out) out->reserve(std::min<size_t>(inline_limit, nv * 8));
    Real sr = Real(0);
    for (int i = n_valid - 1; base_sweep && i >= 0; --i)
      suffix_r[i] = sr = std::max(sr, pr[i]);
    for (int i = 0; i < n_valid; ++i) {
      double const c = double(items[i].c[axis]), r = double(pr[i]),
                   ub = c + (r + d_reach) * (1.0 + er) + ed * std::abs(c);
      int j1 = i + 1;
      if (base_sweep)
        while (
            j1 < n_valid
            && !(Real(plo[j1]) - Real(plo[i]) >= pr[i] + suffix_r[j1] + reach))
          ++j1;
      else
        for (; j1 < n_valid && (!std::isfinite(ub) || plo[j1] <= ub); ++j1) {
        }
      int const m = j1 - i;
      eval_row(i, m);
      if (!dst_view && overflowed)
        for (int k = 0; k < m; ++k) hit_count += hb[k];
      else {
        uint16_t const ab = items[i].block;
        for (int k = 0; k < m; ++k)
          if (hb[k])
            emit(
                std::min(ab, items[i + k].block),
                std::max(ab, items[i + k].block));
      }
    }
    if (!sorted && hit_count > 1) {
      if (dst_view && dst_view->stride(0) == 1)
        std::sort(
            dst_view->data() + dst_off, dst_view->data() + dst_off + hit_count);
      else if (dst_view) {
        std::vector<Int> tmp(static_cast<size_t>(hit_count));
        for (int64_t i = 0; i < hit_count; ++i)
          tmp[i] = (*dst_view)[dst_off + i];
        std::sort(tmp.begin(), tmp.end());
        for (int64_t i = 0; i < hit_count; ++i)
          (*dst_view)[dst_off + i] = tmp[i];
      } else if (!overflowed)
        std::sort(out->begin(), out->end());
    }
    return hit_count;
  };

  bool const use_inline = !(np > 1024 && nb <= 16);
  std::vector<PoseBuf> pose_bufs(use_inline ? size_t(np) : 0);
  std::vector<int64_t> pose_offsets(size_t(np) + 1, 0);
  int64_t total = 0;
  auto dispatch = [&](auto&& fn) {
    LAUNCH_BOX_32;
    if (np == 1) return fn(0);
    Ops<Device::CPU>::template foreach_pose_workgroup<launch_t>(mgr, np, 1, fn);
  };
  dispatch([&](int p) {
    pose_offsets[p + 1] =
        build_pose(p, use_inline ? &pose_bufs[p] : nullptr, nullptr, 0);
  });
  pose_offsets[0] = 1;
  for (int p = 0; p < np; ++p)
    pose_offsets[p + 1] = 1 + (total += pose_offsets[p + 1]);
  auto dst = finalize_neighbor_output<Ops, Int>(prepare_out, total, &mgr);
  if (total == 0) return;
  bool const contig = dst.stride(0) == 1;
  dispatch([&](int p) {
    int64_t const off = pose_offsets[p], cnt = pose_offsets[p + 1] - off;
    if (cnt == 0) return;
    if (!use_inline) return void(build_pose(p, nullptr, &dst, off));
    auto& pb = pose_bufs[p];
    if (!pb.bits.empty()) {
      int const nv = pb.blks.empty() ? nb : int(pb.blks.size());
      uint16_t const* blks = pb.blks.empty() ? nullptr : pb.blks.data();
      uint64_t const* wp = pb.bits.data();
      Int* out_p = contig ? dst.data() + off : nullptr;
      int64_t cur = off, pose_base = int64_t(p) * n_pairs;
      for (int i = 0; i < nv; ++i) {
        int const ab = blks ? blks[i] : i, m = nv - i;
        int64_t const row = tri_candidate_id<int64_t>(pose_base, nb, ab, 0);
        for (int k = 0; k < m; k += 64) {
          uint64_t w = *wp++;
          if (out_p && w == ~uint64_t(0)) {
            for (int b = 0; b < 64; ++b)
              out_p[b] =
                  static_cast<Int>(row + (blks ? blks[i + k + b] : i + k + b));
            out_p += 64;
          } else
            for (; w; w &= w - 1) {
              int const j = i + k + __builtin_ctzll(w);
              Int const id = static_cast<Int>(row + (blks ? blks[j] : j));
              out_p ? (*out_p++ = id) : (dst[cur++] = id);
            }
        }
      }
      return pb.bits = {}, pb.blks = {}, void();
    }
    if (int64_t(pb.hits.size()) < cnt)
      return void(build_pose(p, nullptr, &dst, off));
    if (contig)
      std::memcpy(
          dst.data() + off, pb.hits.data(), pb.hits.size() * sizeof(Int));
    else
      for (int64_t i = 0; i < cnt; ++i) dst[off + i] = pb.hits[i];
    pb.hits = {};
  });
}

template <template <Device> class Ops, Device D, typename Real, typename Int>
struct detect_compact_block_neighbors {
  static void f(
      ContextManager& mgr,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Real, 3, D> block_spheres,
      TView<Int, 1, D> neighbor_indices,
      TView<Int, 2, D> movable_blocks,
      Real reach) {
    if constexpr (D == Device::CPU) {
      check_writable_neighbor_view(neighbor_indices);
      run_cpu_compact_block_neighbors<Ops, Real, Int>(
          mgr,
          pose_stack_block_type,
          block_spheres,
          movable_blocks,
          reach,
          [&](int64_t) { return neighbor_indices; },
          true);
    } else {
      bool const filter_frozen = movable_blocks.size(0) != 0,
                 use_aabb = block_spheres.size(2) >= 10 && reach > Real(0);
      auto const d = checked_neighbor_dims(pose_stack_block_type);
      int const max_n_blocks = d.max_n_blocks, n_pairs = d.n_pairs;
      check_writable_neighbor_view(neighbor_indices, d.capacity);
      // One workgroup per (pose, block1); skips frozen rows immediately.
      LAUNCH_BOX_128;
      int const n_rows = common::checked_dispatch_product(
          d.n_poses, max_n_blocks, "block-neighbor rows");
      auto detect_row = ([=] TMOL_DEVICE_FUNC(int cta) {
        CTA_LAUNCH_T_PARAMS;
        int const pose_ind = cta / max_n_blocks,
                  block_ind1 = cta % max_n_blocks;
        if (pose_stack_block_type[pose_ind][block_ind1] < 0
            || (filter_frozen && movable_blocks[pose_ind][block_ind1] == 0))
          return;
        auto const s1 = block_spheres[pose_ind][block_ind1];
        Real const x1 = s1[0], y1 = s1[1], z1 = s1[2], r1 = s1[3];
        int64_t const pose_base = int64_t(pose_ind) * n_pairs;
        int const b2_start = filter_frozen ? 0 : block_ind1;
        auto scan_b2 = ([&] TMOL_DEVICE_FUNC(int tid) {
          for (int b2 = b2_start + tid; b2 < max_n_blocks; b2 += nt) {
            if (pose_stack_block_type[pose_ind][b2] < 0
                || (filter_frozen && b2 < block_ind1
                    && movable_blocks[pose_ind][b2] != 0))
              continue;
            auto const s2 = block_spheres[pose_ind][b2];
            Real const dx = x1 - s2[0], dy = y1 - s2[1], dz = z1 - s2[2],
                       thr = r1 + s2[3] + reach;
            if (dx * dx + dy * dy + dz * dz >= thr * thr
                || (use_aabb
                    && !sphere_aabb_hit(
                        block_spheres[pose_ind], block_ind1, b2, reach)))
              continue;
            int const lo = block_ind1 < b2 ? block_ind1 : b2,
                      hi = block_ind1 + b2 - lo;
            Int const candidate =
                tri_candidate_id<Int>(pose_base, max_n_blocks, lo, hi);
#ifdef __CUDA_ARCH__
            unsigned const mask = __activemask(), lane = threadIdx.x & 31u;
            int const count = __popc(mask), leader = __ffs(mask) - 1;
            Int base = 0;
            if (int(lane) == leader)
              base = accumulate<D, Int>::add(neighbor_indices[0], Int(count));
            base = __shfl_sync(mask, base, leader);
            neighbor_indices[base + __popc(mask & ((1u << lane) - 1u)) + 1] =
                candidate;
#else
            Int const output =
                accumulate<D, Int>::add(neighbor_indices[0], Int(1));
            neighbor_indices[output + 1] = candidate;
#endif
          }
        });
        Ops<D>::template for_each_in_workgroup<nt>(scan_b2);
      });
      Ops<D>::template foreach_workgroup<launch_t>(mgr, n_rows, detect_row);
      fill_device_neighbor_tail<Ops, D, Int>(mgr, neighbor_indices);
    }
  }
};

}  // namespace tmol::score::common::sphere_overlap
