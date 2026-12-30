#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/gen_coord.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.hh>
#include <tmol/score/lk_ball/potentials/lk_ball.hh>
#include <tmol/score/lk_ball/potentials/water.hh>

namespace tmol::score::gridscore::potentials {

namespace live_lk_ball_detail {

namespace math = tmol::portable::math;
using namespace lk_ball::potentials;

// The subitem is a water slot in stages 1/3 or a cell slab in stage 2.
struct WorkIdx {
  int pose, site, sub;
};

template <tmol::Device D>
TMOL_HOST_DEVICE_FUNC WorkIdx
decode_work(int work, int poses, int sites, int count) {
  if constexpr (D == tmol::Device::CUDA) {
    int const item = work / poses;
    return {work % poses, item / count, item % count};
  }
  int const item = work / count;
  return {item / sites, item % sites, work % count};
}

// The neighboring z cells in each xy slab occupy one contiguous range.
template <typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC bool slab_entries(
    LKBVec<Real, 3> const& xyz,
    Real cutoff,
    int slab,
    TView<Real, 1, D> origin,
    TView<Int, 1, D> dims,
    TView<Int, 1, D> offsets,
    Int& begin,
    Int& end) {
  if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0) return false;
  auto cell = [&](int a, int off, Int& out) -> bool {
    double const f =
        std::floor((double(xyz[a]) - double(origin[a])) / double(cutoff));
    constexpr double kMinInt = double(std::numeric_limits<Int>::min());
    constexpr double kMaxIntExcl =
        sizeof(Int) >= 8 ? 9223372036854775808.0
                         : double(int64_t(std::numeric_limits<Int>::max()) + 1);
    if (!(f >= kMinInt && f < kMaxIntExcl)) return false;
    Int const c = static_cast<Int>(f);
    Int const lo = a < 2 ? Int(-off) : Int(-1);
    Int const hi = a < 2 ? (dims[a] - Int(1)) - Int(off) : dims[2];
    if (c < lo || c > hi) return false;
    out = c + Int(off);
    return true;
  };
  Int x = 0, y = 0, z = 0;
  if (!cell(0, slab / 3 - 1, x) || !cell(1, slab % 3 - 1, y) || !cell(2, 0, z))
    return false;
  Int const xy = (x * dims[1] + y) * dims[2];
  begin = offsets[xy + (z > 0 ? z - 1 : 0)];
  end = offsets[xy + (z < dims[2] - 1 ? z + 2 : dims[2])];
  return begin < end;
}

// Pose-innermost SoA scratch: [n_polar, 4|12, 3, n_poses].
template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC LKBVec<Real, 3> load_water(
    TView<Real, 4, D> const& lw, int p, int s, int w) {
  return {lw[s][w][0][p], lw[s][w][1][p], lw[s][w][2][p]};
}

template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC void store_water(
    TView<Real, 4, D> const& lw,
    int p,
    int s,
    int w,
    LKBVec<Real, 3> const& v) {
  lw[s][w][0][p] = v[0];
  lw[s][w][1][p] = v[1];
  lw[s][w][2][p] = v[2];
}

template <tmol::Device D, typename Real>
TMOL_HOST_DEVICE_FUNC void add_d_water(
    TView<Real, 4, D> const& dlw,
    int p,
    int s,
    int cw,
    LKBVec<Real, 3> const& v) {
  common::accumulate<D, Real>::add(dlw[s][cw][0][p], v[0]);
  common::accumulate<D, Real>::add(dlw[s][cw][1][p], v[1]);
  common::accumulate<D, Real>::add(dlw[s][cw][2][p], v[2]);
}

template <bool NeedGrad, typename Real>
TMOL_HOST_DEVICE_FUNC lk_scalar_v_dv<Real> eval_exp_ramp(
    Real exp_sum, Real width) {
  if constexpr (NeedGrad) return lk_exp_ramp_V_dscale(exp_sum, width);
  return {lk_exp_ramp_V(exp_sum, width), Real(0)};
}

template <bool NeedGrad, typename Real>
TMOL_HOST_DEVICE_FUNC lk_scalar_v_dv<Real> eval_bridge_angle(
    Real d2, Real wdist) {
  if constexpr (NeedGrad) return lk_bridge_angle_V_dV(d2, wdist);
  Real const ao = lkball_globals<Real>::angle_overlap_A2();
  Real const d = lk_bridge_base_delta(d2, wdist);
  return {math::abs(d) > ao ? Real(0) : lk_poly_ramp_V(d, ao), Real(0)};
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool can_bridge(LKBallTypeParams<Real> const& atom) {
  using namespace ljlk::potentials;
  return (ljlk_flag_bits(atom.flags)
          & (LJLK_FLAG_IS_DONOR | LJLK_FLAG_IS_ACCEPTOR))
         != 0u;
}

template <bool NeedGrad, tmol::Device D, typename Real>
auto make_lk_result(
    TPack<Real, 2, D> const& e, TPack<LKBVec<Real, 3>, 3, D> const& g) {
  if constexpr (NeedGrad)
    return std::make_tuple(e, g);
  else
    return e;
}

template <bool NeedGrad, typename Real, typename Int, tmol::Device D>
struct PairSums {
  using Real3 = LKBVec<Real, 3>;
  Real e0 = Real(0), e1 = Real(0), e2 = Real(0), e3 = Real(0);
  Real3 d0 = Real3::Zero(), d1 = Real3::Zero();
  Real3 d2 = Real3::Zero(), d3 = Real3::Zero();
  bool contributed = false, contributed_bridge = false;

  TMOL_HOST_DEVICE_FUNC Real accumulate_isotropic(
      LKBallTypeParams<Real> const& polar,
      LKBallTypeParams<Real> const& occluder,
      LKBallGlobalParams<Real> const& globals,
      Real3 const& diff,
      Real dist2,
      Real cutoff,
      Real3& d_iso_dL) {
    using namespace ljlk::potentials;
    Real const dist = math::sqrt(dist2);
    Real const sigma = lj_sigma<Real>(polar, occluder, globals);
    bool const is_cc =
        ((ljlk_flag_bits(polar.flags) & ljlk_flag_bits(occluder.flags))
         & LJLK_FLAG_IS_CARBON_LK)
        != 0u;
    // Match V/V_dV's rounded distance squared at spline boundaries.
    auto const lk_iso = lk_isotropic_pair<Real>::template eval<NeedGrad>(
        dist,
        dist * dist,
        Real(5),
        sigma,
        polar.lj_radius,
        occluder.lk_volume,
        polar.lk_coeff,
        polar.lk_inv_lambda2,
        cutoff,
        is_cc);
    e0 += lk_iso.V;
    if constexpr (NeedGrad) {
      d_iso_dL = dist == Real(0) ? Real3::Zero()
                                 : lk_iso.dV_ddist * (diff * (Real(1) / dist));
      d0 += d_iso_dL;
    }
    return lk_iso.V;
  }

  TMOL_HOST_DEVICE_FUNC void accumulate_bridge(
      int pose,
      Int polar_site,
      Int receptor_atom,
      Real3 const& diff,
      Real dist2,
      Real wdist,
      Real lk_iso_V,
      Real3 const& d_iso_dL,
      TView<Real, 4, D> lig_waters,
      TView<Real3, 2, D> rec_waters,
      TView<Real, 4, D> d_lig_waters) {
    ((void)diff, (void)d_iso_dL, (void)d_lig_waters);
    auto const ang = eval_bridge_angle<NeedGrad>(dist2, wdist);
    if (ang.V == Real(0)) return;
    Real const og = lkball_globals<Real>::overlap_gap_A2();
    Real const ow = lkball_globals<Real>::overlap_width_A2();
    int const ps = int(polar_site);
    Real b_exp_sum = Real(0);
    for (int wl = 0; wl < 4; ++wl) {
      Real3 const WL = load_water(lig_waters, pose, ps, wl);
      if (math::isnan(WL[0])) continue;
      for (int wr = 0; wr < 4; ++wr) {
        Real3 const WR = rec_waters[receptor_atom][wr];
        if (!math::isnan(WR[0]))
          b_exp_sum += math::fast_exp(-((WL - WR).squaredNorm() - og));
      }
    }
    auto const ov = eval_exp_ramp<NeedGrad>(b_exp_sum, ow);
    if (ov.V == Real(0)) return;
    contributed_bridge = true;
    Real const bridge_V = ov.V * ang.V;
    e2 += lk_iso_V * bridge_V;
    e3 += bridge_V * Real(0.5);
    if constexpr (NeedGrad) {
      Real3 const d_bridge_dL = (Real(2) * ov.V * ang.dV) * diff;
      d2 += d_iso_dL * bridge_V + lk_iso_V * d_bridge_dL;
      d3 += d_bridge_dL * Real(0.5);
      Real const w_dscale = ang.V * ov.dV;
      if (w_dscale == Real(0)) return;
      for (int wl = 0; wl < 4; ++wl) {
        Real3 const WL = load_water(lig_waters, pose, ps, wl);
        if (math::isnan(WL[0])) continue;
        Real3 dwl = Real3::Zero();
        for (int wr = 0; wr < 4; ++wr) {
          Real3 const WR = rec_waters[receptor_atom][wr];
          if (math::isnan(WR[0])) continue;
          Real3 const dw = WL - WR;
          dwl += math::fast_exp(-(dw.squaredNorm() - og)) * dw;
        }
        dwl = w_dscale * dwl;
        add_d_water<D>(d_lig_waters, pose, ps, 4 + wl, lk_iso_V * dwl);
        add_d_water<D>(d_lig_waters, pose, ps, 8 + wl, Real(0.5) * dwl);
      }
    }
  }

  TMOL_HOST_DEVICE_FUNC void flush(
      int pose,
      Int atom,
      TView<Real, 2, D> energies,
      TView<Real3, 3, D> gradients) const {
    ((void)atom, (void)gradients);
    if (!contributed) return;
    auto add = [&](int c, Real ev, Real3 const& dv) {
      common::accumulate<D, Real>::add(energies[pose][c], ev);
      if constexpr (NeedGrad)
        common::accumulate<D, Real3>::add(gradients[pose][c][atom], dv);
    };
    add(0, e0, d0);
    add(1, e1, d1);
    if (contributed_bridge) {
      add(2, e2, d2);
      add(3, e3, d3);
    }
  }
};

template <tmol::Device D, typename Real, typename Int>
struct Stage2Views {
  using Real3 = LKBVec<Real, 3>;
  int n_poses, n_tables, n_slabs;
  bool use_cell_list;
  TView<Real3, 2, D> lig_coords, rec_waters;
  TView<LKBallTypeParams<Real>, 2, D> lig_params;
  TView<Real3, 1, D> rec_coords;
  TView<LKBallTypeParams<Real>, 1, D> rec_params;
  TView<Real, 1, D> origin;
  TView<Int, 1, D> dims;
  TView<LKBallGlobalParams<Real>, 1, D> globals;
  TView<Real, 4, D> lig_waters, d_lig_waters;
  TView<Real, 2, D> energies;
  TView<Real3, 3, D> gradients;
};

inline bool fits_launch(int64_t n_poses, int64_t n_sites, int64_t mult) {
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  return mult > 0 && n_poses >= 0 && n_poses <= kMaxInt && n_sites >= 0
         && n_sites <= kMaxInt / mult
         && (n_sites == 0 || n_poses <= kMaxInt / (n_sites * mult));
}

template <
    bool PolarLigand,
    bool NeedGrad,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
void run_stage2(
    ContextManager& mgr,
    Stage2Views<D, Real, Int> const& st,
    TView<Int, 2, D> site_atoms,
    std::conditional_t<PolarLigand, TView<Int, 3, D>, TView<Int, 2, D>>
        extra_table,
    TView<Int, 1, D> cell_offsets,
    TView<Int, 1, D> cell_indices) {
  using Real3 = LKBVec<Real, 3>;
  int64_t const n_sites_64 = site_atoms.size(1);
  if (n_sites_64 == 0) return;
  int const n_poses = st.n_poses, n_tables = st.n_tables, n_slabs = st.n_slabs;
  if (!fits_launch(n_poses, n_sites_64, n_slabs))
    throw std::runtime_error(
        "live LK-ball dimensions exceed kernel integer range");
  int const n_sites = int(n_sites_64);
  bool const use_cell_list = st.use_cell_list;
  auto const lig_coords = st.lig_coords, rec_waters = st.rec_waters;
  auto const lig_params = st.lig_params;
  auto const rec_coords = st.rec_coords;
  auto const rec_params = st.rec_params;
  auto const origin = st.origin;
  auto const dims = st.dims;
  auto const global_params = st.globals;
  auto const lig_waters = st.lig_waters, d_lig_waters = st.d_lig_waters;
  auto const energies = st.energies;
  auto const gradients = st.gradients;

  LAUNCH_BOX_128;
  auto evaluate = [=] TMOL_DEVICE_FUNC(int work) {
    ((void)gradients,
     (void)d_lig_waters,
     (void)extra_table,
     (void)lig_waters,
     (void)rec_params,
     (void)rec_waters);
    auto const [pose, site, slab] =
        decode_work<D>(work, n_poses, n_sites, n_slabs);
    int const table = pose % n_tables;
    Int const atom = site_atoms[table][site];
    if (atom < 0) return;
    Real3 const L = lig_coords[pose][atom];
    auto const globals = global_params[0];
    Real const cutoff = globals.distance_threshold;
    Int entry_begin = 0, entry_end = cell_indices.size(0);
    if (use_cell_list
        && !slab_entries(
            L,
            cutoff,
            slab,
            origin,
            dims,
            cell_offsets,
            entry_begin,
            entry_end))
      return;

    struct CpuWaterCache {
      Real3 w[4], dw[4];
      Real ew[4];
      bool valid[4] = {false, false, false, false};
    };
    struct EmptyCache {};
    std::conditional_t<
        PolarLigand && D == tmol::Device::CPU,
        CpuWaterCache,
        EmptyCache>
        wcache;
    if constexpr (PolarLigand) {
      bool has_w = false;
      for (int w = 0; w < 4; ++w) {
        if (extra_table[table][site][w] != 0
            && !math::isnan(lig_waters[site][w][0][pose])) {
          has_w = true;
          if constexpr (D == tmol::Device::CPU) {
            wcache.w[w] = load_water(lig_waters, pose, site, w);
            wcache.valid[w] = true;
          } else {
            break;
          }
        }
      }
      if (!has_w) return;
    }

    Real const cutoff2 = cutoff * cutoff;
    Real const rw = lkball_globals<Real>::ramp_width_A2();
    auto const lig = lig_params[table][atom];
    Int polar_site = Int(site);
    Real lig_d2_low = Real(0);
    bool lig_can_bridge = false;
    if constexpr (!PolarLigand) {
      polar_site = extra_table[table][atom];
      lig_d2_low = lk_d2_low(lig.lj_radius);
      lig_can_bridge = polar_site >= 0 && can_bridge(lig);
    }

    PairSums<NeedGrad, Real, Int, D> sums;
    for (Int entry = entry_begin; entry < entry_end; ++entry) {
      Int const receptor_atom = cell_indices[entry];
      Real3 const R = rec_coords[receptor_atom];
      Real3 const diff = L - R;
      Real const dist2 = diff.squaredNorm();
      if (dist2 >= cutoff2) continue;

      Real exp_sum = Real(0);
      Real3 d_J_acc = Real3::Zero();
      (void)d_J_acc;
      if constexpr (!PolarLigand) {
        bool rec_has_w = false;
        for (int w = 0; w < 4; ++w) {
          Real3 const W = rec_waters[receptor_atom][w];
          if (math::isnan(W[0])) continue;
          rec_has_w = true;
          Real3 const delta = L - W;
          Real const e = math::fast_exp(-(delta.squaredNorm() - lig_d2_low));
          exp_sum += e;
          if constexpr (NeedGrad) d_J_acc += e * delta;
        }
        if (!rec_has_w) continue;
      }

      sums.contributed = true;
      auto const rec = rec_params[receptor_atom];
      Real3 d_iso_dL = Real3::Zero();
      Real const lk_iso_V = sums.accumulate_isotropic(
          PolarLigand ? lig : rec,
          PolarLigand ? rec : lig,
          globals,
          diff,
          dist2,
          cutoff,
          d_iso_dL);
      Real const d2_low = PolarLigand ? lk_d2_low(rec.lj_radius) : Real(0);
      if constexpr (PolarLigand) {
        for (int w = 0; w < 4; ++w) {
          Real3 W;
          if constexpr (D == tmol::Device::CPU) {
            if (!wcache.valid[w]) continue;
            W = wcache.w[w];
          } else {
            W = load_water(lig_waters, pose, site, w);
            if (math::isnan(W[0])) continue;
          }
          Real3 const delta = R - W;
          Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
          exp_sum += e;
          if constexpr (NeedGrad && D == tmol::Device::CPU) {
            wcache.ew[w] = e;
            wcache.dw[w] = delta;
          }
        }
      }
      auto const frac = eval_exp_ramp<NeedGrad>(exp_sum, rw);
      sums.e1 += lk_iso_V * frac.V;
      if constexpr (NeedGrad) {
        if constexpr (PolarLigand) {
          sums.d1 += d_iso_dL * frac.V;
          if (frac.dV != Real(0)) {
            Real const scale_w = -lk_iso_V * frac.dV;
            for (int w = 0; w < 4; ++w) {
              if constexpr (D == tmol::Device::CPU) {
                if (!wcache.valid[w]) continue;
                add_d_water<D>(
                    d_lig_waters,
                    pose,
                    site,
                    w,
                    (scale_w * wcache.ew[w]) * wcache.dw[w]);
              } else {
                Real3 const W = load_water(lig_waters, pose, site, w);
                if (math::isnan(W[0])) continue;
                Real3 const delta = R - W;
                Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
                add_d_water<D>(
                    d_lig_waters, pose, site, w, (scale_w * e) * delta);
              }
            }
          }
        } else {
          sums.d1 += d_iso_dL * frac.V + (lk_iso_V * frac.dV) * d_J_acc;
        }
      }
      if (PolarLigand ? can_bridge(rec) : lig_can_bridge)
        sums.accumulate_bridge(
            pose,
            polar_site,
            receptor_atom,
            diff,
            dist2,
            globals.lkb_water_dist,
            lk_iso_V,
            d_iso_dL,
            lig_waters,
            rec_waters,
            d_lig_waters);
    }
    sums.flush(pose, atom, energies, gradients);
  };
  DeviceOps<D>::template forall_grouped<launch_t>(
      mgr, n_poses, n_sites * n_slabs, evaluate);
}

}  // namespace live_lk_ball_detail

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int,
    bool NeedGrad>
auto LiveLKBallDispatch<DeviceOps, D, Real, Int, NeedGrad>::forward(
    ContextManager& mgr,
    TView<LKBVec<Real, 3>, 2, D> ligand_coords,
    TView<lk_ball::potentials::LKBallTypeParams<Real>, 2, D> ligand_atom_params,
    TView<Int, 2, D> ligand_heavy_atoms,
    TView<Int, 2, D> ligand_polar_atoms,
    TView<Int, 2, D> ligand_atom_to_polar,
    TView<Int, 3, D> ligand_water_kinds,
    TView<Int, 4, D> ligand_water_atoms,
    TView<LKBVec<Real, 3>, 3, D> ligand_water_params,
    TView<Int, 3, D> ligand_water_is_ring,
    TView<LKBVec<Real, 3>, 1, D> receptor_coords,
    TView<lk_ball::potentials::LKBallTypeParams<Real>, 1, D> receptor_params,
    TView<LKBVec<Real, 3>, 2, D> receptor_waters,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Int, 1, D> receptor_cell_offsets,
    TView<Int, 1, D> receptor_cell_indices,
    TView<Int, 1, D> receptor_polar_cell_offsets,
    TView<Int, 1, D> receptor_polar_cell_indices,
    TView<lk_ball::potentials::LKBallGlobalParams<Real>, 1, D> global_params,
    bool use_cell_list)
    -> std::conditional_t<
        NeedGrad,
        std::tuple<TPack<Real, 2, D>, TPack<LKBVec<Real, 3>, 3, D>>,
        TPack<Real, 2, D>> {
  using namespace live_lk_ball_detail;
  using Real3 = LKBVec<Real, 3>;
  using common::accumulate;

  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  int64_t const n_poses64 = ligand_coords.size(0);
  int64_t const n_atoms64 = ligand_coords.size(1);
  int64_t const n_tables64 = ligand_atom_params.size(0);
  int64_t const n_heavy64 = ligand_heavy_atoms.size(1);
  int64_t const n_polar64 = ligand_polar_atoms.size(1);
  int64_t const n_slabs64 = use_cell_list ? 9 : 1;
  int64_t const polar_mult = n_slabs64 > 4 ? n_slabs64 : 4;
  if (n_atoms64 < 0 || n_atoms64 > kMaxInt || n_tables64 < 0
      || n_tables64 > kMaxInt || !fits_launch(n_poses64, n_polar64, polar_mult)
      || !fits_launch(n_poses64, n_heavy64, n_slabs64))
    throw std::runtime_error(
        "live LK-ball dimensions exceed kernel integer range");

  int const n_poses = int(n_poses64);
  int const n_atoms = int(n_atoms64);
  int const n_tables = int(n_tables64);
  int const n_ligand_polar = int(n_polar64);
  bool const build_sites = n_poses > 0 && n_atoms > 0 && n_ligand_polar > 0;

  auto energies_t = build_sites ? TPack<Real, 2, D>::empty({n_poses, 4})
                                : TPack<Real, 2, D>::zeros({n_poses, 4});
  auto gradients_t = NeedGrad ? TPack<Real3, 3, D>::zeros({n_poses, 4, n_atoms})
                              : TPack<Real3, 3, D>::empty({0, 0, 0});
  auto energies = energies_t.view;
  auto gradients = gradients_t.view;
  if (!n_poses || !n_atoms)
    return make_lk_result<NeedGrad>(energies_t, gradients_t);

  // Scratch buffers for precomputed ligand waters and water gradients
  // (channels 1=lkball, 2=lkbridge, 3=lkbridge_uncpl).
  auto ligand_waters_t =
      TPack<Real, 4, D>::empty({n_ligand_polar, 4, 3, n_poses});
  auto d_ligand_waters_t =
      NeedGrad ? TPack<Real, 4, D>::empty({n_ligand_polar, 12, 3, n_poses})
               : TPack<Real, 4, D>::empty({0, 0, 0, 0});
  auto ligand_waters = ligand_waters_t.view;
  auto d_ligand_waters = d_ligand_waters_t.view;

  LAUNCH_BOX_128;

  // Stage 1: Build each ligand water coordinate once.
  if (build_sites) {
    auto build_waters = [=] TMOL_DEVICE_FUNC(int work) {
      (void)d_ligand_waters;
      auto const [pose, polar_site, slot] =
          decode_work<D>(work, n_poses, n_ligand_polar, 4);
      if (polar_site == 0) energies[pose][slot] = Real(0);
      if constexpr (NeedGrad)
        for (int ch = 0; ch < 3; ++ch)
          store_water(
              d_ligand_waters, pose, polar_site, ch * 4 + slot, Real3::Zero());
      int const table = pose % n_tables;
      Int const atom = ligand_polar_atoms[table][polar_site];
      Int const kind =
          atom < 0 ? Int(0) : ligand_water_kinds[table][polar_site][slot];
      if (kind == 0) {
        Real const nan = math::quiet_nan<Real>();
        store_water(ligand_waters, pose, polar_site, slot, {nan, nan, nan});
        return;
      }
      auto const wa = ligand_water_atoms[table][polar_site][slot];
      Real3 const x0 = ligand_coords[pose][wa[0]],
                  x1 = ligand_coords[pose][wa[1]],
                  p = ligand_water_params[table][polar_site][slot];
      if (kind == 1) {
        store_water(
            ligand_waters,
            pose,
            polar_site,
            slot,
            build_don_water<Real>::V(x0, x1, p[0]));
        return;
      }
      store_water(
          ligand_waters,
          pose,
          polar_site,
          slot,
          build_acc_water<Real>::V(
              x0,
              x1,
              ligand_coords[pose][wa[2]],
              p[0],
              p[1],
              p[2],
              ligand_water_is_ring[table][polar_site][slot] != 0));
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_ligand_polar * 4, build_waters);
  }

  // Stage 2a (polar ligand vs receptor) and 2b (heavy ligand vs polar
  // receptor).
  Stage2Views<D, Real, Int> const st{
      n_poses,
      n_tables,
      use_cell_list ? 9 : 1,
      use_cell_list,
      ligand_coords,
      receptor_waters,
      ligand_atom_params,
      receptor_coords,
      receptor_params,
      cell_origin,
      cell_dims,
      global_params,
      ligand_waters,
      d_ligand_waters,
      energies,
      gradients};
  run_stage2<true, NeedGrad, DeviceOps>(
      mgr,
      st,
      ligand_polar_atoms,
      ligand_water_kinds,
      receptor_cell_offsets,
      receptor_cell_indices);
  run_stage2<false, NeedGrad, DeviceOps>(
      mgr,
      st,
      ligand_heavy_atoms,
      ligand_atom_to_polar,
      receptor_polar_cell_offsets,
      receptor_polar_cell_indices);

  // Stage 3: Propagate accumulated water gradients back to ligand atoms.
  if constexpr (NeedGrad) {
    if (n_ligand_polar > 0) {
      auto propagate_waters = [=] TMOL_DEVICE_FUNC(int work) {
        auto const wk = decode_work<D>(work, n_poses, n_ligand_polar, 4);
        int const pose = wk.pose, polar_site = wk.site, slot = wk.sub;
        int const table = pose % n_tables;
        if (ligand_polar_atoms[table][polar_site] < 0) return;
        Int const kind = ligand_water_kinds[table][polar_site][slot];
        if (kind == 0) return;

        Real3 dW[3];
        bool any_grad = false;
        for (int ch = 0; ch < 3; ++ch) {
          dW[ch] = load_water(d_ligand_waters, pose, polar_site, ch * 4 + slot);
          for (int axis = 0; axis < 3; ++axis)
            any_grad = any_grad || dW[ch][axis] != Real(0);
        }
        if (!any_grad) return;

        auto const wa = ligand_water_atoms[table][polar_site][slot];
        Int const a0 = wa[0], a1 = wa[1];
        Real3 const x0 = ligand_coords[pose][a0], x1 = ligand_coords[pose][a1];
        Real3 const p = ligand_water_params[table][polar_site][slot];
        auto add_g = [&](Int a, auto const& jac) {
          for (int ch = 0; ch < 3; ++ch)
            accumulate<D, Real3>::add(gradients[pose][ch + 1][a], jac * dW[ch]);
        };
        if (kind == 1) {
          auto const dw = build_don_water<Real>::dV(x0, x1, p[0]);
          add_g(a0, dw.dD);
          add_g(a1, dw.dH);
          return;
        }
        Int const a2 = wa[2];
        auto const dw = build_acc_water<Real>::dV(
            x0,
            x1,
            ligand_coords[pose][a2],
            p[0],
            p[1],
            p[2],
            ligand_water_is_ring[table][polar_site][slot] != 0);
        add_g(a0, dw.dA);
        add_g(a1, dw.dB);
        add_g(a2, dw.dB0);
      };
      DeviceOps<D>::template forall_grouped<launch_t>(
          mgr, n_poses, n_ligand_polar * 4, propagate_waters);
    }
  }
  return make_lk_result<NeedGrad>(energies_t, gradients_t);
}

}  // namespace tmol::score::gridscore::potentials
