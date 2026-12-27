#pragma once

#include <cmath>
#include <limits>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/gen_coord.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.hh>
#include <tmol/score/lk_ball/potentials/lk_ball.hh>
#include <tmol/score/lk_ball/potentials/water.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace live_lk_ball_detail {

// The subitem is a water slot in stages 1/3 or a cell slab in stage 2.
template <tmol::Device D>
TMOL_HOST_DEVICE_FUNC void decode_work(
    int work,
    int poses,
    int sites,
    int count,
    int& pose,
    int& site,
    int& subitem) {
  if constexpr (D == tmol::Device::CUDA) {
    pose = work % poses;
    int const item = work / poses;
    site = item / count;
    subitem = item % count;
  } else {
    subitem = work % count;
    int const item = work / count;
    pose = item / sites;
    site = item % sites;
  }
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
  double const cw = static_cast<double>(cutoff);
  Int const x =
      static_cast<Int>(std::floor(
          (static_cast<double>(xyz[0]) - static_cast<double>(origin[0])) / cw))
      + (slab / 3 - 1);
  Int const y =
      static_cast<Int>(std::floor(
          (static_cast<double>(xyz[1]) - static_cast<double>(origin[1])) / cw))
      + (slab % 3 - 1);
  if (x < 0 || x >= dims[0] || y < 0 || y >= dims[1]) return false;
  Int const z = static_cast<Int>(std::floor(
      (static_cast<double>(xyz[2]) - static_cast<double>(origin[2])) / cw));
  if (z < -1 || z > dims[2]) return false;
  Int const xy = (x * dims[1] + y) * dims[2];
  begin = offsets[xy + (z > 0 ? z - 1 : 0)];
  end = offsets[xy + (z < dims[2] - 1 ? z + 2 : dims[2])];
  return begin < end;
}

// Pose-innermost SoA helpers for internal scratch buffers:
//   ligand_waters:   [n_polar, 4, 3, n_poses]
//   d_ligand_waters: [n_polar, 3 * 4, 3, n_poses]
// Adjacent CUDA lanes process consecutive poses for the same (polar_site,
// slot), so stride-1 pose indexing turns 32-sector scatters into coalesced
// 4-sector I/O.
template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC LKBVec<Real, 3> load_water(
    TView<Real, 4, D> const& lw, int pose, int polar_site, int w) {
  return LKBVec<Real, 3>{
      lw[polar_site][w][0][pose],
      lw[polar_site][w][1][pose],
      lw[polar_site][w][2][pose]};
}

template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC void store_water(
    TView<Real, 4, D> const& lw,
    int pose,
    int polar_site,
    int w,
    LKBVec<Real, 3> const& v) {
  lw[polar_site][w][0][pose] = v[0];
  lw[polar_site][w][1][pose] = v[1];
  lw[polar_site][w][2][pose] = v[2];
}

template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC void zero_d_water(
    TView<Real, 4, D> const& dlw, int pose, int polar_site, int w) {
  for (int ch = 0; ch < 3; ++ch) {
    int const cw = ch * 4 + w;
    dlw[polar_site][cw][0][pose] = Real(0);
    dlw[polar_site][cw][1][pose] = Real(0);
    dlw[polar_site][cw][2][pose] = Real(0);
  }
}

template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC LKBVec<Real, 3> load_d_water(
    TView<Real, 4, D> const& dlw, int pose, int polar_site, int ch, int w) {
  int const cw = ch * 4 + w;
  return LKBVec<Real, 3>{
      dlw[polar_site][cw][0][pose],
      dlw[polar_site][cw][1][pose],
      dlw[polar_site][cw][2][pose]};
}

template <tmol::Device D, typename Real>
TMOL_HOST_DEVICE_FUNC void add_d_water(
    TView<Real, 4, D> const& dlw,
    int pose,
    int polar_site,
    int ch,
    int w,
    LKBVec<Real, 3> const& v) {
  int const cw = ch * 4 + w;
  common::accumulate<D, Real>::add(dlw[polar_site][cw][0][pose], v[0]);
  common::accumulate<D, Real>::add(dlw[polar_site][cw][1][pose], v[1]);
  common::accumulate<D, Real>::add(dlw[polar_site][cw][2][pose], v[2]);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real lk_bridge_angle_V(Real dist2, Real lkb_water_dist) {
  Real const ao = lk_ball::potentials::lkball_globals<Real>::angle_overlap_A2();
  Real const base_delta =
      lk_ball::potentials::lk_bridge_base_delta(dist2, lkb_water_dist);
  if (tmol::portable::math::abs(base_delta) > ao) return Real(0);
  return lk_ball::potentials::lk_poly_ramp_V(base_delta, ao);
}

template <bool NeedGrad, typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC void accumulate_bridge_pair(
    int pose,
    Int polar_site,
    Int receptor_atom,
    LKBVec<Real, 3> const& diff,
    Real dist2,
    Real lkb_water_dist,
    Real lk_iso_V,
    LKBVec<Real, 3> const& d_iso_dL,
    TView<Real, 4, D> ligand_waters,
    TView<LKBVec<Real, 3>, 2, D> receptor_waters,
    TView<Real, 4, D> d_ligand_waters,
    bool& contributed_bridge,
    Real& e2,
    Real& e3,
    LKBVec<Real, 3>& d2,
    LKBVec<Real, 3>& d3) {
  using Real3 = LKBVec<Real, 3>;
  namespace math = tmol::portable::math;
  (void)diff;
  (void)d_iso_dL;
  (void)d_ligand_waters;
  (void)d2;
  (void)d3;

  Real angle_V = Real(0);
  Real angle_dV = Real(0);
  if constexpr (NeedGrad) {
    auto const angle =
        lk_ball::potentials::lk_bridge_angle_V_dV(dist2, lkb_water_dist);
    if (angle.V == Real(0)) return;
    angle_V = angle.V;
    angle_dV = angle.dV;
  } else {
    angle_V = lk_bridge_angle_V(dist2, lkb_water_dist);
    if (angle_V == Real(0)) return;
  }

  Real const og = lk_ball::potentials::lkball_globals<Real>::overlap_gap_A2();
  Real const ow = lk_ball::potentials::lkball_globals<Real>::overlap_width_A2();
  Real b_exp_sum = Real(0);
  for (int wl = 0; wl < 4; ++wl) {
    Real3 const WL = load_water(ligand_waters, pose, int(polar_site), wl);
    if (math::isnan(WL[0])) continue;
    for (int wr = 0; wr < 4; ++wr) {
      Real3 const WR = receptor_waters[receptor_atom][wr];
      if (math::isnan(WR[0])) continue;
      b_exp_sum += math::fast_exp(-((WL - WR).squaredNorm() - og));
    }
  }
  Real overlap_V = Real(0);
  Real overlap_dV = Real(0);
  if constexpr (NeedGrad) {
    auto const overlap =
        lk_ball::potentials::lk_exp_ramp_V_dscale(b_exp_sum, ow);
    if (overlap.V == Real(0)) return;
    overlap_V = overlap.V;
    overlap_dV = overlap.dV;
  } else {
    overlap_V = lk_ball::potentials::lk_exp_ramp_V(b_exp_sum, ow);
    if (overlap_V == Real(0)) return;
  }

  contributed_bridge = true;
  Real const bridge_V = overlap_V * angle_V;
  e2 += lk_iso_V * bridge_V;
  e3 += bridge_V * Real(0.5);
  if constexpr (NeedGrad) {
    Real3 const d_bridge_dL = (Real(2) * overlap_V * angle_dV) * diff;
    d2 += d_iso_dL * bridge_V + lk_iso_V * d_bridge_dL;
    d3 += d_bridge_dL * Real(0.5);
    Real const w_dscale = angle_V * overlap_dV;
    if (w_dscale != Real(0)) {
      for (int wl = 0; wl < 4; ++wl) {
        Real3 const WL = load_water(ligand_waters, pose, int(polar_site), wl);
        if (math::isnan(WL[0])) continue;
        Real3 dwl = Real3::Zero();
        for (int wr = 0; wr < 4; ++wr) {
          Real3 const WR = receptor_waters[receptor_atom][wr];
          if (math::isnan(WR[0])) continue;
          Real3 const dw = WL - WR;
          dwl += math::fast_exp(-(dw.squaredNorm() - og)) * dw;
        }
        dwl = w_dscale * dwl;
        add_d_water<D>(
            d_ligand_waters, pose, int(polar_site), 1, wl, lk_iso_V * dwl);
        add_d_water<D>(
            d_ligand_waters, pose, int(polar_site), 2, wl, Real(0.5) * dwl);
      }
    }
  }
}

template <bool NeedGrad, typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC void flush_pair_accumulators(
    int pose,
    Int atom,
    bool contributed,
    bool contributed_bridge,
    Real e0,
    Real e1,
    Real e2,
    Real e3,
    LKBVec<Real, 3> const& d0,
    LKBVec<Real, 3> const& d1,
    LKBVec<Real, 3> const& d2,
    LKBVec<Real, 3> const& d3,
    TView<Real, 2, D> energies,
    TView<LKBVec<Real, 3>, 3, D> gradients) {
  (void)atom;
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)gradients;
  if (!contributed) return;
  common::accumulate<D, Real>::add(energies[pose][0], e0);
  common::accumulate<D, Real>::add(energies[pose][1], e1);
  if constexpr (NeedGrad) {
    common::accumulate<D, LKBVec<Real, 3>>::add(gradients[pose][0][atom], d0);
    common::accumulate<D, LKBVec<Real, 3>>::add(gradients[pose][1][atom], d1);
  }
  if (contributed_bridge) {
    common::accumulate<D, Real>::add(energies[pose][2], e2);
    common::accumulate<D, Real>::add(energies[pose][3], e3);
    if constexpr (NeedGrad) {
      common::accumulate<D, LKBVec<Real, 3>>::add(gradients[pose][2][atom], d2);
      common::accumulate<D, LKBVec<Real, 3>>::add(gradients[pose][3][atom], d3);
    }
  }
}

template <
    bool NeedGrad,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
std::conditional_t<
    NeedGrad,
    std::tuple<TPack<Real, 2, D>, TPack<LKBVec<Real, 3>, 3, D>>,
    TPack<Real, 2, D>>
forward_impl(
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
    bool use_cell_list) {
  using lk_ball::potentials::build_acc_water;
  using lk_ball::potentials::build_don_water;
  using lk_ball::potentials::lk_d2_low;
  using lk_ball::potentials::lk_exp_ramp_V;
  using lk_ball::potentials::lk_exp_ramp_V_dscale;
  using lk_ball::potentials::lkball_globals;
  using lk_ball::potentials::LKBallTypeParams;
  using Real3 = LKBVec<Real, 3>;
  using common::accumulate;
  using ljlk::potentials::lj_sigma;
  using ljlk::potentials::lk_isotropic_pair;
  namespace math = tmol::portable::math;

  int const n_poses = ligand_coords.size(0);
  int const n_atoms = ligand_coords.size(1);
  // Ligand tables are [table pose, ...]; batch pose p reads row p % n_tables.
  // A site whose atom is -1 is one this pose's ligand does not have.
  int const n_tables = ligand_atom_params.size(0);
  int const n_ligand_heavy = ligand_heavy_atoms.size(1);
  int const n_ligand_polar = ligand_polar_atoms.size(1);
  bool const build_sites = n_atoms > 0 && n_ligand_polar > 0;
  auto energies_t = build_sites ? TPack<Real, 2, D>::empty({n_poses, 4})
                                : TPack<Real, 2, D>::zeros({n_poses, 4});
  auto gradients_t = NeedGrad ? TPack<Real3, 3, D>::zeros({n_poses, 4, n_atoms})
                              : TPack<Real3, 3, D>::empty({0, 0, 0});
  auto energies = energies_t.view;
  auto gradients = gradients_t.view;

  if (!n_poses || !n_atoms) {
    if constexpr (NeedGrad) {
      return std::make_tuple(energies_t, gradients_t);
    } else {
      return energies_t;
    }
  }

  // Scratch buffers for precomputed ligand waters and (when NeedGrad)
  // accumulated water gradients (channels 1=lkball, 2=lkbridge,
  // 3=lkbridge_uncpl; channel 0 lkball_iso has identically zero water
  // gradient). Stored pose-innermost SoA so CUDA warps read and write stride-1
  // across consecutive poses.
  auto ligand_waters_t =
      TPack<Real, 4, D>::empty({n_ligand_polar, 4, 3, n_poses});
  auto d_ligand_waters_t =
      NeedGrad ? TPack<Real, 4, D>::empty({n_ligand_polar, 12, 3, n_poses})
               : TPack<Real, 4, D>::empty({0, 0, 0, 0});
  auto ligand_waters = ligand_waters_t.view;
  auto d_ligand_waters = d_ligand_waters_t.view;

  LAUNCH_BOX_128;

  // Stage 1: Build each ligand water coordinate once (1 thread per water slot).
  if (build_sites) {
    auto build_waters = [=] TMOL_DEVICE_FUNC(int work) {
      (void)d_ligand_waters;
      int pose, polar_site, slot;
      decode_work<D>(work, n_poses, n_ligand_polar, 4, pose, polar_site, slot);
      if (polar_site == 0) energies[pose][slot] = Real(0);
      if constexpr (NeedGrad) {
        zero_d_water(d_ligand_waters, pose, polar_site, slot);
      }
      int const table = pose % n_tables;
      Int const atom = ligand_polar_atoms[table][polar_site];
      Int const kind =
          atom < 0 ? Int(0) : ligand_water_kinds[table][polar_site][slot];
      if (kind == 0) {
        Real const nan = math::quiet_nan<Real>();
        store_water(
            ligand_waters, pose, polar_site, slot, Real3{nan, nan, nan});
        return;
      }
      Real3 const xyz0 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][0]];
      Real3 const xyz1 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][1]];
      Real3 const parameters = ligand_water_params[table][polar_site][slot];
      if (kind == 1) {
        store_water(
            ligand_waters,
            pose,
            polar_site,
            slot,
            build_don_water<Real>::V(xyz0, xyz1, parameters[0]));
        return;
      }
      Real3 const xyz2 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][2]];
      store_water(
          ligand_waters,
          pose,
          polar_site,
          slot,
          build_acc_water<Real>::V(
              xyz0,
              xyz1,
              xyz2,
              parameters[0],
              parameters[1],
              parameters[2],
              ligand_water_is_ring[table][polar_site][slot] != 0));
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_ligand_polar * 4, build_waters);
  }

  // Stage 2a: Polar ligand atoms (desolvated I) vs nearby receptor atoms (J).
  if (n_ligand_polar > 0) {
    int const n_slabs = use_cell_list ? 9 : 1;
    auto evaluate_polar = [=] TMOL_DEVICE_FUNC(int work) {
      (void)gradients;
      (void)d_ligand_waters;
      int pose, polar_site, slab;
      decode_work<D>(
          work, n_poses, n_ligand_polar, n_slabs, pose, polar_site, slab);
      int const table = pose % n_tables;
      Int const atom = ligand_polar_atoms[table][polar_site];
      if (atom < 0) return;
      Real3 const L = ligand_coords[pose][atom];
      auto const globals = global_params[0];
      Real const cutoff = globals.distance_threshold;
      Int entry_begin = 0, entry_end = receptor_cell_indices.size(0);
      if (use_cell_list
          && !slab_entries(
              L,
              cutoff,
              slab,
              cell_origin,
              cell_dims,
              receptor_cell_offsets,
              entry_begin,
              entry_end)) {
        return;
      }
      bool has_w = false;
      Real3 lig_w[4];
      bool lig_w_valid[4] = {false, false, false, false};
      for (int w = 0; w < 4; ++w) {
        if (ligand_water_kinds[table][polar_site][w] != 0
            && !math::isnan(ligand_waters[polar_site][w][0][pose])) {
          has_w = true;
          if constexpr (D == tmol::Device::CPU) {
            lig_w[w] = load_water(ligand_waters, pose, polar_site, w);
            lig_w_valid[w] = true;
          } else {
            break;
          }
        }
      }
      if (!has_w) return;
      Real const cutoff2 = cutoff * cutoff;
      Real const rw = lkball_globals<Real>::ramp_width_A2();
      auto const lig = ligand_atom_params[table][atom];

      Real e0 = Real(0), e1 = Real(0), e2 = Real(0), e3 = Real(0);
      Real3 d0 = Real3::Zero(), d1 = Real3::Zero();
      Real3 d2 = Real3::Zero(), d3 = Real3::Zero();
      bool contributed = false;
      bool contributed_bridge = false;

      auto score_pair = [&] TMOL_DEVICE_FUNC(Int receptor_atom) {
        Real3 const R = receptor_coords[receptor_atom];
        Real3 const diff = L - R;
        Real const dist2 = diff.squaredNorm();
        if (dist2 >= cutoff2) return;
        contributed = true;

        auto const rec = receptor_params[receptor_atom];
        Real const dist = math::sqrt(dist2);
        Real const sigma = lj_sigma<Real>(lig, rec, globals);
        bool const is_cc_pair = ((ljlk::potentials::ljlk_flag_bits(lig.flags)
                                  & ljlk::potentials::ljlk_flag_bits(rec.flags))
                                 & ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
                                != 0u;
        Real lk_iso_V = Real(0);
        Real3 d_iso_dL = Real3::Zero();
        if constexpr (NeedGrad) {
          Real3 const d_dist_dL = diff * (Real(1) / dist);
          auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
              dist,
              Real(5),
              sigma,
              lig.lj_radius,
              rec.lk_volume,
              lig.lk_coeff,
              lig.lk_inv_lambda2,
              cutoff,
              is_cc_pair);
          lk_iso_V = lk_iso.V;
          d_iso_dL = lk_iso.dV_ddist * d_dist_dL;
          e0 += lk_iso_V;
          d0 += d_iso_dL;
        } else {
          lk_iso_V = lk_isotropic_pair<Real>::V(
              dist,
              Real(5),
              sigma,
              lig.lj_radius,
              rec.lk_volume,
              lig.lk_coeff,
              lig.lk_inv_lambda2,
              cutoff,
              is_cc_pair);
          e0 += lk_iso_V;
        }

        // Desolvation fraction of ligand polar I by receptor occluder J.
        Real const d2_low = lk_d2_low(rec.lj_radius);
        Real exp_sum = Real(0);
        Real ew[4];
        Real3 dw[4];
        for (int w = 0; w < 4; ++w) {
          Real3 W;
          if constexpr (D == tmol::Device::CPU) {
            if (!lig_w_valid[w]) continue;
            W = lig_w[w];
          } else {
            W = load_water(ligand_waters, pose, polar_site, w);
            if (math::isnan(W[0])) continue;
          }
          Real3 const delta = R - W;
          Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
          exp_sum += e;
          if constexpr (NeedGrad && D == tmol::Device::CPU) {
            ew[w] = e;
            dw[w] = delta;
          }
        }
        if constexpr (NeedGrad) {
          auto const frac = lk_exp_ramp_V_dscale(exp_sum, rw);
          e1 += lk_iso_V * frac.V;
          d1 += d_iso_dL * frac.V;
          if (frac.dV != Real(0)) {
            Real const scale_w = -lk_iso_V * frac.dV;
            for (int w = 0; w < 4; ++w) {
              if constexpr (D == tmol::Device::CPU) {
                if (!lig_w_valid[w]) continue;
                add_d_water<D>(
                    d_ligand_waters,
                    pose,
                    polar_site,
                    0,
                    w,
                    (scale_w * ew[w]) * dw[w]);
              } else {
                Real3 const W = load_water(ligand_waters, pose, polar_site, w);
                if (math::isnan(W[0])) continue;
                Real3 const delta = R - W;
                Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
                add_d_water<D>(
                    d_ligand_waters,
                    pose,
                    polar_site,
                    0,
                    w,
                    (scale_w * e) * delta);
              }
            }
          }
        } else {
          Real const frac_V = lk_exp_ramp_V(exp_sum, rw);
          e1 += lk_iso_V * frac_V;
        }

        // Bridge term when receptor atom is polar and base-atom distance fits.
        if ((ljlk::potentials::ljlk_flag_bits(rec.flags)
             & (ljlk::potentials::LJLK_FLAG_IS_DONOR
                | ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
            != 0u) {
          accumulate_bridge_pair<NeedGrad, Real, Int, D>(
              pose,
              Int(polar_site),
              receptor_atom,
              diff,
              dist2,
              globals.lkb_water_dist,
              lk_iso_V,
              d_iso_dL,
              ligand_waters,
              receptor_waters,
              d_ligand_waters,
              contributed_bridge,
              e2,
              e3,
              d2,
              d3);
        }
      };

      for (Int entry = entry_begin; entry < entry_end; ++entry) {
        score_pair(receptor_cell_indices[entry]);
      }

      flush_pair_accumulators<NeedGrad, Real, Int, D>(
          pose,
          atom,
          contributed,
          contributed_bridge,
          e0,
          e1,
          e2,
          e3,
          d0,
          d1,
          d2,
          d3,
          energies,
          gradients);
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_ligand_polar * n_slabs, evaluate_polar);
  }

  // Stage 2b: Heavy ligand atoms (occluder J) vs nearby receptor polar atoms
  // (I).
  if (n_ligand_heavy > 0) {
    int const n_slabs = use_cell_list ? 9 : 1;
    auto evaluate_heavy = [=] TMOL_DEVICE_FUNC(int work) {
      (void)gradients;
      (void)d_ligand_waters;
      int pose, heavy_site, slab;
      decode_work<D>(
          work, n_poses, n_ligand_heavy, n_slabs, pose, heavy_site, slab);
      int const table = pose % n_tables;
      Int const atom = ligand_heavy_atoms[table][heavy_site];
      if (atom < 0) return;
      Real3 const L = ligand_coords[pose][atom];
      auto const globals = global_params[0];
      Real const cutoff = globals.distance_threshold;
      Int entry_begin = 0, entry_end = receptor_polar_cell_indices.size(0);
      if (use_cell_list
          && !slab_entries(
              L,
              cutoff,
              slab,
              cell_origin,
              cell_dims,
              receptor_polar_cell_offsets,
              entry_begin,
              entry_end)) {
        return;
      }
      Int const polar_site = ligand_atom_to_polar[table][atom];
      Real const cutoff2 = cutoff * cutoff;
      Real const rw = lkball_globals<Real>::ramp_width_A2();
      auto const lig = ligand_atom_params[table][atom];
      Real const d2_low = lk_d2_low(lig.lj_radius);
      bool const lig_can_bridge =
          (polar_site >= 0)
          && ((ljlk::potentials::ljlk_flag_bits(lig.flags)
               & (ljlk::potentials::LJLK_FLAG_IS_DONOR
                  | ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
              != 0u);

      Real e0 = Real(0), e1 = Real(0), e2 = Real(0), e3 = Real(0);
      Real3 d0 = Real3::Zero(), d1 = Real3::Zero();
      Real3 d2 = Real3::Zero(), d3 = Real3::Zero();
      bool contributed = false;
      bool contributed_bridge = false;

      auto score_pair = [&] TMOL_DEVICE_FUNC(Int receptor_atom) {
        Real3 const R = receptor_coords[receptor_atom];
        Real3 const diff = L - R;
        Real const dist2 = diff.squaredNorm();
        if (dist2 >= cutoff2) return;

        // Desolvation of receptor polar I by ligand occluder J; also checks
        // whether receptor atom has any valid water sites.
        bool rec_has_w = false;
        Real exp_sum = Real(0);
        Real3 d_J_acc = Real3::Zero();
        for (int w = 0; w < 4; ++w) {
          Real3 const W = receptor_waters[receptor_atom][w];
          if (math::isnan(W[0])) continue;
          rec_has_w = true;
          Real3 const delta = L - W;
          Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
          exp_sum += e;
          if constexpr (NeedGrad) {
            d_J_acc += e * delta;
          }
        }
        if (!rec_has_w) return;
        contributed = true;

        auto const rec = receptor_params[receptor_atom];
        Real const dist = math::sqrt(dist2);
        Real const sigma = lj_sigma<Real>(rec, lig, globals);
        bool const is_cc_pair = ((ljlk::potentials::ljlk_flag_bits(rec.flags)
                                  & ljlk::potentials::ljlk_flag_bits(lig.flags))
                                 & ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
                                != 0u;
        Real lk_iso_V = Real(0);
        Real3 d_iso_dL = Real3::Zero();
        if constexpr (NeedGrad) {
          Real3 const d_dist_dL = diff * (Real(1) / dist);
          auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
              dist,
              Real(5),
              sigma,
              rec.lj_radius,
              lig.lk_volume,
              rec.lk_coeff,
              rec.lk_inv_lambda2,
              cutoff,
              is_cc_pair);
          lk_iso_V = lk_iso.V;
          d_iso_dL = lk_iso.dV_ddist * d_dist_dL;
          e0 += lk_iso_V;
          d0 += d_iso_dL;
          auto const frac = lk_exp_ramp_V_dscale(exp_sum, rw);
          e1 += lk_iso_V * frac.V;
          d1 += d_iso_dL * frac.V + (lk_iso_V * frac.dV) * d_J_acc;
        } else {
          lk_iso_V = lk_isotropic_pair<Real>::V(
              dist,
              Real(5),
              sigma,
              rec.lj_radius,
              lig.lk_volume,
              rec.lk_coeff,
              rec.lk_inv_lambda2,
              cutoff,
              is_cc_pair);
          e0 += lk_iso_V;
          Real const frac_V = lk_exp_ramp_V(exp_sum, rw);
          e1 += lk_iso_V * frac_V;
        }

        // Bridge term when ligand atom is also polar and base distance fits.
        if (lig_can_bridge) {
          accumulate_bridge_pair<NeedGrad, Real, Int, D>(
              pose,
              polar_site,
              receptor_atom,
              diff,
              dist2,
              globals.lkb_water_dist,
              lk_iso_V,
              d_iso_dL,
              ligand_waters,
              receptor_waters,
              d_ligand_waters,
              contributed_bridge,
              e2,
              e3,
              d2,
              d3);
        }
      };

      for (Int entry = entry_begin; entry < entry_end; ++entry) {
        score_pair(receptor_polar_cell_indices[entry]);
      }

      flush_pair_accumulators<NeedGrad, Real, Int, D>(
          pose,
          atom,
          contributed,
          contributed_bridge,
          e0,
          e1,
          e2,
          e3,
          d0,
          d1,
          d2,
          d3,
          energies,
          gradients);
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_ligand_heavy * n_slabs, evaluate_heavy);
  }

  // Stage 3: Propagate accumulated water gradients back to ligand atoms once
  // per water slot (1 thread per pose/polar_site/slot).
  if (NeedGrad && n_ligand_polar > 0) {
    auto propagate_waters = [=] TMOL_DEVICE_FUNC(int work) {
      int pose, polar_site, slot;
      decode_work<D>(work, n_poses, n_ligand_polar, 4, pose, polar_site, slot);
      int const table = pose % n_tables;
      if (ligand_polar_atoms[table][polar_site] < 0) return;
      Int const kind = ligand_water_kinds[table][polar_site][slot];
      if (kind == 0) return;

      Real3 const dW1 =
          load_d_water(d_ligand_waters, pose, polar_site, 0, slot);
      Real3 const dW2 =
          load_d_water(d_ligand_waters, pose, polar_site, 1, slot);
      Real3 const dW3 =
          load_d_water(d_ligand_waters, pose, polar_site, 2, slot);
      bool const any_grad =
          (dW1[0] != Real(0) || dW1[1] != Real(0) || dW1[2] != Real(0)
           || dW2[0] != Real(0) || dW2[1] != Real(0) || dW2[2] != Real(0)
           || dW3[0] != Real(0) || dW3[1] != Real(0) || dW3[2] != Real(0));
      if (!any_grad) return;

      Int const atom0 = ligand_water_atoms[table][polar_site][slot][0];
      Int const atom1 = ligand_water_atoms[table][polar_site][slot][1];
      Real3 const xyz0 = ligand_coords[pose][atom0];
      Real3 const xyz1 = ligand_coords[pose][atom1];
      Real3 const parameters = ligand_water_params[table][polar_site][slot];
      if (kind == 1) {
        auto const dw = build_don_water<Real>::dV(xyz0, xyz1, parameters[0]);
        accumulate<D, Real3>::add(gradients[pose][1][atom0], dw.dD * dW1);
        accumulate<D, Real3>::add(gradients[pose][1][atom1], dw.dH * dW1);
        accumulate<D, Real3>::add(gradients[pose][2][atom0], dw.dD * dW2);
        accumulate<D, Real3>::add(gradients[pose][2][atom1], dw.dH * dW2);
        accumulate<D, Real3>::add(gradients[pose][3][atom0], dw.dD * dW3);
        accumulate<D, Real3>::add(gradients[pose][3][atom1], dw.dH * dW3);
        return;
      }
      Int const atom2 = ligand_water_atoms[table][polar_site][slot][2];
      Real3 const xyz2 = ligand_coords[pose][atom2];
      auto const dw = build_acc_water<Real>::dV(
          xyz0,
          xyz1,
          xyz2,
          parameters[0],
          parameters[1],
          parameters[2],
          ligand_water_is_ring[table][polar_site][slot] != 0);
      accumulate<D, Real3>::add(gradients[pose][1][atom0], dw.dA * dW1);
      accumulate<D, Real3>::add(gradients[pose][1][atom1], dw.dB * dW1);
      accumulate<D, Real3>::add(gradients[pose][1][atom2], dw.dB0 * dW1);
      accumulate<D, Real3>::add(gradients[pose][2][atom0], dw.dA * dW2);
      accumulate<D, Real3>::add(gradients[pose][2][atom1], dw.dB * dW2);
      accumulate<D, Real3>::add(gradients[pose][2][atom2], dw.dB0 * dW2);
      accumulate<D, Real3>::add(gradients[pose][3][atom0], dw.dA * dW3);
      accumulate<D, Real3>::add(gradients[pose][3][atom1], dw.dB * dW3);
      accumulate<D, Real3>::add(gradients[pose][3][atom2], dw.dB0 * dW3);
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_ligand_polar * 4, propagate_waters);
  }
  if constexpr (NeedGrad) {
    return std::make_tuple(energies_t, gradients_t);
  } else {
    return energies_t;
  }
}

}  // namespace live_lk_ball_detail

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
auto LiveLKBallDispatch<DeviceOps, D, Real, Int>::forward(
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
    -> std::tuple<TPack<Real, 2, D>, TPack<LKBVec<Real, 3>, 3, D>> {
  return live_lk_ball_detail::forward_impl<true, DeviceOps, D, Real, Int>(
      mgr,
      ligand_coords,
      ligand_atom_params,
      ligand_heavy_atoms,
      ligand_polar_atoms,
      ligand_atom_to_polar,
      ligand_water_kinds,
      ligand_water_atoms,
      ligand_water_params,
      ligand_water_is_ring,
      receptor_coords,
      receptor_params,
      receptor_waters,
      cell_origin,
      cell_dims,
      receptor_cell_offsets,
      receptor_cell_indices,
      receptor_polar_cell_offsets,
      receptor_polar_cell_indices,
      global_params,
      use_cell_list);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
auto LiveLKBallDispatch<DeviceOps, D, Real, Int>::forward_energy(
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
    bool use_cell_list) -> TPack<Real, 2, D> {
  return live_lk_ball_detail::forward_impl<false, DeviceOps, D, Real, Int>(
      mgr,
      ligand_coords,
      ligand_atom_params,
      ligand_heavy_atoms,
      ligand_polar_atoms,
      ligand_atom_to_polar,
      ligand_water_kinds,
      ligand_water_atoms,
      ligand_water_params,
      ligand_water_is_ring,
      receptor_coords,
      receptor_params,
      receptor_waters,
      cell_origin,
      cell_dims,
      receptor_cell_offsets,
      receptor_cell_indices,
      receptor_polar_cell_offsets,
      receptor_polar_cell_indices,
      global_params,
      use_cell_list);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
