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

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real square(Real x) {
  return x * x;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void lk_fraction_scalar(
    Real exp_sum, Real& frac, Real& deriv_scale) {
  namespace math = tmol::portable::math;
  Real const rw = lk_ball::potentials::lkball_globals<Real>::ramp_width_A2();
  if (exp_sum >= Real(1)) {
    frac = Real(1);
    deriv_scale = Real(0);
    return;
  }
  if (exp_sum <= math::fast_exp(-rw)) {
    frac = Real(0);
    deriv_scale = Real(0);
    return;
  }
  Real const wted = -math::fast_log(exp_sum);
  Real const rw2 = rw * rw;
  Real const wted2 = wted * wted;
  frac = square(Real(1) - wted2 / rw2);
  Real const dfrac = Real(-4) * wted * (rw2 - wted2) / (rw2 * rw2);
  deriv_scale = Real(2) * dfrac / exp_sum;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool lk_bridge_angle(
    Real dist2,
    Real lkb_water_dist,
    Real& anglefrac,
    Real& d_anglefrac_d_base_delta) {
  namespace math = tmol::portable::math;
  Real const ao = lk_ball::potentials::lkball_globals<Real>::angle_overlap_A2();
  Real const target_len2 =
      (Real(8) / Real(3)) * lkb_water_dist * lkb_water_dist;
  Real const base_delta = dist2 - target_len2;
  if (math::abs(base_delta) > ao) return false;
  Real const ao2 = ao * ao;
  Real const bd2 = base_delta * base_delta;
  anglefrac = square(Real(1) - bd2 / ao2);
  d_anglefrac_d_base_delta =
      math::abs(base_delta) > Real(0)
          ? Real(-4) * base_delta * (ao2 - bd2) / (ao2 * ao2)
          : Real(0);
  return true;
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool lk_bridge_overlap(
    Real exp_sum, Real anglefrac, Real& overlapfrac, Real& water_deriv_scale) {
  namespace math = tmol::portable::math;
  Real const ow = lk_ball::potentials::lkball_globals<Real>::overlap_width_A2();
  if (exp_sum <= math::fast_exp(-ow)) {
    return false;
  }
  if (exp_sum >= Real(1)) {
    overlapfrac = Real(1);
    water_deriv_scale = Real(0);
    return true;
  }
  Real const wted = -math::fast_log(exp_sum);
  Real const ow2 = ow * ow;
  Real const wted2 = wted * wted;
  overlapfrac = square(Real(1) - wted2 / ow2);
  Real const d_overlap = Real(-4) * wted * (ow2 - wted2) / (ow2 * ow2);
  water_deriv_scale =
      exp_sum != Real(0) ? Real(2) * anglefrac * d_overlap / exp_sum : Real(0);
  return true;
}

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
  namespace math = tmol::portable::math;
  Int const x = static_cast<Int>(math::floor((xyz[0] - origin[0]) / cutoff))
                + (slab / 3 - 1);
  Int const y = static_cast<Int>(math::floor((xyz[1] - origin[1]) / cutoff))
                + (slab % 3 - 1);
  if (x < 0 || x >= dims[0] || y < 0 || y >= dims[1]) return false;
  Int const z = static_cast<Int>(math::floor((xyz[2] - origin[2]) / cutoff));
  if (z < -1 || z > dims[2]) return false;
  Int const xy = (x * dims[1] + y) * dims[2];
  begin = offsets[xy + (z > 0 ? z - 1 : 0)];
  end = offsets[xy + (z < dims[2] - 1 ? z + 2 : dims[2])];
  return begin < end;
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
    TView<Int, 1, D> receptor_polar_atoms,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Int, 1, D> receptor_cell_offsets,
    TView<Int, 1, D> receptor_cell_indices,
    TView<Int, 1, D> receptor_polar_cell_offsets,
    TView<Int, 1, D> receptor_polar_cell_indices,
    TView<lk_ball::potentials::LKBallGlobalParams<Real>, 1, D> global_params,
    bool use_cell_list)
    -> std::tuple<TPack<Real, 2, D>, TPack<LKBVec<Real, 3>, 3, D>> {
  using lk_ball::potentials::build_acc_water;
  using lk_ball::potentials::build_don_water;
  using lk_ball::potentials::lkball_globals;
  using lk_ball::potentials::LKBallTypeParams;
  using Real3 = LKBVec<Real, 3>;
  using common::accumulate;
  using ljlk::potentials::lj_sigma;
  using ljlk::potentials::lk_isotropic_pair;
  namespace math = tmol::portable::math;
  using namespace live_lk_ball_detail;

  (void)receptor_polar_atoms;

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
  auto gradients_t = TPack<Real3, 3, D>::zeros({n_poses, 4, n_atoms});
  auto energies = energies_t.view;
  auto gradients = gradients_t.view;

  if (!n_poses || !n_atoms) return std::make_tuple(energies_t, gradients_t);

  // Scratch buffers for precomputed ligand waters and accumulated water
  // gradients (channels 1=lkball, 2=lkbridge, 3=lkbridge_uncpl; channel 0
  // lkball_iso has identically zero water gradient).
  auto ligand_waters_t =
      TPack<Real3, 3, D>::empty({n_poses, n_ligand_polar, 4});
  auto d_ligand_waters_t =
      TPack<Real3, 4, D>::empty({n_poses, n_ligand_polar, 3, 4});
  auto ligand_waters = ligand_waters_t.view;
  auto d_ligand_waters = d_ligand_waters_t.view;

  LAUNCH_BOX_128;

  // Stage 1: Build each ligand water coordinate once (1 thread per water slot).
  if (build_sites) {
    auto build_waters = [=] TMOL_DEVICE_FUNC(int work) {
      int pose, polar_site, slot;
      decode_work<D>(work, n_poses, n_ligand_polar, 4, pose, polar_site, slot);
      if (polar_site == 0) energies[pose][slot] = Real(0);
      d_ligand_waters[pose][polar_site][0][slot] = Real3::Zero();
      d_ligand_waters[pose][polar_site][1][slot] = Real3::Zero();
      d_ligand_waters[pose][polar_site][2][slot] = Real3::Zero();
      int const table = pose % n_tables;
      Int const atom = ligand_polar_atoms[table][polar_site];
      Int const kind =
          atom < 0 ? Int(0) : ligand_water_kinds[table][polar_site][slot];
      if (kind == 0) {
        Real const nan = math::quiet_nan<Real>();
        ligand_waters[pose][polar_site][slot] = Real3{nan, nan, nan};
        return;
      }
      Real3 const xyz0 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][0]];
      Real3 const xyz1 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][1]];
      Real3 const parameters = ligand_water_params[table][polar_site][slot];
      if (kind == 1) {
        ligand_waters[pose][polar_site][slot] =
            build_don_water<Real>::V(xyz0, xyz1, parameters[0]);
        return;
      }
      Real3 const xyz2 =
          ligand_coords[pose][ligand_water_atoms[table][polar_site][slot][2]];
      ligand_waters[pose][polar_site][slot] = build_acc_water<Real>::V(
          xyz0,
          xyz1,
          xyz2,
          parameters[0],
          parameters[1],
          parameters[2],
          ligand_water_is_ring[table][polar_site][slot] != 0);
    };
    DeviceOps<D>::template forall<launch_t>(
        mgr, n_poses * n_ligand_polar * 4, build_waters);
  }

  // Stage 2a: Polar ligand atoms (desolvated I) vs nearby receptor atoms (J).
  if (n_ligand_polar > 0) {
    int const n_slabs = use_cell_list ? 9 : 1;
    auto evaluate_polar = [=] TMOL_DEVICE_FUNC(int work) {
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
      for (int w = 0; w < 4; ++w) {
        if (ligand_water_kinds[table][polar_site][w] != 0
            && !math::isnan(ligand_waters[pose][polar_site][w][0])) {
          has_w = true;
          break;
        }
      }
      if (!has_w) return;
      Real const cutoff2 = cutoff * cutoff;
      Real const rw = lkball_globals<Real>::ramp_width_A2();
      Real const og = lkball_globals<Real>::overlap_gap_A2();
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
        Real3 const d_dist_dL = diff * (Real(1) / dist);
        Real const sigma = lj_sigma<Real>(lig, rec, globals);
        auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
            dist,
            Real(5),
            sigma,
            lig.lj_radius,
            rec.lk_volume,
            lig.lk_coeff,
            lig.lk_inv_lambda2,
            cutoff,
            ((ljlk::potentials::ljlk_flag_bits(lig.flags)
              & ljlk::potentials::ljlk_flag_bits(rec.flags))
             & ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
                != 0u);
        Real3 const d_iso_dL = lk_iso.dV_ddist * d_dist_dL;
        e0 += lk_iso.V;
        d0 += d_iso_dL;

        // Desolvation fraction of ligand polar I by receptor occluder J.
        Real d2_low = square(Real(1.4) + rec.lj_radius) - rw;
        if (d2_low < Real(0)) d2_low = Real(0);
        Real exp_sum = Real(0);
        for (int w = 0; w < 4; ++w) {
          Real3 const W = ligand_waters[pose][polar_site][w];
          if (math::isnan(W[0])) continue;
          Real3 const delta = R - W;
          exp_sum += math::fast_exp(-(delta.squaredNorm() - d2_low));
        }
        Real frac_V, frac_dscale;
        lk_fraction_scalar<Real>(exp_sum, frac_V, frac_dscale);
        e1 += lk_iso.V * frac_V;
        d1 += d_iso_dL * frac_V;
        if (frac_dscale != Real(0)) {
          Real const scale_w = -lk_iso.V * frac_dscale;
          for (int w = 0; w < 4; ++w) {
            Real3 const W = ligand_waters[pose][polar_site][w];
            if (math::isnan(W[0])) continue;
            Real3 const delta = R - W;
            Real const e = math::fast_exp(-(delta.squaredNorm() - d2_low));
            accumulate<D, Real3>::add(
                d_ligand_waters[pose][polar_site][0][w], (scale_w * e) * delta);
          }
        }

        // Bridge term when receptor atom is polar and base-atom distance fits.
        if ((ljlk::potentials::ljlk_flag_bits(rec.flags)
             & (ljlk::potentials::LJLK_FLAG_IS_DONOR
                | ljlk::potentials::LJLK_FLAG_IS_ACCEPTOR))
            != 0u) {
          Real anglefrac, d_angle;
          if (lk_bridge_angle<Real>(
                  dist2, globals.lkb_water_dist, anglefrac, d_angle)) {
            Real b_exp_sum = Real(0);
            for (int wi = 0; wi < 4; ++wi) {
              Real3 const WI = ligand_waters[pose][polar_site][wi];
              if (math::isnan(WI[0])) continue;
              for (int wj = 0; wj < 4; ++wj) {
                Real3 const WJ = receptor_waters[receptor_atom][wj];
                if (math::isnan(WJ[0])) continue;
                Real const d2_d = (WI - WJ).squaredNorm() - og;
                b_exp_sum += math::fast_exp(-d2_d);
              }
            }
            Real overlapfrac, w_dscale;
            if (lk_bridge_overlap<Real>(
                    b_exp_sum, anglefrac, overlapfrac, w_dscale)) {
              contributed_bridge = true;
              Real const bridge_V = overlapfrac * anglefrac;
              Real3 const d_bridge_dL =
                  (Real(2) * overlapfrac * d_angle) * diff;
              e2 += lk_iso.V * bridge_V;
              e3 += bridge_V * Real(0.5);
              d2 += d_iso_dL * bridge_V + lk_iso.V * d_bridge_dL;
              d3 += d_bridge_dL * Real(0.5);
              if (w_dscale != Real(0)) {
                for (int wi = 0; wi < 4; ++wi) {
                  Real3 const WI = ligand_waters[pose][polar_site][wi];
                  if (math::isnan(WI[0])) continue;
                  Real3 dwi = Real3::Zero();
                  for (int wj = 0; wj < 4; ++wj) {
                    Real3 const WJ = receptor_waters[receptor_atom][wj];
                    if (math::isnan(WJ[0])) continue;
                    Real3 const dw = WI - WJ;
                    Real const e = math::fast_exp(-(dw.squaredNorm() - og));
                    dwi += e * dw;
                  }
                  dwi = w_dscale * dwi;
                  accumulate<D, Real3>::add(
                      d_ligand_waters[pose][polar_site][1][wi], lk_iso.V * dwi);
                  accumulate<D, Real3>::add(
                      d_ligand_waters[pose][polar_site][2][wi],
                      Real(0.5) * dwi);
                }
              }
            }
          }
        }
      };

      for (Int entry = entry_begin; entry < entry_end; ++entry) {
        score_pair(receptor_cell_indices[entry]);
      }

      if (!contributed) return;
      accumulate<D, Real>::add(energies[pose][0], e0);
      accumulate<D, Real>::add(energies[pose][1], e1);
      accumulate<D, Real3>::add(gradients[pose][0][atom], d0);
      accumulate<D, Real3>::add(gradients[pose][1][atom], d1);
      if (contributed_bridge) {
        accumulate<D, Real>::add(energies[pose][2], e2);
        accumulate<D, Real>::add(energies[pose][3], e3);
        accumulate<D, Real3>::add(gradients[pose][2][atom], d2);
        accumulate<D, Real3>::add(gradients[pose][3][atom], d3);
      }
    };
    DeviceOps<D>::template forall<launch_t>(
        mgr, n_poses * n_ligand_polar * n_slabs, evaluate_polar);
  }

  // Stage 2b: Heavy ligand atoms (occluder J) vs nearby receptor polar atoms
  // (I).
  if (n_ligand_heavy > 0) {
    int const n_slabs = use_cell_list ? 9 : 1;
    auto evaluate_heavy = [=] TMOL_DEVICE_FUNC(int work) {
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
      Real const og = lkball_globals<Real>::overlap_gap_A2();
      auto const lig = ligand_atom_params[table][atom];
      Real d2_low = square(Real(1.4) + lig.lj_radius) - rw;
      if (d2_low < Real(0)) d2_low = Real(0);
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
          d_J_acc += e * delta;
        }
        if (!rec_has_w) return;
        contributed = true;

        auto const rec = receptor_params[receptor_atom];
        Real const dist = math::sqrt(dist2);
        Real3 const d_dist_dL = diff * (Real(1) / dist);
        Real const sigma = lj_sigma<Real>(rec, lig, globals);
        auto const lk_iso = lk_isotropic_pair<Real>::V_dV(
            dist,
            Real(5),
            sigma,
            rec.lj_radius,
            lig.lk_volume,
            rec.lk_coeff,
            rec.lk_inv_lambda2,
            cutoff,
            ((ljlk::potentials::ljlk_flag_bits(rec.flags)
              & ljlk::potentials::ljlk_flag_bits(lig.flags))
             & ljlk::potentials::LJLK_FLAG_IS_CARBON_LK)
                != 0u);
        Real3 const d_iso_dL = lk_iso.dV_ddist * d_dist_dL;
        e0 += lk_iso.V;
        d0 += d_iso_dL;

        Real frac_V, frac_dscale;
        lk_fraction_scalar<Real>(exp_sum, frac_V, frac_dscale);
        e1 += lk_iso.V * frac_V;
        d1 += d_iso_dL * frac_V + (lk_iso.V * frac_dscale) * d_J_acc;

        // Bridge term when ligand atom is also polar and base distance fits.
        if (lig_can_bridge) {
          Real anglefrac, d_angle;
          if (lk_bridge_angle<Real>(
                  dist2, globals.lkb_water_dist, anglefrac, d_angle)) {
            Real b_exp_sum = Real(0);
            for (int wi = 0; wi < 4; ++wi) {
              Real3 const WI = receptor_waters[receptor_atom][wi];
              if (math::isnan(WI[0])) continue;
              for (int wj = 0; wj < 4; ++wj) {
                Real3 const WJ = ligand_waters[pose][polar_site][wj];
                if (math::isnan(WJ[0])) continue;
                Real const d2_d = (WI - WJ).squaredNorm() - og;
                b_exp_sum += math::fast_exp(-d2_d);
              }
            }
            Real overlapfrac, w_dscale;
            if (lk_bridge_overlap<Real>(
                    b_exp_sum, anglefrac, overlapfrac, w_dscale)) {
              contributed_bridge = true;
              Real const bridge_V = overlapfrac * anglefrac;
              Real3 const d_bridge_dL =
                  (Real(2) * overlapfrac * d_angle) * diff;
              e2 += lk_iso.V * bridge_V;
              e3 += bridge_V * Real(0.5);
              d2 += d_iso_dL * bridge_V + lk_iso.V * d_bridge_dL;
              d3 += d_bridge_dL * Real(0.5);
              if (w_dscale != Real(0)) {
                for (int wj = 0; wj < 4; ++wj) {
                  Real3 const WJ = ligand_waters[pose][polar_site][wj];
                  if (math::isnan(WJ[0])) continue;
                  Real3 dwj = Real3::Zero();
                  for (int wi = 0; wi < 4; ++wi) {
                    Real3 const WI = receptor_waters[receptor_atom][wi];
                    if (math::isnan(WI[0])) continue;
                    Real3 const dw = WJ - WI;
                    Real const e = math::fast_exp(-(dw.squaredNorm() - og));
                    dwj += e * dw;
                  }
                  dwj = w_dscale * dwj;
                  accumulate<D, Real3>::add(
                      d_ligand_waters[pose][polar_site][1][wj], lk_iso.V * dwj);
                  accumulate<D, Real3>::add(
                      d_ligand_waters[pose][polar_site][2][wj],
                      Real(0.5) * dwj);
                }
              }
            }
          }
        }
      };

      for (Int entry = entry_begin; entry < entry_end; ++entry) {
        score_pair(receptor_polar_cell_indices[entry]);
      }

      if (!contributed) return;
      accumulate<D, Real>::add(energies[pose][0], e0);
      accumulate<D, Real>::add(energies[pose][1], e1);
      accumulate<D, Real3>::add(gradients[pose][0][atom], d0);
      accumulate<D, Real3>::add(gradients[pose][1][atom], d1);
      if (contributed_bridge) {
        accumulate<D, Real>::add(energies[pose][2], e2);
        accumulate<D, Real>::add(energies[pose][3], e3);
        accumulate<D, Real3>::add(gradients[pose][2][atom], d2);
        accumulate<D, Real3>::add(gradients[pose][3][atom], d3);
      }
    };
    DeviceOps<D>::template forall<launch_t>(
        mgr, n_poses * n_ligand_heavy * n_slabs, evaluate_heavy);
  }

  // Stage 3: Propagate accumulated water gradients back to ligand atoms once
  // per water slot (1 thread per pose/polar_site/slot).
  if (n_ligand_polar > 0) {
    auto propagate_waters = [=] TMOL_DEVICE_FUNC(int work) {
      int pose, polar_site, slot;
      decode_work<D>(work, n_poses, n_ligand_polar, 4, pose, polar_site, slot);
      int const table = pose % n_tables;
      if (ligand_polar_atoms[table][polar_site] < 0) return;
      Int const kind = ligand_water_kinds[table][polar_site][slot];
      if (kind == 0) return;

      Real3 const dW1 = d_ligand_waters[pose][polar_site][0][slot];
      Real3 const dW2 = d_ligand_waters[pose][polar_site][1][slot];
      Real3 const dW3 = d_ligand_waters[pose][polar_site][2][slot];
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
    DeviceOps<D>::template forall<launch_t>(
        mgr, n_poses * n_ligand_polar * 4, propagate_waters);
  }

  return std::make_tuple(energies_t, gradients_t);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
