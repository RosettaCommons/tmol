#pragma once

#include <cmath>
#include <limits>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/gridscore/potentials/live_hbond.hh>
#include <tmol/score/hbond/potentials/potentials.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace live_hbond_detail {

template <
    bool NeedGrad,
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
std::conditional_t<
    NeedGrad,
    std::tuple<TPack<Real, 1, D>, TPack<HBVec<Real, 3>, 2, D>>,
    TPack<Real, 1, D>>
forward_impl(
    ContextManager& mgr,
    TView<HBVec<Real, 3>, 2, D> ligand_coords,
    TView<Int, 3, D> ligand_donor_atoms,
    TView<Int, 2, D> ligand_donor_types,
    TView<Int, 3, D> ligand_acceptor_atoms,
    TView<Int, 2, D> ligand_acceptor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_donors,
    TView<Int, 1, D> receptor_donor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_acceptors,
    TView<Int, 1, D> receptor_acceptor_types,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Int, 1, D> receptor_donor_cell_offsets,
    TView<Int, 1, D> receptor_donor_cell_indices,
    TView<Int, 1, D> receptor_acceptor_cell_offsets,
    TView<Int, 1, D> receptor_acceptor_cell_indices,
    TView<hbond::potentials::HBondPairParams<Real>, 2, D> pair_params,
    TView<hbond::potentials::HBondPolynomials<double>, 2, D> pair_polynomials,
    TView<hbond::potentials::HBondGlobalParams<Real>, 1, D> global_params) {
  using hbond::potentials::hbond_score;

  int const n_poses = ligand_coords.size(0);
  int const n_atoms = ligand_coords.size(1);
  // Ligand site tables are [table pose, site, ...]; batch pose p reads row
  // p % n_tables, so one table row per pool pose serves every tiled batch.
  int const n_tables = ligand_donor_types.size(0);
  int const n_ligand_donors = ligand_donor_atoms.size(1);
  int const n_ligand_acceptors = ligand_acceptor_atoms.size(1);
  auto energies_t = TPack<Real, 1, D>::zeros({n_poses});
  auto gradients_t =
      NeedGrad ? TPack<HBVec<Real, 3>, 2, D>::zeros({n_poses, n_atoms})
               : TPack<HBVec<Real, 3>, 2, D>::empty({0, 0});
  auto energies = energies_t.view;
  auto gradients = gradients_t.view;
  // One work item per (pose, ligand site): a donor hydrogen is scored against
  // the receptor acceptors around it, a ligand acceptor against the receptor
  // donors.
  int const n_sites = n_ligand_donors + n_ligand_acceptors;
  if (n_poses > 0 && n_sites > 0) {
    LAUNCH_BOX_128;
    auto evaluate_site = [=] TMOL_DEVICE_FUNC(int work) {
      using Vec3 = HBVec<Real, 3>;
      (void)energies;
      (void)gradients;
      (void)pair_params;
      (void)pair_polynomials;
      (void)receptor_acceptor_types;
      (void)receptor_donor_types;
      int const poses = n_poses, sites = n_sites;
      int pose, site;
      if constexpr (D == tmol::Device::CUDA) {
        pose = work % poses;
        site = work / poses;
      } else {
        pose = work / sites;
        site = work % sites;
      }
      bool const is_donor = site < n_ligand_donors;
      auto const globals = global_params[0];
      Real const cutoff = globals.max_ha_dis;
      Real const cutoff2 = cutoff * cutoff;
      Int const nx = cell_dims[0], ny = cell_dims[1], nz = cell_dims[2];

      int const table = pose % n_tables;

      // Ligand site: three atoms (donor, hydrogen, unused | acceptor, base,
      // base0).
      Int a0, a1, a2 = -1;
      Int site_type;
      if (is_donor) {
        a0 = ligand_donor_atoms[table][site][0];
        a1 = ligand_donor_atoms[table][site][1];
        site_type = ligand_donor_types[table][site];
      } else {
        auto const atoms = ligand_acceptor_atoms[table][site - n_ligand_donors];
        a0 = atoms[0];
        a1 = atoms[1];
        a2 = atoms[2];
        site_type = ligand_acceptor_types[table][site - n_ligand_donors];
      }
      // A site this pose's ligand does not have.
      if (site_type < 0) return;
      Vec3 const p0 = ligand_coords[pose][a0];
      Vec3 const p1 = ligand_coords[pose][a1];
      Vec3 p2 = Vec3::Zero();
      if (!is_donor) p2 = ligand_coords[pose][a2];
      Vec3 const anchor = is_donor ? p1 : p0;  // hydrogen | acceptor

      // LiveInputs::indices verifies contiguity before this raw access.
      auto const* offsets = is_donor ? receptor_acceptor_cell_offsets.data()
                                     : receptor_donor_cell_offsets.data();
      auto const* indices = is_donor ? receptor_acceptor_cell_indices.data()
                                     : receptor_donor_cell_indices.data();
      Real total = 0;
      Vec3 g0{}, g1{}, g2{};

      Int cell_xyz[3];
      for (int axis = 0; axis < 3; ++axis) {
        cell_xyz[axis] = static_cast<Int>(std::floor(
            (static_cast<double>(anchor[axis])
             - static_cast<double>(cell_origin[axis]))
            / static_cast<double>(cutoff)));
      }
      auto visit = [&](Int cell) {
        for (Int entry = offsets[cell]; entry < offsets[cell + 1]; ++entry) {
          Int const receptor_site = indices[entry];
          if (is_donor) {
            Vec3 const acceptor = receptor_acceptors[receptor_site][0];
            if ((p1 - acceptor).squaredNorm() >= cutoff2) continue;
            if constexpr (NeedGrad) {
              auto const r = hbond_score<Real, Int>::V_dV(
                  p0,
                  p1,
                  acceptor,
                  receptor_acceptors[receptor_site][1],
                  receptor_acceptors[receptor_site][2],
                  pair_params[site_type]
                             [receptor_acceptor_types[receptor_site]],
                  pair_polynomials[site_type]
                                  [receptor_acceptor_types[receptor_site]],
                  globals);
              total += r.V;
              g0 += r.dV_dD;
              g1 += r.dV_dH;
            } else {
              total += hbond_score<Real, Int>::V(
                  p0,
                  p1,
                  acceptor,
                  receptor_acceptors[receptor_site][1],
                  receptor_acceptors[receptor_site][2],
                  pair_params[site_type]
                             [receptor_acceptor_types[receptor_site]],
                  pair_polynomials[site_type]
                                  [receptor_acceptor_types[receptor_site]],
                  globals);
            }
          } else {
            Vec3 const hydrogen = receptor_donors[receptor_site][1];
            if ((hydrogen - p0).squaredNorm() >= cutoff2) continue;
            if constexpr (NeedGrad) {
              auto const r = hbond_score<Real, Int>::V_dV(
                  receptor_donors[receptor_site][0],
                  hydrogen,
                  p0,
                  p1,
                  p2,
                  pair_params[receptor_donor_types[receptor_site]][site_type],
                  pair_polynomials[receptor_donor_types[receptor_site]]
                                  [site_type],
                  globals);
              total += r.V;
              g0 += r.dV_dA;
              g1 += r.dV_dB;
              g2 += r.dV_dB0;
            } else {
              total += hbond_score<Real, Int>::V(
                  receptor_donors[receptor_site][0],
                  hydrogen,
                  p0,
                  p1,
                  p2,
                  pair_params[receptor_donor_types[receptor_site]][site_type],
                  pair_polynomials[receptor_donor_types[receptor_site]]
                                  [site_type],
                  globals);
            }
          }
        }
      };
      // Both traversals visit cells in xyz order. The FP64 CUDA kernel spills
      // loop state across V_dV with three live induction variables on sm_86.
      if constexpr (sizeof(Real) == 8 && D == tmol::Device::CUDA) {
        for (int neighbor = 0; neighbor < 27; ++neighbor) {
          Int const x = cell_xyz[0] + neighbor / 9 - 1;
          Int const y = cell_xyz[1] + neighbor / 3 % 3 - 1;
          Int const z = cell_xyz[2] + neighbor % 3 - 1;
          if (x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz)
            visit((x * ny + y) * nz + z);
        }
      } else {
        for (Int dx = -1; dx <= 1; ++dx) {
          Int const x = cell_xyz[0] + dx;
          if (x < 0 || x >= nx) continue;
          for (Int dy = -1; dy <= 1; ++dy) {
            Int const y = cell_xyz[1] + dy;
            if (y < 0 || y >= ny) continue;
            for (Int dz = -1; dz <= 1; ++dz) {
              Int const z = cell_xyz[2] + dz;
              if (z >= 0 && z < nz) visit((x * ny + y) * nz + z);
            }
          }
        }
      }
      if constexpr (NeedGrad) {
        // A pair inside the distance cutoff can still be truncated to zero by
        // the angular terms. Preserve nonzero derivatives at a zero energy.
        bool const contributed =
            total != 0 || !g0.isZero() || !g1.isZero() || !g2.isZero();
        if (contributed) {
          common::accumulate<D, Real>::add(energies[pose], total);
          common::accumulate<D, Vec3>::add(gradients[pose][a0], g0);
          common::accumulate<D, Vec3>::add(gradients[pose][a1], g1);
          if (!is_donor)
            common::accumulate<D, Vec3>::add(gradients[pose][a2], g2);
        }
      } else {
        if (total != Real(0)) {
          common::accumulate<D, Real>::add(energies[pose], total);
        }
      }
    };
    DeviceOps<D>::template forall_grouped<launch_t>(
        mgr, n_poses, n_sites, evaluate_site);
  }
  if constexpr (NeedGrad) {
    return std::make_tuple(energies_t, gradients_t);
  } else {
    return energies_t;
  }
}

}  // namespace live_hbond_detail

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
auto LiveHBondDispatch<DeviceOps, D, Real, Int>::forward(
    ContextManager& mgr,
    TView<HBVec<Real, 3>, 2, D> ligand_coords,
    TView<Int, 3, D> ligand_donor_atoms,
    TView<Int, 2, D> ligand_donor_types,
    TView<Int, 3, D> ligand_acceptor_atoms,
    TView<Int, 2, D> ligand_acceptor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_donors,
    TView<Int, 1, D> receptor_donor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_acceptors,
    TView<Int, 1, D> receptor_acceptor_types,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Int, 1, D> receptor_donor_cell_offsets,
    TView<Int, 1, D> receptor_donor_cell_indices,
    TView<Int, 1, D> receptor_acceptor_cell_offsets,
    TView<Int, 1, D> receptor_acceptor_cell_indices,
    TView<hbond::potentials::HBondPairParams<Real>, 2, D> pair_params,
    TView<hbond::potentials::HBondPolynomials<double>, 2, D> pair_polynomials,
    TView<hbond::potentials::HBondGlobalParams<Real>, 1, D> global_params)
    -> std::tuple<TPack<Real, 1, D>, TPack<HBVec<Real, 3>, 2, D>> {
  return live_hbond_detail::forward_impl<true, DeviceOps, D, Real, Int>(
      mgr,
      ligand_coords,
      ligand_donor_atoms,
      ligand_donor_types,
      ligand_acceptor_atoms,
      ligand_acceptor_types,
      receptor_donors,
      receptor_donor_types,
      receptor_acceptors,
      receptor_acceptor_types,
      cell_origin,
      cell_dims,
      receptor_donor_cell_offsets,
      receptor_donor_cell_indices,
      receptor_acceptor_cell_offsets,
      receptor_acceptor_cell_indices,
      pair_params,
      pair_polynomials,
      global_params);
}

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device D,
    typename Real,
    typename Int>
auto LiveHBondDispatch<DeviceOps, D, Real, Int>::forward_energy(
    ContextManager& mgr,
    TView<HBVec<Real, 3>, 2, D> ligand_coords,
    TView<Int, 3, D> ligand_donor_atoms,
    TView<Int, 2, D> ligand_donor_types,
    TView<Int, 3, D> ligand_acceptor_atoms,
    TView<Int, 2, D> ligand_acceptor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_donors,
    TView<Int, 1, D> receptor_donor_types,
    TView<HBVec<Real, 3>, 2, D> receptor_acceptors,
    TView<Int, 1, D> receptor_acceptor_types,
    TView<Real, 1, D> cell_origin,
    TView<Int, 1, D> cell_dims,
    TView<Int, 1, D> receptor_donor_cell_offsets,
    TView<Int, 1, D> receptor_donor_cell_indices,
    TView<Int, 1, D> receptor_acceptor_cell_offsets,
    TView<Int, 1, D> receptor_acceptor_cell_indices,
    TView<hbond::potentials::HBondPairParams<Real>, 2, D> pair_params,
    TView<hbond::potentials::HBondPolynomials<double>, 2, D> pair_polynomials,
    TView<hbond::potentials::HBondGlobalParams<Real>, 1, D> global_params)
    -> TPack<Real, 1, D> {
  return live_hbond_detail::forward_impl<false, DeviceOps, D, Real, Int>(
      mgr,
      ligand_coords,
      ligand_donor_atoms,
      ligand_donor_types,
      ligand_acceptor_atoms,
      ligand_acceptor_types,
      receptor_donors,
      receptor_donor_types,
      receptor_acceptors,
      receptor_acceptor_types,
      cell_origin,
      cell_dims,
      receptor_donor_cell_offsets,
      receptor_donor_cell_indices,
      receptor_acceptor_cell_offsets,
      receptor_acceptor_cell_indices,
      pair_params,
      pair_polynomials,
      global_params);
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
