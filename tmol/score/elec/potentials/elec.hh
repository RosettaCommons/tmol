#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/elec/potentials/params_types.hh>
#include <tmol/score/elec/potentials/potentials.hh>

namespace tmol {
namespace score {
namespace elec {
namespace potentials {

using tmol::score::common::accumulate_grad;

using tmol::portable::Vec;

template <typename Real>
class ElecSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  // Partial charges are not tiled. They sit contiguously in the block type's
  // own row of the charge table, so the tile can point at that row directly
  // instead of copying it: 256 bytes of threadgroup memory and one
  // cooperative copy per tile saved, and threadgroup memory is what bounds
  // this kernel's occupancy. The table is a few kilobytes shared by every
  // workgroup, so the reads hit cache. Coordinates still have to be tiled --
  // they are gathered from a per-pose array, not a per-block-type one.
  TMOL_DEVICE_PTR(Real) charges;
  TMOL_SHARED_PTR(unsigned char) path_dist;
};

template <typename Real>
class ElecScoringData {
 public:
  ElecSingleResData<Real> r1;
  ElecSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  ElecGlobalParams<Real> global_params;
  Real total_elec;
};

template <typename Real, int TILE_SIZE, int MAX_N_CONN>
struct ElecBlockPairSharedData {
  Real coords1[TILE_SIZE * 3];  // 768 bytes for coords
  Real coords2[TILE_SIZE * 3];
  int conn_ats1[MAX_N_CONN];  // Full residue atom indices, including atoms
                              // above 255.
  int conn_ats2[MAX_N_CONN];
  unsigned char path_dist1[MAX_N_CONN * TILE_SIZE];  // 384 bytes
  unsigned char path_dist2[MAX_N_CONN * TILE_SIZE];
  unsigned char conn_seps[MAX_N_CONN * MAX_N_CONN];  // 144 bytes
};

template <typename Real>
TMOL_DEVICE_FUNC Real elec_atom_energy(
    int atom_tile_ind1,
    int atom_tile_ind2,
    TMOL_THREAD ElecScoringData<Real> const& score_dat,
    int cp_separation) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 coord1 =
      coord_from_shared<Real, Real3>(score_dat.r1.coords, atom_tile_ind1);
  Real3 coord2 =
      coord_from_shared<Real, Real3>(score_dat.r2.coords, atom_tile_ind2);

  Real const q1 = score_dat.r1.charges[atom_tile_ind1];
  Real const q2 = score_dat.r2.charges[atom_tile_ind2];
  Real const dist = distance<Real>::V(coord1, coord2);
  Real const result =
      elec(dist, q1, q2, Real(cp_separation), score_dat.global_params);
  return result;
}

template <
    typename Real,
    tmol::Device D,
    typename DvDcoordsView,
    typename GradReal = Real>
TMOL_DEVICE_FUNC void elec_atom_derivs(
    int atom_tile_ind1,
    int atom_tile_ind2,
    int start_atom1,
    int start_atom2,
    TMOL_THREAD ElecScoringData<Real> const& score_dat,
    int cp_separation,
    Real dTdV,
    DvDcoordsView dV_dcoords) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 coord1 =
      coord_from_shared<Real, Real3>(score_dat.r1.coords, atom_tile_ind1);
  Real3 coord2 =
      coord_from_shared<Real, Real3>(score_dat.r2.coords, atom_tile_ind2);

  auto dist_r = distance<Real>::V_dV(coord1, coord2);
  TMOL_THREAD auto& dist = dist_r.V;
  TMOL_THREAD auto& ddist_dat1 = dist_r.dV_dA;
  Real V(0.0), dV_ddist(0.0);
  tie(V, dV_ddist) = elec_delec_ddist(
      dist,
      score_dat.r1.charges[atom_tile_ind1],
      score_dat.r2.charges[atom_tile_ind2],
      Real(cp_separation),
      score_dat.global_params);

  // all threads accumulate derivatives for atom 1 to global memory
  // Remove "0.5 *" as the energy is no longer split between the i,j and j,i
  // pair
  // Preserve pair and weight arithmetic; widen only the accumulated sum.
  Vec<Real, 3> elec_dxyz_at1 = dTdV * dV_ddist * ddist_dat1;
  for (int j = 0; j < 3; ++j) {
    if (elec_dxyz_at1[j] != 0) {
      accumulate_grad<D, GradReal>::add(
          dV_dcoords[0]
                    [score_dat.r1.rot_coord_offset + atom_tile_ind1
                     + start_atom1][j],
          GradReal(elec_dxyz_at1[j]));
    }
  }

  // all threads accumulate derivatives for atom 2 to global memory
  Vec<Real, 3> elec_dxyz_at2 = -elec_dxyz_at1;
  for (int j = 0; j < 3; ++j) {
    if (elec_dxyz_at2[j] != 0) {
      accumulate_grad<D, GradReal>::add(
          dV_dcoords[0]
                    [score_dat.r2.rot_coord_offset + atom_tile_ind2
                     + start_atom2][j],
          GradReal(elec_dxyz_at2[j]));
    }
  }
}

template <typename Real, tmol::Device D, typename DvDcoordsView>
TMOL_DEVICE_FUNC Real elec_atom_energy_and_derivs_full(
    int atom_tile_ind1,
    int atom_tile_ind2,
    int start_atom1,
    int start_atom2,
    TMOL_THREAD ElecScoringData<Real> const& score_dat,
    int cp_separation,
    DvDcoordsView dV_dcoords) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 coord1 =
      coord_from_shared<Real, Real3>(score_dat.r1.coords, atom_tile_ind1);
  Real3 coord2 =
      coord_from_shared<Real, Real3>(score_dat.r2.coords, atom_tile_ind2);

  auto dist_r = distance<Real>::V_dV(coord1, coord2);
  TMOL_THREAD auto& dist = dist_r.V;
  TMOL_THREAD auto& ddist_dat1 = dist_r.dV_dA;
  Real V(0.0), dV_ddist(0.0);
  tie(V, dV_ddist) = elec_delec_ddist(
      dist,
      score_dat.r1.charges[atom_tile_ind1],
      score_dat.r2.charges[atom_tile_ind2],
      Real(cp_separation),
      score_dat.global_params);

  // all threads accumulate derivatives for atom 1 to global memory
  Vec<Real, 3> elec_dxyz_at1 = dV_ddist * ddist_dat1;
  for (int j = 0; j < 3; ++j) {
    if (elec_dxyz_at1[j] != 0) {
      accumulate_grad<D, Real>::add(
          dV_dcoords[0]
                    [score_dat.r1.rot_coord_offset + atom_tile_ind1
                     + start_atom1][j],
          elec_dxyz_at1[j]);
    }
  }

  // all threads accumulate derivatives for atom 2 to global memory
  Vec<Real, 3> elec_dxyz_at2 = -elec_dxyz_at1;
  for (int j = 0; j < 3; ++j) {
    if (elec_dxyz_at2[j] != 0) {
      accumulate_grad<D, Real>::add(
          dV_dcoords[0]
                    [score_dat.r2.rot_coord_offset + atom_tile_ind2
                     + start_atom2][j],
          elec_dxyz_at2[j]);
    }
  }

  return V;
}

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
