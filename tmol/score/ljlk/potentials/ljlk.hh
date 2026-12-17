#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/ljlk/potentials/common.hh>
#include <tmol/score/ljlk/potentials/lj.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

using tmol::score::common::accumulate_grad;

template <typename Real>
class LJLKSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  // Atom type indices, not parameter records. The tile used to hold a copy
  // of LJLKTypeParams per atom -- 52 bytes each, 3328 bytes of the block's
  // 5032 -- and threadgroup memory is what bounds this kernel's occupancy:
  // padding the block by 4 KB costs 39% and by 12 KB costs 148%. An index is
  // two bytes, so the two tiles cost 128 bytes instead of 3328, and the
  // parameters are read from the device table in the inner loop. That table
  // is a few kilobytes shared by every workgroup, so it sits in cache.
  TMOL_SHARED_PTR(short) atom_types;
  TMOL_SHARED_PTR(unsigned char) path_dist;
};

template <typename Real>
class LJLKScoringData {
 public:
  LJLKSingleResData<Real> r1;
  LJLKSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  LJGlobalParams<Real> global_params;
  Real total_ljatr;
  Real total_ljrep;
  Real total_lk;
};

template <typename Real, int TileSize, int MaxNConn>
struct LJLKBlockPairSharedData {
  Real coords1[TileSize * 3];  // 384 bytes for coords
  Real coords2[TileSize * 3];
  short atom_types1[TileSize];  // 64 bytes of type indices, not params
  short atom_types2[TileSize];
  int conn_ats1[MaxNConn];  // Full residue atom indices, including atoms above
                            // 255.
  int conn_ats2[MaxNConn];
  unsigned char path_dist1[MaxNConn * TileSize];  // 384 bytes
  unsigned char path_dist2[MaxNConn * TileSize];
  unsigned char conn_seps[MaxNConn * MaxNConn];  // 144 bytes
};

// Fused LJ/LK energy for pose scoring. Heavy-atom pairs reuse the coordinate
// loads, distance, and count-pair separation for both potentials.
template <typename Real, tmol::Device D, typename TypeParamsView>
TMOL_DEVICE_FUNC tmol::portable::array<Real, 3> ljlk_atom_energy(
    int atom_tile_ind1,
    int atom_tile_ind2,
    TMOL_THREAD LJLKScoringData<Real> const& score_dat,
    int cp_separation,
    TypeParamsView type_params) {
  if constexpr (D == Device::CUDA) {
    if (cp_separation < 4) return {0.0, 0.0, 0.0};
  }

  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 coord1 = coord_from_shared(score_dat.r1.coords, atom_tile_ind1);
  Real3 coord2 = coord_from_shared(score_dat.r2.coords, atom_tile_ind2);
  Real3 const delta = coord1 - coord2;
  Real const dist2 = delta.squaredNorm();
  Real const max_dis = score_dat.global_params.max_dis;
  if (dist2 > max_dis * max_dis) {
    return {0.0, 0.0, 0.0};
  }
  Real const dist = tmol::portable::math::sqrt(dist2);
  LJLKTypeParams<Real> const p1 =
      type_params[score_dat.r1.atom_types[atom_tile_ind1]];
  LJLKTypeParams<Real> const p2 =
      type_params[score_dat.r2.atom_types[atom_tile_ind2]];

  auto const lj = lj_score<Real>::V(
      dist,
      cp_separation,
      p1.lj_params(),
      p2.lj_params(),
      score_dat.global_params);
  Real const lk = (!p1.is_hydrogen && !p2.is_hydrogen)
                      ? lk_isotropic_score<Real>::V(
                            dist,
                            cp_separation,
                            p1.lk_params(),
                            p2.lk_params(),
                            score_dat.global_params)
                      : Real(0);
  return {lj[0], lj[1], lk};
}

// Weighted LJ/LK derivatives. Heavy-atom pairs reuse the LJ traversal,
// coordinate loads, distance, and count-pair separation for LK.
template <
    typename Real,
    tmol::Device D,
    typename GradReal = Real,
    typename DvDcoordsView,
    typename TypeParamsView>
TMOL_DEVICE_FUNC void ljlk_atom_derivs(
    int atom_tile_ind1,
    int atom_tile_ind2,
    int start_atom1,
    int start_atom2,
    TMOL_THREAD LJLKScoringData<Real> const& score_dat,
    int cp_separation,
    Real dTdV_atr,
    Real dTdV_rep,
    Real dTdV_lk,
    DvDcoordsView dV_dcoords,
    TypeParamsView type_params) {
  if constexpr (D == Device::CUDA) {
    if (cp_separation < 4) return;
  }

  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 const coord1 = coord_from_shared(score_dat.r1.coords, atom_tile_ind1);
  Real3 const coord2 = coord_from_shared(score_dat.r2.coords, atom_tile_ind2);
  Real3 const delta = coord1 - coord2;
  Real const dist2 = delta.squaredNorm();
  Real const max_dis = score_dat.global_params.max_dis;
  if (dist2 >= max_dis * max_dis) return;
  Real const dist = tmol::portable::math::sqrt(dist2);
  Real3 unit_delta({0.0, 0.0, 0.0});
  if (dist != 0) unit_delta = delta / dist;

  LJLKTypeParams<Real> const p1 =
      type_params[score_dat.r1.atom_types[atom_tile_ind1]];
  LJLKTypeParams<Real> const p2 =
      type_params[score_dat.r2.atom_types[atom_tile_ind2]];
  auto const lj = lj_score<Real>::V_dV(
      dist,
      cp_separation,
      p1.lj_params(),
      p2.lj_params(),
      score_dat.global_params);

  Real weighted_dV_ddist =
      dTdV_atr * lj.dVatr_ddist + dTdV_rep * lj.dVrep_ddist;
  if (!p1.is_hydrogen && !p2.is_hydrogen) {
    auto const lk = lk_isotropic_score<Real>::V_dV(
        dist,
        cp_separation,
        p1.lk_params(),
        p2.lk_params(),
        score_dat.global_params);
    weighted_dV_ddist += dTdV_lk * lk.dV_ddist;
  }

  Real3 const dxyz_at1 = weighted_dV_ddist * unit_delta;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    if (dxyz_at1[j] == 0) continue;
    accumulate_grad<D, GradReal>::add(
        dV_dcoords[score_dat.r1.rot_coord_offset + atom_tile_ind1 + start_atom1]
                  [j],
        dxyz_at1[j]);
    accumulate_grad<D, GradReal>::add(
        dV_dcoords[score_dat.r2.rot_coord_offset + atom_tile_ind2 + start_atom2]
                  [j],
        -dxyz_at1[j]);
  }
}

template <
    typename Real,
    tmol::Device D,
    typename GradReal = Real,
    typename DvDcoordsView,
    typename TypeParamsView>
TMOL_DEVICE_FUNC tmol::portable::array<Real, 3>
ljlk_atom_energy_and_derivs_full(
    int atom_tile_ind1,
    int atom_tile_ind2,
    int start_atom1,
    int start_atom2,
    TMOL_THREAD LJLKScoringData<Real> const& score_dat,
    int cp_separation,
    DvDcoordsView dV_dcoords,
    TypeParamsView type_params) {
  if constexpr (D == Device::CUDA) {
    if (cp_separation < 4) return {0.0, 0.0, 0.0};
  }

  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 coord1 = coord_from_shared(score_dat.r1.coords, atom_tile_ind1);
  Real3 coord2 = coord_from_shared(score_dat.r2.coords, atom_tile_ind2);
  Real3 const delta = coord1 - coord2;
  Real const dist2 = delta.squaredNorm();
  Real const max_dis = score_dat.global_params.max_dis;
  if (dist2 >= max_dis * max_dis) {
    return {0.0, 0.0, 0.0};
  }
  Real const dist = tmol::portable::math::sqrt(dist2);
  Real3 ddist_dat1({0.0, 0.0, 0.0});
  if (dist != 0) {
    ddist_dat1 = delta / dist;
  }
  LJLKTypeParams<Real> const p1 =
      type_params[score_dat.r1.atom_types[atom_tile_ind1]];
  LJLKTypeParams<Real> const p2 =
      type_params[score_dat.r2.atom_types[atom_tile_ind2]];

  auto const lj = lj_score<Real>::V_dV(
      dist,
      cp_separation,
      p1.lj_params(),
      p2.lj_params(),
      score_dat.global_params);
  typename lk_isotropic_score<Real>::V_dV_t lk{0.0, 0.0};
  if (!p1.is_hydrogen && !p2.is_hydrogen) {
    lk = lk_isotropic_score<Real>::V_dV(
        dist,
        cp_separation,
        p1.lk_params(),
        p2.lk_params(),
        score_dat.global_params);
  }

  Real const radial_derivs[3] = {lj.dVatr_ddist, lj.dVrep_ddist, lk.dV_ddist};
#pragma unroll
  for (int score_type = 0; score_type < 3; ++score_type) {
    Real3 const dxyz_at1 = radial_derivs[score_type] * ddist_dat1;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (dxyz_at1[j] != 0) {
        accumulate_grad<D, GradReal>::add(
            dV_dcoords[score_type]
                      [score_dat.r1.rot_coord_offset + atom_tile_ind1
                       + start_atom1][j],
            dxyz_at1[j]);
      }
      if (dxyz_at1[j] != 0) {
        accumulate_grad<D, GradReal>::add(
            dV_dcoords[score_type]
                      [score_dat.r2.rot_coord_offset + atom_tile_ind2
                       + start_atom2][j],
            -dxyz_at1[j]);
      }
    }
  }

  return {lj.Vatr, lj.Vrep, lk.V};
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
