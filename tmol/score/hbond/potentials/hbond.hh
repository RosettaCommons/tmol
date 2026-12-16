#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/potentials/params_types.hh>
#include <tmol/score/hbond/potentials/potentials.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

using tmol::score::common::WorkgroupLane;

using tmol::portable::Vec;

template <typename Real>
class HBondSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  unsigned char n_donH;
  unsigned char n_acc;
  TMOL_SHARED_PTR(unsigned char) donH_tile_inds;
  TMOL_SHARED_PTR(unsigned char) acc_tile_inds;
  TMOL_SHARED_PTR(int) donH_type;
  TMOL_SHARED_PTR(int) acc_type;
  TMOL_SHARED_PTR(unsigned char) acc_hybridization;
  TMOL_SHARED_PTR(unsigned char) path_dist;
};

// The per-residue-pair state a tile's worth of hbond evaluation needs.
//
// The derived-atom and parameter tensors used to live here as TViews. They are
// passed to the atom-energy functions directly instead: a Metal translation
// unit cannot include the torch tensor layer at all, and the only consumers
// were those three functions, which already take every other input
// explicitly. The views reach them from the enclosing kernel body's scope,
// the same way the energy output tensor does.
template <typename Real>
class HBondRotPairData {
 public:
  // load global params once; store totalE
  HBondGlobalParams<Real> global_params;
  Real total_hbond;
};

template <typename Real>
class HBondScoringData {
 public:
  HBondSingleResData<Real> r1;
  HBondSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  HBondRotPairData<Real> pair_data;
};

template <typename Real, int TILE_SIZE, int MAX_N_CONN>
struct HBondBlockPairSharedData {
  Real coords1[TILE_SIZE * 3];  // 768 bytes for coords
  Real coords2[TILE_SIZE * 3];
  unsigned char don_inds1[TILE_SIZE];  // 320 bytes for indices
  unsigned char don_inds2[TILE_SIZE];
  unsigned char acc_inds1[TILE_SIZE];
  unsigned char acc_inds2[TILE_SIZE];
  int don_type1[TILE_SIZE];
  int don_type2[TILE_SIZE];
  int acc_type1[TILE_SIZE];
  int acc_type2[TILE_SIZE];
  unsigned char acc_hybridization1[TILE_SIZE];
  unsigned char acc_hybridization2[TILE_SIZE];

  int conn_ats1[MAX_N_CONN];  // Full residue atom indices
  int conn_ats2[MAX_N_CONN];
  unsigned char path_dist1[MAX_N_CONN * TILE_SIZE];  // 384 bytes
  unsigned char path_dist2[MAX_N_CONN * TILE_SIZE];
  unsigned char conn_seps[MAX_N_CONN * MAX_N_CONN];  // 144 bytes
};

template <typename Real, typename CoordsView, typename DerivedCoordsView>
TMOL_DEVICE_FUNC tmol::portable::Vec<Real, 3> hbond_load_base_coord(
    CoordsView rot_coords,
    DerivedCoordsView derived_coords,
    int atom_ind,
    int slot,
    int source_ind) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  if (derived_coords.size(0) == 0) {
    if (source_ind >= 0) return rot_coords[source_ind];
    if (source_ind == -2) return Real3{Real(0), Real(0), Real(0)};
    Real qnan = tmol::portable::math::quiet_nan<Real>();
    return Real3{qnan, qnan, qnan};
  }
  return derived_coords[atom_ind][slot];
}

template <
    int TILE_SIZE,
    typename Real,
    typename Int,
    typename CoordsView,
    typename DerivedCoordsView,
    typename DerivedAtomIndsView,
    typename PairParamsView,
    typename PairPolynomialsView>
TMOL_DEVICE_FUNC Real hbond_atom_energy_full(
    int donH_ind,             // in [0:n_donH)
    int acc_ind,              // in [0:n_acc)
    int don_h_atom_tile_ind,  // in [0:TILE_SIZE)
    int acc_atom_tile_ind,    // in [0:TILE_SIZE)
    int don_start,
    int acc_start,
    TMOL_THREAD HBondSingleResData<Real> const& don_dat,
    TMOL_THREAD HBondSingleResData<Real> const& acc_dat,
    TMOL_THREAD HBondRotPairData<Real> const& respair_dat,
    int cp_separation,
    CoordsView rot_coords,
    // The derived-atom tensors produced by the hbond pre-pass kernel, indexed
    // by the global pose-atom index (the same index that addresses
    // rot_coords / dV_dcoords):
    //   derived_coords[atom_ind][0] : D  (donor heavy) for donor H atoms
    //   derived_coords[atom_ind][1] : B  (acceptor base) for acceptor atoms
    //   derived_coords[atom_ind][2] : B0 (acceptor base 2) for acceptor atoms
    // derived_atom_inds mirrors that layout, holding the source atom's global
    // pose-atom index (-1 if unused) so gradients can be attributed back
    // without re-walking the bond graph.
    DerivedCoordsView derived_coords,
    DerivedAtomIndsView derived_atom_inds,
    // The parameters that define the hbond energies, by donor and acceptor
    // type.
    PairParamsView pair_params,
    PairPolynomialsView pair_polynomials) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 Hxyz = coord_from_shared(don_dat.coords, don_h_atom_tile_ind);
  Real3 Axyz = coord_from_shared(acc_dat.coords, acc_atom_tile_ind);

  Real const max_ha_dis = respair_dat.global_params.max_ha_dis;
  if ((Hxyz - Axyz).squaredNorm() < max_ha_dis * max_ha_dis) {
    int const H_pose_atom_ind =
        don_dat.rot_coord_offset + don_start + don_h_atom_tile_ind;
    int const A_pose_atom_ind =
        acc_dat.rot_coord_offset + acc_start + acc_atom_tile_ind;
    // An undefined donor or acceptor base (index -1) leaves NaN derived
    // coordinates; the pair scores 0 but its gradient would be NaN * 0.
    int const D_pose_atom_ind = derived_atom_inds[H_pose_atom_ind][0];
    int const B_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][1];
    if (D_pose_atom_ind < 0 || B_pose_atom_ind < 0) {
      return 0;
    }
    int const B0_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][2];

    Real3 Dxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, H_pose_atom_ind, 0, D_pose_atom_ind);
    Real3 Bxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 1, B_pose_atom_ind);
    Real3 B0xyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 2, B0_pose_atom_ind);

    int dt = don_dat.donH_type[donH_ind];
    int at = acc_dat.acc_type[acc_ind];

    return hbond_score<Real, Int>::V(
        Dxyz,
        Hxyz,
        Axyz,
        Bxyz,
        B0xyz,
        pair_params[dt][at],
        pair_polynomials[dt][at],
        respair_dat.global_params);
  } else {
    return 0;
  }
}

template <
    int TILE_SIZE,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename CoordsView,
    typename DerivedCoordsView,
    typename DerivedAtomIndsView,
    typename PairParamsView,
    typename PairPolynomialsView,
    typename DVDCoordsView>
TMOL_DEVICE_FUNC Real hbond_atom_derivs(
    int donH_ind,             // in [0:n_donH)
    int acc_ind,              // in [0:n_acc)
    int don_h_atom_tile_ind,  // in [0:TILE_SIZE)
    int acc_atom_tile_ind,    // in [0:TILE_SIZE)
    int don_start,
    int acc_start,
    TMOL_THREAD HBondSingleResData<Real> const& don_dat,
    TMOL_THREAD HBondSingleResData<Real> const& acc_dat,
    TMOL_THREAD HBondRotPairData<Real> const& respair_dat,
    int cp_separation,
    Real dTdV,
    CoordsView rot_coords,
    // The derived-atom tensors produced by the hbond pre-pass kernel, indexed
    // by the global pose-atom index (the same index that addresses
    // rot_coords / dV_dcoords):
    //   derived_coords[atom_ind][0] : D  (donor heavy) for donor H atoms
    //   derived_coords[atom_ind][1] : B  (acceptor base) for acceptor atoms
    //   derived_coords[atom_ind][2] : B0 (acceptor base 2) for acceptor atoms
    // derived_atom_inds mirrors that layout, holding the source atom's global
    // pose-atom index (-1 if unused) so gradients can be attributed back
    // without re-walking the bond graph.
    DerivedCoordsView derived_coords,
    DerivedAtomIndsView derived_atom_inds,
    // The parameters that define the hbond energies, by donor and acceptor
    // type.
    PairParamsView pair_params,
    PairPolynomialsView pair_polynomials,
    DVDCoordsView dV_dcoords) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 Hxyz = coord_from_shared(don_dat.coords, don_h_atom_tile_ind);
  Real3 Axyz = coord_from_shared(acc_dat.coords, acc_atom_tile_ind);

  Real const max_ha_dis = respair_dat.global_params.max_ha_dis;
  if ((Hxyz - Axyz).squaredNorm() < max_ha_dis * max_ha_dis) {
    int const H_pose_atom_ind =
        don_dat.rot_coord_offset + don_start + don_h_atom_tile_ind;
    int const A_pose_atom_ind =
        acc_dat.rot_coord_offset + acc_start + acc_atom_tile_ind;
    // An undefined donor or acceptor base (index -1) leaves NaN derived
    // coordinates; the pair scores 0 but its gradient would be NaN * 0.
    int const D_pose_atom_ind = derived_atom_inds[H_pose_atom_ind][0];
    int const B_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][1];
    if (D_pose_atom_ind < 0 || B_pose_atom_ind < 0) {
      return 0;
    }
    int const B0_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][2];

    Real3 Dxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, H_pose_atom_ind, 0, D_pose_atom_ind);
    Real3 Bxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 1, B_pose_atom_ind);
    Real3 B0xyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 2, B0_pose_atom_ind);

    int dt = don_dat.donH_type[donH_ind];
    int at = acc_dat.acc_type[acc_ind];

    auto hbond_V_dV = hbond_score<Real, Int>::V_dV(
        Dxyz,
        Hxyz,
        Axyz,
        Bxyz,
        B0xyz,
        pair_params[dt][at],
        pair_polynomials[dt][at],
        respair_dat.global_params);

    Real dVdT_m = dTdV;

    auto accum_at = ([&] TMOL_DEVICE_FUNC(int atom_ind, Real3 dV_dat) {
      if (atom_ind < 0) return;
      for (int j = 0; j < 3; ++j) {
        if (dV_dat[j] != 0) {
          accumulate<Dev, Real>::add(
              dV_dcoords[atom_ind][j], dVdT_m * dV_dat[j]);
        }
      }
    });

    accum_at(D_pose_atom_ind, hbond_V_dV.dV_dD);
    accum_at(H_pose_atom_ind, hbond_V_dV.dV_dH);
    accum_at(A_pose_atom_ind, hbond_V_dV.dV_dA);
    accum_at(B_pose_atom_ind, hbond_V_dV.dV_dB);
    accum_at(B0_pose_atom_ind, hbond_V_dV.dV_dB0);
    return hbond_V_dV.V;
  } else {
    return 0;
  }
}

template <
    int TILE_SIZE,
    tmol::Device Dev,
    typename Real,
    typename Int,
    typename GradReal = Real,
    typename CoordsView,
    typename DerivedCoordsView,
    typename DerivedAtomIndsView,
    typename PairParamsView,
    typename PairPolynomialsView,
    typename DVDCoordsView>
TMOL_DEVICE_FUNC Real hbond_atom_energy_and_derivs_full(
    int donH_ind,             // in [0:n_donH)
    int acc_ind,              // in [0:n_acc)
    int don_h_atom_tile_ind,  // in [0:TILE_SIZE)
    int acc_atom_tile_ind,    // in [0:TILE_SIZE)
    int don_start,
    int acc_start,
    TMOL_THREAD HBondSingleResData<Real> const& don_dat,
    TMOL_THREAD HBondSingleResData<Real> const& acc_dat,
    TMOL_THREAD HBondRotPairData<Real> const& respair_dat,
    int cp_separation,
    CoordsView rot_coords,
    // The derived-atom tensors produced by the hbond pre-pass kernel, indexed
    // by the global pose-atom index (the same index that addresses
    // rot_coords / dV_dcoords):
    //   derived_coords[atom_ind][0] : D  (donor heavy) for donor H atoms
    //   derived_coords[atom_ind][1] : B  (acceptor base) for acceptor atoms
    //   derived_coords[atom_ind][2] : B0 (acceptor base 2) for acceptor atoms
    // derived_atom_inds mirrors that layout, holding the source atom's global
    // pose-atom index (-1 if unused) so gradients can be attributed back
    // without re-walking the bond graph.
    DerivedCoordsView derived_coords,
    DerivedAtomIndsView derived_atom_inds,
    // The parameters that define the hbond energies, by donor and acceptor
    // type.
    PairParamsView pair_params,
    PairPolynomialsView pair_polynomials,
    DVDCoordsView dV_dcoords,
    Real score_weight = Real(1)) {
  using Real3 = tmol::portable::Vec<Real, 3>;

  Real3 Hxyz = coord_from_shared(don_dat.coords, don_h_atom_tile_ind);
  Real3 Axyz = coord_from_shared(acc_dat.coords, acc_atom_tile_ind);

  Real const max_ha_dis = respair_dat.global_params.max_ha_dis;
  if ((Hxyz - Axyz).squaredNorm() < max_ha_dis * max_ha_dis) {
    int const H_pose_atom_ind =
        don_dat.rot_coord_offset + don_start + don_h_atom_tile_ind;
    int const A_pose_atom_ind =
        acc_dat.rot_coord_offset + acc_start + acc_atom_tile_ind;
    // An undefined donor or acceptor base (index -1) leaves NaN derived
    // coordinates; the pair scores 0 but its gradient would be NaN * 0.
    int const D_pose_atom_ind = derived_atom_inds[H_pose_atom_ind][0];
    int const B_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][1];
    if (D_pose_atom_ind < 0 || B_pose_atom_ind < 0) {
      return 0;
    }
    int const B0_pose_atom_ind = derived_atom_inds[A_pose_atom_ind][2];

    Real3 Dxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, H_pose_atom_ind, 0, D_pose_atom_ind);
    Real3 Bxyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 1, B_pose_atom_ind);
    Real3 B0xyz = hbond_load_base_coord<Real>(
        rot_coords, derived_coords, A_pose_atom_ind, 2, B0_pose_atom_ind);

    int dt = don_dat.donH_type[donH_ind];
    int at = acc_dat.acc_type[acc_ind];

    auto hbond_V_dV = hbond_score<Real, Int>::V_dV(
        Dxyz,
        Hxyz,
        Axyz,
        Bxyz,
        B0xyz,
        pair_params[dt][at],
        pair_polynomials[dt][at],
        respair_dat.global_params);

    auto accum_at = ([&] TMOL_DEVICE_FUNC(int atom_ind, Real3 dV_dat) {
      if (atom_ind < 0) return;
      for (int j = 0; j < 3; ++j) {
        if (dV_dat[j] != 0) {
          accumulate<Dev, GradReal>::add(
              dV_dcoords[0][atom_ind][j],
              GradReal(dV_dat[j]) * GradReal(score_weight));
        }
      }
    });

    accum_at(D_pose_atom_ind, hbond_V_dV.dV_dD);
    accum_at(H_pose_atom_ind, hbond_V_dV.dV_dH);
    accum_at(A_pose_atom_ind, hbond_V_dV.dV_dA);
    accum_at(B_pose_atom_ind, hbond_V_dV.dV_dB);
    accum_at(B0_pose_atom_ind, hbond_V_dV.dV_dB0);
    return hbond_V_dV.V;
  } else {
    return 0;
  }
}

namespace detail {
// Enumerate both donor directions in the same order for screening and
// scoring. On the diagonal the two tiles alias, so the second direction is
// omitted.
template <int nt, typename Func>
TMOL_DEVICE_FUNC void for_each_hbond_pair(
    int tid,
    int donors1,
    int acceptors1,
    int donors2,
    int acceptors2,
    Func visit) {
  int const forward = donors1 * acceptors2;
  int const total = forward + donors2 * acceptors1;
  for (int i = tid; i < total; i += nt) {
    bool const first = i < forward;
    int const k = first ? i : i - forward;
    int const count = first ? acceptors2 : acceptors1;
    visit(first, k / count, k % count);
  }
}
}  // namespace detail

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Func,
    typename Real>
TMOL_DEVICE_FUNC void eval_don_acc_pair_energies(
    TMOL_THREAD HBondScoringData<Real>& data,
    int start1,
    int start2,
    bool same_tile,
    Func score,
    WorkgroupLane<Dev> lane) {
  DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
      [&](int tid) {
        detail::for_each_hbond_pair<nt>(
            tid,
            data.r1.n_donH,
            data.r1.n_acc,
            same_tile ? 0 : data.r2.n_donH,
            data.r2.n_acc,
            [&](bool first, int donor, int acceptor) {
              data.pair_data.total_hbond += score(
                  first ? start1 : start2,
                  first ? start2 : start1,
                  donor,
                  acceptor,
                  data,
                  first);
            });
      },
      lane);
}

}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
