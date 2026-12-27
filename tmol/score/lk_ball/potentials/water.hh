#pragma once

#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>
#include <tmol/utility/portable/traits.hh>

#include <tmol/score/bonded_atom.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/gen_coord.hh>
#include <tmol/score/hbond/identification.hh>

#include "constants.hh"
#include "params_types.hh"

#undef B0

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

using tmol::score::common::WorkgroupLane;

using tmol::portable::Vec;

template <typename Real>
struct build_don_water {
  using Real3 = Vec<Real, 3>;
  using RealMat = tmol::portable::Mat<Real, 3, 3>;

  struct dV_t {
    RealMat dD;
    RealMat dH;

    TMOL_HOST_DEVICE_FUNC auto astuple() { return make_tuple(dD, dH); }
  };

  static TMOL_HOST_DEVICE_FUNC Real3 V(Real3 D, Real3 H, Real dist) {
    return D + dist * (H - D).normalized();
  }

  static TMOL_HOST_DEVICE_FUNC dV_t dV(Real3 D, Real3 H, Real dist) {
    Real3 const delta = H - D;
    Real const dh2 = delta.squaredNorm();
    if (dh2 == Real(0)) return {RealMat::Identity(), RealMat::Zero()};
    return dV_from_frame(delta, dh2, dist / tmol::portable::math::sqrt(dh2));
  }

  static TMOL_HOST_DEVICE_FUNC dV_t
  dV_from_frame(Real3 delta, Real dh2, Real dist_norm) {
    if (dh2 == Real(0)) return {RealMat::Identity(), RealMat::Zero()};
    Real const dhx = delta[0];
    Real const dhy = delta[1];
    Real const dhz = delta[2];
    Real const inv_dh2 = Real(1) / dh2;

    RealMat dW_dH;
    dW_dH(0, 0) = dist_norm * (Real(1) - dhx * dhx * inv_dh2);
    dW_dH(0, 1) = -dist_norm * (dhy * dhx * inv_dh2);
    dW_dH(0, 2) = -dist_norm * (dhx * dhz * inv_dh2);
    dW_dH(1, 0) = dW_dH(0, 1);
    dW_dH(1, 1) = dist_norm * (Real(1) - dhy * dhy * inv_dh2);
    dW_dH(1, 2) = -dist_norm * (dhz * dhy * inv_dh2);
    dW_dH(2, 0) = dW_dH(0, 2);
    dW_dH(2, 1) = dW_dH(1, 2);
    dW_dH(2, 2) = dist_norm * (Real(1) - dhz * dhz * inv_dh2);

    RealMat dW_dD;
    dW_dD(0, 0) = Real(1) - dW_dH(0, 0);
    dW_dD(0, 1) = -dW_dH(0, 1);
    dW_dD(0, 2) = -dW_dH(0, 2);
    dW_dD(1, 0) = -dW_dH(1, 0);
    dW_dD(1, 1) = Real(1) - dW_dH(1, 1);
    dW_dD(1, 2) = -dW_dH(1, 2);
    dW_dD(2, 0) = -dW_dH(2, 0);
    dW_dD(2, 1) = -dW_dH(2, 1);
    dW_dD(2, 2) = Real(1) - dW_dH(2, 2);

    return {dW_dD, dW_dH};
  }
};

// Acceptor water from acceptor A and its bases B and B0. A ring acceptor
// builds from the B-B0 midpoint, so B's share of the gradient splits evenly
// between B and B0.
template <typename Real>
struct build_acc_water {
  using Real3 = Vec<Real, 3>;
  using RealMat = tmol::portable::Mat<Real, 3, 3>;

  struct dV_t {
    RealMat dA;
    RealMat dB;
    RealMat dB0;
  };

  static TMOL_HOST_DEVICE_FUNC Real3
  V(Real3 A,
    Real3 B,
    Real3 B0,
    Real dist,
    Real angle,
    Real torsion,
    bool ring) {
    if (ring) B = (B + B0) / Real(2);
    return common::build_coordinate<Real>::V(A, B, B0, dist, angle, torsion);
  }

  static TMOL_HOST_DEVICE_FUNC dV_t
  dV(Real3 A,
     Real3 B,
     Real3 B0,
     Real dist,
     Real angle,
     Real torsion,
     bool ring) {
    if (ring) B = (B + B0) / Real(2);
    auto d = common::build_coordinate<Real>::dV(A, B, B0, dist, angle, torsion);
    dV_t r{d.dp, d.dgp, d.dggp};
    if (ring) {
      r.dB *= Real(0.5);
      r.dB0 += r.dB;
    }
    return r;
  }
};

template <typename Real, int TileSize>
struct WaterGenSharedData {
  Real coords[TileSize * 3];
  unsigned char don_inds[TileSize];
  unsigned char don_hvy_inds[TileSize];
  unsigned char which_donH_for_hvy[TileSize];
  unsigned char acc_inds[TileSize];
  unsigned char acc_hybridization[TileSize];
  unsigned char acc_n_attached_H[TileSize];
};

namespace detail {

// Each lane keeps the indices for its rotamer and a pointer into the
// workgroup's tile. Donor heavy atoms and acceptor bases can lie outside it.
template <typename Real>
struct WaterTile {
  int rot_ind;
  int pose_ind;
  int block_ind;
  int block_type;
  int rot_coord_offset;
  TMOL_SHARED_PTR(WaterGenSharedData<Real, lk_tile_size>) data;
};

template <
    template <tmol::Device> class DeviceOps,
    tmol::Device Dev,
    int nt,
    typename Ctx,
    typename Real>
TMOL_DEVICE_FUNC void load_water_tile(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD WaterTile<Real> const& tile,
    int tile_ind,
    int n_atoms,
    int n_donH,
    int n_acc,
    WorkgroupLane<Dev> lane) {
  int const type = tile.block_type;
  int const offset = tile.rot_coord_offset + tile_ind * lk_tile_size;
  auto data = tile.data;
  DeviceOps<Dev>::template copy_contiguous_data<nt, 3>(
      data->coords,
      reinterpret_cast<TMOL_DEVICE_PTR(Real)>(&ctx.rot_coords[offset]),
      n_atoms * 3,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->don_inds,
      &ctx.block_type_tile_donH_inds[type][tile_ind][0],
      n_donH,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->don_hvy_inds,
      &ctx.block_type_tile_don_hvy_inds[type][tile_ind][0],
      n_donH,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->which_donH_for_hvy,
      &ctx.block_type_tile_which_donH_for_hvy[type][tile_ind][0],
      n_donH,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->acc_inds,
      &ctx.block_type_tile_acc_inds[type][tile_ind][0],
      n_acc,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->acc_hybridization,
      &ctx.block_type_tile_hybridization[type][tile_ind][0],
      n_acc,
      lane);
  DeviceOps<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      data->acc_n_attached_H,
      &ctx.block_type_tile_acc_n_attached_H[type][tile_ind][0],
      n_acc,
      lane);
}

// The rot_coords offset of the copy of bcat's block that goes with this
// rotamer: its own, the matching conformer of a lockstep group, or else the
// block's first rotamer in this pose. Coordinates and derivatives both use it.
template <typename Int, typename Real, typename Ctx>
TMOL_DEVICE_FUNC int rot_coord_offset_for(
    bonded_atom::BlockCentricAtom<Int> bcat,
    TMOL_THREAD WaterTile<Real> const& tile,
    TMOL_THREAD Ctx const& ctx) {
  if (bcat.block == tile.block_ind) {
    return tile.rot_coord_offset;
  }
  int const pose_ind = tile.pose_ind;
  int const my_group = ctx.lockstep_group_for_block[pose_ind][tile.block_ind];
  int const other_group = ctx.lockstep_group_for_block[pose_ind][bcat.block];
  int other_rot;
  if (my_group >= 0 && my_group == other_group) {
    // the neighbour moves with this block; take the copy that goes with
    // this rotamer rather than the block's first, which is a different
    // conformer of the same group
    int const k =
        tile.rot_ind - ctx.rot_offset_for_block[pose_ind][tile.block_ind];
    other_rot = ctx.rot_offset_for_block[pose_ind][bcat.block] + k;
  } else {
    // every rotamer of the neighbour presents the same atoms here
    other_rot = ctx.first_rot_for_block[pose_ind][bcat.block];
  }
  return ctx.rot_coord_offset[other_rot];
}

template <typename Int, typename Real, typename Ctx>
TMOL_DEVICE_FUNC Vec<Real, 3> load_coord(
    bonded_atom::BlockCentricAtom<Int> atom,
    TMOL_THREAD WaterTile<Real> const& tile,
    TMOL_THREAD Ctx const& ctx,
    int tile_start) {
  int const i = atom.atom - tile_start;
  if (atom.block == tile.block_ind && i >= 0 && i < lk_tile_size) {
    return common::coord_from_shared(tile.data->coords, i);
  }
  return ctx.rot_coords[rot_coord_offset_for(atom, tile, ctx) + atom.atom];
}

// Water geometry stays in Real. A wider cotangent from the scoring kernel
// remains wide through this chain rule and the final concurrent atom sum.
template <
    tmol::Device Dev,
    typename GradReal,
    typename Real,
    typename WaterReal>
TMOL_DEVICE_FUNC void accumulate_water_derivative(
    TMOL_DEVICE_REF(Vec<GradReal, 3>) target,
    TMOL_THREAD tmol::portable::Mat<Real, 3, 3> const& jacobian,
    TMOL_THREAD Vec<WaterReal, 3> const& cotangent) {
  Vec<WaterReal, 3> product;
  if constexpr (tmol::portable::is_same<Real, WaterReal>::value) {
    product = jacobian * cotangent;
  } else {
    for (int i = 0; i < 3; ++i) {
      product[i] = 0;
      for (int j = 0; j < 3; ++j)
        product[i] += WaterReal(jacobian(i, j)) * cotangent[j];
    }
  }
  for (int i = 0; i < 3; ++i)
    common::accumulate<Dev, GradReal>::add(target[i], GradReal(product[i]));
}

template <tmol::Device Dev, typename Ctx, typename Real>
TMOL_DEVICE_FUNC void build_water_for_don(
    TMOL_THREAD Ctx const& pass,
    TMOL_THREAD WaterTile<Real> const& tile,
    int tile_start,
    int donor) {
  TMOL_THREAD auto const& ctx = pass.inputs;
  int const h = tile.data->don_inds[donor];
  int const d = tile.data->don_hvy_inds[donor];
  bonded_atom::BlockCentricAtom<typename Ctx::Inputs::Index> const heavy{
      tile.block_ind, tile.block_type, d};
  int const atom = tile.rot_coord_offset + d;
  int const slot = tile.data->which_donH_for_hvy[donor];
  if constexpr (Ctx::backward) {
    Real const dist = ctx.global_params[0].lkb_water_dist;
    auto const H = common::coord_from_shared(tile.data->coords, h);
    auto const D = load_coord(heavy, tile, ctx, tile_start);
    auto const dW = build_don_water<Real>::dV(D, H, dist);
    auto const grad = pass.dE_dWxyz[atom][slot];
    accumulate_water_derivative<Dev>(pass.dE_d_pose_coords[atom], dW.dD, grad);
    accumulate_water_derivative<Dev>(
        pass.dE_d_pose_coords[tile.rot_coord_offset + tile_start + h],
        dW.dH,
        grad);
  } else {
    Real const dist = ctx.global_params[0].lkb_water_dist;
    auto const H = common::coord_from_shared(tile.data->coords, h);
    auto const D = load_coord(heavy, tile, ctx, tile_start);
    pass.water_coords[atom][slot] = build_don_water<Real>::V(D, H, dist);
  }
}

template <tmol::Device Dev, typename Ctx, typename Real>
TMOL_DEVICE_FUNC void build_water_for_acc(
    TMOL_THREAD Ctx const& pass,
    TMOL_THREAD WaterTile<Real> const& tile,
    int tile_start,
    int acc_ind,
    int water_ind) {
  TMOL_THREAD auto const& ctx = pass.inputs;
  using Int = typename Ctx::Inputs::Index;
  using Hybrid = hbond::AcceptorHybridization;
  auto const params = ctx.global_params[0];
  auto const hyb = tile.data->acc_hybridization[acc_ind];
  Real tor, ang;
  if (hyb == Hybrid::sp2) {
    if (water_ind >= ctx.sp2_water_tors.size(0)) return;
    tor = ctx.sp2_water_tors[water_ind];
    ang = params.lkb_water_angle_sp2;
  } else if (hyb == Hybrid::sp3) {
    if (water_ind >= ctx.sp3_water_tors.size(0)) return;
    tor = ctx.sp3_water_tors[water_ind];
    ang = params.lkb_water_angle_sp3;
  } else if (hyb == Hybrid::ring) {
    if (water_ind >= ctx.ring_water_tors.size(0)) return;
    tor = ctx.ring_water_tors[water_ind];
    ang = params.lkb_water_angle_ring;
  } else {
    return;
  }

  int const i = tile.data->acc_inds[acc_ind];
  int const atom = tile.rot_coord_offset + tile_start + i;
  // Donor waters occupy the first slots on a shared heavy atom.
  int const slot = water_ind + tile.data->acc_n_attached_H[acc_ind];
  auto const Axyz = common::coord_from_shared(tile.data->coords, i);
  typename Ctx::Inputs::Bonds bonds{
      tile.block_ind,
      tile.block_type,
      tile.pose_ind,
      ctx.pose_stack_inter_residue_connections,
      ctx.first_rot_block_type,
      ctx.block_type_n_all_bonds,
      ctx.block_type_all_bonds,
      ctx.block_type_atom_all_bond_ranges,
      ctx.block_type_atoms_forming_chemical_bonds};
  bonded_atom::BlockCentricAtom<Int> A{
      tile.block_ind, tile.block_type, tile_start + i};
  auto const bases = hbond::RotamerCentricAcceptorBases<Int>::for_acceptor(
      A, hyb, bonds, ctx.block_type_atom_is_hydrogen);

  // An undefined frame leaves the slot NaN and contributes no derivative.
  if (bases.B.atom == -1 || bases.B0 == bases.B) return;
  auto const Bxyz = load_coord(bases.B, tile, ctx, tile_start);
  auto const B0xyz = load_coord(bases.B0, tile, ctx, tile_start);
  bool const ring = hyb == Hybrid::ring;
  if constexpr (Ctx::backward) {
    auto const dW = build_acc_water<Real>::dV(
        Axyz, Bxyz, B0xyz, params.lkb_water_dist, ang, tor, ring);
    auto const grad = pass.dE_dWxyz[atom][slot];
    // Scatter to the same pose and lockstep copy that load_coord read.
    int const b = rot_coord_offset_for(bases.B, tile, ctx) + bases.B.atom;
    int const b0 = rot_coord_offset_for(bases.B0, tile, ctx) + bases.B0.atom;
    accumulate_water_derivative<Dev>(pass.dE_d_pose_coords[atom], dW.dA, grad);
    accumulate_water_derivative<Dev>(pass.dE_d_pose_coords[b], dW.dB, grad);
    accumulate_water_derivative<Dev>(pass.dE_d_pose_coords[b0], dW.dB0, grad);
  } else {
    pass.water_coords[atom][slot] = build_acc_water<Real>::V(
        Axyz, Bxyz, B0xyz, params.lkb_water_dist, ang, tor, ring);
  }
}

}  // namespace detail

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
