#pragma once

#include <tmol/score/bonded_atom.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/identification.hh>
#include <tmol/score/hbond/potentials/gen_hbond_bases_ctx.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

// Unused slots stay -1 (NaN). An active site with no base is -2 (zero).
template <typename Ctx>
TMOL_DEVICE_FUNC int base_atom_index(
    TMOL_THREAD Ctx const& ctx,
    bonded_atom::BlockCentricAtom<int32_t> atom,
    int rot,
    int block,
    int pose) {
  if (atom.atom < 0) return -2;
  int source =
      atom.block == block ? rot : ctx.first_rot_for_block[pose][atom.block];
  int index = ctx.rot_coord_offset[source] + atom.atom;
  return index < 0 ? -2 : index;
}

// Each rotamer owns its output rows. Each lane reads its site directly from
// the donor or acceptor table, with no coordinate loads or shared scratch.
template <
    template <tmol::Device> class DeviceOps,
    tmol::Device Dev,
    typename launch_t,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC void hbond_bases_gen(
    TMOL_THREAD Ctx const& ctx, int rot, common::WorkgroupLane<Dev> lane = {}) {
  CTA_LAUNCH_T_PARAMS;
  constexpr int tile_size = 32;
  int const type = ctx.block_type_ind_for_rot[rot];
  if (type == -1) return;
  int const block = ctx.block_ind_for_rot[rot];
  int const pose = ctx.pose_ind_for_rot[rot];
  int const offset = ctx.rot_coord_offset[rot];
  bonded_atom::RotamerCentricIndexedBonds<int32_t, Ctx::template ViewT> bonds{
      block,
      type,
      pose,
      ctx.pose_stack_inter_residue_connections,
      ctx.first_rot_block_type,
      ctx.block_type_n_all_bonds,
      ctx.block_type_all_bonds,
      ctx.block_type_atom_all_bond_ranges,
      ctx.block_type_atoms_forming_chemical_bonds};

  int const n_atoms = ctx.block_type_n_atoms[type];
  for (int start = 0; start < n_atoms; start += tile_size) {
    int const tile = start / tile_size;
    int const donors = ctx.block_type_tile_n_donH[type][tile];
    int const acceptors = ctx.block_type_tile_n_acc[type][tile];
    auto resolve = ([TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(int tid) {
      for (int i = tid; i < donors + acceptors; i += nt) {
        if (i < donors) {
          int h = start + ctx.block_type_tile_donH_inds[type][tile][i];
          auto donor = RotamerCentricDonorBase<int32_t>::for_polar_H(
              {block, type, h}, bonds, ctx.block_type_atom_is_hydrogen);
          ctx.derived_atom_inds[offset + h][0] =
              base_atom_index(ctx, donor.D, rot, block, pose);
        } else {
          int j = i - donors;
          int a = start + ctx.block_type_tile_acc_inds[type][tile][j];
          auto bases = RotamerCentricAcceptorBases<int32_t>::for_acceptor(
              {block, type, a},
              ctx.block_type_tile_hybridization[type][tile][j],
              bonds,
              ctx.block_type_atom_is_hydrogen);
          ctx.derived_atom_inds[offset + a][1] =
              base_atom_index(ctx, bases.B, rot, block, pose);
          ctx.derived_atom_inds[offset + a][2] =
              base_atom_index(ctx, bases.B0, rot, block, pose);
        }
      }
    });
    DeviceOps<Dev>::template for_each_in_workgroup<nt>(resolve, lane);
  }
}

}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
