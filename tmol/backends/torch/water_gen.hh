#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge::detail {

// The joint CUDA backward stores rot_coords before the same 32 positional
// operands used by standalone water generation. Preserve the operator ABI.
template <Device D, typename Real>
auto bind_water_inputs(
    const Tensor& rot_coords,
    const std::vector<Tensor>& args,
    std::size_t offset = 0) {
  TORCH_CHECK(args.size() == offset + 32, "Invalid LK-ball water metadata");
  auto const* a = args.data() + offset;
  score::lk_ball::potentials::WaterGenInputsT<
      score::common::TViewBinder<D>::template View,
      Real,
      int32_t>
      c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.first_rot_for_block = TCAST(a[2]);
  c.first_rot_block_type = TCAST(a[3]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.pose_ind_for_rot = TCAST(a[5]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.lockstep_group_for_block = TCAST(a[11]);
  c.pose_stack_inter_residue_connections = TCAST(a[12]);
  c.block_type_n_atoms = TCAST(a[13]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[15]);
  c.block_type_n_all_bonds = TCAST(a[16]);
  c.block_type_all_bonds = TCAST(a[17]);
  c.block_type_atom_all_bond_ranges = TCAST(a[18]);
  c.block_type_tile_n_donH = TCAST(a[19]);
  c.block_type_tile_n_acc = TCAST(a[20]);
  c.block_type_tile_donH_inds = TCAST(a[21]);
  c.block_type_tile_don_hvy_inds = TCAST(a[22]);
  c.block_type_tile_which_donH_for_hvy = TCAST(a[23]);
  c.block_type_tile_acc_inds = TCAST(a[24]);
  c.block_type_tile_hybridization = TCAST(a[25]);
  c.block_type_tile_acc_n_attached_H = TCAST(a[26]);
  c.block_type_atom_is_hydrogen = TCAST(a[27]);
  c.global_params = TCAST(a[28]);
  c.sp2_water_tors = TCAST(a[29]);
  c.sp3_water_tors = TCAST(a[30]);
  c.ring_water_tors = TCAST(a[31]);
  TORCH_CHECK(
      c.rot_coord_offset.size(0) <= INT32_MAX, "Too many LK-ball rotamers");
  return c;
}

}  // namespace tmol::torch_bridge::detail
