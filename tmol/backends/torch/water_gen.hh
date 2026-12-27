#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/params_types.hh>

namespace tmol::torch_bridge::detail {

template <Device D, typename Real>
auto bind_water_inputs(const Tensor& rot_coords, const std::vector<Tensor>& a) {
  TORCH_CHECK(a.size() == water_input_count, "Invalid LK-ball water metadata");
  score::lk_ball::potentials::WaterGenInputsT<
      score::common::TViewBinder<D>::template View,
      Real,
      int32_t>
      c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.first_rot_for_block = TCAST(a[1]);
  c.first_rot_block_type = TCAST(a[2]);
  c.block_ind_for_rot = TCAST(a[3]);
  c.pose_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[5]);
  c.rot_offset_for_block = TCAST(a[6]);
  c.lockstep_group_for_block = TCAST(a[7]);
  c.pose_stack_inter_residue_connections = TCAST(a[8]);
  c.block_type_n_atoms = TCAST(a[9]);
  kernels::bind_water_tables<Real>(c, TorchViews<D>{a, 10});
  TORCH_CHECK(
      c.rot_coord_offset.size(0) <= INT32_MAX, "Too many LK-ball rotamers");
  return c;
}

}  // namespace tmol::torch_bridge::detail
