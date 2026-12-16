#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/hbond/potentials/gen_hbond_bases_ctx.hh>

namespace tmol::torch_bridge::detail {

template <Device D, typename Real, typename Launch>
std::vector<Tensor> hbond_bases(
    bool compute_coords, const std::vector<Tensor>& a, Launch launch) {
  using Int = int32_t;
  int64_t n_atoms = a[0].size(0);
  auto dc = compute_coords
                ? TPack<Vec<Real, 3>, 2, D>::full({n_atoms, 3}, Real(NAN))
                : TPack<Vec<Real, 3>, 2, D>::empty({0, 3});
  auto di = TPack<Int, 2, D>::full({n_atoms, 3}, -1);
  score::hbond::potentials::
      HBondBasesCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{};
  c.rot_coords = TCAST(a[0]);
  c.rot_coord_offset = TCAST(a[1]);
  c.first_rot_for_block = TCAST(a[2]);
  c.first_rot_block_type = TCAST(a[3]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.pose_ind_for_rot = TCAST(a[5]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.pose_stack_inter_residue_connections = TCAST(a[7]);
  c.block_type_n_atoms = TCAST(a[8]);
  c.block_type_n_interblock_bonds = TCAST(a[9]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[10]);
  c.block_type_n_all_bonds = TCAST(a[11]);
  c.block_type_all_bonds = TCAST(a[12]);
  c.block_type_atom_all_bond_ranges = TCAST(a[13]);
  c.block_type_tile_n_donH = TCAST(a[14]);
  c.block_type_tile_n_acc = TCAST(a[15]);
  c.block_type_tile_donH_inds = TCAST(a[16]);
  c.block_type_tile_acc_inds = TCAST(a[17]);
  c.block_type_tile_hybridization = TCAST(a[18]);
  c.block_type_atom_is_hydrogen = TCAST(a[19]);
  c.derived_coords = dc.view;
  c.derived_atom_inds = di.view;
  launch(c);
  return {dc.tensor, di.tensor};
}

}  // namespace tmol::torch_bridge::detail
