#pragma once

// Metal binds the same 28 inputs for both passes. With one metadata buffer
// this leaves exactly two slots for the backward pass on Apple GPUs.

#include <tmol/score/bonded_atom.hh>
#include <tmol/score/lk_ball/potentials/params_types.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

using tmol::portable::Vec;

template <template <typename, int> class View, typename Real, typename Int>
struct WaterGenInputsT {
  using Index = Int;
  using Bonds = bonded_atom::RotamerCentricIndexedBonds<Int, View>;

  // Coordinates and the block indexing that locates them
  View<Vec<Real, 3>, 1> rot_coords;
  View<Int, 1> rot_coord_offset;
  View<Int, 1> pose_ind_for_rot;
  View<Int, 1> block_ind_for_rot;
  View<Int, 1> block_type_ind_for_rot;
  View<Int, 2> first_rot_for_block;
  View<Int, 2> first_rot_block_type;
  View<Int, 2> lockstep_group_for_block;
  View<Int, 2> rot_offset_for_block;
  View<Vec<Int, 2>, 3> pose_stack_inter_residue_connections;

  // Chemical properties of each block type
  View<Int, 1> block_type_n_atoms;
  View<Int, 2> block_type_atoms_forming_chemical_bonds;
  View<Int, 1> block_type_n_all_bonds;
  View<Vec<Int, 3>, 2> block_type_all_bonds;
  View<Vec<Int, 2>, 2> block_type_atom_all_bond_ranges;
  View<Int, 2> block_type_atom_is_hydrogen;

  // Per-tile donor and acceptor listings
  View<Int, 2> block_type_tile_n_donH;
  View<Int, 2> block_type_tile_n_acc;
  View<Int, 3> block_type_tile_donH_inds;
  View<Int, 3> block_type_tile_don_hvy_inds;
  View<Int, 3> block_type_tile_which_donH_for_hvy;
  View<Int, 3> block_type_tile_acc_inds;
  View<Int, 3> block_type_tile_hybridization;
  View<Int, 3> block_type_tile_acc_n_attached_H;

  // Water-building geometry
  View<LKBallWaterGenGlobalParams<Real>, 1> global_params;
  View<Real, 1> sp2_water_tors;
  View<Real, 1> sp3_water_tors;
  View<Real, 1> ring_water_tors;

  // Pass the visitor by reference so outputs follow the last input slot.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_inputs(TMOL_THREAD F& f) {
    f(rot_coords);
    f(rot_coord_offset);
    f(pose_ind_for_rot);
    f(block_ind_for_rot);
    f(block_type_ind_for_rot);
    f(first_rot_for_block);
    f(first_rot_block_type);
    f(lockstep_group_for_block);
    f(rot_offset_for_block);
    f(pose_stack_inter_residue_connections);
    f(block_type_n_atoms);
    f(block_type_atoms_forming_chemical_bonds);
    f(block_type_n_all_bonds);
    f(block_type_all_bonds);
    f(block_type_atom_all_bond_ranges);
    f(block_type_atom_is_hydrogen);
    f(block_type_tile_n_donH);
    f(block_type_tile_n_acc);
    f(block_type_tile_donH_inds);
    f(block_type_tile_don_hvy_inds);
    f(block_type_tile_which_donH_for_hvy);
    f(block_type_tile_acc_inds);
    f(block_type_tile_hybridization);
    f(block_type_tile_acc_n_attached_H);
    f(global_params);
    f(sp2_water_tors);
    f(sp3_water_tors);
    f(ring_water_tors);
  }
};

template <template <typename, int> class View, typename Real, typename Int>
struct WaterGenCtxT {
  using Inputs = WaterGenInputsT<View, Real, Int>;
  Inputs inputs;
  enum { backward = false, n_views = 29 };
  View<Vec<Real, 3>, 2> water_coords;

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F) {}

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    inputs.visit_inputs(f);
    f(water_coords);
  }
};

template <
    template <typename, int> class View,
    typename Real,
    typename Int,
    typename GradReal = Real,
    typename WaterReal = Real>
struct WaterGenDerivCtxT {
  using Inputs = WaterGenInputsT<View, Real, Int>;
  Inputs inputs;
  enum { backward = true, n_views = 30 };
  View<Vec<WaterReal, 3>, 2> dE_dWxyz;
  View<Vec<GradReal, 3>, 1> dE_d_pose_coords;

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F) {}

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    inputs.visit_inputs(f);
    f(dE_dWxyz);
    f(dE_d_pose_coords);
  }
};

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
