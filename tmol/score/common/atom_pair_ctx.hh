#pragma once

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace common {

// Pose outputs and upstream weights use [term, pose, block, block].
// Sparse outputs use [term, pair]. Layout supplies the per-atom tables and
// the charge-layout policy; see tmol/score/<layout>/potentials/.
template <
    class Layout,
    template <typename, int> class View,
    typename Real,
    int OutRank,
    typename GradReal = Real>
struct AtomPairCtx {
  using Scalar = Real;
  using GradientReal = GradReal;
  using Tables = typename Layout::template Tables<View, Real>;
  enum { is_rotamer = OutRank == 2, charged = Layout::charged };

  View<tmol::portable::Vec<Real, 3>, 1> rot_coords;
  View<int32_t, 1> rot_coord_offset;
  View<int32_t, 1> block_type_ind_for_rot;
  View<int32_t, 1> block_ind_for_rot;
  View<int32_t, 2> rot_offset_for_block;
  View<int32_t, 4> pose_stack_near_blocks;
  View<int8_t, 5> pose_stack_inter_block_bondsep;
  View<int32_t, 1> block_type_n_atoms;
  View<int32_t, 1> block_type_n_interblock_bonds;
  View<int32_t, 2> block_type_atoms_forming_chemical_bonds;
  View<int32_t, 1> block_type_all_atoms_ligand_typed;
  Tables params;
  View<int32_t, 2> dispatch_indices;
  View<int32_t, 1> block_neighbors;
  View<Real, OutRank> output;
  View<Real, OutRank> dTdV;
  View<tmol::portable::Vec<GradReal, 3>, 2> dV_dcoords;

  int max_n_blocks = {};
  int max_n_upper_triangle_inds = {};
  bool output_block_pair_energies = {};

  // Metal uses the same order to bind host buffers and rebuild shader views.
  enum { n_views = 20 };
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    f(rot_coords);
    f(rot_coord_offset);
    f(block_type_ind_for_rot);
    f(block_ind_for_rot);
    f(rot_offset_for_block);
    f(pose_stack_near_blocks);
    f(pose_stack_inter_block_bondsep);
    f(block_type_n_atoms);
    f(block_type_n_interblock_bonds);
    f(block_type_atoms_forming_chemical_bonds);
    f(block_type_all_atoms_ligand_typed);
    params.visit_views(f);
    f(dispatch_indices);
    f(block_neighbors);
    f(output);
    f(dTdV);
    f(dV_dcoords);
  }

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F f) {
    f(max_n_blocks);
    f(max_n_upper_triangle_inds);
    f(output_block_pair_energies);
  }
};

}  // namespace common
}  // namespace score
}  // namespace tmol
