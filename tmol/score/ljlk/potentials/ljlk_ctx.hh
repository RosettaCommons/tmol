#pragma once

#include <tmol/score/ljlk/potentials/params_types.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

using tmol::portable::Vec;

// TView on CPU/CUDA, MetalView in shaders. Pose outputs and upstream
// weights use [term, pose, block, block], sparse outputs use [term, pair].
template <
    template <typename, int> class View,
    typename Real,
    typename Int,
    int OutRank,
    typename GradReal = Real>
struct LJLKCtxT {
  using Scalar = Real;
  using Index = Int;
  using GradientReal = GradReal;
  enum { is_rotamer = OutRank == 2 };

  // Coordinates and the rotamer/block indexing that locates them
  View<Vec<Real, 3>, 1> rot_coords;
  View<Int, 1> rot_coord_offset;
  View<Int, 1> block_ind_for_rot;
  View<Int, 1> pose_ind_for_rot;
  View<Int, 1> block_type_ind_for_rot;
  View<Int, 2> first_rot_block_type;
  View<Int, 2> rot_offset_for_block;

  // Inter-block proximity and bond separation
  View<Int, 4> pose_stack_near_blocks;
  View<int8_t, 5> pose_stack_inter_block_bondsep;
  // Rotamer-pair dispatch list, [3, n_pairs]; bound only by the rotamer
  // entry points, which walk it instead of the block-pair upper triangle.
  View<Int, 2> dispatch_indices;
  View<Int, 1> shared_compact_block_neighbors;

  // Chemical properties of each block type
  View<Int, 1> block_type_n_atoms;
  View<Int, 2> block_type_atom_types;
  View<Int, 1> block_type_n_interblock_bonds;
  View<Int, 2> block_type_atoms_forming_chemical_bonds;
  View<Int, 3> block_type_path_distance;
  View<Int, 1> block_type_all_atoms_ligand_typed;

  View<LJLKTypeParams<Real>, 1> type_params;
  View<LJGlobalParams<Real>, 1> global_params;

  // Outputs
  View<Real, OutRank> output;
  View<Real, OutRank> dTdV;
  // Pair physics remains Real; bindings may widen only gradient accumulation.
  View<Vec<GradReal, 3>, 2> dV_dcoords;

  // Launch-shape constants and the interaction cutoff
  int max_n_blocks = {};
  int max_n_upper_triangle_inds = {};
  bool output_block_pair_energies = {};
  bool require_gradient = {};
  Real max_dis = {};

  // Enumerate the views in a fixed order, applying f to each.
  //
  // One ordering, two uses. The host walks it to bind each view's buffer and
  // to record its shape; the Metal entry walks the same order to rebuild the
  // views. See the comment in elec_ctx.hh for why the list lives in exactly
  // one place.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    f(rot_coords);
    f(rot_coord_offset);
    f(block_ind_for_rot);
    f(pose_ind_for_rot);
    f(block_type_ind_for_rot);
    f(first_rot_block_type);
    f(rot_offset_for_block);
    f(pose_stack_near_blocks);
    f(pose_stack_inter_block_bondsep);
    f(dispatch_indices);
    f(shared_compact_block_neighbors);
    f(block_type_n_atoms);
    f(block_type_atom_types);
    f(block_type_n_interblock_bonds);
    f(block_type_atoms_forming_chemical_bonds);
    f(block_type_path_distance);
    f(block_type_all_atoms_ligand_typed);
    f(type_params);
    f(global_params);
    f(output);
    f(dTdV);
    f(dV_dcoords);
  }

  enum { n_views = 22 };

  // Launch scalars in the order the host writes and the shader reads.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F f) {
    f(max_n_blocks);
    f(max_n_upper_triangle_inds);
    f(output_block_pair_energies);
    f(require_gradient);
    f(max_dis);
  }
};

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
