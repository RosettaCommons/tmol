#pragma once

#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>

namespace tmol {
namespace score {
namespace common {

// Atom-type and charge scores share the traversal and result layout. Only
// the per-atom parameters and bond paths depend on the term.
template <bool Charged, template <typename, int> class View, typename Real>
struct AtomPairTables;

template <template <typename, int> class View, typename Real>
struct AtomPairTables<false, View, Real> {
  using Atom = int32_t;
  using GlobalParams = ljlk::potentials::LJGlobalParams<Real>;
  View<int32_t, 2> atom_types;
  View<int32_t, 3> paths;
  View<ljlk::potentials::LJLKTypeParams<Real>, 1> type_params;
  View<GlobalParams, 1> global_params;

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(TMOL_THREAD F& f) {
    f(atom_types);
    f(paths);
    f(type_params);
    f(global_params);
  }
};

template <template <typename, int> class View, typename Real>
struct AtomPairTables<true, View, Real> {
  using Atom = Real;
  using GlobalParams = elec::potentials::ElecGlobalParams<Real>;
  View<Real, 2> charges;
  View<int32_t, 3> paths;
  View<int32_t, 3> intra_paths;
  View<GlobalParams, 1> global_params;

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(TMOL_THREAD F& f) {
    f(charges);
    f(paths);
    f(intra_paths);
    f(global_params);
  }
};

// Pose outputs and upstream weights use [term, pose, block, block].
// Sparse outputs use [term, pair].
template <
    bool Charged,
    template <typename, int> class View,
    typename Real,
    int OutRank,
    typename GradReal = Real>
struct AtomPairCtx {
  using Scalar = Real;
  using GradientReal = GradReal;
  using Tables = AtomPairTables<Charged, View, Real>;
  enum { is_rotamer = OutRank == 2, charged = Charged };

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
