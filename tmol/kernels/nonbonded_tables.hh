#pragma once

#include <cstdint>
#include <type_traits>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/atom_pair_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/hbond/potentials/params_types.hh>
#include <tmol/score/lk_ball/potentials/params_types.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol::kernels {

// Standalone scores and fused plans use the same chemical tables. Inputs
// supplies checked views over either strided Torch tensors or TensorRefs.
template <
    bool charged,
    Device D,
    typename Real,
    int Rank,
    typename GradReal = Real>
using AtomPairContext = score::common::AtomPairCtx<
    charged,
    score::common::TViewBinder<D>::template View,
    Real,
    Rank,
    GradReal>;

template <Device D, typename Real>
using FusedPairContext = score::ljlk::potentials::
    LJLKElecCtxT<score::common::TViewBinder<D>::template View, Real, int32_t>;

template <
    bool Charged,
    template <typename, int> class View,
    typename Real,
    typename Score,
    typename Inputs>
void bind_radial_tables(
    Score& c,
    score::common::AtomPairTables<Charged, View, Real>& params,
    Inputs in) {
  using I = int32_t;
  auto const types = c.block_type_n_atoms.size(0);
  auto const ports = c.pose_stack_inter_block_bondsep.size(3);
  c.block_type_n_interblock_bonds = in.template v<I, 1>(1, {types});
  c.block_type_atoms_forming_chemical_bonds =
      in.template v<I, 2>(2, {types, ports});
  c.block_type_all_atoms_ligand_typed =
      in.template v<I, 1>(Charged ? 5 : 4, {types});
  if constexpr (Charged) {
    using namespace score::elec::potentials;
    params.charges = in.template v<Real, 2>(0, {types, -1});
    auto const w = params.charges.size(1);
    params.paths = in.template v<I, 3>(3, {types, w, w});
    params.intra_paths = in.template v<I, 3>(4, {types, w, w});
    params.global_params = in.template v<ElecGlobalParams<Real>, 1>(6, {1});
  } else {
    using namespace score::ljlk::potentials;
    params.atom_types = in.template v<I, 2>(0, {types, -1});
    auto const w = params.atom_types.size(1);
    params.paths = in.template v<I, 3>(3, {types, w, w});
    params.type_params = in.template v<LJLKTypeParams<Real>, 1>(5, {-1});
    params.global_params = in.template v<LJGlobalParams<Real>, 1>(6, {1});
  }
}

// Fused inputs begin with the same seven LJ/LK tensors. The charge
// tables reuse the bond metadata and must have the same atom width.
template <Device D, typename Real, typename Inputs>
void bind_fused_tables(FusedPairContext<D, Real>& c, Inputs in) {
  using score::elec::potentials::ElecGlobalParams;
  bind_radial_tables(c, c.ljlk, in);
  auto const types = c.block_type_n_atoms.size(0);
  auto const w = c.ljlk.atom_types.size(1);
  c.elec.charges = in.template v<Real, 2>(7, {types, w});
  c.elec.paths = in.template v<int32_t, 3>(8, {types, w, w});
  c.elec.intra_paths = in.template v<int32_t, 3>(9, {types, w, w});
  c.elec.global_params = in.template v<ElecGlobalParams<Real>, 1>(10, {1});
}

template <typename Real, typename Water, typename Inputs>
void bind_water_tables(Water& water, Inputs in) {
  using namespace score::lk_ball::potentials;
  using I = int32_t;
  using tmol::portable::Vec;
  auto const types = water.block_type_n_atoms.size(0);
  auto const ports = water.pose_stack_inter_residue_connections.size(2);
  water.block_type_atoms_forming_chemical_bonds =
      in.template v<I, 2>(0, {types, ports});
  water.block_type_n_all_bonds = in.template v<I, 1>(1, {types});
  water.block_type_all_bonds = in.template v<Vec<I, 3>, 2>(2, {types, -1});
  water.block_type_atom_all_bond_ranges =
      in.template v<Vec<I, 2>, 2>(3, {types, -1});
  auto const ta = water.block_type_atom_all_bond_ranges.size(1);
  water.block_type_atom_is_hydrogen = in.template v<I, 2>(4, {types, ta});
  water.block_type_tile_n_donH = in.template v<I, 2>(5, {types, -1});
  auto const tiles = water.block_type_tile_n_donH.size(1);
  water.block_type_tile_n_acc = in.template v<I, 2>(6, {types, tiles});
  water.block_type_tile_donH_inds = in.template v<I, 3>(7, {types, tiles, 32});
  water.block_type_tile_don_hvy_inds =
      in.template v<I, 3>(8, {types, tiles, 32});
  water.block_type_tile_which_donH_for_hvy =
      in.template v<I, 3>(9, {types, tiles, 32});
  water.block_type_tile_acc_inds = in.template v<I, 3>(10, {types, tiles, 32});
  water.block_type_tile_hybridization =
      in.template v<I, 3>(11, {types, tiles, 32});
  water.block_type_tile_acc_n_attached_H =
      in.template v<I, 3>(12, {types, tiles, 32});
  water.global_params =
      in.template v<LKBallWaterGenGlobalParams<Real>, 1>(13, {1});
  water.sp2_water_tors = in.template v<Real, 1>(14, {-1});
  water.sp3_water_tors = in.template v<Real, 1>(15, {-1});
  water.ring_water_tors = in.template v<Real, 1>(16, {-1});
}

template <typename Real, typename Score, typename Inputs>
void bind_lk_ball_tables(
    Score& score, Inputs in, int64_t ta = -1, int64_t tiles = -1) {
  using namespace score::lk_ball::potentials;
  using I = int32_t;
  auto const types = score.block_type_n_atoms.size(0);
  score.block_type_path_distance = in.template v<I, 3>(0, {types, ta, ta});
  score.block_type_tile_n_polar_atoms = in.template v<I, 2>(1, {types, tiles});
  tiles = score.block_type_tile_n_polar_atoms.size(1);
  score.block_type_tile_n_occluder_atoms =
      in.template v<I, 2>(2, {types, tiles});
  score.block_type_tile_pol_occ_inds =
      in.template v<I, 3>(3, {types, tiles, 32});
  score.block_type_tile_lk_ball_params =
      in.template v<LKBallTypeParams<Real>, 3>(4, {types, tiles, 32});
  score.global_params = in.template v<LKBallGlobalParams<Real>, 1>(5, {1});
}

template <Device D, typename Real, typename Score, typename Inputs>
void bind_hbond_tables(Score& score, Inputs in, int64_t ta = -1) {
  using namespace score::hbond::potentials;
  using I = int32_t;
  auto const types = score.block_type_n_atoms.size(0);
  score.block_type_path_distance = in.template v<I, 3>(0, {types, ta, ta});
  score.block_type_tile_n_donH = in.template v<I, 2>(1, {types, -1});
  auto const tiles = score.block_type_tile_n_donH.size(1);
  score.block_type_tile_n_acc = in.template v<I, 2>(2, {types, tiles});
  score.block_type_tile_donH_inds = in.template v<I, 3>(3, {types, tiles, 32});
  score.block_type_tile_acc_inds = in.template v<I, 3>(4, {types, tiles, 32});
  score.block_type_tile_donor_type = in.template v<I, 3>(5, {types, tiles, 32});
  score.block_type_tile_acceptor_type =
      in.template v<I, 3>(6, {types, tiles, 32});
  score.block_type_tile_hybridization =
      in.template v<I, 3>(7, {types, tiles, 32});
  score.pair_params = in.template v<HBondPairParams<Real>, 2>(8, {-1, -1});
  score.pair_polynomials = in.template v<HBondPolysFor<D>, 2>(
      9, {score.pair_params.size(0), score.pair_params.size(1)});
  score.global_params = in.template v<HBondGlobalParams<Real>, 1>(10, {1});
  score.derived_atom_inds =
      in.template v<I, 2>(11, {score.rot_coords.size(0), 3});
}

}  // namespace tmol::kernels
