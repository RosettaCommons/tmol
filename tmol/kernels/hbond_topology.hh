// Lightweight HBond topology and base-index TensorRef binders.
#pragma once

#include <cstdint>

#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>

namespace tmol::kernels {

struct HBondDims {
  int64_t poses, blocks, rots, ports, types, type_atoms;
};

template <Device D>
HBondDims bind_hbond_topology(
    Views<D> in,
    score::hbond::potentials::HBondBasesCtxT<
        score::common::TViewBinder<D>::template View>& b,
    int i0,
    int i1,
    bool sparse,
    int sparse_type_idx,
    int64_t expected_poses = -1) {
  b.first_rot_for_block = in(i0 + 1, {expected_poses, -1});
  auto poses = b.first_rot_for_block.size(0);
  auto blocks = b.first_rot_for_block.size(1);
  b.first_rot_block_type = in(i0 + 2, {poses, blocks});
  b.rot_coord_offset = in(i0, {sparse ? -1 : poses * blocks});
  auto rots = b.rot_coord_offset.size(0);
  b.block_ind_for_rot = in(i0 + 3, {rots});
  b.pose_ind_for_rot = in(i0 + 4, {rots});
  b.block_type_ind_for_rot =
      sparse ? in.template v<int32_t, 1>(sparse_type_idx, {rots})
             : contiguous_view<int32_t, 1, D>(in[i0 + 2].data, {rots});
  b.pose_stack_inter_residue_connections = in(i0 + 5, {poses, blocks, -1});
  auto ports = b.pose_stack_inter_residue_connections.size(2);
  check(
      ports <= score::common::atom_pair_max_connections,
      "HBond native connection capacity exceeded");
  b.block_type_n_atoms = in(i1, {-1});
  auto types = b.block_type_n_atoms.size(0);
  b.block_type_n_interblock_bonds = in(i1 + 1, {types});
  b.block_type_atoms_forming_chemical_bonds = in(i1 + 2, {types, ports});
  b.block_type_n_all_bonds = in(i1 + 3, {types});
  b.block_type_all_bonds = in(i1 + 4, {types, -1});
  b.block_type_atom_all_bond_ranges = in(i1 + 5, {types, -1});
  auto type_atoms = b.block_type_atom_all_bond_ranges.size(1);
  b.block_type_atom_is_hydrogen = in(i1 + 6, {types, type_atoms});
  return {poses, blocks, rots, ports, types, type_atoms};
}

template <Device D>
auto bind_hbond_bases(Views<D> in, bool sparse) {
  score::hbond::potentials::HBondBasesCtxT<
      score::common::TViewBinder<D>::template View>
      b{};
  auto d = bind_hbond_topology<D>(in, b, 0, 6, sparse, 18);
  b.block_type_tile_n_donH = in(13, {d.types, -1});
  auto tiles = b.block_type_tile_n_donH.size(1);
  b.block_type_tile_n_acc = in(14, {d.types, tiles});
  b.block_type_tile_donH_inds = in(15, {d.types, tiles, 32});
  b.block_type_tile_acc_inds = in(16, {d.types, tiles, 32});
  b.block_type_tile_hybridization = in(17, {d.types, tiles, 32});
  return b;
}

struct HBondBaseIndicesStage : StageBase {
  static int fill(int64_t, size_t, bool) { return 0xff; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    using namespace score::hbond::potentials;
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == (s.op ? 19 : 18)
            && s.out.size() == 1 && s.extent >= 0 && s.extent <= INT32_MAX / 3,
        "invalid HBond base-indices operands");
    auto b = bind_hbond_bases<D>(Views<D>{s.a}, s.op == 1);
    b.derived_atom_inds = Views<D>{s.out}(0, {s.extent, 3});
    s.clear();
    ContextManager ctx;
    launch_hbond_bases<Ops, D>(ctx, b);
  }
};

}  // namespace tmol::kernels
