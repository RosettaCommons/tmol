#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

#if !TMOL_PORTABLE_METAL
#include <tmol/utility/tensor/TensorAccessor.h>
#endif

namespace tmol {
namespace score {
namespace bonded_atom {

#define def auto TMOL_HOST_DEVICE_FUNC

using tmol::portable::Vec;

// IndexedBonds and BlockCentricIndexedBonds hold TensorAccessor members and
// are reached only from host and CUDA code. RotamerCentricIndexedBonds below
// is the one a Metal kernel needs, and it is templated on the view instead.
#if !TMOL_PORTABLE_METAL

template <typename Int, tmol::Device D>
struct IndexedBonds {
  TensorAccessor<Vec<Int, 2>, 1, D> bonds;
  TensorAccessor<Vec<Int, 2>, 1, D> bond_spans;

  struct BondJIter {
    Int bidx;
    IndexedBonds<Int, D> const& parent;

    def operator++()->BondJIter& {
      bidx++;
      return *this;
    }

    def operator==(BondJIter& other) const->bool { return bidx == other.bidx; }
    def operator!=(BondJIter& other) const->bool { return !(*this == other); }
    def operator*() const->Int& { return parent.bonds[bidx][1]; }
  };

  struct BoundAtomRange {
    Int i;
    IndexedBonds<Int, D> const& parent;

    def begin() -> BondJIter {
      return BondJIter{parent.bond_spans[i][0], parent};
    }

    def end() -> BondJIter {
      return BondJIter{parent.bond_spans[i][1], parent};
    }
  };

  TMOL_HOST_DEVICE_FUNC BoundAtomRange bound_to(Int i) const {
    return BoundAtomRange{i, *this};
  }
};

#endif  // !TMOL_PORTABLE_METAL

template <typename Int>
struct BlockCentricAtom {
  Int block, block_type, atom;

  TMOL_HOST_DEVICE_FUNC bool operator==(
      TMOL_THREAD BlockCentricAtom<Int> const& other) const {
    return block == other.block && block_type == other.block_type
           && atom == other.atom;
  }
  TMOL_HOST_DEVICE_FUNC bool operator!=(
      TMOL_THREAD BlockCentricAtom<Int> const& other) const {
    return !(*this == other);
  }
};

#if !TMOL_PORTABLE_METAL

template <typename Int, tmol::Device D>
struct BlockCentricIndexedBonds {
  // inter_block_connections and block_type are pre-sliced to one Pose.
  TensorAccessor<Vec<Int, 2>, 2, D> inter_block_connections;
  TensorAccessor<Int, 1, D> block_type;

  // Properties of the block types in this molecular system.
  TView<Int, 1, D> block_type_n_all_bonds;
  TView<Vec<Int, 3>, 2, D> block_type_all_bonds;
  TView<Vec<Int, 2>, 2, D> block_type_atom_all_bond_ranges;
  TView<Int, 2, D> block_type_atoms_forming_chemical_bonds;

  struct BondJIter {
    Int block, block_type, bidx;
    BlockCentricIndexedBonds<Int, D> const& parent;

    def operator++()->BondJIter& {
      bidx++;
      return *this;
    }
    def operator==(BondJIter const& other) const->bool {
      return bidx == other.bidx && block == other.block
             && block_type == other.block_type;
    }
    def operator!=(BondJIter const& other) const->bool {
      return !(*this == other);
    }
    def operator*() const->BlockCentricAtom<Int> {
      Int neighb_atm = parent.block_type_all_bonds[block_type][bidx][1];
      if (neighb_atm >= 0) return {block, block_type, neighb_atm};
      // Inter-block chemical bond: look up connection on neighbor block.
      Int conn_id = parent.block_type_all_bonds[block_type][bidx][2];
      Int nbr_conn_id = parent.inter_block_connections[block][conn_id][1];
      if (nbr_conn_id == -1) return {-1, -1, -1};  // undefined connection
      Int nbr_block = parent.inter_block_connections[block][conn_id][0];
      Int nbr_block_type = parent.block_type[nbr_block];
      Int nbr_conn_atom =
          parent.block_type_atoms_forming_chemical_bonds[nbr_block_type]
                                                        [nbr_conn_id];
      return {nbr_block, nbr_block_type, nbr_conn_atom};
    }
  };

  struct BondAtomRange {
    BlockCentricAtom<Int> bcat;
    BlockCentricIndexedBonds<Int, D> const& parent;

    def begin() -> BondJIter {
      return {
          bcat.block,
          bcat.block_type,
          parent.block_type_atom_all_bond_ranges[bcat.block_type][bcat.atom][0],
          parent};
    }
    def end() -> BondJIter {
      return {
          bcat.block,
          bcat.block_type,
          parent.block_type_atom_all_bond_ranges[bcat.block_type][bcat.atom][1],
          parent};
    }
  };

  TMOL_HOST_DEVICE_FUNC BondAtomRange
  bound_to(BlockCentricAtom<Int> bcat) const {
    return {bcat, *this};
  }
};

#endif  // !TMOL_PORTABLE_METAL

// Templated on the view so CPU/CUDA (TView) and Metal (MetalView) share one
// definition. Holds the full views plus pose_ind so the pose slice type does
// not add a second template parameter everywhere this struct travels.
template <typename Int, template <typename, int> class View>
struct RotamerCentricIndexedBonds {
  int const rot_block;
  int const rot_block_type;
  int const pose_ind;
  View<Vec<Int, 2>, 3> inter_block_connections;
  View<Int, 2> neighbor_example_block_types;

  // Properties of the block types in this molecular system.
  View<Int, 1> block_type_n_all_bonds;
  View<Vec<Int, 3>, 2> block_type_all_bonds;
  View<Vec<Int, 2>, 2> block_type_atom_all_bond_ranges;
  View<Int, 2> block_type_atoms_forming_chemical_bonds;

  struct BondJIter {
    Int block, block_type, bidx;
    TMOL_THREAD RotamerCentricIndexedBonds<Int, View> const& parent;

    def operator++()->TMOL_THREAD BondJIter& {
      bidx++;
      return *this;
    }
    def operator==(TMOL_THREAD BondJIter const& other) const->bool {
      return bidx == other.bidx && block == other.block
             && block_type == other.block_type;
    }
    def operator!=(TMOL_THREAD BondJIter const& other) const->bool {
      return !(*this == other);
    }
    def operator*() const->BlockCentricAtom<Int> {
      Int neighb_atm = parent.block_type_all_bonds[block_type][bidx][1];
      if (neighb_atm >= 0) return {block, block_type, neighb_atm};
      // Inter-block chemical bond: look up connection on neighbor block.
      Int conn_id = parent.block_type_all_bonds[block_type][bidx][2];
      Int nbr_conn_id =
          parent.inter_block_connections[parent.pose_ind][block][conn_id][1];
      if (nbr_conn_id == -1) return {-1, -1, -1};  // undefined connection
      Int nbr_block =
          parent.inter_block_connections[parent.pose_ind][block][conn_id][0];
      Int nbr_block_type;
      if (nbr_block == parent.rot_block) {
        nbr_block_type = parent.rot_block_type;
      } else {
        nbr_block_type =
            parent.neighbor_example_block_types[parent.pose_ind][nbr_block];
      }
      Int nbr_conn_atom =
          parent.block_type_atoms_forming_chemical_bonds[nbr_block_type]
                                                        [nbr_conn_id];
      return {nbr_block, nbr_block_type, nbr_conn_atom};
    }
  };

  struct BondAtomRange {
    BlockCentricAtom<Int> bcat;
    TMOL_THREAD RotamerCentricIndexedBonds<Int, View> const& parent;

    def begin() -> BondJIter {
      return {
          bcat.block,
          bcat.block_type,
          parent.block_type_atom_all_bond_ranges[bcat.block_type][bcat.atom][0],
          parent};
    }
    def end() -> BondJIter {
      return {
          bcat.block,
          bcat.block_type,
          parent.block_type_atom_all_bond_ranges[bcat.block_type][bcat.atom][1],
          parent};
    }
  };

  TMOL_HOST_DEVICE_FUNC BondAtomRange
  bound_to(BlockCentricAtom<Int> bcat) const {
    return {bcat, *this};
  }
};

#undef def

}  // namespace bonded_atom
}  // namespace score
}  // namespace tmol
