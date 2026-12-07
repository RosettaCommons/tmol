#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/score/bonded_atom.hh>

#undef B0

namespace tmol {
namespace score {
namespace hbond {

#define def auto TMOL_HOST_DEVICE_FUNC

// Enumerators, not `static constexpr int` members: Metal requires every
// program-scope variable to live in the `constant` address space, and a
// static data member is program scope. See traits.hh for the same pattern.
struct AcceptorHybridization {
  enum { none = 0, sp2 = 1, sp3 = 2, ring = 3 };
};

using tmol::portable::Vec;

template <typename Int>
struct RotamerCentricAcceptorBases {
  bonded_atom::BlockCentricAtom<Int> A;
  bonded_atom::BlockCentricAtom<Int> B;
  bonded_atom::BlockCentricAtom<Int> B0;

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def sp2_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using bonded_atom::BlockCentricAtom;
    BlockCentricAtom<Int> B({-1, -1, -1});
    BlockCentricAtom<Int> B0({-1, -1, -1});

    // The plane needs both bases, so a candidate base that carries no second
    // one is passed over: a diatomic acceptor's other atom is a dead end, while
    // the metal it coordinates is not.
    for (BlockCentricAtom<Int> candidate : bonds.bound_to(A)) {
      if (candidate.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (bt_atom_is_hydrogen[candidate.block_type][candidate.atom]) {
        continue;
      }

      for (BlockCentricAtom<Int> other_atom : bonds.bound_to(candidate)) {
        if (other_atom.atom < 0) {
          continue;  // an unfilled connection has no atom
        }
        // If we have left the starting residue, then
        // skip other_atom if it has walked back to the
        // starting residue. It may very well be that other_atom != A
        // but only because A.block is being redesigned and we
        // are trying to define the hydrogen bond / lk-ball
        // energy for a block type that's not the one on the Pose
        if (candidate.block != A.block && other_atom.block == A.block) {
          continue;
        }

        if (other_atom != A) {
          B = candidate;
          B0 = other_atom;
          break;
        }
      }

      if (B0.atom != -1) {
        break;
      }
    }

    if (B0.atom == -1) {
      return {A, {-1, -1, -1}, {-1, -1, -1}};
    }

    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def sp3_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using bonded_atom::BlockCentricAtom;
    BlockCentricAtom<Int> B{-1, -1, -1};
    BlockCentricAtom<Int> B0{-1, -1, -1};

    // B is the primary (heavy-atom) base that A is bonded to.
    for (BlockCentricAtom<Int> other_atom : bonds.bound_to(A)) {
      if (other_atom.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (!bt_atom_is_hydrogen[other_atom.block_type][other_atom.atom]) {
        B = other_atom;
        break;
      }
    }

    // B0: a bonded hydrogen, else any other bonded atom, else B itself.
    for (BlockCentricAtom<Int> other_atom : bonds.bound_to(A)) {
      if (other_atom.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (other_atom != B
          && bt_atom_is_hydrogen[other_atom.block_type][other_atom.atom]) {
        B0 = other_atom;
        break;
      }
    }
    if (B0.atom == -1) {
      for (BlockCentricAtom<Int> other_atom : bonds.bound_to(A)) {
        if (other_atom.atom < 0) {
          continue;  // an unfilled connection has no atom
        }
        if (other_atom != B) {
          B0 = other_atom;
          break;
        }
      }
    }
    if (B0.atom == -1) {
      B0 = B;
    }

    // B0 == B signals no distinct second base: lk_ball skips, hbond uses B0=B.
    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def ring_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using bonded_atom::BlockCentricAtom;
    BlockCentricAtom<Int> B{-1, -1, -1};
    BlockCentricAtom<Int> B0{-1, -1, -1};

    for (BlockCentricAtom<Int> other_atom : bonds.bound_to(A)) {
      if (other_atom.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (!bt_atom_is_hydrogen[other_atom.block_type][other_atom.atom]) {
        B = other_atom;
        break;
      }
    }

    if (B.atom == -1) {
      return {A, {-1, -1, -1}, {-1, -1, -1}};
    }

    for (BlockCentricAtom<Int> other_atom : bonds.bound_to(A)) {
      if (other_atom.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (other_atom != B
          && !bt_atom_is_hydrogen[other_atom.block_type][other_atom.atom]) {
        B0 = other_atom;
        break;
      }
    }

    if (B0.atom == -1) {
      return {A, {-1, -1, -1}, {-1, -1, -1}};
    }

    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def for_acceptor(
      bonded_atom::BlockCentricAtom<Int> A,
      Int hybridization,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    if (hybridization == AcceptorHybridization::sp2) {
      return sp2_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    } else if (hybridization == AcceptorHybridization::sp3) {
      return sp3_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    } else if (hybridization == AcceptorHybridization::ring) {
      return ring_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    } else {
      return {A, {-1, -1, -1}, {-1, -1, -1}};
    }
  }
};

template <typename Int>
struct RotamerCentricDonorBase {
  bonded_atom::BlockCentricAtom<Int> H;
  bonded_atom::BlockCentricAtom<Int> D;

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def for_polar_H(
      bonded_atom::BlockCentricAtom<Int> H,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricDonorBase<Int> {
    using bonded_atom::BlockCentricAtom;

    BlockCentricAtom<Int> D{-1, -1, -1};
    for (BlockCentricAtom<Int> other_atom : bonds.bound_to(H)) {
      if (other_atom.atom < 0) {
        continue;  // an unfilled connection has no atom
      }
      if (!bt_atom_is_hydrogen[other_atom.block_type][other_atom.atom]) {
        D = other_atom;
      }
    }
    return {H, D};
  }
};

#undef def

}  // namespace hbond
}  // namespace score
}  // namespace tmol
