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
  bonded_atom::BlockCentricAtom<Int> A, B, B0;

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def sp2_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using Atom = bonded_atom::BlockCentricAtom<Int>;
    // The plane needs both bases, so a candidate base that carries no second
    // one is passed over: a diatomic acceptor's other atom is a dead end, while
    // the metal it coordinates is not.
    Atom B{-1, -1, -1}, B0{-1, -1, -1};
    for (Atom candidate : bonds.bound_to(A)) {
      if (candidate.atom < 0) continue;
      if (bt_atom_is_hydrogen[candidate.block_type][candidate.atom]) continue;
      // Skip walking back to A.block after leaving it: during redesign,
      // another atom on A.block may differ from A only because A.block uses a
      // candidate block type.
      for (Atom other : bonds.bound_to(candidate)) {
        if (other.atom < 0) continue;
        if (candidate.block != A.block && other.block == A.block) continue;
        if (other != A) {
          B = candidate;
          B0 = other;
          break;
        }
      }
      if (B0.atom != -1) break;
    }
    if (B0.atom == -1) return {A, {-1, -1, -1}, {-1, -1, -1}};
    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def sp3_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using Atom = bonded_atom::BlockCentricAtom<Int>;
    Atom B{-1, -1, -1}, B0{-1, -1, -1};
    // B is the primary (heavy-atom) base that A is bonded to.
    for (Atom other : bonds.bound_to(A)) {
      if (other.atom < 0) continue;
      if (!bt_atom_is_hydrogen[other.block_type][other.atom]) {
        B = other;
        break;
      }
    }
    // B0: a bonded hydrogen, else any other bonded atom, else B itself
    // (B0 == B signals no distinct second base: lk_ball skips, hbond uses B).
    for (Atom other : bonds.bound_to(A)) {
      if (other.atom < 0) continue;
      if (other != B && bt_atom_is_hydrogen[other.block_type][other.atom]) {
        B0 = other;
        break;
      }
    }
    if (B0.atom == -1) {
      for (Atom other : bonds.bound_to(A)) {
        if (other.atom < 0) continue;
        if (other != B) {
          B0 = other;
          break;
        }
      }
    }
    if (B0.atom == -1) B0 = B;
    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def ring_acceptor_base(
      bonded_atom::BlockCentricAtom<Int> A,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    using Atom = bonded_atom::BlockCentricAtom<Int>;
    Atom B{-1, -1, -1}, B0{-1, -1, -1};
    for (Atom other : bonds.bound_to(A)) {
      if (other.atom < 0) continue;
      if (!bt_atom_is_hydrogen[other.block_type][other.atom]) {
        B = other;
        break;
      }
    }
    if (B.atom == -1) return {A, {-1, -1, -1}, {-1, -1, -1}};
    for (Atom other : bonds.bound_to(A)) {
      if (other.atom < 0) continue;
      if (other != B && !bt_atom_is_hydrogen[other.block_type][other.atom]) {
        B0 = other;
        break;
      }
    }
    if (B0.atom == -1) return {A, {-1, -1, -1}, {-1, -1, -1}};
    return {A, B, B0};
  }

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def for_acceptor(
      bonded_atom::BlockCentricAtom<Int> A,
      Int hybridization,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricAcceptorBases {
    if (hybridization == AcceptorHybridization::sp2)
      return sp2_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    if (hybridization == AcceptorHybridization::sp3)
      return sp3_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    if (hybridization == AcceptorHybridization::ring)
      return ring_acceptor_base(A, bonds, bt_atom_is_hydrogen);
    return {A, {-1, -1, -1}, {-1, -1, -1}};
  }
};

template <typename Int>
struct RotamerCentricDonorBase {
  bonded_atom::BlockCentricAtom<Int> H, D;

  template <template <typename, int> class View, typename AtomIsHydrogenView>
  static def for_polar_H(
      bonded_atom::BlockCentricAtom<Int> H,
      bonded_atom::RotamerCentricIndexedBonds<Int, View> bonds,
      AtomIsHydrogenView bt_atom_is_hydrogen) -> RotamerCentricDonorBase<Int> {
    bonded_atom::BlockCentricAtom<Int> D{-1, -1, -1};
    for (auto other : bonds.bound_to(H)) {
      if (other.atom < 0) continue;
      if (!bt_atom_is_hydrogen[other.block_type][other.atom]) D = other;
    }
    return {H, D};
  }
};

#undef def

}  // namespace hbond
}  // namespace score
}  // namespace tmol
