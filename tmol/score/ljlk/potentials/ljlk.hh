#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/score/common/atom_pair.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/ljlk/potentials/common.hh>
#include <tmol/score/ljlk/potentials/lj.hh>
#include <tmol/score/ljlk/potentials/lk_isotropic.hh>

// Shared by the CPU, CUDA and Metal entry points. IDs 0 and 2 are reserved
// for electrostatics and hydrogen bonds in existing Torch graphs.
#define TMOL_ATOM_PAIR_SCORES(V) \
  V(ljlk, tmol::score::ljlk::potentials::LJLKPotential, 1)

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

using common::AtomPairResult;

template <typename Real>
class LJLKSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  // Atom type indices, not parameter records. The tile used to hold a copy
  // of LJLKTypeParams per atom -- 52 bytes each, 3328 bytes of the block's
  // 5032 -- and threadgroup memory is what bounds this kernel's occupancy:
  // padding the block by 4 KB costs 39% and by 12 KB costs 148%. An index is
  // two bytes, so the two tiles cost 128 bytes instead of 3328, and the
  // parameters are read from the device table in the inner loop. That table
  // is a few kilobytes shared by every workgroup, so it sits in cache.
  TMOL_SHARED_PTR(short) atom_types;
  TMOL_SHARED_PTR(unsigned char) path_dist;

  template <typename Types>
  TMOL_DEVICE_FUNC LJLKTypeParams<Real> parameter(int i, Types types) const {
    return types[atom_types[i]];
  }
};

template <typename Real, int Channels>
class LJLKScoringData {
 public:
  enum { charged = false };
  LJLKSingleResData<Real> r1;
  LJLKSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  LJGlobalParams<Real> global_params;
  tmol::portable::array<Real, Channels> totals;
};

template <typename Real, int TileSize, int MaxNConn>
struct LJLKBlockPairSharedData {
  Real coords1[TileSize * 3];  // 384 bytes for coords
  Real coords2[TileSize * 3];
  short atom_types1[TileSize];  // 64 bytes of type indices, not params
  short atom_types2[TileSize];
  int conn_ats1[MaxNConn];  // Full residue atom indices, including atoms above
                            // 255.
  int conn_ats2[MaxNConn];
  unsigned char path_dist1[MaxNConn * TileSize];  // 384 bytes
  unsigned char path_dist2[MaxNConn * TileSize];
  unsigned char conn_seps[MaxNConn * MaxNConn];  // 144 bytes
};

struct LJLKPotential {
  enum { channels = 3 };

  template <bool Derivatives, typename Real>
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate(
      Real dist,
      int separation,
      LJLKTypeParams<Real> p1,
      LJLKTypeParams<Real> p2,
      LJGlobalParams<Real> global) {
    bool const heavy = !p1.is_hydrogen && !p2.is_hydrogen;
    if constexpr (Derivatives) {
      auto lj = lj_score<Real>::V_dV(
          dist, separation, p1.lj_params(), p2.lj_params(), global);
      typename lk_isotropic_score<Real>::V_dV_t lk{};
      if (heavy) {
        lk = lk_isotropic_score<Real>::V_dV(
            dist, separation, p1.lk_params(), p2.lk_params(), global);
      }
      return {
          {lj.Vatr, lj.Vrep, lk.V},
          {lj.dVatr_ddist, lj.dVrep_ddist, lk.dV_ddist}};
    } else {
      auto lj = lj_score<Real>::V(
          dist, separation, p1.lj_params(), p2.lj_params(), global);
      Real lk =
          heavy ? lk_isotropic_score<Real>::V(
                      dist, separation, p1.lk_params(), p2.lk_params(), global)
                : Real(0);
      return {{lj[0], lj[1], lk}, {}};
    }
  }
};

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
