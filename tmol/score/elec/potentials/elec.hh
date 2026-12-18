#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/score/common/atom_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/elec/potentials/params_types.hh>
#include <tmol/score/elec/potentials/potentials.hh>

#define TMOL_CHARGE_PAIR_SCORES(V) \
  V(elec, tmol::score::elec::potentials::ElecPotential, 0)

namespace tmol {
namespace score {
namespace elec {
namespace potentials {

using common::AtomPairResult;

template <typename Real>
class ElecSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  // Partial charges are not tiled. They sit contiguously in the block type's
  // own row of the charge table, so the tile can point at that row directly
  // instead of copying it: 256 bytes of threadgroup memory and one
  // cooperative copy per tile saved, and threadgroup memory is what bounds
  // this kernel's occupancy. The table is a few kilobytes shared by every
  // workgroup, so the reads hit cache. Coordinates still have to be tiled --
  // they are gathered from a per-pose array, not a per-block-type one.
  TMOL_DEVICE_PTR(Real) charges;
  TMOL_SHARED_PTR(unsigned char) path_dist;

  TMOL_DEVICE_FUNC Real parameter(int i, int) const { return charges[i]; }
};

template <typename Real, int Channels = 1>
class ElecScoringData {
 public:
  enum { charged = true };
  ElecSingleResData<Real> r1;
  ElecSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  ElecGlobalParams<Real> global_params;
  tmol::portable::array<Real, Channels> totals;
};

template <typename Real, int TILE_SIZE, int MAX_N_CONN>
struct ElecBlockPairSharedData {
  Real coords1[TILE_SIZE * 3];  // 768 bytes for coords
  Real coords2[TILE_SIZE * 3];
  int conn_ats1[MAX_N_CONN];  // Full residue atom indices, including atoms
                              // above 255.
  int conn_ats2[MAX_N_CONN];
  unsigned char path_dist1[MAX_N_CONN * TILE_SIZE];  // 384 bytes
  unsigned char path_dist2[MAX_N_CONN * TILE_SIZE];
  unsigned char conn_seps[MAX_N_CONN * MAX_N_CONN];  // 144 bytes
};

struct ElecPotential {
  enum { channels = 1 };

  template <bool Derivatives, typename Real>
  static TMOL_DEVICE_FUNC AtomPairResult<Real, channels> evaluate(
      Real dist,
      int separation,
      Real q1,
      Real q2,
      ElecGlobalParams<Real> global) {
    AtomPairResult<Real, channels> pair{};
    tie(pair.energy[0], pair.derivative[0]) =
        elec_delec_ddist(dist, q1, q2, Real(separation), global);
    return pair;
  }
};

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
