#pragma once

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>

namespace tmol {
namespace score {
namespace common {
namespace count_pair {

// Slot of block2 in a near-block row, else of an empty slot whose separations
// are the cap (see InterBlockBondsep).
template <typename NearBlockRow>
TMOL_HOST_DEVICE_FUNC int near_block_slot(
    NearBlockRow near_blocks, int block2) {
  int const last = int(near_blocks.size(0)) - 1;
  int slot = 0;
  while (slot < last && near_blocks[slot][0] != block2
         && near_blocks[slot][0] >= 0) {
    ++slot;
  }
  return slot;
}

// Each row of the shared path-distance table spans one tile of N atoms.
template <int N, class T>
static TMOL_HOST_DEVICE_FUNC int shared_mem_inter_block_separation(
    int const max_important_bond_separation,
    int atom_ind_1,
    int atom_ind_2,
    int const n_conn1,
    int const n_conn2,
    TMOL_SHARED_PTR(T const) path_dist1,  // size max_n_conn * N
    TMOL_SHARED_PTR(T const) path_dist2,  // size max_n_conn * N
    TMOL_SHARED_PTR(T const) conn_seps) {
  int separation = max_important_bond_separation + 1;

  for (int ii = 0; ii < n_conn1; ++ii) {
    int const ii_alt_bonds_to_conn = path_dist1[ii * N + atom_ind_1];
    for (int jj = 0; jj < n_conn2; ++jj) {
      int ii_jj_interblock_bond_sep = conn_seps[ii * n_conn2 + jj];

      int const jj_neighb_bonds_to_conn = path_dist2[jj * N + atom_ind_2];
      int const ii_jj_sep = ii_alt_bonds_to_conn + ii_jj_interblock_bond_sep
                            + jj_neighb_bonds_to_conn;
      if (ii_jj_sep < separation) {
        separation = ii_jj_sep;
      }
    }
  }
  return separation;
}

// Electrostatics and LJ/LK apply the same rule to inter-block pairs.
template <int TILE, typename Data>
TMOL_HOST_DEVICE_FUNC int interres_separation(
    TMOL_THREAD Data const& inter_dat,
    int atom_tile_ind1,
    int atom_tile_ind2,
    bool crossover_3full) {
  int separation = inter_dat.min_separation;
  if (separation <= inter_dat.max_important_bond_separation) {
    separation = shared_mem_inter_block_separation<TILE>(
        inter_dat.max_important_bond_separation,
        atom_tile_ind1,
        atom_tile_ind2,
        inter_dat.r1.n_conn,
        inter_dat.r2.n_conn,
        inter_dat.r1.path_dist,
        inter_dat.r2.path_dist,
        inter_dat.conn_seps);
  }
  if (crossover_3full && (separation == 3 || separation == 4)) separation = 5;
  return separation;
}

}  // namespace count_pair
}  // namespace common
}  // namespace score
}  // namespace tmol
