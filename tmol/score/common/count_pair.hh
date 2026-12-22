#pragma once

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>

#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>

#if !TMOL_PORTABLE_METAL
#include <cassert>
#endif

namespace tmol {
namespace score {
namespace common {

template <typename Real>
struct AtomPairTile {
  enum { size = atom_pair_tile_size, connections = atom_pair_max_connections };
  Real coords1[size * 3], coords2[size * 3];
  int conn_ats1[connections], conn_ats2[connections];
  unsigned char path_dist1[connections * size], path_dist2[connections * size];
  unsigned char conn_seps[connections * connections];
};

// A workgroup reuses the tile for the reduction after its last pair.
// Metal entries must declare this storage at kernel scope.
template <typename Real, class launch_t, typename Tile = AtomPairTile<Real>>
union AtomPairSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;
#if !TMOL_PORTABLE_METAL
  AtomPairSharedMem() {}
#endif
  Tile m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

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

// Above four bonds, all atom pairs use the unscaled interaction.
enum { max_important_bond_separation = 4 };

// Stage the connection atoms and their pairwise separations once per block
// pair. A zero connection count also skips per-tile path loads for distant
// blocks and for intra-block pairs, which use their own distance table.
template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int nt,
    typename Ctx,
    typename Data,
    typename Shared>
TMOL_DEVICE_FUNC void prepare(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD BlockPair const& pair,
    TMOL_THREAD Data& data,
    TMOL_SHARED_REF(Shared) m,
    WorkgroupLane<D> lane) {
  data.r1.block_type = pair.type1;
  data.r2.block_type = pair.type2;
  data.r1.rot_coord_offset = ctx.rot_coord_offset[pair.rot1];
  data.r2.rot_coord_offset = ctx.rot_coord_offset[pair.rot2];
  data.r1.n_atoms = ctx.block_type_n_atoms[pair.type1];
  data.r2.n_atoms = ctx.block_type_n_atoms[pair.type2];
  data.r1.n_conn = data.r2.n_conn = 0;
  data.conn_seps = m.conn_seps;
  data.min_separation = 0;
  if (pair.block1 == pair.block2) return;

  auto const row = ctx.pose_stack_near_blocks[pair.pose][pair.block1];
  int const slot = near_block_slot(row, pair.block2);
  data.min_separation = row[slot][1];
  if (data.min_separation > max_important_bond_separation) return;

  int const n1 = ctx.block_type_n_interblock_bonds[pair.type1];
  int const n2 = ctx.block_type_n_interblock_bonds[pair.type2];
  assert(n1 <= int(sizeof(m.conn_ats1) / sizeof(int)));
  assert(n2 <= int(sizeof(m.conn_ats2) / sizeof(int)));
  data.r1.n_conn = n1;
  data.r2.n_conn = n2;
  auto load = [&](int tid) {
    for (int i = tid; i < n1 + n2 + n1 * n2; i += nt) {
      if (i < n1) {
        m.conn_ats1[i] =
            ctx.block_type_atoms_forming_chemical_bonds[pair.type1][i];
      } else if (i < n1 + n2) {
        m.conn_ats2[i - n1] =
            ctx.block_type_atoms_forming_chemical_bonds[pair.type2][i - n1];
      } else {
        int const k = i - n1 - n2;
        m.conn_seps[k] =
            ctx.pose_stack_inter_block_bondsep[pair.pose][pair.block1][slot]
                                              [k / n2][k % n2];
      }
    }
  };
  Dispatch<D>::template for_each_in_workgroup<nt>(load, lane);
}

template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int nt,
    int TILE,
    typename PathDistance,
    typename Residue>
TMOL_DEVICE_FUNC void load_paths(
    PathDistance distances,
    TMOL_THREAD Residue const& res,
    TMOL_SHARED_PTR(int const) conn_ats,
    int start,
    int count,
    WorkgroupLane<D> lane) {
  if (!res.n_conn) return;
  auto load = [&](int tid) {
    for (int i = tid; i < count; i += nt) {
      for (int j = 0; j < res.n_conn; ++j) {
        res.path_dist[j * TILE + i] =
            distances[res.block_type][conn_ats[j]][start + i];
      }
    }
  };
  Dispatch<D>::template for_each_in_workgroup<nt>(load, lane);
}

// Fused terms can supply distinct path tables for the same pair of tiles.
template <int TILE, typename Data>
TMOL_HOST_DEVICE_FUNC int interres_separation(
    TMOL_THREAD Data const& data,
    int atom1,
    int atom2,
    TMOL_SHARED_PTR(unsigned char const) path1,
    TMOL_SHARED_PTR(unsigned char const) path2,
    bool crossover_3full) {
  if (data.min_separation > max_important_bond_separation)
    return data.min_separation;
  int separation = max_important_bond_separation + 1;
  for (int i = 0; i < data.r1.n_conn; ++i) {
    int const left = path1[i * TILE + atom1];
    for (int j = 0; j < data.r2.n_conn; ++j) {
      int const between = data.conn_seps[i * data.r2.n_conn + j];
      int const length = left + between + path2[j * TILE + atom2];
      if (length < separation) separation = length;
    }
  }
  if (crossover_3full && (separation == 3 || separation == 4)) return 5;
  return separation;
}

template <int TILE, typename Data>
TMOL_HOST_DEVICE_FUNC int interres_separation(
    TMOL_THREAD Data const& data,
    int atom1,
    int atom2,
    bool crossover_3full = false) {
  return interres_separation<TILE>(
      data,
      atom1,
      atom2,
      data.r1.path_dist,
      data.r2.path_dist,
      crossover_3full);
}

}  // namespace count_pair
}  // namespace common
}  // namespace score
}  // namespace tmol
