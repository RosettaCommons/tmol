#pragma once

#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/score/common/tuple.hh>

#include <tmol/score/common/diamond_macros.hh>

namespace tmol {
namespace score {
namespace common {

using portable::Vec;

// A term spanning connections may depend on any direct neighbor.
template <typename Int, Device D>
TMOL_DEVICE_FUNC bool region_is_frozen(
    TView<Int, 2, D> movable,
    TView<Vec<Int, 2>, 3, D> connections,
    int pose,
    int block) {
  if (movable.size(0) == 0 || movable[pose][block] != 0) return false;
  for (int c = 0; c < connections.size(2); ++c) {
    int const neighbor = connections[pose][block][c][0];
    if (neighbor >= 0 && movable[pose][neighbor] != 0) return false;
  }
  return true;
}

template <typename Real>
struct ConnectionOutput {
  Real weight;
  Real* energy;
};

// Forward accumulates one term per pose or upper-triangle block pair.
// Backward reads the corresponding weight and writes only gradients.
template <bool Backward, typename Real, Device D>
TMOL_DEVICE_FUNC ConnectionOutput<Real> connection_output(
    TView<Real, 4, D> values,
    bool block_pair,
    int pose,
    int first,
    int second) {
  if (!Backward && !block_pair) return {Real(1), &values[0][pose][0][0]};
  int const lo = first < second ? first : second;
  int const hi = first < second ? second : first;
  auto& slot = values[0][pose][lo][hi];
  if constexpr (Backward) return {slot, nullptr};
  return {Real(1), &slot};
}

template <typename Int, int N>
TMOL_DEVICE_FUNC Int count_real_atoms(Vec<Int, N> const& v) {
  Int n = 0;
  for (int i = 0; i < N; ++i) {
    if (v[i] != -1) {
      ++n;
    }
  }
  return n;
}

// Assemble a path from the reversed first block and the second block without
// dynamic array indexing so small Vecs stay in registers.
template <typename Int, int ND, int NA, int NB>
TMOL_DEVICE_FUNC void join_tail_head(
    Vec<Int, ND>& dst,
    Vec<Int, NA> const& a,
    Int na,
    Vec<Int, NB> const& b,
    Int nb) {
#pragma unroll
  for (int j = 0; j < ND; ++j) {
    Int val = Int(-1);
    if (j < na) {
      int const idx = NA - int(na) + j;
#pragma unroll
      for (int k = 0; k < NA; ++k) {
        if (k == idx) val = a[k];
      }
    } else if (j < na + nb) {
      int const idx = j - int(na);
#pragma unroll
      for (int k = 0; k < NB; ++k) {
        if (k == idx) val = b[k];
      }
    }
    dst[j] = val;
  }
}

template <typename Int, int size>
TMOL_DEVICE_FUNC Vec<Int, size> atom_local_to_global_indices(
    Vec<Int, size> local_indices, Int offset) {
  // Retain -1 padding when converting to global coordinate indices.
  Vec<Int, size> global_indices;
  for (int i = 0; i < size; ++i)
    global_indices[i] = local_indices[i] == -1 ? -1 : local_indices[i] + offset;
  return global_indices;
}

inline constexpr int MAX_PATHS_FROM_CONN = 13;
// One length and six angles precede the 27 torsions in the table below.
inline constexpr int FIRST_TORSION_PATH = 1 + 6;
inline constexpr int NUM_INTER_RES_PATHS = FIRST_TORSION_PATH + 27;

enum subgraph_type { subgraph_length = 0, subgraph_angle, subgraph_torsion };

// Given an integer, returns a tuple of three integers, a type and two indices
// into the atom_paths_from_conn tensor. Using these indices on two connected
// blocks will give you all combinations of paths that form lengths, angles, and
// torsions. Chose to make this a lookup table because it is clearer and faster
// to simply enumerate the possibilities.
template <typename Int>
TMOL_DEVICE_FUNC tuple<Int, Int, Int> get_connection_spanning_subgraph_indices(
    Int index) {
  static const int CON_PATH_INDICES[NUM_INTER_RES_PATHS][3] = {
      // Length
      {Int(subgraph_length), 0, 0},

      // Angles
      {Int(subgraph_angle), 0, 1},
      {Int(subgraph_angle), 0, 2},
      {Int(subgraph_angle), 0, 3},
      {Int(subgraph_angle), 1, 0},
      {Int(subgraph_angle), 2, 0},
      {Int(subgraph_angle), 3, 0},

      // Torsions
      {Int(subgraph_torsion), 0, 4},
      {Int(subgraph_torsion), 0, 5},
      {Int(subgraph_torsion), 0, 6},
      {Int(subgraph_torsion), 0, 7},
      {Int(subgraph_torsion), 0, 8},
      {Int(subgraph_torsion), 0, 9},
      {Int(subgraph_torsion), 0, 10},
      {Int(subgraph_torsion), 0, 11},
      {Int(subgraph_torsion), 0, 12},

      {Int(subgraph_torsion), 1, 1},
      {Int(subgraph_torsion), 1, 2},
      {Int(subgraph_torsion), 1, 3},
      {Int(subgraph_torsion), 2, 1},
      {Int(subgraph_torsion), 2, 2},
      {Int(subgraph_torsion), 2, 3},
      {Int(subgraph_torsion), 3, 1},
      {Int(subgraph_torsion), 3, 2},
      {Int(subgraph_torsion), 3, 3},

      {Int(subgraph_torsion), 4, 0},
      {Int(subgraph_torsion), 5, 0},
      {Int(subgraph_torsion), 6, 0},
      {Int(subgraph_torsion), 7, 0},
      {Int(subgraph_torsion), 8, 0},
      {Int(subgraph_torsion), 9, 0},
      {Int(subgraph_torsion), 10, 0},
      {Int(subgraph_torsion), 11, 0},
      {Int(subgraph_torsion), 12, 0}};
  return {
      CON_PATH_INDICES[index][0],
      CON_PATH_INDICES[index][1],
      CON_PATH_INDICES[index][2]};
}

}  // namespace common
}  // namespace score
}  // namespace tmol
