#pragma once

#include <cstdint>

#include <tmol/score/common/bonded.hh>
#include <tmol/score/common/connection.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/hash_util.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/genbonded/potentials/potentials.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::score::genbonded::potentials {

using portable::Vec;

inline constexpr int GB_MAX_HIER_DEPTH = 5;
inline constexpr int GB_COMPACT_TABLE_MAGIC = -2;

template <typename Real, typename Int, Device D>
struct GenBondedTables {
  static constexpr int channels = 1;
  static constexpr bool limit_forward_registers = false;
  static constexpr bool include_movable_neighbors = true;

  template <int nt, typename Output>
  TMOL_DEVICE_FUNC void evaluate(
      int tid,
      TView<Vec<Real, 3>, 1, D> const& coords,
      common::BondedBlock a,
      common::BondedBlock b,
      Output& out) const;

  TView<Vec<Int, 3>, 3, D> paths;
  TView<Vec<Int, 5>, 1, D> subgraphs;
  TView<Int, 1, D> offsets;
  TView<Vec<Real, 5>, 1, D> params;
  TView<Vec<Int, GB_MAX_HIER_DEPTH>, 2, D> hierarchy;
  TView<Int, 2, D> is_rosetta;
  TView<Int, 3, D> bins;
  TView<Int, 2, D> claimed, source_atom;
  TView<Int, 1, D> source_type;
  TView<Vec<Int, 6>, 1, D> torsion_keys;
  TView<Vec<Real, 5>, 1, D> torsion_values;
  TView<Vec<Int, 5>, 1, D> improper_keys;
  TView<Vec<Real, 5>, 1, D> improper_values;

  TMOL_DEVICE_FUNC int end(int type) const {
    return type + 1 == offsets.size(0) ? subgraphs.size(0) : offsets[type + 1];
  }
};

namespace detail {
// Parameter indices are ranked by database multiplicity and source order.
// Both directions and concrete bond bins are already in the shared CPU index.
template <typename Int, tmol::Device D>
TMOL_DEVICE_FUNC int inter_block_torsion_lookup_compact(
    Int t1,
    Int t2,
    Int t3,
    Int t4,
    Int bond_bin,
    TView<Vec<Int, 6>, 1, D> const& table) {
  auto const header = table[0];
  int const n_types = int(header[1]);
  if (t1 < 0 || t2 < 0 || t3 < 0 || t4 < 0 || t1 >= n_types || t2 >= n_types
      || t3 >= n_types || t4 >= n_types || bond_bin < 1 || bond_bin > 8)
    return -1;
  int const m2 = int(table[1 + t2][0]);
  int const m3 = int(table[1 + t3][0]);
  if (m2 < 0 || m3 < 0) return -1;
  int64_t const n_mid = int64_t(header[2]);
  int64_t const mid_table_row = int64_t(header[3]);
  int64_t const slot =
      (int64_t(m2) * n_mid + int64_t(m3)) * int64_t(8) + int64_t(bond_bin - 1);
  int const entry = int(table[mid_table_row + slot / 6][int(slot % 6)]);
  if (entry == -1) return -1;
  if (entry < -1) return -(entry + 2);

  auto const meta1 = table[1 + t1];
  auto const meta4 = table[1 + t4];
  uint32_t const m1_lo = static_cast<uint32_t>(meta1[1]);
  uint32_t const m1_hi = static_cast<uint32_t>(meta1[2]);
  uint32_t const m4_lo = static_cast<uint32_t>(meta4[1]);
  uint32_t const m4_hi = static_cast<uint32_t>(meta4[2]);

  int64_t const rules_row = int64_t(header[4]) + int64_t(entry & 0xFFFF);
  int const n_rows = (entry >> 16) & 0x7FFF;
  for (int r = 0; r < n_rows; ++r) {
    auto const row = table[rules_row + r];
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      int const rule = int(row[c]);
      if (rule < 0) return -1;
      int const b1 = (rule >> 6) & 63;
      int const b4 = rule & 63;
      bool const hit1 = (((b1 < 32 ? m1_lo : m1_hi) >> (b1 & 31)) & 1u) != 0u;
      bool const hit4 = (((b4 < 32 ? m4_lo : m4_hi) >> (b4 & 31)) & 1u) != 0u;
      if (hit1 && hit4) return rule >> 12;
    }
  }
  return -1;
}

template <typename Int, tmol::Device D>
TMOL_DEVICE_FUNC int inter_block_torsion_lookup(
    Vec<Int, GB_MAX_HIER_DEPTH> h1,
    Vec<Int, GB_MAX_HIER_DEPTH> h2,
    Vec<Int, GB_MAX_HIER_DEPTH> h3,
    Vec<Int, GB_MAX_HIER_DEPTH> h4,
    Int bond_bin,
    TView<Vec<Int, 6>, 1, D> hash_keys) {
  if (hash_keys.size(0) > 0 && hash_keys[0][0] == GB_COMPACT_TABLE_MAGIC)
    return inter_block_torsion_lookup_compact<Int, D>(
        h1[0], h2[0], h3[0], h4[0], bond_bin, hash_keys);
  int best = -1;
  for (int i = 0; i < GB_MAX_HIER_DEPTH && h1[i] != -1; ++i) {
    for (int j = 0; j < GB_MAX_HIER_DEPTH && h2[j] != -1; ++j) {
      for (int k = 0; k < GB_MAX_HIER_DEPTH && h3[k] != -1; ++k) {
        for (int l = 0; l < GB_MAX_HIER_DEPTH && h4[l] != -1; ++l) {
          Vec<Int, 5> key = {h1[i], h2[j], h3[k], h4[l], bond_bin};
          int value = common::hash_lookup<Int, 5, D>(key, hash_keys);
          if (value >= 0 && (best < 0 || value < best)) best = value;
          if (best == 0) return best;
        }
      }
    }
  }
  return best;
}

template <typename Int>
TMOL_DEVICE_FUNC int unpack_improper_depth(Vec<Int, 5> const& words, int idx) {
  int const slot = idx >> 3;
  uint32_t const w = static_cast<uint32_t>(
      slot == 0   ? words[0]
      : slot == 1 ? words[1]
      : slot == 2 ? words[2]
                  : words[3]);
  return int((w >> ((idx & 7) << 2)) & 0xFu);
}

template <typename Int, tmol::Device D>
TMOL_DEVICE_FUNC int inter_block_improper_lookup_compact(
    Int tc, Int t1, Int t2, Int t3, TView<Vec<Int, 5>, 1, D> const& table) {
  static_assert(
      GB_MAX_HIER_DEPTH <= 5,
      "Compact improper depth check assumes 3 * (GB_MAX_HIER_DEPTH - 1) < 15");
  auto const header = table[0];
  int const n_types = int(header[1]);
  if (tc < 0 || t1 < 0 || t2 < 0 || t3 < 0 || tc >= n_types || t1 >= n_types
      || t2 >= n_types || t3 >= n_types)
    return -1;
  int const entry = int(table[1 + tc][4]);
  if (entry < 0) return -1;

  auto const d1 = table[1 + t1];
  auto const d2 = table[1 + t2];
  auto const d3 = table[1 + t3];
  int64_t const rules_row = int64_t(header[2]) + int64_t(entry & 0xFFFF);
  int const n_rules = (entry >> 16) & 0x7FFF;

  int best_val_idx = -1;
  int best_key = 0x7FFFFFFF;
  for (int r = 0; r < n_rules; ++r) {
    auto const rule = table[rules_row + r];
    int const ic = int(rule[0]);
    if (ic >= (best_key >> 9)) break;
    int const u1 = int(rule[1]);
    int const a1 = unpack_improper_depth(d1, u1);
    int const b1 = unpack_improper_depth(d2, u1);
    int const c1 = unpack_improper_depth(d3, u1);
    if ((a1 & b1 & c1) == 15) continue;

    int const u2 = int(rule[2]);
    int const a2 = unpack_improper_depth(d1, u2);
    int const b2 = unpack_improper_depth(d2, u2);
    int const c2 = unpack_improper_depth(d3, u2);
    if ((a2 & b2 & c2) == 15) continue;

    int const u3 = int(rule[3]);
    int const a3 = unpack_improper_depth(d1, u3);
    int const b3 = unpack_improper_depth(d2, u3);
    int const c3 = unpack_improper_depth(d3, u3);
    if ((a3 & b3 & c3) == 15) continue;

    int const val_idx = int(rule[4]);
    auto try_perm = [&](int i1, int i2, int i3) {
      int const s = i1 + i2 + i3;
      if (s < 15) {
        int const key = ((ic + s) << 9) | (ic << 6) | (i1 << 3) | i2;
        if (key < best_key) {
          best_key = key;
          best_val_idx = val_idx;
        }
      }
    };
    try_perm(a1, b2, c3);
    try_perm(a1, b3, c2);
    try_perm(a2, b1, c3);
    try_perm(a2, b3, c1);
    try_perm(a3, b1, c2);
    try_perm(a3, b2, c1);
  }
  return best_val_idx;
}

template <typename Int, tmol::Device D>
TMOL_DEVICE_FUNC int inter_block_improper_lookup(
    Vec<Int, GB_MAX_HIER_DEPTH> hc,
    Vec<Int, GB_MAX_HIER_DEPTH> h1,
    Vec<Int, GB_MAX_HIER_DEPTH> h2,
    Vec<Int, GB_MAX_HIER_DEPTH> h3,
    TView<Vec<Int, 5>, 1, D> hash_keys) {
  if (hash_keys.size(0) > 0 && hash_keys[0][0] == GB_COMPACT_TABLE_MAGIC)
    return inter_block_improper_lookup_compact<Int, D>(
        hc[0], h1[0], h2[0], h3[0], hash_keys);
  int best_val_idx = -1;
  int best_score = 1000000;
  for (int ic = 0; ic < GB_MAX_HIER_DEPTH; ++ic) {
    if (hc[ic] < 0) continue;
    for (int i1 = 0; i1 < GB_MAX_HIER_DEPTH; ++i1) {
      if (h1[i1] < 0) continue;
      for (int i2 = 0; i2 < GB_MAX_HIER_DEPTH; ++i2) {
        if (h2[i2] < 0) continue;
        for (int i3 = 0; i3 < GB_MAX_HIER_DEPTH; ++i3) {
          if (h3[i3] < 0) continue;
          Vec<Int, 4> key = {hc[ic], h1[i1], h2[i2], h3[i3]};
          int val_idx = common::hash_lookup<Int, 4, D>(key, hash_keys);
          int score = ic + i1 + i2 + i3;
          if (val_idx >= 0 && score < best_score) {
            best_score = score;
            best_val_idx = val_idx;
          }
        }
      }
    }
  }
  return best_val_idx;
}

// Either connection atom can be the three-coordinate center.
template <typename Real, typename Int, Device D>
TMOL_DEVICE_FUNC int inter_block_improper(
    common::BondedBlock center,
    common::BondedBlock other,
    GenBondedTables<Real, Int, D> const& t,
    Vec<Int, 4>& atoms) {
  int const center_bt = center.type, other_bt = other.type;
  int const center_conn = center.conn, other_conn = other.conn;
  int const center_offset = center.offset, other_offset = other.offset;
  Int center_atom = t.paths[center_bt][center_conn][0][0];
  if (center_atom < 0 || t.is_rosetta[center_bt][center_atom]) return -1;
  Vec<Int, 3> direct[3];
  int n_direct = 0;
  for (int path_ind = 1; path_ind <= 3; ++path_ind) {
    Vec<Int, 3> path = t.paths[center_bt][center_conn][path_ind];
    if (path[0] >= 0 && path[1] >= 0) direct[n_direct++] = path;
  }
  if (n_direct != 2) return -1;
  Vec<Int, 3> remote_path = t.paths[other_bt][other_conn][0];
  if (remote_path[0] < 0) return -1;

  Int neighbor_local[3] = {direct[0][1], direct[1][1], remote_path[0]};
  Int neighbor_bt[3] = {center_bt, center_bt, other_bt};
  Int neighbor_offset[3] = {center_offset, center_offset, other_offset};
  Int source_index[3] = {
      t.source_atom[center_bt][neighbor_local[0]],
      t.source_atom[center_bt][neighbor_local[1]],
      t.source_atom[other_bt][neighbor_local[2]]};
  for (int i = 0; i < 2; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (source_index[j] < source_index[i]) {
        Int tmp = source_index[i];
        source_index[i] = source_index[j];
        source_index[j] = tmp;
        tmp = neighbor_local[i];
        neighbor_local[i] = neighbor_local[j];
        neighbor_local[j] = tmp;
        tmp = neighbor_bt[i];
        neighbor_bt[i] = neighbor_bt[j];
        neighbor_bt[j] = tmp;
        tmp = neighbor_offset[i];
        neighbor_offset[i] = neighbor_offset[j];
        neighbor_offset[j] = tmp;
      }
    }
  }
  atoms = {
      center_offset + direct[0][0],
      neighbor_offset[0] + neighbor_local[0],
      neighbor_offset[1] + neighbor_local[1],
      neighbor_offset[2] + neighbor_local[2]};
  if (t.improper_keys.size(0) > 0
      && t.improper_keys[0][0] == GB_COMPACT_TABLE_MAGIC) {
    return inter_block_improper_lookup_compact<Int, D>(
        t.hierarchy[center_bt][direct[0][0]][0],
        t.hierarchy[neighbor_bt[0]][neighbor_local[0]][0],
        t.hierarchy[neighbor_bt[1]][neighbor_local[1]][0],
        t.hierarchy[neighbor_bt[2]][neighbor_local[2]][0],
        t.improper_keys);
  }
  return inter_block_improper_lookup<Int, D>(
      t.hierarchy[center_bt][direct[0][0]],
      t.hierarchy[neighbor_bt[0]][neighbor_local[0]],
      t.hierarchy[neighbor_bt[1]][neighbor_local[1]],
      t.hierarchy[neighbor_bt[2]][neighbor_local[2]],
      t.improper_keys);
}

template <typename Real, typename Int, Device D>
TMOL_DEVICE_FUNC int source_torsion_param_index(
    Int source_block_type,
    Vec<Int, 4> source_atoms,
    GenBondedTables<Real, Int, D> const& t) {
  int const begin = t.offsets[source_block_type];
  int const end = t.end(source_block_type);
  for (int index = begin; index < end; ++index) {
    Vec<Int, 5> sg = t.subgraphs[index];
    if (sg[0] != 0) continue;
    bool forward = true;
    bool reverse = true;
    for (int atom = 0; atom < 4; ++atom) {
      forward = forward && sg[atom + 1] == source_atoms[atom];
      reverse = reverse && sg[atom + 1] == source_atoms[3 - atom];
    }
    if (forward || reverse) return index;
  }
  return -1;
}

template <typename Real, typename Int, Device D>
TMOL_DEVICE_FUNC int inter_block_torsion_parameter(
    common::BondedBlock a,
    common::BondedBlock b,
    int ia,
    int ib,
    GenBondedTables<Real, Int, D> const& t,
    Vec<Int, 4>& atoms,
    bool& source_parameter) {
  int const block_type1 = a.type, block_type2 = b.type;
  auto path_a = t.paths[a.type][a.conn][ia];
  auto path_b = t.paths[b.type][b.conn][ib];
  if (path_a[0] < 0 || path_b[0] < 0) return -1;
  int const len_a = common::count_real_atoms(path_a);
  int const len_b = common::count_real_atoms(path_b);
  if (len_a + len_b != 4) return -1;
  // Only the 2+2 split turns about the connection itself, which may
  // already be scored as backbone omega.
  if (len_a == 2 && (t.claimed[a.type][a.conn] || t.claimed[b.type][b.conn]))
    return -1;
  // For 3+1 paths preparation leaves a zero bin on claimed local axes.
  // For 2+2 the central pair still determines ownership.
  int const bin = len_a == 3   ? t.bins[a.type][a.conn][ia + 1]
                  : len_b == 3 ? t.bins[b.type][b.conn][ib + 1]
                               : t.bins[a.type][a.conn][0];
  if (bin == 0) return -1;

  Vec<Int, 3> path_a_rev = {path_a[2], path_a[1], path_a[0]};
  Vec<Int, 4> local_indices, local_block_types;
  common::join_tail_head(local_indices, path_a_rev, len_a, path_b, len_b);
  for (int pos = 0; pos < 4; ++pos) {
    auto const& endpoint = pos < len_a ? a : b;
    atoms[pos] = local_indices[pos] + endpoint.offset;
    local_block_types[pos] = endpoint.type;
  }

  if (len_a == 2 && t.is_rosetta[a.type][local_indices[1]]
      && t.is_rosetta[b.type][local_indices[2]])
    return -1;
  Int const source_bt = t.source_type[block_type1];
  bool const same_source_fragments = source_bt == t.source_type[block_type2]
                                     && source_bt != block_type1
                                     && source_bt != block_type2;
  if (same_source_fragments
      && t.source_atom[local_block_types[0]][local_indices[0]]
             > t.source_atom[local_block_types[3]][local_indices[3]]) {
    for (int pos = 0; pos < 2; ++pos) {
      int opposite = 3 - pos;
      Int tmp = atoms[pos];
      atoms[pos] = atoms[opposite];
      atoms[opposite] = tmp;
      tmp = local_indices[pos];
      local_indices[pos] = local_indices[opposite];
      local_indices[opposite] = tmp;
      tmp = local_block_types[pos];
      local_block_types[pos] = local_block_types[opposite];
      local_block_types[opposite] = tmp;
    }
  }

  if (same_source_fragments) {
    Vec<Int, 4> source_atoms;
    for (int pos = 0; pos < 4; ++pos) {
      source_atoms[pos] =
          t.source_atom[local_block_types[pos]][local_indices[pos]];
    }
    int source_index = source_torsion_param_index(source_bt, source_atoms, t);
    if (source_index >= 0) {
      source_parameter = true;
      return source_index;
    }
  }

  source_parameter = false;
  if (t.torsion_keys.size(0) > 0
      && t.torsion_keys[0][0] == GB_COMPACT_TABLE_MAGIC) {
    return inter_block_torsion_lookup_compact<Int, D>(
        t.hierarchy[local_block_types[0]][local_indices[0]][0],
        t.hierarchy[local_block_types[1]][local_indices[1]][0],
        t.hierarchy[local_block_types[2]][local_indices[2]][0],
        t.hierarchy[local_block_types[3]][local_indices[3]][0],
        bin,
        t.torsion_keys);
  }
  Vec<Int, GB_MAX_HIER_DEPTH> hierarchy[4];
  for (int pos = 0; pos < 4; ++pos) {
    hierarchy[pos] = t.hierarchy[local_block_types[pos]][local_indices[pos]];
  }
  return inter_block_torsion_lookup<Int, D>(
      hierarchy[0],
      hierarchy[1],
      hierarchy[2],
      hierarchy[3],
      bin,
      t.torsion_keys);
}

}  // namespace detail

template <typename Real, typename Int, Device D>
template <int nt, typename Output>
TMOL_DEVICE_FUNC void GenBondedTables<Real, Int, D>::evaluate(
    int tid,
    TView<Vec<Real, 3>, 1, D> const& coords,
    common::BondedBlock a,
    common::BondedBlock b,
    Output& out) const {
  auto score = [&](Vec<Int, 4> atoms, Vec<Real, 5> params, bool improper) {
    auto result = detail::torsion(
        coords[atoms[0]],
        coords[atoms[1]],
        coords[atoms[2]],
        coords[atoms[3]],
        params,
        improper,
        out.derivatives);
    out.add(0, out.weight(0), atoms, result);
  };
  if (a.conn < 0) {
    int const last = end(a.type);
    for (int64_t i = int64_t(offsets[a.type]) + tid; i < last; i += nt) {
      auto sg = subgraphs[i];
      if (sg[0] < 0) continue;
      auto atoms =
          common::atom_local_to_global_indices(sg.template tail<4>(), a.offset);
      score(atoms, params[i], sg[0] != 0);
    }
    return;
  }

  // The Cartesian path table lists exactly the 1+3, 2+2 and 3+1
  // combinations, in the same order as a full 13 by 13 walk.
  for (int i = common::FIRST_TORSION_PATH + tid;
       i < common::NUM_INTER_RES_PATHS;
       i += nt) {
    auto pair = common::get_connection_spanning_subgraph_indices(i);
    Vec<Int, 4> atoms;
    bool source = false;
    int const idx = detail::inter_block_torsion_parameter(
        a, b, common::get<1>(pair), common::get<2>(pair), *this, atoms, source);
    if (idx >= 0)
      score(atoms, source ? params[idx] : torsion_values[idx], false);
  }
  for (int side = tid; side < 2; side += nt) {
    Vec<Int, 4> atoms;
    int const idx =
        detail::inter_block_improper(side ? b : a, side ? a : b, *this, atoms);
    if (idx >= 0) score(atoms, improper_values[idx], true);
  }
}

}  // namespace tmol::score::genbonded::potentials
