#pragma once

#ifndef __NVCC__
#include <cstdint>
#include <vector>
#endif

#include <tmol/score/cartbonded/potentials/potentials.hh>
#include <tmol/score/common/bonded.hh>
#include <tmol/score/common/connection.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/hash_util.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::score::cartbonded::potentials {

template <typename Real, typename Int, Device D>
struct CartBondedTables {
  static constexpr int channels = 5;
  static constexpr bool limit_forward_registers = true;
  static constexpr bool include_movable_neighbors = false;

  TView<Vec<Int, 3>, 3, D> atom_paths;
  TView<Int, 2, D> atom_unique_ids, atom_wildcard_ids, is_rosetta;
  TView<Int, 1, D> is_fragment;
  TView<Int, 2, D> atom_cross_ids;
  TView<Vec<Int, 5>, 1, D> connection_hash_keys;
  TView<Vec<Int, 2>, 1, D> connection_spans;
  TView<Vec<Int, 5>, 1, D> connection_paths, hash_keys;
  TView<Vec<Real, 7>, 1, D> params;
  TView<Vec<Int, 4>, 1, D> subgraphs;
  TView<Int, 1, D> offsets, parameter_indices;

#ifdef __NVCC__
  struct CudaConnectionCache {
    static constexpr int max_terms = 48;
    struct Term {
      int32_t local[4];
      int32_t param;
      uint32_t is_b;
    };
    int type1, conn1, type2, conn2;
    int count;
    Term terms[max_terms];
  };

  template <int nt, typename Output>
  __device__ void evaluate_cuda_cached(
      int tid,
      TView<Vec<Real, 3>, 1, D> const& coords,
      common::BondedBlock a,
      common::BondedBlock b,
      Output& out,
      CudaConnectionCache& cache) const {
    if (a.conn < 0) {
      evaluate<nt>(tid, coords, a, b, out);
      return;
    }
    if (cache.type1 != a.type || cache.conn1 != a.conn || cache.type2 != b.type
        || cache.conn2 != b.conn) {
      __syncwarp();
      if (tid == 0) {
        cache.type1 = a.type;
        cache.conn1 = a.conn;
        cache.type2 = b.type;
        cache.conn2 = b.conn;
        cache.count = 0;
      }
      __syncwarp();
      constexpr int32_t b_tag = 1 << 29;
      common::BondedBlock a_tag{a.type, a.conn, 0};
      common::BondedBlock b_tag_block{b.type, b.conn, b_tag};
      auto record = [&](Vec<Int, 4> atoms, int param) {
        int const slot = atomicAdd(&cache.count, 1);
        if (slot < CudaConnectionCache::max_terms) {
          typename CudaConnectionCache::Term t{
              {-1, -1, -1, -1}, int32_t(param), 0u};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (atoms[k] >= b_tag) {
              t.local[k] = int32_t(atoms[k] - b_tag);
              t.is_b |= (1u << k);
            } else if (atoms[k] >= 0) {
              t.local[k] = int32_t(atoms[k]);
            }
          }
          cache.terms[slot] = t;
        }
      };
      paths<nt>(tid, a_tag, b_tag_block, record);
      impropers<nt>(tid, a_tag, b_tag_block, record);
      __syncwarp();
      // Canonicalize term order so cached reduction does not depend on
      // warp-level atomicAdd execution order under independent thread
      // scheduling.
      if (tid == 0 && cache.count > 1
          && cache.count <= CudaConnectionCache::max_terms) {
        auto term_less = [](typename CudaConnectionCache::Term const& u,
                            typename CudaConnectionCache::Term const& v) {
          if (u.param != v.param) return u.param < v.param;
          if (u.is_b != v.is_b) return u.is_b < v.is_b;
          for (int k = 0; k < 4; ++k) {
            if (u.local[k] != v.local[k]) return u.local[k] < v.local[k];
          }
          return false;
        };
        for (int i = 1; i < cache.count; ++i) {
          auto key = cache.terms[i];
          int j = i - 1;
          while (j >= 0 && term_less(key, cache.terms[j])) {
            cache.terms[j + 1] = cache.terms[j];
            --j;
          }
          cache.terms[j + 1] = key;
        }
      }
      __syncwarp();
    }
    int const n_terms = cache.count;
    if (n_terms > CudaConnectionCache::max_terms) {
      evaluate<nt>(tid, coords, a, b, out);
      return;
    }
    for (int i = tid; i < n_terms; i += nt) {
      auto const& term = cache.terms[i];
      auto const p = params[term.param];
      int const channel = p[0];
      int const a0 = term.local[0] + ((term.is_b & 1u) ? b.offset : a.offset);
      int const a1 = term.local[1] + ((term.is_b & 2u) ? b.offset : a.offset);
      auto const x = coords[a0], y = coords[a1];
      if (term.local[2] < 0) {
        out.scores[0] += cblength_V(x, y, p[2], p[1]);
      } else if (term.local[3] < 0) {
        int const a2 = term.local[2] + ((term.is_b & 4u) ? b.offset : a.offset);
        auto const z = coords[a2];
        out.scores[1] += cbangle_V(x, y, z, p[2], p[1]);
      } else {
        int const a2 = term.local[2] + ((term.is_b & 4u) ? b.offset : a.offset);
        int const a3 = term.local[3] + ((term.is_b & 8u) ? b.offset : a.offset);
        auto const z = coords[a2], t = coords[a3];
        out.add_score(
            channel,
            cbtorsion_V(x, y, z, t, p[1], p[2], p[3], p[4], p[5], p[6]));
      }
    }
  }
#else
  struct ConnectionCache {
    struct Term {
      int32_t local[4];
      uint8_t is_b;
      int32_t param;
    };
    int type1 = -1, conn1 = -1, type2 = -1, conn2 = -1;
    std::vector<Term> terms;
  };

  template <typename Output>
  void evaluate_cpu_cached(
      TView<Vec<Real, 3>, 1, D> const& coords,
      common::BondedBlock a,
      common::BondedBlock b,
      Output& out,
      ConnectionCache& cache) const {
    if (a.conn < 0) {
      evaluate<1>(0, coords, a, b, out);
      return;
    }
    if (cache.type1 != a.type || cache.conn1 != a.conn || cache.type2 != b.type
        || cache.conn2 != b.conn) {
      cache.type1 = a.type;
      cache.conn1 = a.conn;
      cache.type2 = b.type;
      cache.conn2 = b.conn;
      cache.terms.clear();
      constexpr int32_t b_tag = 1 << 20;
      common::BondedBlock a_tag{a.type, a.conn, 0};
      common::BondedBlock b_tag_block{b.type, b.conn, b_tag};
      auto record = [&](Vec<Int, 4> atoms, int param) {
        typename ConnectionCache::Term t{{-1, -1, -1, -1}, 0, int32_t(param)};
        for (int k = 0; k < 4; ++k) {
          if (atoms[k] >= b_tag) {
            t.local[k] = int32_t(atoms[k] - b_tag);
            t.is_b |= uint8_t(1u << k);
          } else if (atoms[k] >= 0) {
            t.local[k] = int32_t(atoms[k]);
          }
        }
        cache.terms.push_back(t);
      };
      paths<1>(0, a_tag, b_tag_block, record);
      impropers<1>(0, a_tag, b_tag_block, record);
    }
    for (auto const& term : cache.terms) {
      auto const p = params[term.param];
      int const channel = p[0];
      int const a0 = term.local[0] + ((term.is_b & 1u) ? b.offset : a.offset);
      int const a1 = term.local[1] + ((term.is_b & 2u) ? b.offset : a.offset);
      auto const x = coords[a0], y = coords[a1];
      if (term.local[2] < 0) {
        out.scores[0] += cblength_V(x, y, p[2], p[1]);
      } else if (term.local[3] < 0) {
        int const a2 = term.local[2] + ((term.is_b & 4u) ? b.offset : a.offset);
        auto const z = coords[a2];
        out.scores[1] += cbangle_V(x, y, z, p[2], p[1]);
      } else {
        int const a2 = term.local[2] + ((term.is_b & 4u) ? b.offset : a.offset);
        int const a3 = term.local[3] + ((term.is_b & 8u) ? b.offset : a.offset);
        auto const z = coords[a2], t = coords[a3];
        out.scores[channel] +=
            cbtorsion_V(x, y, z, t, p[1], p[2], p[3], p[4], p[5], p[6]);
      }
    }
  }
#endif

  template <int nt, typename Output>
  TMOL_DEVICE_FUNC void evaluate(
      int tid,
      TView<Vec<Real, 3>, 1, D> const& coords,
      common::BondedBlock a,
      common::BondedBlock b,
      Output& out) const {
    // Atom slots are padded with -1. Parameter 0 selects the output channel.
    auto score = [&](Vec<Int, 4> atoms, int param) {
      auto const p = params[param];
      int const channel = p[0];
      Real const w = out.weight(channel);
      if (Output::backward && w == 0) return;

      auto const x = coords[atoms[0]], y = coords[atoms[1]];
      if (atoms[2] < 0) {
        if (out.derivatives)
          out.add(
              channel,
              w,
              atoms.template head<2>(),
              cblength_V_dV(x, y, p[2], p[1]));
        else
          out.scores[0] += cblength_V(x, y, p[2], p[1]);
      } else if (atoms[3] < 0) {
        auto const z = coords[atoms[2]];
        if (out.derivatives)
          out.add(
              channel,
              w,
              atoms.template head<3>(),
              cbangle_V_dV(x, y, z, p[2], p[1]));
        else
          out.scores[1] += cbangle_V(x, y, z, p[2], p[1]);
      } else {
        auto const z = coords[atoms[2]], t = coords[atoms[3]];
        if (out.derivatives)
          out.add(
              channel,
              w,
              atoms,
              cbtorsion_V_dV(x, y, z, t, p[1], p[2], p[3], p[4], p[5], p[6]));
        else
          out.add_score(
              channel,
              cbtorsion_V(x, y, z, t, p[1], p[2], p[3], p[4], p[5], p[6]));
      }
    };
    if (a.conn < 0) {
      int const end = a.type + 1 == offsets.size(0) ? subgraphs.size(0)
                                                    : offsets[a.type + 1];
      for (int64_t i = int64_t(offsets[a.type]) + tid; i < end; i += nt) {
        int const param = parameter_indices[i];
        if (param >= 0)
          score(
              common::atom_local_to_global_indices(subgraphs[i], a.offset),
              param);
      }
    } else {
      paths<nt>(tid, a, b, score);
      impropers<nt>(tid, a, b, score);
    }
  }

 private:
  // A connection-centered improper has the center at position 2.
  template <int nt, typename ScoreSubgraph>
  TMOL_DEVICE_FUNC void impropers(
      int tid,
      common::BondedBlock first,
      common::BondedBlock second,
      ScoreSubgraph const& score_subgraph) const {
    for (int i = tid; i < 2 * 6; i += nt) {
      bool const reverse = i % 2 == 1;
      int const ordering = i / 2;
      auto const a = reverse ? second : first;
      auto const b = reverse ? first : second;

      Int const centre = atom_paths[a.type][a.conn][0][0];
      Int const partner = atom_paths[b.type][b.conn][0][0];
      if (centre == -1 || partner == -1) continue;

      // paths 1..3 are the connection atom plus one neighbour each
      Int nbr0 = -1, nbr1 = -1;
      int n_nbr = 0;
#pragma unroll
      for (int p = 1; p <= 3; ++p) {
        Int const cand = atom_paths[a.type][a.conn][p][1];
        if (cand == -1) continue;
        if (n_nbr == 0)
          nbr0 = cand;
        else if (n_nbr == 1)
          nbr1 = cand;
        ++n_nbr;
      }
      // a planarity centre has exactly three substituents, one across
      if (n_nbr != 2) continue;
      // a centre the Rosetta terms do not type belongs to the generic
      // term, which carries its own improper for it
      if (!is_rosetta[a.type][centre]) continue;

      // Six permutations of {0: nbr0, 1: nbr1, 2: partner} for slots (0, 1, 3),
      // with centre fixed at slot 2.
      int const o0 = ordering >> 1;
      int const o1 =
          ordering == 0
              ? 1
              : (ordering == 1
                     ? 2
                     : (ordering == 2
                            ? 0
                            : (ordering == 3 ? 2 : (ordering == 4 ? 0 : 1))));
      int const o3 = 3 - o0 - o1;
      auto pick = [&](int which) -> Int {
        return which == 0 ? nbr0 : (which == 1 ? nbr1 : partner);
      };

      Vec<Int, 4> local{pick(o0), pick(o1), centre, pick(o3)};
      int const is_b_mask =
          ((o0 == 2) ? 1 : 0) | ((o1 == 2) ? 2 : 0) | ((o3 == 2) ? 8 : 0);
      Vec<Int, 4> atom_indices;
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        atom_indices[slot] =
            local[slot] + (((is_b_mask >> slot) & 1) ? b.offset : a.offset);
      }

      for (int lookup_mode = 1; lookup_mode < 3; ++lookup_mode) {
        Vec<Int, 4> ids;
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
          ids[slot] =
              ((is_b_mask >> slot) & 1)
                  ? atom_cross_ids[b.type][local[slot]]
                  : (lookup_mode == 2 ? atom_wildcard_ids[a.type][local[slot]]
                                      : atom_unique_ids[a.type][local[slot]]);
        }
        int const param = common::hash_lookup<Int, 4, D>(ids, hash_keys);
        if (param < 0) continue;
        score_subgraph(atom_indices, param);
        break;
      }
    }
  }

  // Use precomputed connection records when available.
  template <int nt, typename ScoreSubgraph>
  TMOL_DEVICE_FUNC void paths(
      int tid,
      common::BondedBlock first,
      common::BondedBlock second,
      ScoreSubgraph const& score_subgraph) const {
    if (connection_spans.size(0) != 0) {
      Vec<Int, 4> key = {first.type, first.conn, second.type, second.conn};
      int const found =
          common::hash_lookup<Int, 4, D>(key, connection_hash_keys);
      if (found != -1) {
        int const start = connection_spans[found][0];
        int const signed_count = connection_spans[found][1];
        int const sign = signed_count < 0 ? -1 : 1;
        int const count = sign * signed_count;
        for (int i = tid; i < count; i += nt) {
          auto const path = connection_paths[start + i];
          Vec<Int, 4> atoms = {-1, -1, -1, -1};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int const encoded = sign * path[j];
            if (encoded != 0) {
              atoms[j] = encoded > 0 ? first.offset + encoded - 1
                                     : second.offset - encoded - 1;
            }
          }
          score_subgraph(atoms, path[4]);
        }
        return;
      }
    }
    for (int i = tid; i < 2 * common::NUM_INTER_RES_PATHS; i += nt) {
      bool reverse = i % 2 == 1;
      // interleave the subgraphs from the two directions so we can have
      // better warp coherence.
      int const subgraph_index = i / 2;
      auto const a = reverse ? second : first;
      auto const b = reverse ? first : second;

      auto pair =
          common::get_connection_spanning_subgraph_indices(subgraph_index);
      auto left = atom_paths[a.type][a.conn][common::get<1>(pair)];
      auto right = atom_paths[b.type][b.conn][common::get<2>(pair)];
      if (left[0] < 0 || right[0] < 0) continue;
      int const na = common::count_real_atoms(left);
      int const nb = common::count_real_atoms(right);
      int const count = na + nb;
      if (count > 4) continue;
      left.reverseInPlace();
      Vec<Int, 4> local;
      common::join_tail_head(local, left, na, right, nb);
      if (count == 4
          && (!is_rosetta[na > 1 ? a.type : b.type][local[1]]
              || !is_rosetta[na > 2 ? a.type : b.type][local[2]]))
        continue;

      // Fragment pairs can match exact IDs before the usual unique/cross
      // and wildcard/cross fallbacks. Only the IDs vary between attempts.
      int const mode = is_fragment[a.type] && is_fragment[b.type] ? 0 : 1;
      for (int lookup = mode; lookup < 3; ++lookup) {
        auto first_ids =
            lookup == 2 ? atom_wildcard_ids[a.type] : atom_unique_ids[a.type];
        auto second_ids =
            lookup == 0 ? atom_unique_ids[b.type] : atom_cross_ids[b.type];
        auto ids = Vec<Int, 4>::Constant(-1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j < count) ids[j] = (j < na ? first_ids : second_ids)[local[j]];
        }
        int const param = common::hash_lookup<Int, 4, D>(ids, hash_keys);
        if (param < 0) continue;
        auto atoms = Vec<Int, 4>::Constant(-1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j < count) atoms[j] = local[j] + (j < na ? a.offset : b.offset);
        }
        score_subgraph(atoms, param);
        break;
      }
    }
  }
};

}  // namespace tmol::score::cartbonded::potentials
