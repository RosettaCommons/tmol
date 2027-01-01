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

namespace detail {

// Register-only 4-key linear-probing hash lookup matching common::hash_lookup.
// Avoids placing a Vec<Int, 4> key in local memory due to unrolled loops.
template <typename Int, Device D>
TMOL_DEVICE_FUNC int hash_lookup_4(
    Int k0, Int k1, Int k2, Int k3, TView<Vec<Int, 5>, 1, D> hash_keys) {
  int const max_size = hash_keys.size(0);
  int index = 0x1234;
  if (k0 != -1) {
    index = (k0 ^ index) * 3141 % max_size;
    if (k1 != -1) {
      index = (k1 ^ index) * 3141 % max_size;
      if (k2 != -1) {
        index = (k2 ^ index) * 3141 % max_size;
        if (k3 != -1) index = (k3 ^ index) * 3141 % max_size;
      }
    }
  }
  while (true) {
    auto const entry = hash_keys[index];
    if (entry[0] == k0 && entry[1] == k1 && entry[2] == k2 && entry[3] == k3)
      return entry[4];
    if (entry[0] == -1) return -1;
    ++index;
    if (index == max_size) index = 0;
  }
}

template <Device D, typename Real, typename Output>
TMOL_DEVICE_FUNC void emit_atom_grad(
    Output& out, int channel, Real w, int atom, Vec<Real, 3> const& grad) {
  if (w == Real(0)) return;
  using Grad = std::remove_reference_t<decltype(out.gradient[0][0][0])>;
  auto dst = out.gradient[out.weights.size(0) ? 0 : channel];
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    common::accumulate<D, Grad>::add(dst[atom][axis], Grad(grad[axis] * w));
  }
}

template <typename Term, int32_t BTag, typename Int>
TMOL_DEVICE_FUNC Term
pack_cached_term(Int a0, Int a1, Int a2, Int a3, int param) {
  Term t{};
  t.param = int32_t(param);
  Int const atoms[4] = {a0, a1, a2, a3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (atoms[k] >= BTag) {
      t.local[k] = int32_t(atoms[k] - BTag);
      t.is_b |= static_cast<decltype(t.is_b)>(1u << k);
    } else {
      t.local[k] = atoms[k] >= 0 ? int32_t(atoms[k]) : -1;
    }
  }
  return t;
}

template <typename Term>
TMOL_DEVICE_FUNC bool cached_term_less(Term const& u, Term const& v) {
  if (u.param != v.param) return u.param < v.param;
  if (u.is_b != v.is_b) return u.is_b < v.is_b;
  for (int k = 0; k < 4; ++k)
    if (u.local[k] != v.local[k]) return u.local[k] < v.local[k];
  return false;
}

template <typename Cache>
TMOL_DEVICE_FUNC bool cache_matches(
    Cache const& c, common::BondedBlock a, common::BondedBlock b) {
  return c.type1 == a.type && c.conn1 == a.conn && c.type2 == b.type
         && c.conn2 == b.conn;
}

template <typename Cache>
TMOL_DEVICE_FUNC void set_cache_key(
    Cache& c, common::BondedBlock a, common::BondedBlock b) {
  c.type1 = a.type;
  c.conn1 = a.conn;
  c.type2 = b.type;
  c.conn2 = b.conn;
}

}  // namespace detail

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
    if (!detail::cache_matches(cache, a, b)) {
      __syncwarp();
      if (tid == 0) {
        detail::set_cache_key(cache, a, b);
        cache.count = 0;
      }
      __syncwarp();
      constexpr int32_t b_tag = 1 << 29;
      common::BondedBlock a_tag{a.type, a.conn, 0};
      common::BondedBlock b_tag_block{b.type, b.conn, b_tag};
      auto record = [&](Int a0, Int a1, Int a2, Int a3, int param) {
        int const slot = atomicAdd(&cache.count, 1);
        if (slot < CudaConnectionCache::max_terms) {
          cache.terms[slot] = detail::
              pack_cached_term<typename CudaConnectionCache::Term, b_tag>(
                  a0, a1, a2, a3, param);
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
        for (int i = 1; i < cache.count; ++i) {
          auto key = cache.terms[i];
          int j = i - 1;
          while (j >= 0 && detail::cached_term_less(key, cache.terms[j])) {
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
      score_cached(coords, a, b, cache.terms[i], out);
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
    if (!detail::cache_matches(cache, a, b)) {
      detail::set_cache_key(cache, a, b);
      cache.terms.clear();
      constexpr int32_t b_tag = 1 << 20;
      common::BondedBlock a_tag{a.type, a.conn, 0};
      common::BondedBlock b_tag_block{b.type, b.conn, b_tag};
      auto record = [&](Int a0, Int a1, Int a2, Int a3, int param) {
        cache.terms.push_back(
            detail::pack_cached_term<typename ConnectionCache::Term, b_tag>(
                a0, a1, a2, a3, param));
      };
      paths<1>(0, a_tag, b_tag_block, record);
      impropers<1>(0, a_tag, b_tag_block, record);
    }
    for (auto const& term : cache.terms) {
      score_cached(coords, a, b, term, out);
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
    if (a.conn < 0) {
      if (offsets.size(0) == 0) return;
      int64_t const end = a.type + 1 >= offsets.size(0) ? subgraphs.size(0)
                                                        : offsets[a.type + 1];
      for (int64_t i = int64_t(offsets[a.type]) + tid; i < end; i += nt) {
        int const param = parameter_indices[i];
        if (param < 0) continue;
        auto const sg = subgraphs[i];
        score_term(
            coords,
            sg[0] < 0 ? Int(-1) : sg[0] + a.offset,
            sg[1] < 0 ? Int(-1) : sg[1] + a.offset,
            sg[2] < 0 ? Int(-1) : sg[2] + a.offset,
            sg[3] < 0 ? Int(-1) : sg[3] + a.offset,
            param,
            out);
      }
    } else {
      paths<nt>(tid, a, b, [&](Int a0, Int a1, Int a2, Int a3, int param) {
        score_term<false>(coords, a0, a1, a2, a3, param, out);
      });
      impropers<nt>(tid, a, b, [&](Int a0, Int a1, Int a2, Int a3, int param) {
        score_term<true>(coords, a0, a1, a2, a3, param, out);
      });
    }
  }

 private:
  // Atom slots are padded with -1. Parameter 0 selects the output channel.
  template <bool TorsionOnly = false, typename Output>
  TMOL_DEVICE_FUNC void score_term(
      TView<Vec<Real, 3>, 1, D> const& coords,
      Int a0,
      Int a1,
      Int a2,
      Int a3,
      int param,
      Output& out) const {
    int const channel = static_cast<int>(params[param][0]);
    Real const w = Output::derivatives ? out.weight(channel) : Real(0);
    if constexpr (Output::backward) {
      if (w == Real(0)) return;
    }
    if constexpr (!TorsionOnly) {
      if (a2 < 0 || a3 < 0) {
        auto const x = coords[a0], y = coords[a1];
        Real const x0 = params[param][1], K = params[param][2];
        if (a2 < 0) {
          if constexpr (Output::derivatives) {
            out.add_score(
                channel,
                cblength_eval_emit(
                    x, y, K, x0, [&](int slot, Vec<Real, 3> const& grad) {
                      detail::emit_atom_grad<D>(
                          out, channel, w, slot == 0 ? a0 : a1, grad);
                    }));
          } else {
            out.scores[0] += cblength_V(x, y, K, x0);
          }
        } else {
          auto const z = coords[a2];
          if constexpr (Output::derivatives) {
            out.add_score(
                channel,
                cbangle_eval_emit(
                    x, y, z, K, x0, [&](int slot, Vec<Real, 3> const& grad) {
                      Int const atom = slot == 0 ? a0 : (slot == 1 ? a1 : a2);
                      detail::emit_atom_grad<D>(out, channel, w, atom, grad);
                    }));
          } else {
            out.scores[1] += cbangle_V(x, y, z, K, x0);
          }
        }
        return;
      }
    }
    Real const E = cbtorsion_eval_indexed<Output::derivatives, Real>(
        coords,
        a0,
        a1,
        a2,
        a3,
        params,
        param,
        [&](int atom, Vec<Real, 3> const& grad) {
          if constexpr (Output::derivatives)
            detail::emit_atom_grad<D>(out, channel, w, atom, grad);
        });
    out.add_score(channel, E);
  }

  template <typename Term, typename Output>
  TMOL_DEVICE_FUNC void score_cached(
      TView<Vec<Real, 3>, 1, D> const& coords,
      common::BondedBlock a,
      common::BondedBlock b,
      Term const& term,
      Output& out) const {
    auto decode = [&](int k) -> Int {
      if (term.local[k] < 0) return Int(-1);
      return Int(
          term.local[k] + ((term.is_b & (1u << k)) ? b.offset : a.offset));
    };
    score_term(
        coords, decode(0), decode(1), decode(2), decode(3), term.param, out);
  }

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
      if (n_nbr != 2 || !is_rosetta[a.type][centre]) continue;

      // Six permutations of {0: nbr0, 1: nbr1, 2: partner} for slots (0, 1, 3),
      // with centre fixed at slot 2.
      int const o0 = ordering >> 1;
      int const o1 = (ordering & 1) ? (o0 == 2 ? 1 : 2) : (o0 == 0 ? 1 : 0);
      int const o3 = 3 - o0 - o1;
      auto pick = [&](int which) -> Int {
        return which == 0 ? nbr0 : (which == 1 ? nbr1 : partner);
      };

      Int const l0 = pick(o0), l1 = pick(o1), l2 = centre, l3 = pick(o3);
      Int const a0 = l0 + (o0 == 2 ? b.offset : a.offset);
      Int const a1 = l1 + (o1 == 2 ? b.offset : a.offset);
      Int const a2 = l2 + a.offset;
      Int const a3 = l3 + (o3 == 2 ? b.offset : a.offset);

      for (int lookup_mode = 1; lookup_mode < 3; ++lookup_mode) {
        auto a_ids = lookup_mode == 2 ? atom_wildcard_ids[a.type]
                                      : atom_unique_ids[a.type];
        Int const id0 = o0 == 2 ? atom_cross_ids[b.type][l0] : a_ids[l0];
        Int const id1 = o1 == 2 ? atom_cross_ids[b.type][l1] : a_ids[l1];
        Int const id2 = a_ids[l2];
        Int const id3 = o3 == 2 ? atom_cross_ids[b.type][l3] : a_ids[l3];
        int const param =
            detail::hash_lookup_4<Int, D>(id0, id1, id2, id3, hash_keys);
        if (param < 0) continue;
        score_subgraph(a0, a1, a2, a3, param);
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
      int const found = detail::hash_lookup_4<Int, D>(
          first.type,
          first.conn,
          second.type,
          second.conn,
          connection_hash_keys);
      if (found != -1) {
        int64_t const start = connection_spans[found][0];
        int const signed_count = connection_spans[found][1];
        int const sign = signed_count < 0 ? -1 : 1;
        int const count = sign * signed_count;
        auto decode = [&](Int raw) -> Int {
          int const encoded = sign * int(raw);
          if (encoded == 0) return Int(-1);
          return encoded > 0 ? first.offset + encoded - 1
                             : second.offset - encoded - 1;
        };
        for (int i = tid; i < count; i += nt) {
          auto const path = connection_paths[start + i];
          score_subgraph(
              decode(path[0]),
              decode(path[1]),
              decode(path[2]),
              decode(path[3]),
              path[4]);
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
      auto const left = atom_paths[a.type][a.conn][common::get<1>(pair)];
      auto const right = atom_paths[b.type][b.conn][common::get<2>(pair)];
      if (left[0] < 0 || right[0] < 0) continue;
      int const na = common::count_real_atoms(left);
      int const nb = common::count_real_atoms(right);
      int const count = na + nb;
      if (count > 4) continue;

      // Reversed `left` (length na) followed by `right` (length nb) in scalar
      // registers so no Vec<Int, 4> is forced into local memory.
      Int const l0 = (na == 1) ? left[0] : (na == 2 ? left[1] : left[2]);
      Int const l1 = (na == 1) ? right[0] : (na == 2 ? left[0] : left[1]);
      Int const l2 =
          count <= 2 ? Int(-1)
                     : (na == 1 ? right[1] : (na == 2 ? right[0] : left[0]));
      Int const l3 =
          count <= 3 ? Int(-1)
                     : (na == 1 ? right[2] : (na == 2 ? right[1] : right[0]));
      if (count == 4
          && (!is_rosetta[na > 1 ? a.type : b.type][l1]
              || !is_rosetta[na > 2 ? a.type : b.type][l2]))
        continue;

      // Fragment pairs can match exact IDs before the usual unique/cross
      // and wildcard/cross fallbacks. Only the IDs vary between attempts.
      int const mode = is_fragment[a.type] && is_fragment[b.type] ? 0 : 1;
      for (int lookup = mode; lookup < 3; ++lookup) {
        auto first_ids =
            lookup == 2 ? atom_wildcard_ids[a.type] : atom_unique_ids[a.type];
        auto second_ids =
            lookup == 0 ? atom_unique_ids[b.type] : atom_cross_ids[b.type];
        Int const id0 = first_ids[l0];
        Int const id1 = (1 < na ? first_ids : second_ids)[l1];
        Int const id2 =
            count > 2 ? (2 < na ? first_ids : second_ids)[l2] : Int(-1);
        Int const id3 = count > 3 ? second_ids[l3] : Int(-1);
        int const param =
            detail::hash_lookup_4<Int, D>(id0, id1, id2, id3, hash_keys);
        if (param < 0) continue;
        Int const a0 = l0 + a.offset;
        Int const a1 = l1 + (1 < na ? a.offset : b.offset);
        Int const a2 =
            count > 2 ? l2 + (2 < na ? a.offset : b.offset) : Int(-1);
        Int const a3 = count > 3 ? l3 + b.offset : Int(-1);
        score_subgraph(a0, a1, a2, a3, param);
        break;
      }
    }
  }
};

}  // namespace tmol::score::cartbonded::potentials
