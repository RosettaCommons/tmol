#pragma once

#include <tmol/pack/compiled/annealer_policy.hh>
#include <cmath>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace tmol::pack::compiled {

namespace detail {
inline int random_below(std::mt19937_64& rng, int n) {
  return static_cast<int>(rng() % static_cast<uint64_t>(n));
}
template <typename IndexView>
void set_quench_order(
    IndexView quench_order,
    int const n_rots,
    int const pose_rotamer_offset,
    std::mt19937_64& rng) {
  // Visit every rotamer once in a random order during each quench sweep.
  for (int i = 0; i < n_rots; ++i) {
    quench_order[i] = i + pose_rotamer_offset;
  }
  for (int i = 0; i <= n_rots - 2; ++i) {
    int j = i + random_below(rng, n_rots - i);
    std::swap(quench_order[i], quench_order[j]);
  }
}

inline bool pass_metropolis(
    float temperature, float roll, float delta, float previous, bool quench) {
  if (delta < 0) return true;
  if (quench) return false;
  // The single-trajectory schedule favors escaping a high-energy rotamer.
  if (previous > 1) delta /= previous;
  return roll < tmol::portable::math::exp(-delta / temperature);
}
}  // namespace detail

// Both CPU schedules borrow the same graph. Assignments use residue-local
// indices with -1 for unassigned residues. Padding is outside the pose length.
struct CpuInteractionGraph {
  template <typename T, int N>
  using View = TView<T, N, Device::CPU>;
  using Assignment = TensorAccessor<int32_t, 1, Device::CPU>;
  View<int32_t, 2> n_rotamers_for_res, oneb_offsets;
  View<int64_t, 1> neighbor_row_offsets, neighbor_chunk_offset_offsets,
      chunk_offsets;
  View<int32_t, 1> neighbor_blocks;
  View<float, 1> energy1b, energy2b;
  int chunk_size;

  float total(int pose, int n_res, Assignment assignment) const {
    return ig_assignment_energy<float, true>(
        *this, assignment, pose, n_res, n_rotamers_for_res.size(1), 0, 1);
  }

  struct Neighbor {
    int residue;
    int64_t reverse_offset;
  };
  using Neighbors = std::vector<std::vector<Neighbor>>;

  // A sparse dispatch can cover entire edges with zero energy. Check each
  // occupied chunk once before the trajectories repeatedly visit this row.
  bool has_energy(int64_t start, int rows, int cols) const {
    for (int64_t i = 0; i < rows; i += chunk_size) {
      int const height = std::min<int64_t>(rows - i, chunk_size);
      for (int64_t j = 0; j < cols; j += chunk_size) {
        int64_t const offset = chunk_offsets[start++];
        if (offset < 0) continue;
        int64_t const size =
            int64_t(height) * std::min<int64_t>(cols - j, chunk_size);
        for (int64_t k = 0; k < size; ++k)
          if (energy2b[offset + k] != 0) return true;
      }
    }
    return false;
  }

  // Cache reverse edges once per pose, before launching any trajectories.
  Neighbors neighbors(int pose, int n_res) const {
    int const start = pose * n_rotamers_for_res.size(1);
    Neighbors result(n_res);
    for (int i = 0; i < n_res; ++i) {
      int const row = start + i;
      result[i].reserve(
          neighbor_row_offsets[row + 1] - neighbor_row_offsets[row]);
      for (int64_t edge = neighbor_row_offsets[row];
           edge < neighbor_row_offsets[row + 1];
           ++edge) {
        int const j = neighbor_blocks[edge];
        int64_t const reverse =
            ig_find_edge(neighbor_row_offsets, neighbor_blocks, start + j, i);
        auto const offset = neighbor_chunk_offset_offsets[reverse];
        auto const counts = n_rotamers_for_res[pose];
        if (has_energy(offset, counts[j], counts[i]))
          result[i].push_back({j, offset});
      }
    }
    return result;
  }

  double delta(
      int pose,
      Assignment cur,
      int res,
      int rot,
      Neighbors const& neighbors,
      double* previous_energy = nullptr) const {
    auto counts = n_rotamers_for_res[pose];
    auto const proposed = ig_chunk(rot, counts[res], chunk_size);
    auto const previous = ig_chunk(cur[res], counts[res], chunk_size);
    int const base = oneb_offsets[pose][res];
    double prev = energy1b[base + cur[res]];
    double change = energy1b[base + rot] - prev;
    for (auto const& nb : neighbors[res]) {
      int const other = cur[nb.residue];
      if (other < 0) continue;
      auto const neighbor = ig_chunk(other, counts[nb.residue], chunk_size);
      auto const move = ig_move_energies(
          chunk_offsets,
          energy2b,
          nb.reverse_offset,
          neighbor,
          proposed,
          previous);
      // CPU sums in double. Keep the two contributions separate.
      change += move.proposed;
      change -= move.previous;
      prev += move.previous;
    }
    if (previous_energy) *previous_energy = prev;
    return change;
  }
};

struct CpuAnnealerContext : CpuInteractionGraph {
  View<int32_t, 1> pose_n_res, n_rotamers_for_pose, rotamer_offset_for_pose,
      res_for_rot, quench_order;
  View<float, 2> scores;
  View<int32_t, 3> current_rotamer_assignments, best_rotamer_assignments;

  void copy(int pose, Assignment from, Assignment to) const {
    for (int r = 0; r < pose_n_res[pose]; ++r) to[r] = from[r];
  }

  template <bool Funnel>
  Assignment trajectory(
      int pose,
      std::mt19937_64& rng,
      Assignment cur,
      Assignment best,
      Neighbors const& edges,
      bool high = false) const {
    auto const counts = n_rotamers_for_res[pose];
    if (!Funnel || high) {
      for (int i = 0; i < pose_n_res[pose]; ++i)
        cur[i] = counts[i] == 0 ? -1 : detail::random_below(rng, counts[i]);
    }
    copy(pose, cur, best);
    int const n = n_rotamers_for_pose[pose],
              offset = rotamer_offset_for_pose[pose];
    if (!n) return high ? best : cur;
    using S = FunnelSchedule;
    float temperature =
        Funnel ? (high ? S::high_temp_initial : S::high_temp_later) : 100.f;
    float const low =
        Funnel ? (high ? S::low_temp_initial : S::low_temp_later) : 0.3f;
    int const rounds = Funnel ? (high ? S::outer_hitemp : S::outer_lotemp) : 20;
    float const mult = high ? S::inner_mult_hitemp : S::inner_mult_lotemp;
    int64_t const steps = Funnel ? int(n * mult) : 5LL * n;
    std::uniform_real_distribution<float> uniform;
    auto energy = [&] { return total(pose, pose_n_res[pose], cur); };
    double current = energy(), minimum = current;
    int since_refresh = 0;
    for (int i = 0; i < rounds; ++i) {
      bool const quench = !Funnel && i == rounds - 1;
      if (quench) {
        copy(pose, best, cur);
        current = energy();
      }
      for (int64_t j = 0; j < steps; ++j) {
        int global;
        if (quench) {
          if (j % n == 0)
            detail::set_quench_order(quench_order, n, offset, rng);
          global = quench_order[j % n];
        } else {
          global = offset + detail::random_below(rng, n);
        }
        int const res = res_for_rot[global];
        int const rot = Funnel ? detail::random_below(rng, counts[res])
                               : global - oneb_offsets[pose][res];
        float const roll = uniform(rng);
        if (Funnel && rot == cur[res]) continue;
        double previous;
        double const d =
            delta(pose, cur, res, rot, edges, Funnel ? nullptr : &previous);
        if (Funnel ? (d < 0 || roll < std::exp(-d / temperature))
                   : detail::pass_metropolis(
                         temperature, roll, d, previous, quench)) {
          cur[res] = rot;
          current += d;
          // Single refreshes accepted moves before ranking. Funnel refreshes
          // all nontrivial proposals after ranking, including rejections.
          if (!Funnel && ++since_refresh > 1000) {
            current = energy();
            since_refresh = 0;
          }
          if (current < minimum) {
            copy(pose, cur, best);
            minimum = current;
          }
        }
        if (Funnel && ++since_refresh > 10000) {
          current = energy();
          since_refresh = 0;
        }
      }
      temperature =
          Funnel ? S::cooling_factor * (temperature - low) + low
                 : (100.f - low) * tmol::portable::math::exp(-(i + 1)) + low;
    }
    if (Funnel) copy(pose, best, cur);
    // High-temperature runs quench best, preserving cur for the next phase.
    return high ? best : cur;
  }
};

// Single-trajectory schedule for small CPU thread pools.
inline void run_cpu_annealer(CpuAnnealerContext const& c, uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (int pose = 0; pose < c.pose_n_res.size(0); ++pose) {
    int const n_res = c.pose_n_res[pose];
    auto const neighbors = c.neighbors(pose, n_res);
    auto cur = c.current_rotamer_assignments[pose][0];
    auto best = c.best_rotamer_assignments[pose][0];
    c.trajectory<false>(pose, rng, cur, best, neighbors);
    c.scores[pose][0] = c.total(pose, n_res, best);
  }
}

}  // namespace tmol::pack::compiled
