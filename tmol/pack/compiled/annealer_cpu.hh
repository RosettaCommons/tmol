#pragma once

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
    int const start = pose * n_rotamers_for_res.size(1);
    auto counts = n_rotamers_for_res[pose];
    float sum = 0;
    for (int i = 0; i < n_res; ++i) {
      int const rot = assignment[i];
      if (rot < 0 || counts[i] == 0) continue;
      sum += energy1b[oneb_offsets[pose][i] + rot];
      auto const a = ig_chunk(rot, counts[i], chunk_size);
      int const row = start + i;
      for (int64_t edge = neighbor_row_offsets[row];
           edge < neighbor_row_offsets[row + 1];
           ++edge) {
        int const j = neighbor_blocks[edge];
        if (j <= i || assignment[j] < 0) continue;
        auto const b = ig_chunk(assignment[j], counts[j], chunk_size);
        int64_t const offset =
            chunk_offsets[neighbor_chunk_offset_offsets[edge] + a.pair(b)];
        sum += ig_pair_energy(energy2b, offset, a, b);
      }
    }
    return sum;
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
};

// Single-trajectory schedule for small CPU thread pools.
inline void run_cpu_annealer(CpuAnnealerContext const& c, uint64_t seed) {
  constexpr int rounds = 20;
  constexpr float high = 100.f, low = 0.3f;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  for (int pose = 0; pose < c.pose_n_res.size(0); ++pose) {
    int const n_res = c.pose_n_res[pose];
    int const n_rots = c.n_rotamers_for_pose[pose];
    int const offset = c.rotamer_offset_for_pose[pose];
    auto const neighbors = c.neighbors(pose, n_res);
    auto cur = c.current_rotamer_assignments[pose][0];
    auto best = c.best_rotamer_assignments[pose][0];
    for (int i = 0; i < n_res; ++i) {
      int const count = c.n_rotamers_for_res[pose][i];
      cur[i] = best[i] = count == 0 ? -1 : detail::random_below(rng, count);
    }

    float temperature = high;
    double best_energy = c.total(pose, n_res, cur);
    double current_energy = best_energy;
    int accepted = 0;
    for (int i = 0; i < rounds; ++i) {
      bool const quench = i == rounds - 1;
      if (quench) {
        for (int j = 0; j < n_res; ++j) cur[j] = best[j];
        current_energy = c.total(pose, n_res, cur);
      }

      for (int64_t j = 0; j < 5LL * n_rots; ++j) {
        int global;
        if (quench) {
          if (j % n_rots == 0)
            detail::set_quench_order(c.quench_order, n_rots, offset, rng);
          global = c.quench_order[j % n_rots];
        } else {
          global = offset + detail::random_below(rng, n_rots);
        }
        int const res = c.res_for_rot[global];
        int const rot = global - c.oneb_offsets[pose][res];
        double previous;
        double const delta = c.delta(pose, cur, res, rot, neighbors, &previous);
        if (!detail::pass_metropolis(
                temperature, uniform(rng), delta, previous, quench))
          continue;
        cur[res] = rot;
        current_energy += delta;
        if (++accepted > 1000) {
          current_energy = c.total(pose, n_res, cur);
          accepted = 0;
        }
        if (current_energy < best_energy) {
          for (int k = 0; k < n_res; ++k) best[k] = cur[k];
          best_energy = current_energy;
        }
      }
      temperature = (high - low) * tmol::portable::math::exp(-(i + 1)) + low;
    }
    c.scores[pose][0] = c.total(pose, n_res, best);
  }
}

}  // namespace tmol::pack::compiled
