#pragma once

// Host and Metal views of the same interaction graph and trajectory state.
#include <tmol/backends/metal/score/common/mps_layout.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace pack {
namespace compiled {

template <template <typename, int> class View, typename Real, typename Int>
struct AnnealerCtxT {
  // ── interaction graph ──────────────────────────────────────────────────
  View<Int, 1> pose_n_res;
  View<Int, 1> pose_n_rotamers;
  View<Int, 1> pose_rotamer_offset;
  View<Int, 2> n_rotamers_for_res;
  View<Int, 2> oneb_offsets;
  View<Int, 1> res_for_rot;
  View<int64_t, 1> neighbor_row_offsets;
  View<int32_t, 1> neighbor_blocks;
  View<int64_t, 1> neighbor_chunk_offset_offsets;
  // The transposed companion: a move looks its neighbours up as
  // [neighbour][moved residue], which is the other triangle of the table.
  View<int64_t, 1> reverse_neighbor_chunk_offset_offsets;
  View<int64_t, 1> chunk_offsets;
  View<Real, 1> energy1b;
  View<Real, 1> energy2b;

  // ── per-trajectory state, [n_poses, n_traj, ...] ───────────────────────
  // [best, current] x poses x trajectories. At the end of a round the
  // first plane holds the exact score used for ranking.
  View<float, 3> scores;
  View<int32_t, 3> current_assignments;
  View<int32_t, 3> best_assignments;
  // The previous round's results, read-only. Separate from best_assignments
  // because a later phase seeds trajectory t from survivor s: with one array
  // a trajectory could read a slot another is concurrently overwriting.
  View<int32_t, 3> seed_assignments;

  // Launch shape and schedule, carried in the metadata buffer.
  int chunk_size = {};
  int max_n_res = {};
  int n_traj = {};
  int n_outer_iterations = {};
  int n_inner_iterations = {};
  int seed_lo = {};
  int seed_hi = {};
  float high_temp = {};
  float low_temp = {};
  float cooling_factor = {};
  // Phase selector: 0 = high temperature from a random start, 1 = low
  // temperature seeded from a ranked survivor, 2 = greedy quench.
  int phase = {};
  // Parent indices for the seeded rounds. Unused during random starts.
  View<int32_t, 2> seed_ranking;
  // Half-open interval of proposals in this command buffer.
  int step_begin = {};
  int step_end = {};

  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_views(F f) {
    f(pose_n_res);
    f(pose_n_rotamers);
    f(pose_rotamer_offset);
    f(n_rotamers_for_res);
    f(oneb_offsets);
    f(res_for_rot);
    f(neighbor_row_offsets);
    f(neighbor_blocks);
    f(neighbor_chunk_offset_offsets);
    f(reverse_neighbor_chunk_offset_offsets);
    f(chunk_offsets);
    f(energy1b);
    f(energy2b);
    f(scores);
    f(current_assignments);
    f(best_assignments);
    f(seed_assignments);
    f(seed_ranking);
  }

  enum { n_views = 18 };

  // Launch scalars in the order the host writes and the shader reads.
  template <typename F>
  TMOL_HOST_DEVICE_FUNC void visit_scalars(F f) {
    f(chunk_size);
    f(max_n_res);
    f(n_traj);
    f(n_outer_iterations);
    f(n_inner_iterations);
    f(seed_lo);
    f(seed_hi);
    f(phase);
    f(high_temp);
    f(low_temp);
    f(cooling_factor);
    f(step_begin);
    f(step_end);
  }

  // This lane's share of the total energy of an assignment.
  template <typename Assignment>
  TMOL_HOST_DEVICE_FUNC Real partial_energy(
      int pose,
      TMOL_THREAD Assignment const& assignment,
      int lane,
      int n_lanes) const {
    Real totalE = 0;
    int const n_res = pose_n_res[pose];

    for (int i = lane; i < n_res; i += n_lanes) {
      int const irot_local = assignment[i];
      if (irot_local < 0) continue;
      totalE += energy1b[irot_local + oneb_offsets[pose][i]];

      auto const a =
          ig_chunk(irot_local, n_rotamers_for_res[pose][i], chunk_size);
      int const row = pose * max_n_res + i;
      for (int64_t edge = neighbor_row_offsets[row];
           edge < neighbor_row_offsets[row + 1];
           ++edge) {
        int const j = neighbor_blocks[edge];
        if (j <= i) continue;  // count each pair once
        int const jrot_local = assignment[j];
        if (jrot_local < 0) continue;
        auto const b =
            ig_chunk(jrot_local, n_rotamers_for_res[pose][j], chunk_size);
        int64_t const offset =
            chunk_offsets[neighbor_chunk_offset_offsets[edge] + a.pair(b)];
        totalE += ig_pair_energy(energy2b, offset, a, b);
      }
    }
    return totalE;
  }

  // This lane's share of the energy change from moving `res` to `new_rot`.
  template <typename Assignment>
  TMOL_HOST_DEVICE_FUNC Real partial_delta_energy(
      int pose,
      TMOL_THREAD Assignment const& assignment,
      int res,
      int prev_rot,
      int new_rot,
      int lane,
      int n_lanes) const {
    int const res_n_rots = n_rotamers_for_res[pose][res];
    auto const proposed = ig_chunk(new_rot, res_n_rots, chunk_size);
    auto const previous = ig_chunk(prev_rot, res_n_rots, chunk_size);

    int const base = oneb_offsets[pose][res];
    Real dE = (lane == 0) ? energy1b[new_rot + base] - energy1b[prev_rot + base]
                          : Real(0);

    int const row = pose * max_n_res + res;
    int64_t const row_begin = neighbor_row_offsets[row];
    int64_t const row_end = neighbor_row_offsets[row + 1];

    for (int64_t edge = row_begin + lane; edge < row_end; edge += n_lanes) {
      int const k = neighbor_blocks[edge];
      int const k_rot = assignment[k];
      if (k_rot < 0) continue;
      auto const neighbor =
          ig_chunk(k_rot, n_rotamers_for_res[pose][k], chunk_size);
      auto const move = ig_move_energies(
          chunk_offsets,
          energy2b,
          reverse_neighbor_chunk_offset_offsets[edge],
          neighbor,
          proposed,
          previous);
      dE += move.proposed - move.previous;
    }
    return dE;
  }
};

}  // namespace compiled
}  // namespace pack
}  // namespace tmol
