#pragma once

// Simulated annealing, one workgroup per trajectory.
//
// The Metal annealer uses the CUDA funnel with a Philox stream per trajectory.
// All lanes draw the same proposal and acceptance roll. Each lane handles
// part of the neighbour list, then the group reduces the energy change.
// Initial rotamers are keyed by residue so they do not depend on lane order.

#include <tmol/pack/compiled/annealer_ctx.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/philox.hh>
#include <tmol/utility/portable/reduce_ops.hh>

namespace tmol {
namespace pack {
namespace compiled {

using tmol::portable::Philox4x32_10;

// Phase selector, mirroring the three rounds of the CUDA funnel.
enum {
  kAnnealPhaseHitemp = 0,  // random start, high temperature, track best
  kAnnealPhaseLotemp = 1,  // seeded from a ranked survivor, low temperature
  kAnnealPhaseQuench = 2   // greedy descent from the incoming assignment
};

// A unit is one SIMD group, indexed by pose * n_traj + trajectory.
// Assignment is either a threadgroup pointer or a slice of a device view.
template <
    bool cached,
    typename Ops,
    int nt,
    typename Ctx,
    typename Lane,
    typename Assignment>
TMOL_HOST_DEVICE_FUNC void annealer_run_trajectory(
    TMOL_THREAD Ctx const& ctx, int unit, Lane lane, Assignment current) {
  auto sum = [=](float partial) {
    return Ops::template shuffle_reduce_and_broadcast_in_workgroup<nt>(
        partial, tmol::portable::plus_t<float>(), lane);
  };
  int const tid = int(lane.lane);
  int const pose = unit / ctx.n_traj;
  int const traj = unit - pose * ctx.n_traj;
  int const n_res = ctx.pose_n_res[pose];
  int const n_rotamers = ctx.pose_n_rotamers[pose];
  if (n_res <= 0 || n_rotamers <= 0) return;

  int const phase = ctx.phase;
  bool const track_best = phase != kAnnealPhaseQuench;

  int const walk = (ctx.n_outer_iterations - 1) * ctx.n_inner_iterations;
  int const steps = walk + n_rotamers;
  if (ctx.step_begin >= steps) return;

  // Two Philox words per proposal, four per counter. The quench reuses
  // its single starting draw across all slices of the same sweep.
  uint64_t const seed =
      (uint64_t(uint32_t(ctx.seed_hi)) << 32) | uint64_t(uint32_t(ctx.seed_lo));
  int const skip = ctx.step_begin < walk ? ctx.step_begin : walk;
  Philox4x32_10 rng(seed, (uint64_t(unit) << 2) | uint64_t(phase), skip / 2);
  if (skip % 2) {
    rng.next();
    rng.next();
  }

  auto persisted = ctx.current_assignments[pose][traj];
  auto best = ctx.best_assignments[pose][traj];
  float current_energy, best_energy;
  if (ctx.step_begin == 0) {
    for (int i = tid; i < n_res; i += nt) {
      int rot;
      if (phase == kAnnealPhaseHitemp) {
        int const count = ctx.n_rotamers_for_res[pose][i];
        Philox4x32_10 pick(seed, uint64_t(unit), uint64_t(i) + 1);
        rot = count > 0 ? pick.next_below(count) : -1;
      } else {
        int const source = ctx.seed_ranking[pose][traj];
        rot = ctx.seed_assignments[pose][source][i];
      }
      current[i] = best[i] = rot;
    }
    Ops::synchronize_device_memory(lane);
    current_energy = sum(ctx.partial_energy(pose, current, tid, nt));
    best_energy = current_energy;
  } else {
    if constexpr (cached) {
      for (int i = tid; i < n_res; i += nt) current[i] = persisted[i];
      Ops::synchronize_workgroup(lane);
    }
    best_energy = ctx.scores[0][pose][traj];
    current_energy = ctx.scores[1][pose][traj];
  }

  float temperature = ctx.high_temp;
  for (int outer = 0; outer < ctx.n_outer_iterations; ++outer) {
    bool const quench = outer == ctx.n_outer_iterations - 1;
    int const offset = outer * ctx.n_inner_iterations;
    int const count = quench ? n_rotamers : ctx.n_inner_iterations;
    int const first = ctx.step_begin > offset ? ctx.step_begin - offset : 0;
    int const last =
        ctx.step_end < offset + count ? ctx.step_end - offset : count;
    int quench_start = 0;
    if (quench && first < last) {
      if (first == 0 && track_best) {
        for (int i = tid; i < n_res; i += nt) current[i] = best[i];
        Ops::synchronize_device_memory(lane);
        current_energy = best_energy;
      }
      quench_start = rng.next_below(n_rotamers);
    }
    for (int step = first; step < last; ++step) {
      // Every lane draws the same values, so there is nothing to broadcast.
      int global_candidate;
      float accept_roll;
      if (quench) {
        // Stride n - 1 visits each rotamer once in reverse. Subtracting
        // avoids overflowing step * (n - 1) on large poses.
        global_candidate = quench_start - step;
        if (global_candidate < 0) global_candidate += n_rotamers;
        accept_roll = 0.0f;
      } else {
        global_candidate = rng.next_below(n_rotamers);
        accept_roll = rng.next_uniform();
      }
      global_candidate += ctx.pose_rotamer_offset[pose];

      int const res = ctx.res_for_rot[global_candidate];
      int const res_offset = ctx.oneb_offsets[pose][res];
      int const new_rot = global_candidate - res_offset;
      int const prev_rot = current[res];
      if (prev_rot < 0 || new_rot == prev_rot) continue;

      float const delta = sum(ctx.partial_delta_energy(
          pose, current, res, prev_rot, new_rot, tid, nt));

      bool const accept =
          delta < 0
          || (!quench
              && accept_roll < tmol::portable::math::exp(-delta / temperature));
      if (!accept) continue;

      // A single lane publishes the accepted move to the whole group.
      Ops::synchronize_device_memory(lane);
      if (tid == 0) current[res] = int32_t(new_rot);
      Ops::synchronize_device_memory(lane);

      current_energy += delta;
      if (track_best && current_energy < best_energy) {
        best_energy = current_energy;
        for (int i = tid; i < n_res; i += nt) best[i] = current[i];
        Ops::synchronize_device_memory(lane);
      }
    }

    // Geometric cooling toward the low temperature, as CUDA does.
    temperature =
        ctx.cooling_factor * (temperature - ctx.low_temp) + ctx.low_temp;
  }

  if (ctx.step_end < steps) {
    if constexpr (cached) {
      for (int i = tid; i < n_res; i += nt) persisted[i] = current[i];
    }
    if (tid == 0) {
      ctx.scores[0][pose][traj] = best_energy;
      ctx.scores[1][pose][traj] = current_energy;
    }
    return;
  }

  // Recompute the ranked score from the assignment, without drift from
  // accumulating many single-precision energy changes.
  if (!track_best) {
    for (int i = tid; i < n_res; i += nt) best[i] = current[i];
    Ops::synchronize_device_memory(lane);
  }
  float const final_energy = sum(ctx.partial_energy(pose, best, tid, nt));
  if (tid == 0) ctx.scores[0][pose][traj] = final_energy;
}

}  // namespace compiled
}  // namespace pack
}  // namespace tmol
