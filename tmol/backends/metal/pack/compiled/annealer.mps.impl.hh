#pragma once

// Metal keeps trajectory state on device and ranks each round on the host.

#include <tmol/pack/compiled/annealer_policy.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/pack/compiled/annealer_ctx.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/pack/compiled/annealer_kernels.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/pack/compiled/annealer_mps_kernels_source.h>
#endif
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/native.hh>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace tmol::pack::compiled {

template <typename Real, typename Int, tmol::Device D>
using AnnealerCtx =
    AnnealerCtxT<tmol::score::common::TViewBinder<D>::template View, Real, Int>;

inline TPack<int32_t, 2, tmol::Device::CPU> rank_trajectories(
    TPack<float, 3, tmol::Device::CPU> const& scores_cpu,
    int n_traj,
    int n_out,
    int expansions) {
  auto scores = scores_cpu.view[0];
  int const n_poses = scores.size(0);
  auto ranking_t =
      TPack<int32_t, 2, tmol::Device::CPU>::zeros({n_poses, n_out});

  std::vector<int> order(n_traj);
  for (int pose = 0; pose < n_poses; ++pose) {
    std::iota(order.begin(), order.end(), 0);
    // Keep trajectory order for equal scores.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return scores[pose][a] < scores[pose][b];
    });
    for (int k = 0; k < n_out; ++k)
      ranking_t.view[pose][k] = order[k / expansions];
  }
  return ranking_t;
}

// Resolve transposed chunk offsets once per edge for all trajectories.
inline TPack<int64_t, 1, tmol::Device::CPU> build_reverse_chunk_offsets(
    TView<int64_t, 1, tmol::Device::CPU> rows,
    TView<int32_t, 1, tmol::Device::CPU> blocks,
    TView<int64_t, 1, tmol::Device::CPU> chunks,
    int n_poses,
    int max_n_res) {
  int64_t const n_edges = blocks.size(0);
  auto reverse_t = TPack<int64_t, 1, tmol::Device::CPU>::zeros({n_edges});

  for (int pose = 0; pose < n_poses; ++pose) {
    for (int block = 0; block < max_n_res; ++block) {
      int const row = pose * max_n_res + block;
      for (int64_t edge = rows[row]; edge < rows[row + 1]; ++edge) {
        int64_t const back =
            ig_find_edge(rows, blocks, pose * max_n_res + blocks[edge], block);
        reverse_t.view[edge] = chunks[back];
      }
    }
  }
  return reverse_t;
}

// MPS pointers are opaque handles. Transfer tensors for host ranking.
inline std::tuple<tmol::native::Tensor, tmol::native::Tensor> anneal_mps(
    int64_t max_n_rotamers_per_pose,
    tmol::native::Tensor pose_n_res,
    tmol::native::Tensor pose_n_rotamers,
    tmol::native::Tensor pose_rotamer_offset,
    tmol::native::Tensor n_rotamers_for_res,
    tmol::native::Tensor oneb_offsets,
    tmol::native::Tensor res_for_rot,
    int64_t chunk_size,
    tmol::native::Tensor neighbor_row_offsets,
    tmol::native::Tensor neighbor_blocks,
    tmol::native::Tensor neighbor_chunk_offset_offsets,
    tmol::native::Tensor chunk_offsets,
    tmol::native::Tensor energy1b,
    tmol::native::Tensor energy2b,
    int64_t n_hitemp_traj) {
  namespace nat = tmol::native;
  constexpr auto Dev = tmol::Device::MPS;
  constexpr auto Cpu = tmol::Device::CPU;
  auto const cpu_device = nat::Device(nat::kCPU);
  auto const device = energy1b.device();

  if (chunk_size < 1 || chunk_size > INT32_MAX || max_n_rotamers_per_pose < 0
      || max_n_rotamers_per_pose > INT32_MAX || pose_n_res.size(0) > INT32_MAX
      || n_rotamers_for_res.size(1) > INT32_MAX) {
    throw std::invalid_argument("Metal annealer dimensions exceed int32");
  }
  int const n_poses = int(pose_n_res.size(0));
  int const max_n_res = int(n_rotamers_for_res.size(1));
  int const max_n_rotamers = int(max_n_rotamers_per_pose);

  using S = FunnelSchedule;
  AnnealerTrajectoryCounts const counts{static_cast<int>(n_hitemp_traj)};
  int const n_hitemp = counts.high;
  int const n_lotemp = counts.low;
  int const n_quench = counts.final;
  int const n_traj_max = std::max({n_hitemp, n_lotemp, n_quench});

  int const inner_hitemp = int(max_n_rotamers * float(S::inner_mult_hitemp));
  int const inner_lotemp = int(max_n_rotamers * float(S::inner_mult_lotemp));

  if (int64_t(n_poses) * n_traj_max > INT32_MAX
      || int64_t(n_poses) * max_n_res > INT32_MAX) {
    throw std::invalid_argument("Metal annealer schedule exceeds int32");
  }

  TPack<int64_t, 1, Cpu> const row_offsets_cpu(
      neighbor_row_offsets.to(cpu_device));
  TPack<int32_t, 1, Cpu> const blocks_cpu(neighbor_blocks.to(cpu_device));
  TPack<int64_t, 1, Cpu> const chunk_offset_offsets_cpu(
      neighbor_chunk_offset_offsets.to(cpu_device));
  auto reverse_cpu = build_reverse_chunk_offsets(
      row_offsets_cpu.view,
      blocks_cpu.view,
      chunk_offset_offsets_cpu.view,
      n_poses,
      max_n_res);
  TPack<int64_t, 1, Dev> const reverse_dev(reverse_cpu.tensor.to(device));

  // Allocate once at the widest round.
  auto scores_t = TPack<float, 3, Dev>::zeros({2, n_poses, n_traj_max});
  using Assignments = TPack<int32_t, 3, Dev>;
  auto current_t = Assignments::empty({n_poses, n_traj_max, max_n_res});
  auto best_t = Assignments::zeros({n_poses, n_traj_max, max_n_res});
  auto seed_t = Assignments::zeros({n_poses, n_traj_max, max_n_res});
  TPack<int32_t, 2, Dev> round_ranking;

  // Each (phase, trajectory) has a distinct stream under the same seed.
  auto seed_tensor = nat::random_seed_tensor({}, cpu_device);
  uint64_t const seed = static_cast<uint64_t>(seed_tensor.item<int64_t>());

  AnnealerCtx<float, int32_t, Dev> ctx{
      TPack<int32_t, 1, Dev>(pose_n_res).view,
      TPack<int32_t, 1, Dev>(pose_n_rotamers).view,
      TPack<int32_t, 1, Dev>(pose_rotamer_offset).view,
      TPack<int32_t, 2, Dev>(n_rotamers_for_res).view,
      TPack<int32_t, 2, Dev>(oneb_offsets).view,
      TPack<int32_t, 1, Dev>(res_for_rot).view,
      TPack<int64_t, 1, Dev>(neighbor_row_offsets).view,
      TPack<int32_t, 1, Dev>(neighbor_blocks).view,
      TPack<int64_t, 1, Dev>(neighbor_chunk_offset_offsets).view,
      reverse_dev.view,
      TPack<int64_t, 1, Dev>(chunk_offsets).view,
      TPack<float, 1, Dev>(energy1b).view,
      TPack<float, 1, Dev>(energy2b).view,
      scores_t.view,
      current_t.view,
      best_t.view,
      seed_t.view,
      int(chunk_size),
      max_n_res,
      n_hitemp,
      S::outer_hitemp,
      inner_hitemp,
      int32_t(seed & 0xffffffffu),
      int32_t(seed >> 32),
      S::high_temp_initial,
      S::low_temp_initial,
      S::cooling_factor,
      kAnnealPhaseHitemp,
      round_ranking.view};

  auto run_round = [&] {
    // Cap each trajectory at 16K steps. Scale down for wider rounds.
    constexpr int64_t width = AnnealerTrajectoryCounts::default_high;
    constexpr int64_t max_proposals = width * 16384;
    int64_t const units = int64_t(n_poses) * ctx.n_traj;
    int64_t const steps =
        max_n_rotamers
        + int64_t(ctx.n_outer_iterations - 1) * ctx.n_inner_iterations;
    if (steps > INT32_MAX) {
      throw std::invalid_argument("Metal annealer step count exceeds int32");
    }
    int64_t const batch =
        std::max<int64_t>(1, max_proposals / std::max(units, width));
    ctx.step_begin = 0;
    while (true) {
      ctx.step_end = int(std::min(steps, ctx.step_begin + batch));
      tmol::score::common::mps_launch_if<Dev>(
          TMOL_MPS_SOURCE(kAnnealerMetalShaderSource),
          "annealer_run_f32",
          ctx,
          units,
          true);
      TPack<float, 3, Cpu> scores_cpu(scores_t.tensor.to(cpu_device));
      if (ctx.step_end == steps) return scores_cpu;
      ctx.step_begin = ctx.step_end;
    }
  };

  auto run_and_seed = [&](int n_out, int expansions) {
    auto scores_cpu = run_round();
    auto ranking = rank_trajectories(scores_cpu, ctx.n_traj, n_out, expansions);
    round_ranking = TPack<int32_t, 2, Dev>(ranking.tensor.to(device));
    ctx.seed_ranking = round_ranking.view;
    // Keep survivor assignments read-only without copying the entire table.
    std::swap(best_t, seed_t);
    ctx.best_assignments = best_t.view;
    ctx.seed_assignments = seed_t.view;
  };

  run_and_seed(n_lotemp, S::lotemp_expansions);

  ctx.phase = kAnnealPhaseLotemp;
  ctx.n_traj = n_lotemp;
  ctx.n_outer_iterations = S::outer_lotemp;
  ctx.n_inner_iterations = inner_lotemp;
  ctx.high_temp = S::high_temp_later;
  ctx.low_temp = S::low_temp_later;
  run_and_seed(n_quench, 1);

  ctx.phase = kAnnealPhaseQuench;
  ctx.n_traj = n_quench;
  ctx.n_outer_iterations = 1;
  ctx.n_inner_iterations = max_n_rotamers;
  auto const final_scores_cpu = run_round();

  TPack<int32_t, 3, Cpu> const final_best_cpu(best_t.tensor.to(cpu_device));
  auto out_scores = TPack<float, 2, Cpu>::zeros({n_poses, 1});
  auto out_assignments = TPack<int32_t, 3, Cpu>::zeros({n_poses, 1, max_n_res});
  for (int pose = 0; pose < n_poses; ++pose) {
    int argbest = 0;
    for (int traj = 1; traj < n_quench; ++traj) {
      if (final_scores_cpu.view[0][pose][traj]
          < final_scores_cpu.view[0][pose][argbest]) {
        argbest = traj;
      }
    }
    out_scores.view[pose][0] = final_scores_cpu.view[0][pose][argbest];
    for (int i = 0; i < max_n_res; ++i) {
      out_assignments.view[pose][0][i] = final_best_cpu.view[pose][argbest][i];
    }
  }

  return {out_scores.tensor.to(device), out_assignments.tensor.to(device)};
}

}  // namespace tmol::pack::compiled
