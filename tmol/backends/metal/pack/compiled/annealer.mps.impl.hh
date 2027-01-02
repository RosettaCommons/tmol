#pragma once

// Metal keeps trajectory state on device and ranks each round on the host.

#include <tmol/backends/metal/pack/compiled/annealer_host.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/pack/compiled/annealer_mps_kernels_source.h>
#endif
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/native.hh>

namespace tmol::pack::compiled {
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

  for (auto energy : {&energy1b, &energy2b}) {
    if (!energy->is_mps() || energy->scalar_type() != nat::kFloat32
        || energy->dim() != 1) {
      throw std::invalid_argument(
          "Metal annealer energies must be 1D float32 MPS tensors");
    }
  }
  if (pose_n_res.dim() != 1 || pose_n_rotamers.sizes() != pose_n_res.sizes()
      || pose_rotamer_offset.sizes() != pose_n_res.sizes()
      || n_rotamers_for_res.dim() != 2
      || n_rotamers_for_res.size(0) != pose_n_res.size(0)
      || oneb_offsets.sizes() != n_rotamers_for_res.sizes()
      || res_for_rot.dim() != 1 || energy1b.sizes() != res_for_rot.sizes()
      || chunk_offsets.dim() != 1) {
    throw std::invalid_argument("invalid Metal annealer graph tensor shapes");
  }
  if (chunk_size < 1 || chunk_size > INT32_MAX || max_n_rotamers_per_pose < 0
      || max_n_rotamers_per_pose > INT32_MAX || pose_n_res.size(0) > INT32_MAX
      || n_rotamers_for_res.size(1) > INT32_MAX
      || res_for_rot.size(0) > INT32_MAX || n_hitemp_traj < 4
      || n_hitemp_traj > INT32_MAX) {
    throw std::invalid_argument("Metal annealer dimensions exceed int32");
  }
  int const n_poses = int(pose_n_res.size(0));
  int const max_n_res = int(n_rotamers_for_res.size(1));
  int64_t const n_rows = int64_t(n_poses) * max_n_res;
  if (neighbor_row_offsets.dim() != 1
      || neighbor_row_offsets.size(0) != n_rows + 1
      || neighbor_blocks.dim() != 1
      || neighbor_chunk_offset_offsets.sizes() != neighbor_blocks.sizes()) {
    throw std::invalid_argument("invalid Metal annealer CSR tensor shapes");
  }

  AnnealerTrajectoryCounts const counts{static_cast<int>(n_hitemp_traj)};
  int const n_hitemp = counts.high;
  int const n_lotemp = counts.low;
  int const n_quench = counts.final;
  int const n_traj_max = std::max({n_hitemp, n_lotemp, n_quench});

  if (int64_t(n_poses) * n_traj_max > INT32_MAX || n_rows > INT32_MAX) {
    throw std::invalid_argument("Metal annealer schedule exceeds int32");
  }

  TPack<int32_t, 1, Cpu> const n_res_cpu(pose_n_res.to(cpu_device));
  TPack<int32_t, 1, Cpu> const n_rots_cpu(pose_n_rotamers.to(cpu_device));
  TPack<int32_t, 2, Cpu> const counts_cpu(n_rotamers_for_res.to(cpu_device));
  int const actual_max = validate_annealer_poses(
      n_res_cpu.view,
      n_rots_cpu.view,
      TPack<int32_t, 1, Cpu>(pose_rotamer_offset.to(cpu_device)).view,
      counts_cpu.view,
      TPack<int32_t, 2, Cpu>(oneb_offsets.to(cpu_device)).view,
      TPack<int32_t, 1, Cpu>(res_for_rot.to(cpu_device)).view);
  // Preserve schedules with a sufficient (possibly padded) upper bound.
  int const max_n_rotamers = std::max(int(max_n_rotamers_per_pose), actual_max);
  auto reverse_cpu = TPack<int64_t, 1, Cpu>::empty({neighbor_blocks.size(0)});
  build_reverse_chunk_offsets(
      reverse_cpu.view,
      TPack<int64_t, 1, Cpu>(neighbor_row_offsets.to(cpu_device)).view,
      TPack<int32_t, 1, Cpu>(neighbor_blocks.to(cpu_device)).view,
      TPack<int64_t, 1, Cpu>(neighbor_chunk_offset_offsets.to(cpu_device)).view,
      n_res_cpu.view,
      counts_cpu.view,
      TPack<int64_t, 1, Cpu>(chunk_offsets.to(cpu_device)).view,
      int(chunk_size),
      energy2b.size(0));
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
      max_n_res};

  auto launch = [&](int64_t units, bool last) {
    score::common::mps_launch_if<Dev>(
        TMOL_MPS_SOURCE(kAnnealerMetalShaderSource),
        "annealer_run_f32",
        ctx,
        units,
        true);
    // Host ranking fences the last slice. Earlier slices use one sentinel
    // because the stable shim exposes no separate MPS stream fence.
    if (!last) (void)neighbor_row_offsets.narrow(0, 0, 1).to(cpu_device);
  };
  auto read_scores = [&] {
    return TPack<float, 2, Cpu>(
        scores_t.tensor.select(0, 0).narrow(1, 0, ctx.n_traj).to(cpu_device));
  };
  auto rank = [&](int n_out, int expansions) {
    auto ranking = TPack<int32_t, 2, Cpu>::empty({n_poses, n_out});
    rank_trajectories(
        read_scores().view, ranking.view, ctx.n_traj, n_out, expansions);
    round_ranking = TPack<int32_t, 2, Dev>(ranking.tensor.to(device));
    ctx.seed_ranking = round_ranking.view;
  };
  run_metal_funnel(ctx, counts, max_n_rotamers, seed, launch, rank);
  auto const final_scores_cpu = read_scores();

  auto out_scores = TPack<float, 2, Cpu>::zeros({n_poses, 1});
  auto winner_rows = TPack<int32_t, 1, Cpu>::empty({n_poses});
  for (int pose = 0; pose < n_poses; ++pose) {
    int argbest = 0;
    for (int traj = 1; traj < n_quench; ++traj) {
      if (final_scores_cpu.view[pose][traj]
          < final_scores_cpu.view[pose][argbest]) {
        argbest = traj;
      }
    }
    out_scores.view[pose][0] = final_scores_cpu.view[pose][argbest];
    winner_rows.view[pose] = pose * n_traj_max + argbest;
  }

  auto out_assignments =
      best_t.tensor.reshape({int64_t(n_poses) * n_traj_max, max_n_res})
          .index_select(0, winner_rows.tensor.to(device))
          .unsqueeze(1);
  return {out_scores.tensor.to(device), out_assignments};
}

}  // namespace tmol::pack::compiled
