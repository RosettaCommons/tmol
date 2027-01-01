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
#include <cmath>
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
    TPack<float, 2, tmol::Device::CPU> const& scores_cpu,
    int n_out,
    int expansions) {
  auto scores = scores_cpu.view;
  int const n_poses = scores.size(0);
  auto ranking_t =
      TPack<int32_t, 2, tmol::Device::CPU>::zeros({n_poses, n_out});

  std::vector<int> order(scores.size(1));
  for (int pose = 0; pose < n_poses; ++pose) {
    std::iota(order.begin(), order.end(), 0);
    // Keep trajectory order for equal scores, with NaNs last.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      float const lhs = scores[pose][a], rhs = scores[pose][b];
      return std::isnan(rhs) ? !std::isnan(lhs) : lhs < rhs;
    });
    for (int k = 0; k < n_out; ++k)
      ranking_t.view[pose][k] = order[k / expansions];
  }
  return ranking_t;
}

// Only the active prefix of a pose has residue metadata. An empty residue has
// no meaningful one-body offset, and empty poses need no proposal range.
inline int validate_annealer_poses(
    TView<int32_t, 1, Device::CPU> n_res,
    TView<int32_t, 1, Device::CPU> n_rots,
    TView<int32_t, 1, Device::CPU> pose_offsets,
    TView<int32_t, 2, Device::CPU> counts,
    TView<int32_t, 2, Device::CPU> oneb_offsets,
    TView<int32_t, 1, Device::CPU> res_for_rot) {
  int maximum = 0;
  for (int p = 0; p < n_res.size(0); ++p) {
    if (n_res[p] < 0 || n_res[p] > counts.size(1) || n_rots[p] < 0) {
      throw std::invalid_argument("invalid Metal annealer pose counts");
    }
    int64_t const begin = pose_offsets[p], end = begin + n_rots[p];
    if (n_rots[p] && (begin < 0 || end > res_for_rot.size(0))) {
      throw std::invalid_argument("invalid Metal annealer pose_rotamer_offset");
    }
    int64_t total = 0;
    for (int i = 0; i < n_res[p]; ++i) {
      int const count = counts[p][i];
      if (count == 0) continue;
      int64_t const first = oneb_offsets[p][i];
      if (count < 0 || first < begin || first + count > end) {
        throw std::invalid_argument("invalid Metal annealer one-body range");
      }
      total += count;
      for (int64_t r = first; r < first + count; ++r) {
        if (res_for_rot[r] != i) {
          throw std::invalid_argument("invalid Metal annealer res_for_rot");
        }
      }
    }
    if (total != n_rots[p]) {
      throw std::invalid_argument(
          "inconsistent Metal annealer pose_n_rotamers");
    }
    maximum = std::max(maximum, n_rots[p]);
  }
  return maximum;
}

// Check each edge's possibly sparse, ragged chunk table before the shader can
// use it. Bases may include gaps; only the referenced ranges must exist.
inline void validate_annealer_chunks(
    int64_t start,
    int a,
    int b,
    int width,
    TView<int64_t, 1, Device::CPU> offsets,
    int64_t n_energies) {
  if (!a || !b) return;  // Unassigned residues never access a pair table.
  int64_t const na = (int64_t(a) + width - 1) / width;
  int64_t const nb = (int64_t(b) + width - 1) / width;
  if (start < 0 || start > offsets.size(0) - na * nb) {
    throw std::invalid_argument("invalid Metal annealer neighbor chunk range");
  }
  for (int64_t i = 0; i < a; i += width) {
    int64_t const height = std::min<int64_t>(a - i, width);
    for (int64_t j = 0; j < b; j += width) {
      int64_t const offset = offsets[start++];
      int64_t const size = height * std::min<int64_t>(b - j, width);
      if (offset != -1 && (offset < 0 || offset > n_energies - size)) {
        throw std::invalid_argument("invalid Metal annealer two-body range");
      }
    }
  }
}

// Resolve transposed chunk offsets once per edge for all trajectories. A
// reverse lookup can visit a later row, so validate all rows before searching.
inline TPack<int64_t, 1, tmol::Device::CPU> build_reverse_chunk_offsets(
    TView<int64_t, 1, tmol::Device::CPU> rows,
    TView<int32_t, 1, tmol::Device::CPU> blocks,
    TView<int64_t, 1, tmol::Device::CPU> chunks,
    TView<int32_t, 1, Device::CPU> n_res,
    TView<int32_t, 2, Device::CPU> counts,
    TView<int64_t, 1, Device::CPU> chunk_offsets,
    int chunk_size,
    int64_t n_energies) {
  int const n_poses = n_res.size(0), max_n_res = counts.size(1);
  int64_t const n_edges = blocks.size(0);
  if (rows[0] != 0 || rows[int64_t(n_poses) * max_n_res] != n_edges) {
    throw std::invalid_argument("invalid Metal annealer CSR endpoints");
  }
  for (int pose = 0; pose < n_poses; ++pose) {
    for (int block = 0; block < max_n_res; ++block) {
      int const row = pose * max_n_res + block;
      if (rows[row + 1] < rows[row] || rows[row + 1] > n_edges) {
        throw std::invalid_argument("invalid Metal annealer CSR row offsets");
      }
      int previous = -1;
      for (int64_t edge = rows[row]; edge < rows[row + 1]; ++edge) {
        int const neighbor = blocks[edge];
        if (block >= n_res[pose] || neighbor <= previous
            || neighbor >= n_res[pose] || neighbor == block) {
          throw std::invalid_argument("invalid Metal annealer CSR neighbor");
        }
        previous = neighbor;
        validate_annealer_chunks(
            chunks[edge],
            counts[pose][block],
            counts[pose][neighbor],
            chunk_size,
            chunk_offsets,
            n_energies);
      }
    }
  }
  auto reverse_t = TPack<int64_t, 1, tmol::Device::CPU>::empty({n_edges});
  for (int pose = 0; pose < n_poses; ++pose) {
    for (int block = 0; block < n_res[pose]; ++block) {
      int const row = pose * max_n_res + block;
      for (int64_t edge = rows[row]; edge < rows[row + 1]; ++edge) {
        int const other = pose * max_n_res + blocks[edge];
        int64_t const back = ig_find_edge(rows, blocks, other, block);
        if (back == rows[other + 1] || blocks[back] != block) {
          throw std::invalid_argument(
              "Metal annealer CSR missing reverse edge");
        }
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

  using S = FunnelSchedule;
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
  int const inner_hitemp = int(max_n_rotamers * float(S::inner_mult_hitemp));
  int const inner_lotemp = int(max_n_rotamers * float(S::inner_mult_lotemp));

  auto reverse_cpu = build_reverse_chunk_offsets(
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
      if (ctx.step_end == steps) {
        return TPack<float, 2, Cpu>(scores_t.tensor.select(0, 0)
                                        .narrow(1, 0, ctx.n_traj)
                                        .to(cpu_device));
      }
      // The blocking copy commits and waits for this watchdog-bounded slice.
      // The stable shim has no MPS stream fence. Use one fixed-size sentinel.
      (void)neighbor_row_offsets.narrow(0, 0, 1).to(cpu_device);
      ctx.step_begin = ctx.step_end;
    }
  };

  auto run_and_seed = [&](int n_out, int expansions) {
    auto scores_cpu = run_round();
    auto ranking = rank_trajectories(scores_cpu, n_out, expansions);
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
