#pragma once
#include <tmol/pack/compiled/annealer_cpu.hh>
#include <tmol/pack/compiled/annealer_workspace.hh>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <utility>

namespace tmol::pack::compiled {
// Caller-owned, zero-initialized phase storage; outputs belong to Context.
struct CpuFunnelWorkspace : AnnealerWorkspace<Device::CPU> {
  static constexpr Device D = Device::CPU;
  AnnealerTrajectoryCounts counts;
  TView<int32_t, 3, D> hi_cur, hi_best, lo_cur, lo_best, fq;
  TView<float, 2, D> hi_score, lo_score, fq_score;
  CpuFunnelWorkspace(
      int64_t poses,
      int64_t residues,
      int high = AnnealerTrajectoryCounts::default_high,
      void* storage = nullptr,
      int64_t storage_bytes = -1)
      : AnnealerWorkspace(storage), counts(high, true) {
    if (poses < 0 || residues < 0 || poses > INT32_MAX || residues > INT32_MAX
        || (residues && poses > INT32_MAX / residues))
      throw std::invalid_argument(
          "CPU annealer dimensions exceed dispatch capacity");
    hi_cur = take<int32_t, 3>({poses, counts.high, residues});
    hi_best = take<int32_t, 3>({poses, counts.high, residues});
    hi_score = take<float, 2>({poses, counts.high});
    lo_cur = take<int32_t, 3>({poses, counts.low, residues});
    lo_best = take<int32_t, 3>({poses, counts.low, residues});
    lo_score = take<float, 2>({poses, counts.low});
    fq = take<int32_t, 3>({poses, counts.final, residues});
    fq_score = take<float, 2>({poses, counts.final});
    validate(storage_bytes);
  }
};

namespace detail {
inline std::mt19937_64 trajectory_rng(uint64_t seed, int pose, int traj) {
  std::seed_seq seq{
      uint32_t(seed), uint32_t(seed >> 32), uint32_t(pose), uint32_t(traj)};
  return std::mt19937_64(seq);
}

struct FunnelAnnealer {
  using Assignment = CpuInteractionGraph::Assignment;
  CpuAnnealerContext const& graph;
  std::vector<CpuInteractionGraph::Neighbors> neighbors;

  // One greedy pass over the pose's rotamers in random order; lite visits
  // every quench_lite_stride-th rotamer of each residue.
  void quench(
      int pose,
      std::mt19937_64& rng,
      Assignment cur,
      std::vector<std::pair<int, int>>& order,
      bool lite) const {
    int const stride = lite ? FunnelSchedule::quench_lite_stride : 1;
    order.clear();
    for (int res = 0; res < graph.pose_n_res[pose]; ++res) {
      int const count = graph.n_rotamers_for_res[pose][res];
      for (int rot = 0; rot < count; rot += stride)
        order.emplace_back(res, rot);
    }
    std::shuffle(order.begin(), order.end(), rng);
    for (auto [res, rot] : order) {
      if (rot != cur[res]
          && graph.delta(pose, cur, res, rot, neighbors[pose]) < 0)
        cur[res] = rot;
    }
  }
};

// High-temperature trajectories, the best seeding low-temperature ones, the
// best of those fully quenched; trajectories run in parallel.
template <typename ParallelFor>
void run_funnel(
    FunnelAnnealer const& a,
    CpuFunnelWorkspace& w,
    uint64_t seed,
    ParallelFor parallel_for) {
  auto const& graph = a.graph;
  int const n_poses = graph.pose_n_res.size(0);
  std::mt19937_64 master(seed);

  auto phase = [&](auto scores, bool lite, auto fn) {
    int const n_traj = scores.size(1);
    auto const phase_seed = master();
    parallel_for(
        0, int64_t(n_poses) * n_traj, 1, [&](int64_t begin, int64_t end) {
          std::vector<std::pair<int, int>> order;
          for (int64_t i = begin; i < end; ++i) {
            int const pose = i / n_traj, t = i % n_traj;
            auto rng = trajectory_rng(phase_seed, pose, t);
            auto ranked = fn(pose, t, rng);
            if (!graph.n_rotamers_for_pose[pose]) continue;
            a.quench(pose, rng, ranked, order, lite);
            scores[pose][t] = graph.total(pose, graph.pose_n_res[pose], ranked);
          }
        });
    std::vector<std::vector<int>> ranks(n_poses, std::vector<int>(n_traj));
    for (int pose = 0; pose < n_poses; ++pose) {
      auto& rank = ranks[pose];
      auto score = scores[pose];
      std::iota(rank.begin(), rank.end(), 0);
      std::stable_sort(rank.begin(), rank.end(), [&](int i, int j) {
        return score[i] < score[j];
      });
    }
    return ranks;
  };
  auto hi_rank = phase(w.hi_score, true, [&](int pose, int t, auto& rng) {
    return graph.trajectory<true>(
        pose,
        rng,
        w.hi_cur[pose][t],
        w.hi_best[pose][t],
        a.neighbors[pose],
        true);
  });
  auto lo_rank = phase(w.lo_score, true, [&](int pose, int t, auto& rng) {
    int const source = hi_rank[pose][t / FunnelSchedule::lotemp_expansions];
    auto cur = w.lo_cur[pose][t];
    graph.copy(pose, w.hi_cur[pose][source], cur);
    return graph.trajectory<true>(
        pose, rng, cur, w.lo_best[pose][t], a.neighbors[pose]);
  });
  auto fq_rank = phase(w.fq_score, false, [&](int pose, int t, auto&) {
    auto cur = w.fq[pose][t];
    graph.copy(pose, w.lo_cur[pose][lo_rank[pose][t]], cur);
    return cur;
  });

  for (int pose = 0; pose < n_poses; ++pose) {
    for (int t = 0; t < w.counts.final; ++t) {
      int const source = fq_rank[pose][t];
      graph.scores[pose][t] = w.fq_score[pose][source];
      graph.copy(
          pose, w.fq[pose][source], graph.best_rotamer_assignments[pose][t]);
    }
  }
}

}  // namespace detail
template <typename ParallelFor>
void run_cpu_funnel(
    CpuAnnealerContext const& c,
    CpuFunnelWorkspace& w,
    uint64_t seed,
    ParallelFor parallel_for) {
  int const poses = c.pose_n_res.size(0),
            residues = c.n_rotamers_for_res.size(1);
  auto const best = c.best_rotamer_assignments;
  if (c.scores.size(0) != poses || c.scores.size(1) != w.counts.final
      || best.size(0) != poses || best.size(1) != w.counts.final
      || best.size(2) != residues || w.hi_cur.size(0) != poses
      || w.hi_cur.size(2) != residues)
    throw std::invalid_argument("CPU funnel output/workspace axes differ");
  if (!poses) return;
  if (!w.data) throw std::invalid_argument("CPU funnel requires workspace");
  std::memset(w.data, 0, w.bytes);
  int64_t const outputs = int64_t(poses) * w.counts.final;
  std::memset(c.scores.data(), 0, outputs * sizeof(float));
  if (residues)
    std::memset(best.data(), 0, outputs * residues * sizeof(int32_t));
  detail::FunnelAnnealer a{c, {}};
  a.neighbors.reserve(poses);
  for (int pose = 0; pose < poses; ++pose)
    a.neighbors.push_back(c.neighbors(pose, c.pose_n_res[pose]));
  detail::run_funnel(a, w, seed, parallel_for);
}
}  // namespace tmol::pack::compiled
