#pragma once

// Metal keeps trajectory state on device and ranks each round on the host.

#include <tmol/pack/compiled/annealer_policy.hh>
#include <tmol/pack/compiled/interaction_graph_layout.hh>
#include <tmol/pack/compiled/annealer_ctx.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/pack/compiled/annealer_kernels.hh>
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

inline void rank_trajectories(
    TView<float, 2, Device::CPU> scores,
    TView<int32_t, 2, Device::CPU> ranking,
    int active,
    int n_out,
    int expansions) {
  int const n_poses = scores.size(0);
  std::vector<int> order(active);
  for (int pose = 0; pose < n_poses; ++pose) {
    std::iota(order.begin(), order.end(), 0);
    // Keep trajectory order for equal scores, with NaNs last.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      float const lhs = scores[pose][a], rhs = scores[pose][b];
      return std::isnan(rhs) ? !std::isnan(lhs) : lhs < rhs;
    });
    for (int k = 0; k < n_out; ++k) ranking[pose][k] = order[k / expansions];
  }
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
inline void build_reverse_chunk_offsets(
    TView<int64_t, 1, Device::CPU> reverse,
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
        reverse[edge] = chunks[back];
      }
    }
  }
}

// Both the Torch MPS stream and the standalone Metal queue use the same
// watchdog slices, survivor ranking, and per-round temperature schedule.
template <class Ctx, class Launch, class Rank>
void run_metal_funnel(
    Ctx& ctx,
    const AnnealerTrajectoryCounts& counts,
    int max_n_rotamers,
    uint64_t seed,
    Launch launch,
    Rank rank) {
  using S = FunnelSchedule;
  int const n_poses = ctx.pose_n_res.size(0);
  ctx.seed_lo = int32_t(seed & 0xffffffffu);
  ctx.seed_hi = int32_t(seed >> 32);
  ctx.cooling_factor = S::cooling_factor;
  ctx.phase = kAnnealPhaseHitemp;
  ctx.n_traj = counts.high;
  ctx.n_outer_iterations = S::outer_hitemp;
  ctx.n_inner_iterations = int(max_n_rotamers * float(S::inner_mult_hitemp));
  ctx.high_temp = S::high_temp_initial;
  ctx.low_temp = S::low_temp_initial;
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
      launch(units, ctx.step_end == steps);
      if (ctx.step_end == steps) return;
      ctx.step_begin = ctx.step_end;
    }
  };
  auto run_and_seed = [&](int n_out, int expansions) {
    run_round();
    rank(n_out, expansions);
    // Keep survivor assignments read-only without copying the entire table.
    std::swap(ctx.best_assignments, ctx.seed_assignments);
  };

  run_and_seed(counts.low, S::lotemp_expansions);

  ctx.phase = kAnnealPhaseLotemp;
  ctx.n_traj = counts.low;
  ctx.n_outer_iterations = S::outer_lotemp;
  ctx.n_inner_iterations = int(max_n_rotamers * float(S::inner_mult_lotemp));
  ctx.high_temp = S::high_temp_later;
  ctx.low_temp = S::low_temp_later;
  run_and_seed(counts.final, 1);

  ctx.phase = kAnnealPhaseQuench;
  ctx.n_traj = counts.final;
  ctx.n_outer_iterations = 1;
  ctx.n_inner_iterations = max_n_rotamers;
  run_round();
}
}  // namespace tmol::pack::compiled
