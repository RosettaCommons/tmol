#pragma once
#include <cstdint>
#include <stdexcept>

namespace tmol::pack::compiled {
// The multi-trajectory annealers share a cooling schedule and survivor counts.
// CPU and Metal scale proposal counts in float, CUDA in double.
struct FunnelSchedule {
  static constexpr int min_cpu_threads = 8;
  static constexpr int lotemp_expansions = 10;
  static constexpr int outer_hitemp = 5, outer_lotemp = 5;
  static constexpr double inner_mult_hitemp = 0.4, inner_mult_lotemp = 0.15;
  static constexpr float high_temp_initial = 30.f, low_temp_initial = 0.3f;
  static constexpr float high_temp_later = 0.2f, low_temp_later = 0.1f;
  static constexpr float cooling_factor = 0.35f;
  static constexpr int quench_lite_stride = 31;
};

struct AnnealerTrajectoryCounts {
  static constexpr int default_high = 128;
  int high, low, final;
  explicit AnnealerTrajectoryCounts(int n = default_high, bool cpu = false)
      : high(n) {
    if (n < 4)
      throw std::invalid_argument("annealer requires at least 4 trajectories");
    // Preserve PR626 rounding for counts that are not divisible by four.
    constexpr int64_t expand = FunnelSchedule::lotemp_expansions;
    int64_t const l = cpu ? n * expand / 4 : (n / 4) * expand;
    if (l > INT32_MAX)
      throw std::invalid_argument("annealer trajectory count exceeds int32");
    low = static_cast<int>(l);
    final = low / 4;
  }
};
}  // namespace tmol::pack::compiled
