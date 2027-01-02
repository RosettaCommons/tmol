#pragma once
#include <tmol/kernels/grid.hh>
#include <tmol/kernels/stage_adapter.hh>

namespace tmol::kernels {
extern "C" {
using GridEntry =
    int(StageExecutor, const StageCtx*, double, double, char*, size_t);
__attribute__((visibility("default"))) GridEntry tmol_cpu_grid_v1;
__attribute__((visibility("default"))) GridEntry tmol_cuda_grid_v1;
}

struct GridStage : StageBase {
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double spacing, double penalty) {
    if constexpr (shared_stages<D>) {
      constexpr auto entry =
          D == Device::CPU ? tmol_cpu_grid_v1 : tmol_cuda_grid_v1;
      call_stage_entry<D>(entry, &s, spacing, penalty);
    } else {
      execute_grid<Ops, D>(s, spacing, penalty);
    }
  }
};
}  // namespace tmol::kernels
