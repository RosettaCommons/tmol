#pragma once

#include <memory>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/plan_layout.hh>

namespace tmol::kernels {

bool metal_rotamer_radial(FusedPairContext<Device::CPU, float>& ctx);

// Begin the GPU work before running the independent CPU terms. The owned
// command keeps its inputs alive even when a CPU term raises an exception.
struct MetalPairs {
  virtual ~MetalPairs() = default;
  virtual void accumulate(double* energy, float* gradient) = 0;
};

std::unique_ptr<MetalPairs> launch_metal_pairs(
    const PlanHeader<Device::CPU, float>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CPU> neighbors,
    bool derivative,
    bool water,
    float reach);

}  // namespace tmol::kernels
