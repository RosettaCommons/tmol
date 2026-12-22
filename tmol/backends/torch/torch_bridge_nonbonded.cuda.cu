// Nonbonded CUDA Torch bridge translation unit (compiled WITH --use_fast_math).
// Also hosts the WholePosePlan nonbonded CUDA instantiations.
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nonbonded_kernels.hh>
#include <tmol/kernels/plan_nonbonded_cuda.hh>

namespace tmol::torch_bridge {
template struct NonbondedDispatch<Device::CUDA>;
template struct NeighborDispatch<Device::CUDA>;
}  // namespace tmol::torch_bridge
