// Exact-math CUDA Torch bridge: pose backward scoring (compiled WITHOUT
// --use_fast_math).
#include <tmol/backends/torch/torch_exact_score.hh>

namespace tmol::torch_bridge {

template Tensor ExactDispatch<Device::CUDA>::pose_bwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, const Tensor&);

}  // namespace tmol::torch_bridge
