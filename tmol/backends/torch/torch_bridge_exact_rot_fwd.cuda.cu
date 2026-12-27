// Exact-math CUDA Torch bridge: rotamer forward scoring (compiled WITHOUT
// --use_fast_math).
#include <tmol/backends/torch/torch_exact_score.hh>

namespace tmol::torch_bridge {

template std::vector<Tensor> ExactDispatch<Device::CUDA>::rot_fwd(
    int64_t, const Tensor&, const std::vector<Tensor>&, bool, bool, bool);

}  // namespace tmol::torch_bridge
