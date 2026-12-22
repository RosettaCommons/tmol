// Exact-math CUDA Torch bridge translation unit (compiled WITHOUT
// --use_fast_math).
#include <tmol/backends/torch/torch_exact_kernels.hh>

namespace tmol::torch_bridge {
template struct ExactDispatch<Device::CUDA>;
}  // namespace tmol::torch_bridge

namespace tmol::kernels {
void execute_whole_pose_plan_cuda_entry(
    void* stream_ptr,
    TensorSpan a,
    TensorRef energy_out,
    const TensorRef* grad_out,
    TensorRef workspace_ref,
    uint64_t term_mask,
    uint64_t flags,
    double shared_reach,
    bool precise) {
  execute_whole_pose_plan<Device::CUDA>(
      stream_ptr,
      a,
      energy_out,
      grad_out,
      workspace_ref,
      term_mask,
      flags,
      shared_reach,
      precise);
}
}  // namespace tmol::kernels
