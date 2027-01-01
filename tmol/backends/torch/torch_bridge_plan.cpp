// WholePosePlan PyTorch entry point and CPU plan instantiation.
#include <array>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/kernels/plan_adapter.hh>
#ifdef WITH_CUDA
#include <tmol/utility/tensor/native_cuda.hh>
#ifndef TMOL_SHARED_PLAN_CUDA
#include <tmol/kernels/whole_pose_plan.hh>
#endif
#endif

namespace tmol::kernels {
#if defined(WITH_CUDA) && !defined(TMOL_SHARED_PLAN_CUDA)
decltype(execute_whole_pose_plan<Device::CPU>)
    execute_whole_pose_plan_cuda_entry;
#endif

std::vector<tmol::native::Tensor> torch_whole_pose_plan_forward(
    std::vector<tmol::native::Tensor> inputs,
    int64_t term_mask_i,
    int64_t flags_i,
    double shared_reach,
    bool compute_grad,
    bool precise) {
  TORCH_CHECK(inputs.size() >= 11, "WholePosePlan requires >= 11 inputs");
  std::array<TensorRef, 224> refs{};
  TORCH_CHECK(inputs.size() <= refs.size(), "WholePosePlan operand overflow");
  auto const device = inputs[0].device();
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& input = inputs[i];
    TORCH_CHECK(
        input.device() == device,
        "WholePosePlan operands must all live on the same device");
    if (!input.is_contiguous()) input = input.contiguous();
    refs[i] = tmol::torch_bridge::to_ref(input);
  }
  TensorSpan span{refs.data(), inputs.size()};
  auto const& coords = inputs[0];
  auto const& block_type = inputs[4];
  TORCH_CHECK(coords.dim() == 3, "WholePosePlan coords must be 3D");
  TORCH_CHECK(block_type.dim() == 2, "WholePosePlan block_type must be 2D");
  auto st = coords.scalar_type();
  TORCH_CHECK(
      st == tmol::native::ScalarType::Float
          || st == tmol::native::ScalarType::Double,
      "WholePosePlan requires float32 or float64 coordinates");
  int64_t const poses = coords.size(0);
  int64_t const atoms = coords.size(1);
  int64_t const blocks = block_type.size(1);
  uint64_t const term_mask = uint64_t(term_mask_i);
  uint64_t const flags = uint64_t(flags_i);
  bool const is_cuda = coords.is_cuda();
  TORCH_CHECK(
      is_cuda || coords.device().is_cpu(),
      "WholePosePlan supports CPU and CUDA tensors only");
  int const bits = st == tmol::native::ScalarType::Double ? 64 : 32;

  uint64_t ws_bytes = plan_workspace(
      term_mask,
      poses,
      blocks,
      atoms,
      plan_layout(span, term_mask, flags).dun_dihedrals,
      bits,
      compute_grad,
      precise);

  auto opts = coords.options();
  auto energy = tmol::native::empty({poses}, opts);
  tmol::native::Tensor workspace;
  TensorRef ws_ref{nullptr, {int64_t(ws_bytes)}, 1, DType::U8};
  if (is_cuda) {
    workspace = tmol::native::empty(
        {int64_t(ws_bytes)}, opts.dtype(tmol::native::ScalarType::Byte));
    ws_ref.data = workspace.data_ptr();
  } else {
    // Reuse caller-thread scratch across score evaluations.
    thread_local std::vector<uint8_t> host_ws;
    if (host_ws.size() < ws_bytes) host_ws.resize(ws_bytes);
    ws_ref.data = host_ws.data();
  }

  tmol::native::Tensor grad;
  TensorRef grad_ref{};
  const TensorRef* grad_ptr = nullptr;
  if (compute_grad) {
    grad = tmol::native::empty({poses, atoms, 3}, opts);
    grad_ref = tmol::torch_bridge::to_ref(grad);
    grad_ptr = &grad_ref;
  }
  TensorRef energy_ref = tmol::torch_bridge::to_ref(energy);

  auto run = [&](auto execute, void* stream) {
    execute(
        stream,
        span,
        energy_ref,
        grad_ptr,
        ws_ref,
        term_mask,
        flags,
        shared_reach,
        precise);
  };
  if (is_cuda) {
#ifdef WITH_CUDA
    tmol::native::CUDAGuard guard(coords.device());
#ifdef TMOL_SHARED_PLAN_CUDA
    run(run_shared_plan<Device::CUDA>,
#else
    run(execute_whole_pose_plan_cuda_entry,
#endif
        tmol::native::current_cuda_stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
    TORCH_CHECK(false, "WholePosePlan CUDA requested on CPU-only build");
#endif
  } else {
    tmol::torch_bridge::TorchParallelScope scope;
#ifdef TMOL_SHARED_PLAN_CPU
    run(run_shared_plan<Device::CPU>, nullptr);
#else
    run(execute_whole_pose_plan<Device::CPU>, nullptr);
#endif
  }

  if (compute_grad) return {energy, grad};
  return {energy};
}
}  // namespace tmol::kernels
