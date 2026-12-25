#pragma once
#include <tmol/utility/tensor/native.hh>
#ifdef TORCH_TARGET_VERSION
#include <torch/csrc/stable/accelerator.h>
#else
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <cuda_runtime_api.h>

namespace tmol::native {
inline void cuda_check(cudaError_t error) {
  TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
struct CUDAGuard {
#ifdef TORCH_TARGET_VERSION
  torch::stable::accelerator::DeviceGuard guard;
  explicit CUDAGuard(Device device)
      : guard(
            static_cast<torch::stable::accelerator::DeviceIndex>(
                device.index())) {}
  explicit CUDAGuard(int device)
      : guard(static_cast<torch::stable::accelerator::DeviceIndex>(device)) {}
#else
  c10::cuda::CUDAGuard guard;
  explicit CUDAGuard(Device device) : guard(device) {}
  explicit CUDAGuard(int device)
      : guard(static_cast<c10::DeviceIndex>(device)) {}
#endif
};
inline cudaStream_t current_cuda_stream() {
#ifdef TORCH_TARGET_VERSION
  auto const device = torch::stable::accelerator::getCurrentDeviceIndex();
  void* stream;
  STABLE_TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_cuda_stream(device, &stream));
  return static_cast<cudaStream_t>(stream);
#else
  return c10::cuda::getCurrentCUDAStream().stream();
#endif
}
}  // namespace tmol::native
#define C10_CUDA_KERNEL_LAUNCH_CHECK() \
  tmol::native::cuda_check(cudaGetLastError())
