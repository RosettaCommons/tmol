#include <cstdint>

#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/dock/lbfgs_compiled.impl.hh>

namespace tmol {
namespace dock {

namespace {

__global__ void greedy_diverse_mask_kernel(
    bool const* __restrict__ too_close,
    bool* __restrict__ kept,
    uint8_t* __restrict__ rejected,
    int64_t n) {
  int const tid = threadIdx.x;
  int const stride = blockDim.x;
  for (int64_t i = 0; i < n; ++i) {
    if (rejected[i]) {
      continue;
    }
    if (tid == 0) {
      kept[i] = true;
    }
    bool const* row = too_close + i * n;
    for (int64_t j = i + 1 + tid; j < n; j += stride) {
      if (!rejected[j] && row[j]) {
        rejected[j] = 1;
      }
    }
    __syncthreads();
  }
}

}  // namespace

template struct LBFGSDispatch<
    score::common::DeviceOperations,
    tmol::Device::CUDA,
    float>;
template struct LBFGSDispatch<
    score::common::DeviceOperations,
    tmol::Device::CUDA,
    double>;

template <>
TPack<bool, 1, tmol::Device::CUDA>
DiversityDispatch<tmol::Device::CUDA>::greedy_diverse_mask(
    ContextManager&, TView<bool, 2, tmol::Device::CUDA> too_close) {
  int64_t const n = too_close.size(0);
  auto kept = TPack<bool, 1, tmol::Device::CUDA>::zeros({n});
  if (n == 0) {
    return kept;
  }
  auto rejected = TPack<uint8_t, 1, tmol::Device::CUDA>::zeros({n});
  cudaStream_t stream = tmol::native::current_cuda_stream();
  constexpr int kThreads = 256;
  greedy_diverse_mask_kernel<<<1, kThreads, 0, stream>>>(
      too_close.data(), kept.view.data(), rejected.view.data(), n);
  return kept;
}

}  // namespace dock
}  // namespace tmol
