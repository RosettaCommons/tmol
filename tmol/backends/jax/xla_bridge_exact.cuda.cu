// Exact-math CUDA XLA FFI translation unit (bonded, topology, pack,
// kinematics).
#define TMOL_JAX_EXCLUDE_NONBONDED
#include "xla_bridge.hh"
#include <tmol/kernels/pack_dlpack.hh>
#include "dlpack_ffi.hh"

#pragma GCC visibility push(default)
extern "C" {

int tmol_cuda_memory_info(
    int device, uint64_t* free_bytes, uint64_t* total_bytes) {
  if (!free_bytes || !total_bytes) return cudaErrorInvalidValue;
  int count = 0;
  auto status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) return status;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  int previous = -1;
  status = cudaGetDevice(&previous);
  if (status != cudaSuccess) return status;
  status = cudaSetDevice(device);
  if (status != cudaSuccess) {
    cudaSetDevice(previous);
    return status;
  }
  size_t available = 0, capacity = 0;
  status = cudaMemGetInfo(&available, &capacity);
  auto restored = cudaSetDevice(previous);
  if (status != cudaSuccess) return status;
  if (restored != cudaSuccess) return restored;
  *free_bytes = available;
  *total_bytes = capacity;
  return cudaSuccess;
}

uint64_t tmol_sampling_workspace_bytes(
    int64_t count, int64_t segments, int bits, int emit) {
  try {
    if (bits != 32 && bits != 64) return UINT64_MAX;
    return tmol::kernels::dispatch_real(
        bits == 32 ? tmol::kernels::DType::F32 : tmol::kernels::DType::F64,
        [&](auto r) -> uint64_t {
          return tmol::kernels::SamplingWorkspace<decltype(r)>(
                     count, segments, emit != 0)
              .storage.size_bytes();
        });
  } catch (...) {
    return UINT64_MAX;
  }
}

}  // extern "C"

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tmol_sampling_plan,
    tmol::jax::run_sampling<false>,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
        .RemainingRets()
        .Attr<int64_t>("count"),
    {xla::ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tmol_sampling_emit,
    tmol::jax::run_sampling<true>,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
        .RemainingRets()
        .Attr<int64_t>("count"),
    {xla::ffi::Traits::kCmdBufferCompatible});
#pragma GCC visibility pop
