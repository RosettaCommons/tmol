// Framework-free DLPack 1.0 C ABI, OwnedBuffer/OwnedPack, and zero-copy bridge.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/score/common/diamond_macros.hh>

#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#endif

namespace tmol::kernels {

// Standard DLPack 1.0 C ABI definitions (zero external header dependency).
enum DLDeviceType : int32_t {
  kDLCPU = 1,
  kDLCUDA = 2,
};

struct DLDevice {
  int32_t device_type;
  int32_t device_id;
};

enum DLDataTypeCode : uint8_t {
  kDLInt = 0U,
  kDLUInt = 1U,
  kDLFloat = 2U,
  kDLBool = 6U,
};

struct DLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};

struct DLTensor {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};

struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(DLManagedTensor* self);
};

inline DType dlpack_to_dtype(DLDataType dt) {
  check(dt.lanes == 1, "DLPack vectorized lanes are unsupported");
  if (dt.code == kDLFloat && dt.bits == 32) return DType::F32;
  if (dt.code == kDLFloat && dt.bits == 64) return DType::F64;
  if (dt.code == kDLInt && dt.bits == 32) return DType::I32;
  if (dt.code == kDLInt && dt.bits == 64) return DType::I64;
  if (dt.code == kDLInt && dt.bits == 8) return DType::I8;
  if (dt.code == kDLUInt && dt.bits == 8) return DType::U8;
  if (dt.code == kDLBool && dt.bits == 8) return DType::Bool;
  throw std::invalid_argument("unsupported DLPack scalar dtype");
}

inline DLDataType dtype_to_dlpack(DType dt) {
  switch (dt) {
    case DType::F32:
      return {kDLFloat, 32, 1};
    case DType::F64:
      return {kDLFloat, 64, 1};
    case DType::I32:
      return {kDLInt, 32, 1};
    case DType::I64:
      return {kDLInt, 64, 1};
    case DType::I8:
      return {kDLInt, 8, 1};
    case DType::U8:
      return {kDLUInt, 8, 1};
    case DType::Bool:
      return {kDLBool, 8, 1};
  }
  return {kDLUInt, 8, 1};
}

inline TensorRef dlpack_to_ref(const DLManagedTensor* mt) {
  check(mt != nullptr, "null DLManagedTensor");
  const DLTensor& t = mt->dl_tensor;
  check(t.ndim >= 0 && t.ndim <= 6, "DLPack tensor rank out of range");
  check(t.ndim == 0 || t.shape != nullptr, "DLPack missing shape pointer");
  TensorRef r{};
  r.dtype = dlpack_to_dtype(t.dtype);
  r.ndim = uint8_t(t.ndim);
  if (t.ndim) std::copy_n(t.shape, t.ndim, r.shape);
  size_t numel = r.numel();
  if (t.strides != nullptr && numel > 1) {
    size_t expected = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
      if (t.shape[i] > 1) {
        check(
            t.strides[i] >= 0 && size_t(t.strides[i]) == expected,
            "DLPack input tensor must be C-contiguous");
      }
      expected *= t.shape[i];
    }
  }
  check(
      t.data != nullptr || numel == 0, "DLPack non-empty tensor has null data");
  r.data = t.data ? static_cast<uint8_t*>(t.data) + t.byte_offset : nullptr;
  return r;
}

// The descriptor and its shape share a lifetime and one host allocation.
struct OwnedDlpackCtx {
  DLManagedTensor tensor{};
  int64_t shape[7] = {};
  OwnedDlpackCtx* next = nullptr;
};

#ifdef __CUDACC__
namespace detail {
// DLPack callbacks can outlive static destructors during Python/XLA shutdown.
struct DeferredOwned {
  std::mutex mutex;
  OwnedDlpackCtx* head = nullptr;
  static DeferredOwned& instance() {
    static DeferredOwned* state = new DeferredOwned();
    return *state;
  }
};

inline void defer_owned(OwnedDlpackCtx* ctx) {
  auto& state = DeferredOwned::instance();
  std::lock_guard<std::mutex> lock(state.mutex);
  ctx->next = state.head;
  state.head = ctx;
}

inline void drain_owned(int device, OwnedDlpackCtx* batch = nullptr) {
  if (is_stream_capturing(tu_cuda_stream())) {
    if (batch) defer_owned(batch);
    return;
  }
  // Detach before fencing: concurrent releases need their own later fence.
  {
    auto& state = DeferredOwned::instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto** link = &state.head;
    while (*link) {
      auto* ctx = *link;
      if (ctx->tensor.dl_tensor.device.device_id != device) {
        link = &ctx->next;
        continue;
      }
      *link = ctx->next;
      ctx->next = batch;
      batch = ctx;
    }
  }
  if (!batch) return;
  RelaxedCaptureModeGuard guard;
  // XLA may have pending copies on unrelated nonblocking streams. cudaFree
  // does not fence async allocations and DLPack has no last-use event.
  bool ready = guard.exchanged && cudaDeviceSynchronize() == cudaSuccess;
  while (batch) {
    auto* ctx = batch;
    batch = ctx->next;
    if (!ready
        || cudaFree(ctx->tensor.dl_tensor.data)
               == cudaErrorStreamCaptureUnsupported) {
      defer_owned(ctx);
    } else {
      delete ctx;
    }
  }
  (void)cudaGetLastError();
}
}  // namespace detail
#endif

template <Device D>
inline void owned_dlpack_deleter(DLManagedTensor* self) {
  if (!self) return;
  std::unique_ptr<OwnedDlpackCtx> ctx(
      static_cast<OwnedDlpackCtx*>(self->manager_ctx));
  auto& tensor = self->dl_tensor;
  if (!tensor.data) return;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    if (!ctx) return;
    int previous = -1;
    int device = tensor.device.device_id;
    bool known = cudaGetDevice(&previous) == cudaSuccess;
    if (!known
        || (previous != device && cudaSetDevice(device) != cudaSuccess)) {
      (void)cudaGetLastError();
      detail::defer_owned(ctx.release());
    } else {
      detail::drain_owned(device, ctx.release());
    }
    if (known && previous != device) (void)cudaSetDevice(previous);
    (void)cudaGetLastError();
    return;
  }
#endif
  std::free(tensor.data);
}

template <Device D>
inline void* alloc_owned_bytes(size_t bytes) {
  size_t n = align_bytes<64>(std::max<size_t>(bytes, 64));
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    int device;
    detail::check_cuda(cudaGetDevice(&device));
    detail::drain_owned(device);
    void* ptr = nullptr;
    detail::check_cuda(cudaMallocAsync(&ptr, n, detail::tu_cuda_stream()));
    return ptr;
  }
#endif
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 64, n) != 0 || !ptr) throw std::bad_alloc();
  return ptr;
}

template <Device D>
inline void free_owned_bytes(void* ptr) {
  if (!ptr) return;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    cudaFreeAsync(ptr, detail::tu_cuda_stream());
    return;
  }
#endif
  std::free(ptr);
}

template <Device D>
inline void zero_owned_bytes(void* ptr, size_t bytes) {
  if (!bytes) return;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    detail::check_cuda(
        cudaMemsetAsync(ptr, 0, bytes, detail::tu_cuda_stream()));
    return;
  }
#endif
  std::memset(ptr, 0, bytes);
}

template <Device D>
struct FreeOwnedBytes {
  void operator()(void* ptr) const { free_owned_bytes<D>(ptr); }
};

template <Device D>
using OwnedBytes = std::unique_ptr<void, FreeOwnedBytes<D>>;

// Transfer ownership only after all fallible setup succeeds.
template <Device D>
DLManagedTensor* export_dlpack(
    OwnedBytes<D>& storage, DType dtype, int ndim, const int64_t* shape) {
  check(ndim >= 0 && ndim <= 7, "DLPack output rank out of range");
  auto ctx = std::make_unique<OwnedDlpackCtx>();
  auto& mt = ctx->tensor;
  auto& tensor = mt.dl_tensor;
  tensor.device = {kDLCPU, 0};
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    tensor.device.device_type = kDLCUDA;
    detail::check_cuda(cudaGetDevice(&tensor.device.device_id));
  }
#endif
  if (ndim) std::copy_n(shape, ndim, ctx->shape);
  tensor.shape = ctx->shape;
  tensor.ndim = ndim;
  tensor.dtype = dtype_to_dlpack(dtype);
  tensor.data = storage.release();
  mt.deleter = &owned_dlpack_deleter<D>;
  mt.manager_ctx = ctx.release();
  return &mt;
}

// TView carries its own copy of the dimensions and strides.
template <typename T, size_t Rank, Device D>
struct OwnedPack {
  OwnedBytes<D> storage;
  size_t count = 0;
  TView<T, Rank, D> view{};

  static OwnedPack empty(const int64_t (&dims)[Rank]) {
    size_t bytes = tensor_size(dims, Rank, sizeof(T));
    OwnedPack p;
    p.count = bytes / sizeof(T);
    p.storage.reset(alloc_owned_bytes<D>(bytes));
    p.view = contiguous_view<T, Rank, D>(p.storage.get(), dims);
    return p;
  }

  static OwnedPack zeros(const int64_t (&dims)[Rank]) {
    auto p = empty(dims);
    zero_owned_bytes<D>(p.storage.get(), p.count * sizeof(T));
    return p;
  }

  static OwnedPack full(const int64_t (&dims)[Rank], T val) {
    auto p = empty(dims);
    if (p.count > 0) {
      int const n_d = score::common::checked_dispatch_size(
          int64_t(p.count), "OwnedPack::full");
      T* data = p.view.data();
      ContextManager ctx;
      LAUNCH_BOX_128;
      KernelOps<D>::template forall_independent<launch_t>(
          ctx, n_d, [=] TMOL_DEVICE_FUNC(int i) { data[i] = val; });
    }
    return p;
  }

  DLManagedTensor* release_dlpack(bool i64_as_u8 = false) && {
    int64_t shape[Rank + 2];
    for (size_t i = 0; i < Rank; ++i) shape[i] = view.size(i);
    int ndim = int(Rank);
    if constexpr (ElemSpec<T>::lanes > 1) shape[ndim++] = ElemSpec<T>::lanes;
    DType dtype = ElemSpec<T>::dtype;
    if (dtype == DType::I64 && i64_as_u8) {
      dtype = DType::U8;
      shape[ndim++] = 8;
    }
    return export_dlpack<D>(storage, dtype, ndim, shape);
  }
};

template <Device D>
struct DlpackExecGuard {
#ifdef __CUDACC__
  int prev_dev = -1;
  bool switched = false;
  detail::StreamScope stream_scope;
  DlpackExecGuard(const DLManagedTensor* const* in_ptrs, int32_t n_in)
      : stream_scope(nullptr) {
    if constexpr (D == Device::CUDA) {
      check(n_in >= 0, "DLPack negative input count");
      int target_dev = -1;
      for (int32_t i = 0; i < n_in; ++i) {
        check(in_ptrs && in_ptrs[i] != nullptr, "null DLManagedTensor");
        const auto& dev = in_ptrs[i]->dl_tensor.device;
        check(
            dev.device_type == kDLCUDA,
            "CUDA DLPack op received non-CUDA tensor");
        if (target_dev < 0)
          target_dev = dev.device_id;
        else
          check(
              dev.device_id == target_dev,
              "CUDA DLPack op received tensors on different CUDA devices");
      }
      if (target_dev >= 0) {
        detail::check_cuda(cudaGetDevice(&prev_dev));
        if (prev_dev != target_dev) {
          detail::check_cuda(cudaSetDevice(target_dev));
          switched = true;
        }
      }
    }
  }
  ~DlpackExecGuard() {
    if constexpr (D == Device::CUDA) {
      if (switched && prev_dev >= 0) cudaSetDevice(prev_dev);
    }
  }
#else
  detail::HostParallelScope host_par{detail::eager_host_parallel()};
  DlpackExecGuard(const DLManagedTensor* const* in_ptrs, int32_t n_in) {
    check(n_in >= 0, "DLPack negative input count");
    for (int32_t i = 0; i < n_in; ++i) {
      check(in_ptrs && in_ptrs[i] != nullptr, "null DLManagedTensor");
      check(
          in_ptrs[i]->dl_tensor.device.device_type == kDLCPU,
          "CPU DLPack op received non-CPU tensor");
    }
  }
#endif
};

inline int write_dlpack_error(const char* msg, char* err_buf, size_t err_cap) {
  if (err_buf && err_cap) {
    std::strncpy(err_buf, msg ? msg : "native error", err_cap - 1);
    err_buf[err_cap - 1] = '\0';
  }
  return 1;
}

}  // namespace tmol::kernels
