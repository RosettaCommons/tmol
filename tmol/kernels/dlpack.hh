// Framework-free DLPack 1.0 C ABI, OwnedBuffer/OwnedPack, and zero-copy bridge.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>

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
  size_t numel = 1;
  for (int i = 0; i < t.ndim; ++i) {
    check(t.shape[i] >= 0, "DLPack negative shape");
    r.shape[i] = t.shape[i];
    size_t dim = size_t(t.shape[i]);
    if (dim > 0 && numel > std::numeric_limits<size_t>::max() / dim)
      throw std::overflow_error("DLPack tensor numel overflow");
    numel *= dim;
  }
  if (t.strides != nullptr && numel > 1) {
    int64_t expected = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
      if (t.shape[i] > 1) {
        check(
            t.strides[i] == expected,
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

struct OwnedDlpackCtx {
  void* ptr = nullptr;
  int32_t device_type = kDLCPU;
  int32_t device_id = 0;
  int64_t shape[7] = {};
};

template <Device D>
inline void owned_dlpack_deleter(DLManagedTensor* self) {
  if (!self) return;
  auto* ctx = static_cast<OwnedDlpackCtx*>(self->manager_ctx);
  if (ctx) {
    if (ctx->ptr) {
#ifdef __CUDACC__
      if constexpr (D == Device::CUDA) {
        if (ctx->device_type == kDLCUDA) {
          int prev_dev = -1;
          bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
          bool switched = false;
          bool can_free = true;
          if (!got_prev || prev_dev != ctx->device_id) {
            if (cudaSetDevice(ctx->device_id) == cudaSuccess)
              switched = true;
            else
              can_free = false;
          }
          // Producers synchronize stream 0 before release_dlpack(), so freeing
          // on stream 0 avoids referencing a caller stream that may no longer
          // exist when Python GC runs the DLPack deleter.
          if (can_free) cudaFreeAsync(ctx->ptr, nullptr);
          if (switched && got_prev && prev_dev >= 0) cudaSetDevice(prev_dev);
        } else {
          std::free(ctx->ptr);
        }
      } else
#endif
      {
        std::free(ctx->ptr);
      }
    }
    delete ctx;
  }
  delete self;
}

template <Device D>
inline void* alloc_owned_bytes(size_t bytes) {
  size_t n = std::max<size_t>(bytes, 64);
  n = (n + 63) & ~size_t(63);
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    void* ptr = nullptr;
    cudaError_t err = cudaMallocAsync(&ptr, n, detail::tu_cuda_stream());
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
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
    cudaError_t err = cudaMemsetAsync(ptr, 0, bytes, detail::tu_cuda_stream());
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return;
  }
#endif
  std::memset(ptr, 0, bytes);
}

// Framework-free RAII tensor container compatible with TPack<T, Rank, D>
// and zero-copy exportable to DLPack!
template <typename T, size_t Rank, Device D>
struct OwnedPack {
  void* storage = nullptr;
  int64_t shape[Rank] = {};
  int64_t strides[Rank] = {};
  size_t count = 0;
  TView<T, Rank, D> view{};

  OwnedPack() = default;
  OwnedPack(const OwnedPack&) = delete;
  OwnedPack& operator=(const OwnedPack&) = delete;

  OwnedPack(OwnedPack&& other) noexcept
      : storage(other.storage), count(other.count), view(other.view) {
    for (size_t i = 0; i < Rank; ++i) {
      shape[i] = other.shape[i];
      strides[i] = other.strides[i];
    }
    other.storage = nullptr;
    other.count = 0;
    other.view = {};
  }

  OwnedPack& operator=(OwnedPack&& other) noexcept {
    if (this != &other) {
      free_owned_bytes<D>(storage);
      storage = other.storage;
      count = other.count;
      view = other.view;
      for (size_t i = 0; i < Rank; ++i) {
        shape[i] = other.shape[i];
        strides[i] = other.strides[i];
      }
      other.storage = nullptr;
      other.count = 0;
      other.view = {};
    }
    return *this;
  }

  ~OwnedPack() { free_owned_bytes<D>(storage); }

  static OwnedPack empty(const int64_t (&dims)[Rank]) {
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    OwnedPack p;
    size_t n = 1;
    for (size_t i = 0; i < Rank; ++i) {
      check(dims[i] >= 0, "OwnedPack negative shape");
      p.shape[i] = dims[i];
      size_t const d = size_t(dims[i]);
      if (d != 0 && n > maximum / d)
        throw std::overflow_error("OwnedPack element count overflow");
      n *= d;
    }
    if (n > maximum / sizeof(T))
      throw std::overflow_error("OwnedPack byte size overflow");
    int64_t s = 1;
    for (int i = int(Rank) - 1; i >= 0; --i) {
      p.strides[i] = s;
      s *= p.shape[i];
    }
    p.count = n;
    p.storage = alloc_owned_bytes<D>(n * sizeof(T));
    p.view = TView<T, Rank, D>(static_cast<T*>(p.storage), p.shape, p.strides);
    return p;
  }

  static OwnedPack zeros(const int64_t (&dims)[Rank]) {
    auto p = empty(dims);
    zero_owned_bytes<D>(p.storage, p.count * sizeof(T));
    return p;
  }

  static OwnedPack full(const int64_t (&dims)[Rank], T val) {
    auto p = empty(dims);
    if (p.count > 0) {
      int const n_d = score::common::checked_dispatch_size(
          int64_t(p.count), "OwnedPack::full");
      T* data = static_cast<T*>(p.storage);
      ContextManager ctx;
      LAUNCH_BOX_128;
      KernelOps<D>::template forall_independent<launch_t>(
          ctx, n_d, [=] TMOL_DEVICE_FUNC(int i) { data[i] = val; });
    }
    return p;
  }

  DLManagedTensor* release_dlpack(bool i64_as_u8 = false) && {
    auto ctx = std::make_unique<OwnedDlpackCtx>();
    auto mt = std::make_unique<DLManagedTensor>();
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      int dev = 0;
      cudaError_t err = cudaGetDevice(&dev);
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
      ctx->device_type = kDLCUDA;
      ctx->device_id = dev;
    } else
#endif
    {
      ctx->device_type = kDLCPU;
      ctx->device_id = 0;
    }
    DType dt = ElemSpec<T>::dtype;
    int ndim = int(Rank);
    int extra_dims = (ElemSpec<T>::lanes > 1 ? 1 : 0)
                     + ((dt == DType::I64 && i64_as_u8) ? 1 : 0);
    check(ndim + extra_dims <= 7, "DLPack output rank exceeds 7");
    for (size_t i = 0; i < Rank; ++i) ctx->shape[i] = shape[i];
    if constexpr (ElemSpec<T>::lanes > 1)
      ctx->shape[ndim++] = ElemSpec<T>::lanes;
    if (dt == DType::I64 && i64_as_u8) {
      dt = DType::U8;
      ctx->shape[ndim++] = 8;
    }
    ctx->ptr = storage;
    storage = nullptr;
    count = 0;
    view = {};
    mt->dl_tensor.data = ctx->ptr;
    mt->dl_tensor.device = {ctx->device_type, ctx->device_id};
    mt->dl_tensor.ndim = ndim;
    mt->dl_tensor.dtype = dtype_to_dlpack(dt);
    mt->dl_tensor.shape = ctx->shape;
    mt->dl_tensor.strides = nullptr;
    mt->dl_tensor.byte_offset = 0;
    mt->manager_ctx = ctx.release();
    mt->deleter = &owned_dlpack_deleter<D>;
    return mt.release();
  }
};

inline int write_dlpack_error(const char* msg, char* err_buf, size_t err_cap) {
  if (err_buf && err_cap) {
    std::strncpy(err_buf, msg ? msg : "native error", err_cap - 1);
    err_buf[err_cap - 1] = '\0';
  }
  return 1;
}

}  // namespace tmol::kernels
