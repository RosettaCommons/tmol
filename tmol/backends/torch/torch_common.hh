// Shared Torch tensor / TView helpers for unified Torch and Metal bridges.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <vector>

#include <tmol/kernels/registry.hh>
#include <tmol/utility/tensor/TensorCast.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/utility/tensor/native.hh>
#ifdef __CUDACC__
#include <tmol/utility/tensor/native_cuda.hh>
#endif

namespace tmol::torch_bridge {

using tmol::Device;
using tmol::TPack;
using tmol::TView;
using tmol::kernels::DType;
using tmol::kernels::KernelOps;
using tmol::kernels::TensorRef;
using tmol::kernels::TensorSpan;
using tmol::native::Tensor;
using tmol::portable::Vec;

inline DType torch_to_dtype(tmol::native::ScalarType st) {
  using S = tmol::native::ScalarType;
  if (st == S::Float) return DType::F32;
  if (st == S::Double) return DType::F64;
  if (st == S::Int) return DType::I32;
  if (st == S::Long) return DType::I64;
  if (st == S::Char) return DType::I8;
  if (st == S::Byte) return DType::U8;
  if (st == S::Bool) return DType::Bool;
  TORCH_CHECK(false, "unsupported tensor dtype in torch_bridge");
}

template <typename Real>
inline tmol::native::ScalarType scalar_type_of() {
  if constexpr (std::is_same_v<Real, float>)
    return tmol::native::ScalarType::Float;
  if constexpr (std::is_same_v<Real, double>)
    return tmol::native::ScalarType::Double;
  if constexpr (std::is_same_v<Real, int32_t>)
    return tmol::native::ScalarType::Int;
  if constexpr (std::is_same_v<Real, int64_t>)
    return tmol::native::ScalarType::Long;
  if constexpr (std::is_same_v<Real, int8_t>)
    return tmol::native::ScalarType::Char;
  if constexpr (std::is_same_v<Real, uint8_t>)
    return tmol::native::ScalarType::Byte;
  if constexpr (std::is_same_v<Real, bool>)
    return tmol::native::ScalarType::Bool;
}

inline Tensor ensure_contig(const Tensor& t) {
  return (!t.defined() || t.is_contiguous()) ? t : t.contiguous();
}

inline TensorRef to_ref(const Tensor& t) {
  TORCH_CHECK(
      t.defined() && t.is_contiguous(),
      "torch_bridge requires contiguous defined tensors");
  TensorRef r{};
  r.data = t.data_ptr();
  r.ndim = uint8_t(t.dim());
  TORCH_CHECK(r.ndim <= 6, "torch_bridge supports up to 6D tensors");
  for (uint8_t i = 0; i < r.ndim; ++i) r.shape[i] = t.size(i);
  r.dtype = torch_to_dtype(t.scalar_type());
  return r;
}

template <typename T, typename = void>
struct HasElemSpec : std::false_type {};
template <typename T>
struct HasElemSpec<T, std::void_t<decltype(kernels::ElemSpec<T>::dtype)>>
    : std::true_type {};

template <typename T, size_t R, Device D>
TView<T, R, D> tv(const Tensor& t) {
  TensorRef r = to_ref(t);
  int64_t wild[R > 0 ? R : 1];
  for (size_t i = 0; i < R; ++i) wild[i] = -1;
  if constexpr (HasElemSpec<T>::value) {
    using S = kernels::ElemSpec<T>;
    kernels::check_ref(r, S::dtype, wild, R, S::lanes, S::align);
  } else {
    using Scalar = typename T::Scalar;
    constexpr int lanes = int(sizeof(T) / sizeof(Scalar));
    kernels::check_ref(
        r, kernels::ElemSpec<Scalar>::dtype, wild, R, lanes, alignof(T));
  }
  return kernels::ref_view<T, R, D>(r);
}

template <typename T, size_t R, Device D>
struct DevBuf {
  Tensor tensor;
  TView<T, R, D> view;
};

template <typename T, size_t R, Device D>
DevBuf<T, R, D> make_buf(
    const tmol::native::TensorOptions& base_opts,
    std::initializer_list<int64_t> dims,
    bool zero) {
  using S = kernels::ElemSpec<T>;
  std::vector<int64_t> shape(dims.begin(), dims.end());
  if constexpr (S::lanes > 1) shape.push_back(S::lanes);
  auto st = [&]() {
    switch (S::dtype) {
      case DType::F32:
        return tmol::native::ScalarType::Float;
      case DType::F64:
        return tmol::native::ScalarType::Double;
      case DType::I32:
        return tmol::native::ScalarType::Int;
      case DType::I64:
        return tmol::native::ScalarType::Long;
      case DType::I8:
        return tmol::native::ScalarType::Char;
      case DType::U8:
        return tmol::native::ScalarType::Byte;
      case DType::Bool:
        return tmol::native::ScalarType::Bool;
    }
    return tmol::native::ScalarType::Float;
  }();
  auto opts = base_opts.dtype(st);
  Tensor t = zero ? tmol::native::zeros(shape, opts)
                  : tmol::native::empty(shape, opts);
  return {t, tv<T, R, D>(t)};
}

template <Device D, typename Fn>
void with_device_guard(const Tensor& anchor, Fn&& fn) {
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    tmol::native::CUDAGuard guard(anchor.device());
    kernels::detail::StreamScope scope(tmol::native::current_cuda_stream());
    fn();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#else
  (void)anchor;
#endif
  fn();
}

template <Device D, typename Fn>
void dispatch_float_dev(const Tensor& anchor, Fn&& fn) {
  with_device_guard<D>(anchor, [&] {
    auto st = anchor.scalar_type();
    if (st == tmol::native::ScalarType::Float) {
      fn(float{});
    } else if (st == tmol::native::ScalarType::Double) {
      fn(double{});
    } else {
      TORCH_CHECK(false, "torch_bridge op requires float32 or float64 tensor");
    }
  });
}

inline ContextManager& shared_ctx_mgr() {
  static ContextManager mgr;
  return mgr;
}

}  // namespace tmol::torch_bridge
