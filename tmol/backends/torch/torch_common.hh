// Shared Torch tensor / TView helpers for unified Torch and Metal bridges.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <vector>

#include <tmol/backends/torch/host_parallel.hh>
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

namespace detail {

inline void check_mps_f32(const Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == tmol::native::ScalarType::Float,
      "tmol Metal backend supports float32 only in ",
      name);
}

}  // namespace detail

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

// Match kernels::Views while preserving Torch strides.
template <Device D>
struct TorchViews {
  const std::vector<Tensor>& tensors;
  size_t offset = 0;

  template <typename T, size_t Rank>
  TView<T, Rank, D> v(size_t i, std::initializer_list<int64_t> shape) const {
    TORCH_CHECK(shape.size() == Rank, "Torch tensor rank mismatch");
    auto view = view_tensor<T, Rank, D>(tensors.at(offset + i));
    size_t axis = 0;
    for (auto dim : shape) {
      TORCH_CHECK(
          dim < 0 || view.size(axis) == dim,
          "Torch tensor shape mismatch at input ",
          offset + i);
      ++axis;
    }
    return view;
  }
};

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
  TorchParallelScope scope;
  fn();
}

inline std::vector<Tensor> contig_vec(const std::vector<Tensor>& args_in) {
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  return a;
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

template <Device D, typename Fn>
auto dispatch_float_ret(const Tensor& anchor, Fn&& fn) {
  using Ret = decltype(fn(float{}));
  Ret out{};
  dispatch_float_dev<D>(anchor, [&](auto r) { out = fn(r); });
  return out;
}

template <Device D, typename Fn>
auto with_device_ret(const Tensor& anchor, Fn&& fn) {
  using Ret = decltype(fn());
  Ret out{};
  with_device_guard<D>(anchor, [&] { out = fn(); });
  return out;
}

inline ContextManager& shared_ctx_mgr() {
  static ContextManager mgr;
  return mgr;
}

}  // namespace tmol::torch_bridge
