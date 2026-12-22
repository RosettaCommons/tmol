#pragma once

#include <tmol/utility/tensor/native_pybind.hh>
#include <tmol/utility/tensor/TensorUtilEigen.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <tmol/utility/portable/pybind.h>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorCollection.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/TensorUtil.h>
#include <tmol/utility/nvtx.hh>

namespace pybind11 {
namespace detail {

template <tmol::Device D>
struct device_name {};

template <>
struct device_name<tmol::Device::CPU> {
  static constexpr auto name = _("\'cpu\'");
};

template <>
struct device_name<tmol::Device::CUDA> {
  static constexpr auto name = _("\'cuda\'");
};

template <typename T, int M, int N>
struct npy_format_descriptor_name<Eigen::Matrix<T, M, N>>
    : npy_format_descriptor_name<tmol::portable::Mat<T, M, N>> {};

template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct handle_type_name<tmol::TView<T, N, D, P>> {
  static constexpr auto name =
      _("torch.Tensor[") + npy_format_descriptor_name<T>::name + _(", ")
      + _<N>() + _(", ") + device_name<D>::name + _("]");
};

template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct handle_type_name<tmol::TPack<T, N, D, P>>
    : handle_type_name<tmol::TView<T, N, D, P>> {};

template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct handle_type_name<tmol::TCollection<T, N, D, P>> {
  static constexpr auto name =
      _("torch.TensorCollection[") + npy_format_descriptor_name<T>::name
      + _(", ") + _<N>() + _(", ") + device_name<D>::name + _("]");
};

template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct type_caster<tmol::TPack<T, N, D, P>> {
 public:
  typedef tmol::TPack<T, N, D, P> PackType;
  PYBIND11_TYPE_CASTER(PackType, handle_type_name<PackType>::name);

  bool load(handle src, bool convert) {
    nvtx_range_function();

    type_caster<tmol::native::Tensor> conv;

    if (!conv.load(src, convert)) {
#ifdef DEBUG
      print("Error casting to tensor: ", src);
#endif
      return false;
    }

    try {
      value = tmol::TPack<T, N, D, P>(conv);
      return true;
    } catch (tmol::native::Error const& err) {
#ifdef DEBUG
      print("Error casting to", type_id<PackType>(), src, err.what());
#endif
      return false;
    }
  }

  static handle cast(PackType src, return_value_policy policy, handle parent) {
    nvtx_range_function();

    return type_caster<tmol::native::Tensor>::cast(src.tensor, policy, parent);
  }
};

// A view borrows the tensor held by the pack for the duration of the call.
template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct type_caster<tmol::TView<T, N, D, P>> {
  using View = tmol::TView<T, N, D, P>;
  using Pack = tmol::TPack<T, N, D, P>;
  PYBIND11_TYPE_CASTER(View, handle_type_name<View>::name);
  type_caster<Pack> pack;

  bool load(handle src, bool convert) {
    if (!pack.load(src, convert)) return false;
    value = static_cast<Pack&>(pack).view;
    return true;
  }
};

template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
struct type_caster<tmol::TCollection<T, N, D, P>> {
 public:
  typedef tmol::TCollection<T, N, D, P> ViewCollType;
  PYBIND11_TYPE_CASTER(ViewCollType, handle_type_name<ViewCollType>::name);

  bool load(handle src, bool convert) {
    type_caster<std::vector<tmol::native::Tensor>> conv;

    if (conv.load(src, convert)) {
      value = tmol::TCollection<T, N, D, P>(conv);
      return true;
    }
    return false;
  }
};

}  // namespace detail
}  // namespace pybind11
