// Shared lightweight helpers for exact-math Torch kernel dispatch headers.
#pragma once

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>

namespace tmol::torch_bridge {

template <typename T, size_t N, Device D>
using TorchPack = TPack<T, N, D>;

template <typename T, size_t N, Device D>
TPack<T, N, D> make_buf(native::IntList dims, bool zero) {
  return zero ? TPack<T, N, D>::zeros(dims) : TPack<T, N, D>::empty(dims);
}

template <typename Real>
inline Tensor cast_to_real(const Tensor& t) {
  auto target = enable_tensor_view<Real>::scalar_type();
  return t.scalar_type() == target ? t : t.to(target);
}

template <typename... Packs>
std::vector<Tensor> unpack_packs(std::tuple<Packs...>&& tup) {
  return std::apply(
      [](auto&&... p) { return std::vector<Tensor>{std::move(p.tensor)...}; },
      std::move(tup));
}

template <size_t N>
TensorSpan stage_refs(
    const std::vector<Tensor>& tensors,
    std::array<TensorRef, N>& refs,
    const Tensor& first = {}) {
  size_t i = 0;
  if (first.defined()) refs[i++] = to_ref(first);
  TORCH_CHECK(i + tensors.size() <= N, "too many stage tensors");
  const auto& anchor = first.defined() ? first : tensors.at(0);
  for (const auto& t : tensors) {
    TORCH_CHECK(
        t.device() == anchor.device(), "stage operands must share a device");
    refs[i++] = to_ref(t);
  }
  return {refs.data(), i};
}

}  // namespace tmol::torch_bridge
