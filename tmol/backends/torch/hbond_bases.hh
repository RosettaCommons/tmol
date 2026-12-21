#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/kernels/score_nonbonded.hh>

namespace tmol::torch_bridge::detail {

template <Device D, typename Launch>
Tensor hbond_base_indices(
    int64_t n_atoms, const std::vector<Tensor>& a, Launch launch) {
  std::array<TensorRef, 19> refs;
  for (size_t i = 0; i < refs.size(); ++i) refs[i] = to_ref(a[i]);
  score::hbond::potentials::HBondBasesCtxT<
      score::common::TViewBinder<D>::template View>
      c{};
  // Torch supplies the per-rotamer types for both pose and packing calls.
  kernels::bind_hbond_bases<D>(
      {{refs.data(), refs.size()}}, c, 0, 6, 13, 17, true, 18);
  auto indices = TPack<int32_t, 2, D>::full({n_atoms, 3}, -1);
  c.derived_atom_inds = indices.view;
  launch(c);
  return indices.tensor;
}

}  // namespace tmol::torch_bridge::detail
