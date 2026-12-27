#pragma once
#include "native_sampling.impl.hh"
#include <tmol/kernels/ops.hh>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/utility/tensor/owned_host_tensor.hh>

namespace tmol {
namespace pack {
namespace rotamer {
namespace dunbrack {

template <typename Real, typename Int = int32_t>
using HostDunbrackSampling = NativeDunbrackChiSampler<
    kernels::KernelOps,
    Device::CPU,
    Real,
    Int,
    OwnedHostTensor,
    ContextManager>;
// Small host allocation plan shared by eager and staged device adapters.
// Device execution receives these exact counts/offsets, never a frontend
// reinterpretation of rotamer-library or libraryless-residue semantics.
template <typename Int = int32_t>
struct DunbrackSamplingHostLayout {
  OwnedHostTensor<Int, 1, Device::CPU> possible_counts;
  OwnedHostTensor<Int, 1, Device::CPU> possible_offsets;
  Int n_possible_rotamers;
  Int max_n_chi;
};

template <typename Int>
DunbrackSamplingHostLayout<Int> prepare_dunbrack_sampling_layout(
    TView<Int, 2, Device::CPU> buildable_types,
    TView<int64_t, 1, Device::CPU> library_counts,
    TView<Int, 1, Device::CPU> chi_counts) {
  sampling_require(
      buildable_types.size(1) == 2
          && buildable_types.size(0) == chi_counts.size(0),
      "Dunbrack sampling layout shape mismatch");
  int64_t const count = chi_counts.size(0);
  sampling_require(
      count <= std::numeric_limits<Int>::max(),
      "Dunbrack sampling layout exceeds index capacity");
  for (int64_t i = 0; i < count; ++i) {
    sampling_require(
        buildable_types[i][1] < library_counts.size(0),
        "Dunbrack sampling table index out of range");
    sampling_require(chi_counts[i] >= 0, "Negative Dunbrack chi count");
  }
  ContextManager context;
  auto counts = OwnedHostTensor<Int, 1, Device::CPU>::empty(count);
  auto offsets = OwnedHostTensor<Int, 1, Device::CPU>::empty(count);
  using Sampler = HostDunbrackSampling<float, Int>;
  Sampler::determine_n_possible_rots(
      context, buildable_types, library_counts, counts.view);
  Int total =
      Sampler::checked_count_offsets(context, counts.view, offsets.view);
  Int max_chi =
      count == 0
          ? 0
          : kernels::KernelOps<Device::CPU>::reduce(
                context, chi_counts.data(), count, portable::maximum_t<Int>());
  return {counts, offsets, total, max_chi};
}
}  // namespace dunbrack
}  // namespace rotamer
}  // namespace pack
}  // namespace tmol
