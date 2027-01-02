#pragma once

// The native plan and the Torch MPS adapter share the shader argument layout.

#include <tmol/backends/metal/score/common/mps_float_scalar.hh>
#include <tmol/backends/metal/score/common/mps_layout.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tmol::score::common {

struct MpsBuffer {
  void* data = nullptr;
  int64_t n_bytes = 0;
};

struct MpsArgs {
  std::vector<MpsBuffer> buffers;
  std::vector<int64_t> meta;
};

namespace detail {

// Record view dimensions in visit order. A vector view can have a different
// rank and stride units from the tensor backing it.
struct MpsViewRecorder {
  MpsArgs* args;
  int next = 0;

  template <typename T, size_t N, tmol::Device D, tmol::PtrTag P>
  void operator()(TView<T, N, D, P> const& view) {
    static_assert(
        N <= size_t(TMOL_MAX_VIEW_RANK),
        "a view's rank exceeds its metadata slot; raise TMOL_MAX_VIEW_RANK");
    int const i = next++;
    int64_t* sizes = args->meta.data() + size_t(i) * TMOL_VIEW_META_STRIDE;
    int64_t* strides = sizes + TMOL_MAX_VIEW_RANK;

    // Span the highest reachable index even for non-contiguous views.
    int64_t extent = 1;
    bool empty = false;
    for (size_t d = 0; d < N; ++d) {
      sizes[d] = view.size(int64_t(d));
      strides[d] = view.stride(int64_t(d));
      empty |= sizes[d] == 0;
      if (sizes[d] > 0) extent += (sizes[d] - 1) * strides[d];
    }

    args->buffers[i] = MpsBuffer{
        const_cast<void*>(static_cast<void const*>(view.data())),
        view.data() == nullptr || empty ? 0 : extent * int64_t(sizeof(T))};
  }
};

struct MpsScalarRecorder {
  MpsArgs* args;
  size_t next;

  template <typename T>
  void operator()(T const& value) {
    args->meta.at(next++) = std::is_floating_point_v<T>
                                ? tmol_pack_float(float(value))
                                : int64_t(value);
  }
};

}  // namespace detail

template <typename Ctx>
MpsArgs mps_collect(Ctx& ctx) {
  constexpr size_t scalar_start = size_t(Ctx::n_views) * TMOL_VIEW_META_STRIDE;
  MpsArgs args;
  args.buffers.resize(Ctx::n_views);
  args.meta.resize(scalar_start + TMOL_MAX_SCALARS);

  detail::MpsViewRecorder recorder{&args};
  ctx.visit_views(recorder);
  ctx.visit_scalars(detail::MpsScalarRecorder{&args, scalar_start});
  return args;
}

// Shader source must have a stable address for the library cache.
void mps_launch(
    char const* shader_source,
    char const* kernel_name,
    MpsArgs const& args,
    int64_t n_items,
    int64_t threadgroup_size);

#ifdef WITH_MPS
#define TMOL_MPS_SOURCE(symbol) (symbol)
#else
#define TMOL_MPS_SOURCE(symbol) static_cast<char const*>(nullptr)
#endif

// Dispatch n groups or round n individual threads up to whole groups.
template <tmol::Device D, typename Ctx>
void mps_launch_if(
    char const* source,
    char const* kernel,
    Ctx& ctx,
    int64_t n,
    bool one_group_per_item,
    int64_t group = TMOL_MPS_THREADGROUP_SIZE) {
  if constexpr (D == tmol::Device::MPS) {
    if (source == nullptr) {
      throw std::runtime_error(
          "tmol: an MPS tensor reached a Metal kernel, but this build has no "
          "Metal backend");
    }
    if (n <= 0) return;
    int64_t const n_items =
        one_group_per_item ? n * group : ((n + group - 1) / group) * group;
    mps_launch(source, kernel, mps_collect(ctx), n_items, group);
  }
}

}  // namespace tmol::score::common
