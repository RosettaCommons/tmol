#pragma once

// Mirror the host visit order to recover typed views from untyped buffers.

#include <tmol/backends/metal/score/common/mps_float_scalar.hh>
#include <tmol/backends/metal/score/common/mps_layout.hh>
#include <tmol/utility/portable/metal_view.hh>

#if !TMOL_PORTABLE_METAL
#error "mps_ctx_builder.hh is for Metal translation units only"
#endif

namespace tmol {
namespace score {
namespace common {

struct MpsCtxBuilder {
  device void* const* ptrs;
  device const int64_t* meta;
  thread int* next;

  template <typename T, int N>
  void operator()(thread tmol::portable::MetalView<T, N>& view) const {
    int const i = (*next)++;
    view.data_ = reinterpret_cast<device T*>(ptrs[i]);
    view.sizes_ = meta + i * TMOL_VIEW_META_STRIDE;
    view.strides_ = view.sizes_ + TMOL_MAX_VIEW_RANK;
  }
};

struct MpsScalarReader {
  device const int64_t* slots;
  thread int* next;

  void operator()(thread int& value) const { value = int(slots[(*next)++]); }
  void operator()(thread int64_t& value) const { value = slots[(*next)++]; }
  void operator()(thread bool& value) const { value = slots[(*next)++] != 0; }
  void operator()(thread float& value) const {
    value = tmol_unpack_float(slots[(*next)++]);
  }
};

template <typename Ctx>
Ctx mps_build_ctx(device void* const* ptrs, device const int64_t* meta) {
  Ctx ctx;
  int next = 0;
  ctx.visit_views(MpsCtxBuilder{ptrs, meta, &next});
  int next_scalar = 0;
  ctx.visit_scalars(
      MpsScalarReader{
          meta + Ctx::n_views * TMOL_VIEW_META_STRIDE, &next_scalar});
  return ctx;
}

}  // namespace common
}  // namespace score
}  // namespace tmol
