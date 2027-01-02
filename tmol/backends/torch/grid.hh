#pragma once

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/kernels/grid.hh>

namespace tmol::torch_bridge {
template <Device D>
void run_grid(
    const Tensor& anchor,
    const kernels::StageCtx& stage,
    double spacing,
    double penalty);

inline kernels::GridStorage grid_storage(const Tensor& grid) {
  using S = native::ScalarType;
  using G = kernels::GridStorage;
  switch (grid.scalar_type()) {
    case S::Float:
    case S::Double:
      return G::Real;
    case S::Half:
      return G::Half;
    case S::BFloat16:
      return G::BF16;
    case S::Float8_e4m3fn:
      return G::E4M3;
    default:
      TORCH_CHECK(false, "unsupported grid coefficient dtype");
  }
}

inline TensorRef grid_ref(const Tensor& grid) {
  using G = kernels::GridStorage;
  auto storage = grid_storage(grid);
  if (storage == G::Real) return to_ref(grid);
  TORCH_CHECK(
      grid.dim() == 4 && grid.is_contiguous(), "expected contiguous 4D grid");
  TensorRef r{grid.data_ptr(), {}, 4, DType::U8};
  std::copy_n(grid.sizes().data(), 4, r.shape);
  if (storage != G::E4M3) r.shape[r.ndim++] = 2;
  return r;
}
}  // namespace tmol::torch_bridge
