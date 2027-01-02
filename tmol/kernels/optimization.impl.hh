#pragma once

#include <tmol/kernels/lbfgs_armijo.hh>
#include <tmol/kernels/optimization_adapter.hh>

namespace tmol::kernels {
namespace lbfgs_detail {

// Derive buffer dtypes from the launcher itself. Classification omits the
// previous gradient, which is only read in the later update phase.
template <typename... Args, size_t N>
void invoke(
    const LbfgsCall& call,
    void (*launch)(Args...),
    const int64_t (&values)[N]) {
  constexpr size_t pointers = (size_t(std::is_pointer_v<Args>) + ...);
  static_assert(sizeof...(Args) == pointers + N);
  check(
      call.args.size() + (call.op == 3) == pointers,
      "invalid L-BFGS buffer count");
  size_t slot = 0, scalar = 0;
  auto next = [&](auto tag) {
    using T = decltype(tag);
    if constexpr (std::is_pointer_v<T>) {
      auto i = slot++;
      if (call.op == 3 && i == 4) return T(nullptr);
      auto& ref = call.args[i - (call.op == 3 && i > 4)];
      if (call.op == 1 && i == 9 && !ref.numel()) return T(nullptr);
      using Element = std::remove_cv_t<std::remove_pointer_t<T>>;
      check(
          ref.dtype == ElemSpec<Element>::dtype,
          "L-BFGS buffer dtype mismatch");
      return static_cast<T>(ref.data);
    } else {
      return T(values[scalar++]);
    }
  };
  // Braced initialization consumes the two sequences left to right.
  std::apply(launch, std::tuple<Args...>{next(Args{})...});
}

}  // namespace lbfgs_detail

template <Device D>
void execute_lbfgs(const LbfgsCall& call) {
  auto a = call.args;
  auto op = call.op, i0 = call.first, i1 = call.second;
  constexpr size_t counts[] = {7, 10, 22, 17, 18};
  check(
      op >= 0 && op < 5 && a.size() == counts[op], "invalid lbfgs_op operands");
  check(
      i0 >= 0 && i0 <= INT32_MAX && i1 >= 0 && i1 <= INT32_MAX,
      "invalid L-BFGS index");
  auto real = require_real(a[0]);
  dispatch_real(real, [&](auto r) {
    using Real = decltype(r);
    if (op == 1) {
      require_shape(a[2], DType::F64, {-1, -1, -1});
      auto p = a[2].shape[0], m = a[2].shape[1], n = a[2].shape[2];
      require_shape(a[3], DType::F64, {p, m, n});
      require_shape(a[4], DType::F64, {p, m, m});
      for (int i : {0, 1, 5, 6, 7, 8})
        check(a[i].numel() == size_t(p * n), "L-BFGS vector length mismatch");
      bool keep = a[9].numel() != 0;
      check(!keep || a[9].numel() == size_t(p), "invalid L-BFGS keep mask");
      return lbfgs_detail::invoke(
          call, lbfgs_update_history_native<D, Real>, {p, m, n, i0, i1, keep});
    }
    require_shape(a[0], real, {-1, -1});
    auto p = a[0].shape[0], n = a[0].shape[1];
    if (op == 0) {
      require_shape(a[1], DType::F64, {p, -1, n});
      auto m = a[1].shape[1];
      require_shape(a[2], DType::F64, {p, m, n});
      require_shape(a[3], DType::F64, {p, m, m});
      require_shape(a[4], DType::F64, {p, n});
      require_shape(a[6], real, {p, n});
      check(a[5].numel() >= 4 * size_t(p) * i0, "L-BFGS workspace too small");
      return lbfgs_detail::invoke(
          call, lbfgs_direction_native<D, Real>, {p, m, n, i0, i1});
    }
    check(
        a[a.size() - 2].numel() >= 7 && a[a.size() - 1].numel() >= 10,
        "invalid L-BFGS control buffers");
    if (op == 2) {
      check(a[6].ndim >= 1, "invalid L-BFGS history");
      return lbfgs_detail::invoke(
          call,
          lbfgs_step_prep_cuda_native<D, Real>,
          {p, a[6].shape[0], n, i0, i1});
    }
    lbfgs_detail::invoke(
        call, launch_lbfgs_armijo_phase<D, Real>, {op == 4, p, n});
  });
}
}  // namespace tmol::kernels
