#pragma once

#include <tmol/kernels/host_parallel.hh>
#include <tmol/utility/tensor/native.hh>

namespace tmol::torch_bridge {

struct TorchParallelScope : kernels::detail::HostParallelScope {
  TorchParallelScope()
      : HostParallelScope({run, nullptr, native::get_num_threads()}) {}

 private:
  static void run(
      void*,
      int count,
      int,
      kernels::detail::ParallelRangeBody body,
      void* ctx) {
    native::parallel_for(
        0, count, 1, [=](int64_t b, int64_t e) { body(ctx, int(b), int(e)); });
  }
};

}  // namespace tmol::torch_bridge
