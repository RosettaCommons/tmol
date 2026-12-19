// Exercise layout arithmetic and ownership with release-mode checks.
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/host_parallel.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/score/common/load_balance.hh>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace tmol::kernels;

template <typename Error, typename Fn>
void expect_error(Fn fn) {
  try {
    fn();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("expected an exception");
}

void check_host_dispatch() {
  // A nested serial scope must restore the outer executor on every exit.
  auto hook = detail::eager_host_parallel();
  hook.num_threads = 3;
  detail::HostParallelScope scope(hook);
  expect_error<std::runtime_error>([] {
    detail::HostParallelScope serial({});
    check(detail::host_parallel_threads() == 1);
    throw std::runtime_error("exit scope");
  });
  check(detail::host_parallel_threads() == 3);

  // All three disjoint ranges finish even when a worker or caller fails.
  for (int fail : {0, 5}) {
    std::atomic<int> visited{0};
    expect_error<std::runtime_error>([&] {
      detail::run_host_parallel(7, 2, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) visited.fetch_or(1 << i);
        if (begin == fail) throw std::runtime_error("range failed");
      });
    });
    check(visited == 127);
  }
  detail::ThreadExecutor run{4};
  run(3, 3, 1, [](auto, auto) { check(false); });
  expect_error<std::invalid_argument>([&] { run(3, 7, 0, [](auto, auto) {}); });
}

int main() {
  check_host_dispatch();
  alignas(64) uint8_t data[128]{};
  PackedWorkspace packed(data);
  packed.take<uint8_t>(1);
  check(packed.take<double>(1) == reinterpret_cast<double*>(data + 8));
  check(packed.size_bytes() == 16);
  ByteWorkspace padded(data);
  padded.take<uint8_t>(1);
  check(padded.take<double>(1) == reinterpret_cast<double*>(data + 64));
  check(padded.size_bytes() == 128);

  // The live count occupies one slot in the int32-indexed neighbor buffer.
  check(pose_neighbor_capacity(0, 1) == 1);
  check(pose_neighbor_capacity(INT32_MAX - 1, 1) == INT32_MAX);
  expect_error<std::overflow_error>(
      [] { pose_neighbor_capacity(INT32_MAX, 1); });

  using tmol::score::common::checked_load_balance_extent;
  check(checked_load_balance_extent(INT32_MAX - 1, 1) == INT32_MAX);
  expect_error<std::overflow_error>(
      [] { checked_load_balance_extent(INT32_MAX - 1, 2); });
  expect_error<std::invalid_argument>(
      [] { checked_load_balance_extent(1, 0); });
  for (int spacing : {896, 1408}) {
    int const end = INT32_MAX / spacing * spacing;
    check(checked_load_balance_extent(end - 1, 1, spacing) == end);
    expect_error<std::overflow_error>(
        [&] { checked_load_balance_extent(end, 1, spacing); });
    check(checked_load_balance_extent(0, INT32_MAX, spacing) == INT32_MAX);
  }

  constexpr size_t max = std::numeric_limits<size_t>::max();
  expect_error<std::overflow_error>([&] { padded.take<double>(max); });
  expect_error<std::overflow_error>([] { align_bytes<64>(max); });
  TensorRef ref{data, {INT64_MAX}, 1, DType::F64};
  expect_error<std::overflow_error>([&] { ref.size_bytes(); });
  ref.shape[0] = -1;
  expect_error<std::invalid_argument>([&] { ref.numel(); });

  using Pack = OwnedPack<int64_t, 1, Device::CPU>;
  auto pack = Pack::zeros({2});
  pack.view[1] = 42;
  auto* managed = std::move(pack).release_dlpack(true);
  check(!pack.storage);
  ref = dlpack_to_ref(managed);
  Views<Device::CPU> inputs{{&ref, 1}};
  check(inputs.v<int64_t, 1>(0, {2})[1] == 42);
  ref.shape[1] = 7;
  expect_error<std::invalid_argument>([&] { inputs.v<int64_t, 1>(0); });
  ref.shape[1] = 8;
  ref.data = data + 1;
  expect_error<std::invalid_argument>([&] { inputs.v<int64_t, 1>(0, {2}); });
  managed->deleter(managed);
}
