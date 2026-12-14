// Exercise layout arithmetic and ownership with release-mode checks.
#include <tmol/kernels/dlpack.hh>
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
  throw std::runtime_error("expected an invalid buffer to be rejected");
}

int main() {
  alignas(64) uint8_t data[128]{};
  PackedWorkspace packed(data);
  packed.take<uint8_t>(1);
  check(packed.take<double>(1) == reinterpret_cast<double*>(data + 8));
  check(packed.size_bytes() == 16);
  ByteWorkspace padded(data);
  padded.take<uint8_t>(1);
  check(padded.take<double>(1) == reinterpret_cast<double*>(data + 64));
  check(padded.size_bytes() == 128);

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
