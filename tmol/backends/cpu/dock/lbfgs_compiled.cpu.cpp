#include <cstdint>
#include <vector>

#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#include <tmol/dock/lbfgs_compiled.impl.hh>

namespace tmol {
namespace dock {

template struct LBFGSDispatch<
    score::common::DeviceOperations,
    tmol::Device::CPU,
    float>;
template struct LBFGSDispatch<
    score::common::DeviceOperations,
    tmol::Device::CPU,
    double>;

template <>
TPack<bool, 1, tmol::Device::CPU>
DiversityDispatch<tmol::Device::CPU>::greedy_diverse_mask(
    ContextManager&, TView<bool, 2, tmol::Device::CPU> too_close) {
  int64_t const n = too_close.size(0);
  auto kept = TPack<bool, 1, tmol::Device::CPU>::zeros({n});
  if (n == 0) {
    return kept;
  }
  std::vector<uint8_t> rejected(static_cast<size_t>(n), 0);
  bool const* tc = too_close.data();
  bool* out = kept.view.data();
  for (int64_t i = 0; i < n; ++i) {
    if (rejected[i]) {
      continue;
    }
    out[i] = true;
    bool const* row = tc + i * n;
    for (int64_t j = i + 1; j < n; ++j) {
      if (!rejected[j] && row[j]) {
        rejected[j] = 1;
      }
    }
  }
  return kept;
}

}  // namespace dock
}  // namespace tmol
