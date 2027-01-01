#pragma once

// Generic dispatch instantiates device lambdas even though MPS launches named
// shaders. Borrow serial CPU primitives only to satisfy those host templates.

#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>

namespace tmol::score::common {

template <>
struct DeviceOperations<tmol::Device::MPS>
    : DeviceOperations<tmol::Device::CPU> {};

}  // namespace tmol::score::common
