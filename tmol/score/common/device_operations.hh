#pragma once

// Each backend specializes the dispatcher. Shared kernels only need its
// declaration, including Metal kernels that cannot include host tensor types.
#include <tmol/utility/portable/device.hh>

namespace tmol {
namespace score {
namespace common {

template <tmol::Device D>
struct DeviceOperations;

}  // namespace common
}  // namespace score
}  // namespace tmol
