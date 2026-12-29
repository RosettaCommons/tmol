#pragma once

#include <tmol/utility/portable/qualifiers.hh>

#if !TMOL_PORTABLE_METAL
#include <cstdint>
#endif

// Store float bits in the same int64 slots as sizes and strides.

namespace tmol {
namespace score {
namespace common {

#if TMOL_PORTABLE_METAL

inline float tmol_unpack_float(int64_t bits) {
  // MSL as_type is an unqualified builtin.
  return as_type<float>(uint32_t(bits));
}

#else

inline int64_t tmol_pack_float(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return int64_t(bits);
}

inline float tmol_unpack_float(int64_t bits) {
  uint32_t const narrowed = uint32_t(bits);
  float value;
  __builtin_memcpy(&value, &narrowed, sizeof(value));
  return value;
}

#endif

}  // namespace common
}  // namespace score
}  // namespace tmol
