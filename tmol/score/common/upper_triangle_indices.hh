#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/utility/portable/math.hh>

namespace tmol {
namespace score {
namespace common {

// Number of entries preceding row i of the strict upper triangle of an n-x-n
// matrix.
TMOL_HOST_DEVICE_FUNC int64_t upper_triangle_row_start(int64_t i, int64_t n) {
  return i * (2 * n - i - 1) / 2;
}

TMOL_HOST_DEVICE_FUNC tuple<int, int> upper_triangle_inds_from_linear_index(
    int64_t k,  // the linear index in [0, n*(n-1)/2)
    int64_t n   // dimension, up to INT32_MAX + 1 (indices still fit in int)
) {
  // Count back from the last pair before converting to float. This avoids
  // integer overflow in the discriminant and works on Metal (no double).
  int64_t const remaining = n * (n - 1) / 2 - 1 - k;
  int64_t i =
      n - 2
      - int64_t(
          tmol::portable::math::sqrt(2.0f * float(remaining) + 0.25f) - 0.5f);

  if (i < 0) i = 0;
  while (i > 0 && upper_triangle_row_start(i, n) > k) --i;
  while (i < n - 2 && upper_triangle_row_start(i + 1, n) <= k) ++i;

  int const j = int(k - upper_triangle_row_start(i, n) + i + 1);
  return make_tuple(int(i), j);
}

}  // namespace common
}  // namespace score
}  // namespace tmol
