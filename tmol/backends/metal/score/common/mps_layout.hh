#pragma once

// Metal launch ABI: fixed-size view slots in visit order, then scalar slots.

namespace tmol {
namespace score {
namespace common {

enum { TMOL_MAX_VIEW_RANK = 5 };

// Per view: TMOL_MAX_VIEW_RANK sizes followed by TMOL_MAX_VIEW_RANK strides.
enum { TMOL_VIEW_META_STRIDE = 2 * TMOL_MAX_VIEW_RANK };

// One int64 per scalar. Use mps_float_scalar.hh for float bit patterns.
enum { TMOL_MAX_SCALARS = 16 };

enum { TMOL_META_BUFFER_INDEX = 0, TMOL_FIRST_VIEW_BUFFER_INDEX = 1 };

}  // namespace common
}  // namespace score
}  // namespace tmol
