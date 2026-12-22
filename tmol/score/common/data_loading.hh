#pragma once

#include <tmol/utility/portable/metal_view.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace common {

// CPU coordinates are already contiguous. GPU lanes stage the same
// coordinate range once in their shared tile.
template <
    template <Device> class Dispatch,
    Device D,
    int nt,
    class Real,
    class Coords>
TMOL_DEVICE_FUNC TMOL_SHARED_PTR(Real) load_tile_coords(
    TMOL_SHARED_PTR(Real) buffer,
    TMOL_THREAD Coords const& coords,
    int offset,
    int count,
    WorkgroupLane<D> lane) {
  auto source = reinterpret_cast<TMOL_DEVICE_PTR(Real)>(&coords[offset]);
#if !TMOL_PORTABLE_METAL
  if constexpr (D == Device::CPU) return source;
#endif
  Dispatch<D>::template copy_contiguous_data<nt, 3>(
      buffer, source, count * 3, lane);
  return buffer;
}

// The vector type is a parameter so a caller can ask for a specific
// spelling; it defaults to the portable vector.
template <typename Real, typename V3 = tmol::portable::Vec<Real, 3>>
TMOL_HOST_DEVICE_FUNC V3
coord_from_shared(TMOL_SHARED_PTR(Real) coord_array, int atom_ind) {
  V3 local_coord;
  for (int i = 0; i < 3; ++i) {
    local_coord[i] = coord_array[3 * atom_ind + i];
  }
  return local_coord;
}

#if TMOL_PORTABLE_METAL
// Same read, for a tile that was never staged into threadgroup memory and is
// read straight out of the source tensor. On CPU and CUDA the two pointer
// types are the same type and this overload would be a redefinition; on Metal
// the address space is part of the type, so both spellings are needed.
template <typename Real, typename V3 = tmol::portable::Vec<Real, 3>>
TMOL_HOST_DEVICE_FUNC V3
coord_from_shared(TMOL_DEVICE_PTR(Real) coord_array, int atom_ind) {
  V3 local_coord;
  for (int i = 0; i < 3; ++i) {
    local_coord[i] = coord_array[3 * atom_ind + i];
  }
  return local_coord;
}
#endif

}  // namespace common
}  // namespace score
}  // namespace tmol
