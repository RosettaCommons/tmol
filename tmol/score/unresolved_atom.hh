#pragma once

#include <tmol/utility/tensor/TensorUtil.h>

#include "unresolved_atom_types.hh"

namespace tmol {
template <typename T>
struct enable_tensor_view<UnresolvedAtomID<T>>
    : PackedTensorView<UnresolvedAtomID, T> {};

}  // namespace tmol
