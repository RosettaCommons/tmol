#pragma once

#include <tmol/utility/tensor/TensorUtil.h>
#include "params_types.hh"

namespace tmol {

template <typename T>
struct enable_tensor_view<score::elec::potentials::ElecGlobalParams<T>>
    : PackedTensorView<score::elec::potentials::ElecGlobalParams, T> {};

}  // namespace tmol
