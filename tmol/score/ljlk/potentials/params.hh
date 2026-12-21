#pragma once

#include <tmol/utility/tensor/TensorUtil.h>
#include "params_types.hh"

namespace tmol {

template <typename T>
struct enable_tensor_view<score::ljlk::potentials::LJLKTypeParams<T>>
    : PackedTensorView<score::ljlk::potentials::LJLKTypeParams, T> {};

template <typename T>
struct enable_tensor_view<score::ljlk::potentials::LJGlobalParams<T>>
    : PackedTensorView<score::ljlk::potentials::LJGlobalParams, T> {};

}  // namespace tmol
