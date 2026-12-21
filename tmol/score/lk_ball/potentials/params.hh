#pragma once

#include <tmol/utility/tensor/TensorUtil.h>
#include "params_types.hh"

namespace tmol {

template <typename T>
struct enable_tensor_view<score::lk_ball::potentials::LKBallTypeParams<T>>
    : PackedTensorView<score::lk_ball::potentials::LKBallTypeParams, T> {};

template <typename T>
struct enable_tensor_view<score::lk_ball::potentials::LKBallGlobalParams<T>>
    : PackedTensorView<score::lk_ball::potentials::LKBallGlobalParams, T> {};

template <typename T>
struct enable_tensor_view<
    score::lk_ball::potentials::LKBallWaterGenGlobalParams<T>>
    : PackedTensorView<
          score::lk_ball::potentials::LKBallWaterGenGlobalParams,
          T> {};

}  // namespace tmol
