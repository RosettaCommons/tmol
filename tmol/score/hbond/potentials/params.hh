#pragma once

#include <tmol/utility/tensor/TensorUtil.h>
#include "params_types.hh"

namespace tmol {

template <typename T>
struct enable_tensor_view<tmol::portable::DoubleFloat<T>>
    : PackedTensorView<tmol::portable::DoubleFloat, T> {};

template <typename T>
struct enable_tensor_view<score::hbond::potentials::HBondPolynomials<T>>
    : PackedTensorView<score::hbond::potentials::HBondPolynomials, T> {};

template <typename T>
struct enable_tensor_view<score::hbond::potentials::HBondGlobalParams<T>>
    : PackedTensorView<score::hbond::potentials::HBondGlobalParams, T> {};

template <typename T>
struct enable_tensor_view<score::hbond::potentials::HBondPairParams<T>>
    : PackedTensorView<score::hbond::potentials::HBondPairParams, T> {};

}  // namespace tmol
