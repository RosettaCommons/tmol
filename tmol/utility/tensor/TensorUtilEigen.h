#pragma once

// enable_tensor_view for Eigen element types.
//
// Kept apart from TensorUtil.h so that the tensor layer -- and through it the
// device-side math that includes it -- does not pull in Eigen. Only the
// subsystems still built on Eigen (kinematics' 4x4 transforms, the b-spline
// setup code) need this header.

#include <Eigen/Core>

#include <tmol/utility/tensor/TensorUtil.h>

namespace tmol {

// Eigen and portable fixed-size matrices consume the same tensor axes.
template <typename T, int M, int N>
struct enable_tensor_view<Eigen::Matrix<T, M, N>>
    : enable_tensor_view<tmol::portable::Mat<T, M, N>> {};

}  // namespace tmol
