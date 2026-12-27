#pragma once
#include "kinematics_math.hh"
#include "params_types.hh"
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/launch_box_macros.hh>

namespace tmol {
namespace kinematics {
template <class Real>
using KinDofs = Eigen::Matrix<Real, 9, 1>;
template <class Real>
using KinTransform = Eigen::Matrix<Real, 4, 4>;
template <class Real>
using KinCoord = Eigen::Matrix<Real, 3, 1>;

// Keep the rigid inverse at fixed indices. Dynamic Eigen corner expressions
// force the CUDA compiler to materialize temporaries in thread-local memory.
// Preserve the existing 4x4 product and the inverse translation's dot order.
template <class Real>
EIGEN_DEVICE_FUNC inline KinTransform<Real> inverse_frame(
    const KinTransform<Real>& h) {
  KinTransform<Real> inv;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
#pragma unroll
    for (int r = 0; r < 3; ++r) inv(r, c) = h(c, r);
    inv(3, c) = std::fma(
        -h(3, 2), h(c, 2), std::fma(-h(3, 0), h(c, 0), -h(3, 1) * h(c, 1)));
  }
  inv.col(3) << Real(0), Real(0), Real(0), Real(1);
  return inv;
}

// All atom indices address the supplied coordinate/forest arrays, including
// the virtual root at index zero. The caller allocates outputs and transform
// scratch; both are fully assigned. Transform elements retain Eigen's native
// column-major storage. Ops owns only execution and stream selection.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    class Real,
    class Int>
void inverse_kinematics_native(
    ContextManager& mgr,
    TView<KinCoord<Real>, 1, D> coords,
    TView<Int, 1, D> parent,
    TView<Int, 1, D> frame_x,
    TView<Int, 1, D> frame_y,
    TView<Int, 1, D> frame_z,
    TView<Int, 1, D> doftype,
    TView<KinTransform<Real>, 1, D> HTs,
    TView<KinDofs<Real>, 1, D> dofs) {
  int const num_atoms = coords.size(0);
  LAUNCH_BOX_128;
  auto k_coords2hts = ([=] EIGEN_DEVICE_FUNC(int i) {
    if (i == 0) {
      HTs[i] = KinTransform<Real>::Identity();
    } else {
      HTs[i] = common<D, Real, Int>::hts_from_frames(
          coords[i],
          coords[frame_x[i]],
          coords[frame_y[i]],
          coords[frame_z[i]]);
    }
  });

  Ops<D>::template forall<launch_t>(mgr, num_atoms, k_coords2hts);

  auto k_hts2dofs = ([=] EIGEN_DEVICE_FUNC(int i) {
    KinTransform<Real> lclHT;
    if (doftype[i] == ROOT) {
      dofs[i] = KinDofs<Real>::Constant(0);  // for num deriv check
    } else {
      const auto& child_ht = HTs[i];
      const auto& parent_ht = HTs[parent[i]];
      if constexpr (D == Device::CUDA) {
        lclHT = child_ht * inverse_frame(parent_ht);
      } else {
        lclHT = child_ht * common<D, Real, Int>::ht_inv(parent_ht);
      }

      if (doftype[i] == JUMP) {
        dofs[i] = common<D, Real, Int>::invJumpTransform(lclHT);
      } else if (doftype[i] == BOND) {
        dofs[i] = common<D, Real, Int>::invBondTransform(lclHT);
      }
    }
  });

  Ops<D>::template forall<launch_t>(mgr, num_atoms, k_hts2dofs);
}
}  // namespace kinematics
}  // namespace tmol
