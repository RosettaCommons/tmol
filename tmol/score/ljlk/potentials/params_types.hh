#pragma once

// Plain parameter structs, free of the torch tensor layer.
//
// Split out of params.hh so that device-side scalar math can include the
// struct definitions without dragging in TensorUtil.h (and through it Eigen
// and torch), which exist only for the enable_tensor_view specializations.
// A Metal kernel receives these as bound buffers and needs the layout, not
// the tensor machinery. See tmol/tests/utility/portable/.

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

template <typename Real>
struct LJLKTypeParams {
  Real lj_radius;
  Real lj_sqrt_wdepth;
  Real lk_dgfree;
  Real lk_lambda;
  Real lk_volume;
  Real is_donor;
  Real is_hydroxyl;
  Real is_polarh;
  Real is_acceptor;
  Real is_carbon_lk;
  Real is_hydrogen;
  Real lk_coeff;
  Real lk_inv_lambda2;
};
template <typename Real>
Real tensor_lane(LJLKTypeParams<Real>);

template <typename Real>
struct LJGlobalParams {
  Real max_dis;
  Real lj_dlin_sigma_factor;
  Real lj_hbond_dis;
  Real lj_hbond_OH_donor_dis;
  Real lj_hbond_hdis;
};
template <typename Real>
Real tensor_lane(LJGlobalParams<Real>);

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
