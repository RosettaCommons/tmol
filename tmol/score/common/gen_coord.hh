#pragma once

#include <tmol/score/common/geom.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace common {

#define def auto TMOL_HOST_DEVICE_FUNC

using tmol::portable::col_ref;
using tmol::portable::Mat;
using tmol::portable::Vec;

template <typename Real, bool average_linear = false>
struct build_coordinate {
  typedef Vec<Real, 3> Real3;
  typedef Mat<Real, 3, 3> RealMat;

  struct dV_t {
    RealMat dp;    // parent
    RealMat dgp;   // grand-parent
    RealMat dggp;  // great-grand parent
  };

  static def V(Real3 A, Real3 B, Real3 C, Real dist, Real angle, Real torsion)
      -> Real3 {
    const Real pi = tmol::portable::math::pi<Real>();

    Real3 const u = A - B, v = C - B;
    Real3 const x = u.normalized();
    Real3 z = x.cross(v);
    Real const axial = dist * tmol::portable::math::cos(pi - angle);
    Real radial = dist * tmol::portable::math::sin(pi - angle);
    if constexpr (average_linear) {
      // Averaging over the azimuth of a linear acceptor leaves only the axis.
      Real const weight = plane_weight(u, v).value;
      if (weight == 0) return A + axial * x;
      radial *= weight;
    } else if (z.squaredNorm() == 0) {
      // Without an axis the caller must supply missing-atom coordinates.
      if (u.squaredNorm() == 0) return Real3::Constant(Real(NAN));
      z = x.cross(x[0] == 1 || x[0] == -1 ? Real3{0, 1, 0} : Real3{1, 0, 0});
    }

    RealMat frame{};
    col_ref(frame, 0) = x;
    col_ref(frame, 2) = z.normalized();
    col_ref(frame, 1) = frame.col(2).cross(x);
    return frame
               * Real3{axial, radial * tmol::portable::math::cos(torsion), radial * tmol::portable::math::sin(torsion)}
           + A;
  }

  static def dV(Real3 A, Real3 B, Real3 C, Real dist, Real angle, Real torsion)
      -> dV_t {
    const Real pi = tmol::portable::math::pi<Real>();

    Real3 const u = A - B, v = C - B;
    Real const length = u.norm();
    Real3 const n = u.cross(v);
    Real const area = n.norm();
    if (length == 0 || (!average_linear && area == 0))
      return {RealMat::Identity(), {}, {}};

    Real3 const x = u / length;
    Real3 const z = area == 0 ? Real3{} : n / area;
    Real const a = dist * tmol::portable::math::cos(pi - angle);
    Real const radial = dist * tmol::portable::math::sin(pi - angle);
    Real const b = radial * tmol::portable::math::cos(torsion);
    Real const c = radial * tmol::portable::math::sin(torsion);
    PlaneWeight<Real> w{1, {}, {}, false};
    if constexpr (average_linear) w = plane_weight(u, v);

    // W = A + a*x + w*(b*(z cross x) + c*z). Pull each output component
    // back through both unit vectors. Columns are gradients with respect
    // to the input coordinates, ready to multiply by dE/dW.
    Real3 const transverse = b * z.cross(x) + c * z;
    Real const normal_scale = area == 0 ? Real(0) : w.value / area;
    dV_t dcoord;
    for (int i = 0; i < 3; ++i) {
      Real3 e{};
      e[i] = 1;
      Real3 const dx = a * e + (w.value * b) * e.cross(z);
      Real3 const dz = b * x.cross(e) + c * e;
      Real3 const dn = normal_scale * (dz - z.dot(dz) * z);
      Real3 const du =
          (dx - x.dot(dx) * x) / length + v.cross(dn) + transverse[i] * w.du;
      Real3 const dv = dn.cross(u) + transverse[i] * w.dv;
      col_ref(dcoord.dp, i) = e + du;
      col_ref(dcoord.dgp, i) = -(du + dv);
      col_ref(dcoord.dggp, i) = dv;
    }
    return dcoord;
  }
};

#undef def

}  // namespace common
}  // namespace score
}  // namespace tmol
