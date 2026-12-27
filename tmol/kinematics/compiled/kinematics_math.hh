#pragma once
// Framework-neutral Eigen kinematic transforms and coordinate derivatives.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <tmol/utility/portable/device.hh>
#include <cmath>
#include <type_traits>
namespace tmol {
namespace kinematics {
#define Dofs Eigen::Matrix<Real, 9, 1>
#define HomogeneousTransform Eigen::Matrix<Real, 4, 4>
#define QuatTranslation Eigen::Matrix<Real, 7, 1>
#define Coord Eigen::Matrix<Real, 3, 1>

template <typename Real, int N>
using Vec = Eigen::Matrix<Real, N, 1>;

enum DOFtype { ROOT = 0, JUMP, BOND };

enum JumpDOFidx {
  DOF_RBx = 0,
  DOF_RBy,
  DOF_RBz,
  DOF_rotdelalpha,
  DOF_rotdelbeta,
  DOF_rotdelgamma,
  DOF_rotalpha,
  DOF_rotbeta,
  DOF_rotgamma
};
enum BondDOFidx { DOF_phip = 0, DOF_theta, DOF_D, DOF_phic };

template <typename Real>
EIGEN_DEVICE_FUNC inline void sincos_real(Real x, Real& s, Real& c) {
#ifdef __CUDA_ARCH__
  if constexpr (std::is_same_v<Real, float>) {
    sincosf(x, &s, &c);
  } else {
    sincos(x, &s, &c);
  }
#else
  s = std::sin(x);
  c = std::cos(x);
#endif
}

// Compact 4x3 affine transform matching columns 0..2 of Eigen's column-major
// 4x4 HomogeneousTransform (row-vector convention: rows 0..2 are the 3x3
// rotation, row 3 is translation, implicit column 3 is [0, 0, 0, 1]^T).
// Element (r, c) is stored at m[c * 4 + r].
template <typename Real>
struct Affine43 {
  Real m[12];

  EIGEN_DEVICE_FUNC static inline Affine43 identity() {
    Affine43 a;
    a.m[0] = Real(1);
    a.m[1] = Real(0);
    a.m[2] = Real(0);
    a.m[3] = Real(0);
    a.m[4] = Real(0);
    a.m[5] = Real(1);
    a.m[6] = Real(0);
    a.m[7] = Real(0);
    a.m[8] = Real(0);
    a.m[9] = Real(0);
    a.m[10] = Real(1);
    a.m[11] = Real(0);
    return a;
  }

  EIGEN_DEVICE_FUNC inline Vec<Real, 3> row(int r) const {
    return Vec<Real, 3>(m[r], m[4 + r], m[8 + r]);
  }

  EIGEN_DEVICE_FUNC inline Vec<Real, 3> translation() const {
    return Vec<Real, 3>(m[3], m[7], m[11]);
  }

  EIGEN_DEVICE_FUNC static inline Affine43 load(const Real* ptr) {
    Affine43 a;
#ifdef __CUDA_ARCH__
    if constexpr (std::is_same_v<Real, float>) {
      const float4* v = reinterpret_cast<const float4*>(ptr);
      float4 c0 = v[0];
      float4 c1 = v[1];
      float4 c2 = v[2];
      a.m[0] = c0.x;
      a.m[1] = c0.y;
      a.m[2] = c0.z;
      a.m[3] = c0.w;
      a.m[4] = c1.x;
      a.m[5] = c1.y;
      a.m[6] = c1.z;
      a.m[7] = c1.w;
      a.m[8] = c2.x;
      a.m[9] = c2.y;
      a.m[10] = c2.z;
      a.m[11] = c2.w;
      return a;
    } else if constexpr (std::is_same_v<Real, double>) {
      const double2* v = reinterpret_cast<const double2*>(ptr);
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        double2 d = v[i];
        a.m[2 * i] = d.x;
        a.m[2 * i + 1] = d.y;
      }
      return a;
    }
#endif
#pragma unroll
    for (int i = 0; i < 12; ++i) a.m[i] = ptr[i];
    return a;
  }

  EIGEN_DEVICE_FUNC inline void store_full(Real* ptr) const {
#ifdef __CUDA_ARCH__
    if constexpr (std::is_same_v<Real, float>) {
      float4* v = reinterpret_cast<float4*>(ptr);
      v[0] = make_float4(m[0], m[1], m[2], m[3]);
      v[1] = make_float4(m[4], m[5], m[6], m[7]);
      v[2] = make_float4(m[8], m[9], m[10], m[11]);
      v[3] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
      return;
    } else if constexpr (std::is_same_v<Real, double>) {
      double2* v = reinterpret_cast<double2*>(ptr);
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        v[i] = make_double2(m[2 * i], m[2 * i + 1]);
      }
      v[6] = make_double2(0.0, 0.0);
      v[7] = make_double2(0.0, 1.0);
      return;
    }
#endif
#pragma unroll
    for (int i = 0; i < 12; ++i) ptr[i] = m[i];
    ptr[12] = Real(0);
    ptr[13] = Real(0);
    ptr[14] = Real(0);
    ptr[15] = Real(1);
  }

  EIGEN_DEVICE_FUNC inline Eigen::Matrix<Real, 4, 4> to_homogeneous() const {
    Eigen::Matrix<Real, 4, 4> ht;
    store_full(ht.data());
    return ht;
  }

  // Exact affine product a * b (36 FMAs instead of 64 for 4x4).
  EIGEN_DEVICE_FUNC static inline Affine43 compose(
      const Affine43& a, const Affine43& b) {
    Affine43 out;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      Real b0 = b.m[c * 4 + 0];
      Real b1 = b.m[c * 4 + 1];
      Real b2 = b.m[c * 4 + 2];
      Real b3 = b.m[c * 4 + 3];
      out.m[c * 4 + 0] = a.m[0] * b0 + a.m[4] * b1 + a.m[8] * b2;
      out.m[c * 4 + 1] = a.m[1] * b0 + a.m[5] * b1 + a.m[9] * b2;
      out.m[c * 4 + 2] = a.m[2] * b0 + a.m[6] * b1 + a.m[10] * b2;
      out.m[c * 4 + 3] = a.m[3] * b0 + a.m[7] * b1 + a.m[11] * b2 + b3;
    }
    return out;
  }

  EIGEN_DEVICE_FUNC static inline Affine43 bond_transform(const Real* dof) {
    Real spp, cpp, spc, cpc, sth, cth;
    sincos_real(dof[DOF_phip], spp, cpp);
    sincos_real(dof[DOF_phic], spc, cpc);
    sincos_real(dof[DOF_theta], sth, cth);
    Real d = dof[DOF_D];

    Affine43 ht;
    Real r00 = cth;
    Real r01 = cpp * sth;
    Real r02 = spp * sth;
    ht.m[0] = r00;
    ht.m[1] = -cpc * sth;
    ht.m[2] = spc * sth;
    ht.m[3] = d * r00;
    ht.m[4] = r01;
    ht.m[5] = cpc * cpp * cth - spc * spp;
    ht.m[6] = -cpp * cth * spc - cpc * spp;
    ht.m[7] = d * r01;
    ht.m[8] = r02;
    ht.m[9] = cpp * spc + cpc * cth * spp;
    ht.m[10] = cpc * cpp - cth * spc * spp;
    ht.m[11] = d * r02;
    return ht;
  }

  EIGEN_DEVICE_FUNC static inline Affine43 jump_transform(const Real* dof) {
    Real si, ci, sj, cj, sk, ck;
    sincos_real(dof[DOF_rotalpha], si, ci);
    sincos_real(dof[DOF_rotbeta], sj, cj);
    sincos_real(dof[DOF_rotgamma], sk, ck);
    Real cc = ci * ck;
    Real cs = ci * sk;
    Real sc = si * ck;
    Real ss = si * sk;

    Real g00 = cj * ck;
    Real g10 = sj * sc - cs;
    Real g20 = sj * cc + ss;
    Real g01 = cj * sk;
    Real g11 = sj * ss + cc;
    Real g21 = sj * cs - sc;
    Real g02 = -sj;
    Real g12 = cj * si;
    Real g22 = cj * ci;

    Affine43 ht;
    Real da = dof[DOF_rotdelalpha];
    Real db = dof[DOF_rotdelbeta];
    Real dg = dof[DOF_rotdelgamma];
    if (da == Real(0) && db == Real(0) && dg == Real(0)) {
      ht.m[0] = g00;
      ht.m[1] = g10;
      ht.m[2] = g20;
      ht.m[4] = g01;
      ht.m[5] = g11;
      ht.m[6] = g21;
      ht.m[8] = g02;
      ht.m[9] = g12;
      ht.m[10] = g22;
    } else {
      sincos_real(da, si, ci);
      sincos_real(db, sj, cj);
      sincos_real(dg, sk, ck);
      cc = ci * ck;
      cs = ci * sk;
      sc = si * ck;
      ss = si * sk;

      Real d00 = cj * ck;
      Real d10 = sj * sc - cs;
      Real d20 = sj * cc + ss;
      Real d01 = cj * sk;
      Real d11 = sj * ss + cc;
      Real d21 = sj * cs - sc;
      Real d02 = -sj;
      Real d12 = cj * si;
      Real d22 = cj * ci;

      ht.m[0] = g00 * d00 + g01 * d10 + g02 * d20;
      ht.m[1] = g10 * d00 + g11 * d10 + g12 * d20;
      ht.m[2] = g20 * d00 + g21 * d10 + g22 * d20;
      ht.m[4] = g00 * d01 + g01 * d11 + g02 * d21;
      ht.m[5] = g10 * d01 + g11 * d11 + g12 * d21;
      ht.m[6] = g20 * d01 + g21 * d11 + g22 * d21;
      ht.m[8] = g00 * d02 + g01 * d12 + g02 * d22;
      ht.m[9] = g10 * d02 + g11 * d12 + g12 * d22;
      ht.m[10] = g20 * d02 + g21 * d12 + g22 * d22;
    }

    ht.m[3] = dof[DOF_RBx];
    ht.m[7] = dof[DOF_RBy];
    ht.m[11] = dof[DOF_RBz];
    return ht;
  }

  EIGEN_DEVICE_FUNC static inline Affine43 from_dof(
      DOFtype doftype, const Real* dof) {
    if (doftype == BOND) {
      return bond_transform(dof);
    } else if (doftype == JUMP) {
      return jump_transform(dof);
    }
    return identity();
  }
};

// Derivatives follow TMol's movable-DOF contract: JUMP slots 0:6 and BOND
// slots 0:4. Jump slots 6:9 are fixed reference angles used by the forward
// transform; the reverse routine is not their full nine-input Jacobian.
template <tmol::Device D, typename Real, typename Int>
struct common {
  static auto EIGEN_DEVICE_FUNC jumpDerivativesPtr(
      const Real* dof,
      const Real* M_ptr,
      const Real* Mparent_ptr,
      Coord f1,
      Coord f2) -> Dofs {
    Dofs dsc_ddof = Dofs::Constant(Real(0));

    Coord xaxis(Mparent_ptr[0], Mparent_ptr[4], Mparent_ptr[8]);
    Coord yaxis(Mparent_ptr[1], Mparent_ptr[5], Mparent_ptr[9]);
    Coord zaxis(Mparent_ptr[2], Mparent_ptr[6], Mparent_ptr[10]);

    // dE/drb_i
    dsc_ddof[DOF_RBx] = xaxis.dot(f2);
    dsc_ddof[DOF_RBy] = yaxis.dot(f2);
    dsc_ddof[DOF_RBz] = zaxis.dot(f2);

    Coord end_pos(M_ptr[3], M_ptr[7], M_ptr[11]);
    Coord rotdof3_axes = -zaxis;

    Real sg, cg, sb, cb;
    sincos_real(dof[DOF_rotdelgamma], sg, cg);
    sincos_real(dof[DOF_rotdelbeta], sb, cb);

    // -(zrot * Mparent).row(1) and -(yrot * (zrot * Mparent)).row(0)
    Coord rotdof2_axes = sg * xaxis - cg * yaxis;
    Coord zrot_row0 = cg * xaxis + sg * yaxis;
    Coord rotdof1_axes = -cb * zrot_row0 + sb * zaxis;

    // dE/drot_i
    dsc_ddof[DOF_rotdelalpha] =
        rotdof1_axes.dot(f1) + f2.dot(rotdof1_axes.cross(end_pos));
    dsc_ddof[DOF_rotdelbeta] =
        rotdof2_axes.dot(f1) + f2.dot(rotdof2_axes.cross(end_pos));
    dsc_ddof[DOF_rotdelgamma] =
        rotdof3_axes.dot(f1) + f2.dot(rotdof3_axes.cross(end_pos));

    return dsc_ddof;
  }

  static auto EIGEN_DEVICE_FUNC jumpDerivatives(
      const Dofs& dof,
      const HomogeneousTransform& M,
      const HomogeneousTransform& Mparent,
      Coord f1,
      Coord f2) -> Dofs {
    return jumpDerivativesPtr(dof.data(), M.data(), Mparent.data(), f1, f2);
  }

  static auto EIGEN_DEVICE_FUNC bondDerivativesPtr(
      const Real* dof,
      const Real* M_ptr,
      const Real* Mparent_ptr,
      Coord f1,
      Coord f2) -> Dofs {
    Dofs dsc_ddof = Dofs::Constant(Real(0));

    Coord end_ppos(Mparent_ptr[3], Mparent_ptr[7], Mparent_ptr[11]);
    Coord end_cpos(M_ptr[3], M_ptr[7], M_ptr[11]);
    Coord phi_paxis(Mparent_ptr[0], Mparent_ptr[4], Mparent_ptr[8]);
    Coord phi_caxis(M_ptr[0], M_ptr[4], M_ptr[8]);
    Coord m_row1(M_ptr[1], M_ptr[5], M_ptr[9]);
    Coord m_row2(M_ptr[2], M_ptr[6], M_ptr[10]);

    // (unrot_phic * M).row(2) = sin(phic) * M.row(1) + cos(phic) * M.row(2)
    Real spc, cpc;
    sincos_real(dof[DOF_phic], spc, cpc);
    Coord theta_axis = spc * m_row1 + cpc * m_row2;

    dsc_ddof[DOF_D] = phi_caxis.dot(f2);
    dsc_ddof[DOF_theta] =
        -theta_axis.dot(f1) - f2.dot(theta_axis.cross(end_ppos));
    dsc_ddof[DOF_phip] = -phi_paxis.dot(f1) - f2.dot(phi_paxis.cross(end_ppos));
    dsc_ddof[DOF_phic] = -phi_caxis.dot(f1) - f2.dot(phi_caxis.cross(end_cpos));

    return dsc_ddof;
  }

  static auto EIGEN_DEVICE_FUNC bondDerivatives(
      const Dofs& dof,
      const HomogeneousTransform& M,
      const HomogeneousTransform& Mparent,
      Coord f1,
      Coord f2) -> Dofs {
    return bondDerivativesPtr(dof.data(), M.data(), Mparent.data(), f1, f2);
  }

  // convert BOND dofs to HT
  static auto EIGEN_DEVICE_FUNC bondTransform(const Dofs& dof) {
    return Affine43<Real>::bond_transform(dof.data()).to_homogeneous();
  }

  // HTs -> BOND dofs
  //
  // Given the matrix definition in BondTransforms, we calculate the dofs
  //   that give rise to this HT.
  // A special case below handles a "singularity," that is, a configuration
  //   where there are multiple parameterizations that give the same HT
  // Specifically, when theta==0, the rx rotation can be put into
  //   phi_c or phi_p (we use phi_c)
  static auto EIGEN_DEVICE_FUNC invBondTransform(HomogeneousTransform M) {
    Dofs dof =
        Dofs::Constant(0);  //(NAN); <- chnage to 0 so deriv checks work wo mask

    if (std::fabs(M(0, 0) - 1) < 1e-6) {
      dof[DOF_phip] = 0.0;
      dof[DOF_phic] = std::atan2(M(1, 2), M(1, 1));
      dof[DOF_theta] = 0.0;
    } else {
      dof[DOF_phip] = std::atan2(M(0, 2), M(0, 1));
      dof[DOF_phic] = std::atan2(M(2, 0), -M(1, 0));
      dof[DOF_theta] =
          std::atan2(std::sqrt(M(1, 0) * M(1, 0) + M(2, 0) * M(2, 0)), M(0, 0));
    }
    dof[DOF_D] = M.bottomLeftCorner(1, 3).norm();

    return dof;
  }

  // convert JUMP dofs to HT
  static auto EIGEN_DEVICE_FUNC jumpTransform(const Dofs& dof) {
    return Affine43<Real>::jump_transform(dof.data()).to_homogeneous();
  }

  // HTs -> JUMP dofs
  //
  // Given the matrix definition in JumpTransforms, we calculate the dofs
  //   that give rise to this HT.
  // A special case handles the problematic region where cos(beta)=0.
  // In this case, the alpha and gamma rotation are coincident so
  //    we assign all rotation to alpha.
  //
  // Since RB and RBdel are redundant, this function always returns its
  //    non-zero components into RB, and RBdel is always 0
  static auto EIGEN_DEVICE_FUNC invJumpTransform(HomogeneousTransform M) {
    Dofs dof;

    dof[DOF_RBx] = M(3, 0);
    dof[DOF_RBy] = M(3, 1);
    dof[DOF_RBz] = M(3, 2);
    dof[DOF_rotdelalpha] = dof[DOF_rotdelbeta] = dof[DOF_rotdelgamma] = 0.0;

    Real cy = std::sqrt(M(0, 0) * M(0, 0) + M(0, 1) * M(0, 1));
    if (cy < 1e-6) {
      dof[DOF_rotalpha] = std::atan2(-M(2, 1), M(1, 1));
      dof[DOF_rotbeta] = std::atan2(-M(0, 2), cy);
      dof[DOF_rotgamma] = 0.0;
    } else {
      dof[DOF_rotalpha] = std::atan2(M(1, 2), M(2, 2));
      dof[DOF_rotbeta] = std::atan2(-M(0, 2), cy);
      dof[DOF_rotgamma] = std::atan2(M(0, 1), M(0, 0));
    }

    return dof;
  }

  static auto EIGEN_DEVICE_FUNC
  hts_from_frames(Coord ori, Coord a, Coord b, Coord c) {
    HomogeneousTransform ht;

    Coord xaxis = (a - b).normalized();
    Coord ca = c - a;
    Coord zaxis = xaxis.cross(ca);
    // (Near-)collinear frame fix
    // This needs to match the collinear guard in score/common/gen_coord.hh!
    Real ca_norm = ca.norm();
    if (ca_norm < Real(1e-6) || zaxis.norm() < Real(1e-2) * ca_norm) {
      Coord alt =
          (std::fabs(xaxis[0]) < Real(0.99)) ? Coord(1, 0, 0) : Coord(0, 1, 0);
      zaxis = xaxis.cross(alt);
    }
    zaxis = zaxis.normalized();
    Coord yaxis = zaxis.cross(xaxis).normalized();

    ht.block(0, 0, 1, 3) = xaxis.transpose();
    ht.block(1, 0, 1, 3) = yaxis.transpose();
    ht.block(2, 0, 1, 3) = zaxis.transpose();
    ht.block(3, 0, 1, 3) = ori.transpose();
    ht.col(3) = Eigen::Matrix<Real, 1, 4>(0, 0, 0, 1);

    return ht;
  }

  // note: not a proper inversion; assumes the R component is a
  //   proper rotation
  static auto EIGEN_DEVICE_FUNC ht_inv(HomogeneousTransform ht) {
    HomogeneousTransform htinv;
    htinv.topLeftCorner(3, 3) = ht.topLeftCorner(3, 3).transpose();
    htinv.bottomLeftCorner(1, 3) =
        -ht.bottomLeftCorner(1, 3) * htinv.topLeftCorner(3, 3);
    htinv.col(3) = Eigen::Matrix<Real, 1, 4>(0, 0, 0, 1);
    return htinv;
  }
};

#undef Dofs
#undef HomogeneousTransform
#undef QuatTranslation
#undef Coord
}  // namespace kinematics
}  // namespace tmol
