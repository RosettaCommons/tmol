#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/tuple.hh>

namespace tmol {
namespace score {
namespace common {

using tmol::portable::Vec;

namespace detail {

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool all_finite(Vec<Real, 3> v) {
  return tmol::portable::math::isfinite(v[0])
         && tmol::portable::math::isfinite(v[1])
         && tmol::portable::math::isfinite(v[2]);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real safe_norm(Vec<Real, 3> v) {
  using tmol::portable::math::abs;
  using tmol::portable::math::fmax;
  using tmol::portable::math::isfinite;
  Real const n = v.norm();
  if (n > Real(0) && isfinite(n)) return n;
  // Squaring can overflow or underflow even when the norm is representable.
  Real const s = fmax(abs(v[0]), fmax(abs(v[1]), abs(v[2])));
  if (s == Real(0) || !isfinite(s)) return s;
  return s * (v / s).norm();
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Vec<Real, 3> safe_unit(Vec<Real, 3> v, Real n) {
  using tmol::portable::math::abs;
  using tmol::portable::math::fmax;
  using tmol::portable::math::isfinite;
  if (isfinite(n)) return v / n;
  Real const s = fmax(abs(v[0]), fmax(abs(v[1]), abs(v[2])));
  Vec<Real, 3> const scaled = v / s;
  return scaled / scaled.norm();
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Vec<Real, 3> safe_scale(Real c, Vec<Real, 3> v) {
  Vec<Real, 3> const zero{Real(0), Real(0), Real(0)};
  if (c == Real(0) || !tmol::portable::math::isfinite(c)) return zero;
  Vec<Real, 3> const out = c * v;
  return all_finite(out) ? out : zero;
}

template <typename Real>
struct DihedralJvpTerms {
  Vec<Real, 3> normal, projection;
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC DihedralJvpTerms<Real> dihedral_endpoint_jvp(
    Vec<Real, 3> f,
    Vec<Real, 3> df,
    Vec<Real, 3> n,
    Vec<Real, 3> dn,
    Vec<Real, 3> g,
    Vec<Real, 3> dg,
    Real u,
    Real du) {
  using tmol::portable::math::isfinite;
  Real const a = n.dot(n);
  if (a == Real(0) || !isfinite(a)) return {};
  Real const da = 2 * n.dot(dn);
  Real const fg = f.dot(g) / u;
  Real const dfg = (df.dot(g) + f.dot(dg) - fg * du) / u;
  Real const p = u / a, q = fg / a;
  Real const dp = (du - p * da) / a, dq = (dfg - q * da) / a;
  auto const normal = dp * n + p * dn;
  auto const projection = dq * n + q * dn;
  return {
      all_finite(normal) ? normal : Vec<Real, 3>{},
      all_finite(projection) ? projection : Vec<Real, 3>{}};
}

}  // namespace detail

#define def auto TMOL_HOST_DEVICE_FUNC

#define Real3 Vec<Real, 3>

// Generic over the 3-vector type so that terms can move from Eigen to
// tmol::portable::Vec one at a time: both spellings supply the operators used
// here, and each caller gets back whichever type it passed in.
template <typename Real>
struct distance {
  template <typename V3>
  struct V_dV_T_of {
    Real V;
    V3 dV_dA;
    V3 dV_dB;

    def astuple() -> auto { return make_tuple(V, dV_dA, dV_dB); }
  };

  typedef V_dV_T_of<Vec<Real, 3>> V_dV_T;

  template <typename V3>
  static def V(V3 A, V3 B) -> Real {
    return (A - B).norm();
  }

  template <typename V3>
  static def V_dV(V3 A, V3 B) -> V_dV_T_of<V3> {
    V3 delta = (A - B);
    Real V = delta.norm();

    if (V != 0) {
      // One reciprocal rather than six divisions. A division on Metal is an
      // IEEE-correct multi-instruction sequence under MTLMathModeSafe, and
      // this runs per atom pair in the derivative kernels.
      Real const inv_V = Real(1) / V;
      return {V, delta * inv_V, -delta * inv_V};
    } else {
      // Correct for nan, gradient is discontinuous across dist = 0
      return {V, V3({0.0, 0.0, 0.0}), V3({0.0, 0.0, 0.0})};
    }
  }
};

template <typename Real>
struct interior_angle {
  struct V_dV_T {
    Real V;
    Vec<Real, 3> dV_dA;
    Vec<Real, 3> dV_dB;

    def astuple() -> auto { return make_tuple(V, dV_dA, dV_dB); }
  };

  static def V(Real3 A, Real3 B) -> Real {
    // The half-angle denominator |A||B| + A.B loses precision near pi.
    return tmol::portable::math::atan2(A.cross(B).norm(), A.dot(B));
  }

  static def V_dV(Real3 A, Real3 B) -> V_dV_T {
    using tmol::portable::math::atan2;
    using tmol::portable::math::isfinite;
    auto CR = A.cross(B);
    Real dot = A.dot(B);
    if (!detail::all_finite(A) || !detail::all_finite(B)) {
      auto const z_unit = CR.normalized();
      Real const inv_A_norm = Real(1) / A.norm();
      Real const inv_B_norm = Real(1) / B.norm();
      return {
          atan2(CR.norm(), dot),
          (A * inv_A_norm).cross(z_unit) * inv_A_norm,
          -(B * inv_B_norm).cross(z_unit) * inv_B_norm};
    }

    Real3 const zero{};
    Real const A_norm = detail::safe_norm(A);
    Real const B_norm = detail::safe_norm(B);
    if (A_norm == Real(0) || B_norm == Real(0)) {
      return {atan2(CR.norm(), dot), zero, zero};
    }
    auto const A_unit = detail::safe_unit(A, A_norm);
    auto const B_unit = detail::safe_unit(B, B_norm);
    Real CR_norm = detail::safe_norm(CR);
    // If the products themselves overflow, rescale both atan2 arguments.
    if (!detail::all_finite(CR) || !isfinite(CR_norm) || !isfinite(dot)
        || (CR_norm == Real(0) && dot == Real(0))) {
      CR = A_unit.cross(B_unit);
      CR_norm = detail::safe_norm(CR);
      dot = A_unit.dot(B_unit);
    }
    Real const V = atan2(CR_norm, dot);
    if (CR_norm == Real(0)) return {V, zero, zero};
    auto const z_unit = CR / CR_norm;
    auto const dA = A_unit.cross(z_unit) / A_norm;
    auto const dB = -B_unit.cross(z_unit) / B_norm;
    return {
        V,
        detail::all_finite(dA) ? dA : zero,
        detail::all_finite(dB) ? dB : zero};
  }
};

template <typename Real>
struct pt_interior_angle {
  struct V_dV_T {
    Real V;
    Vec<Real, 3> dV_dA;
    Vec<Real, 3> dV_dB;
    Vec<Real, 3> dV_dC;

    def astuple() -> auto { return make_tuple(V, dV_dA, dV_dB, dV_dC); }
  };
  static def V(Real3 A, Real3 B, Real3 C) -> Real {
    Real3 BA = A - B;
    Real3 BC = C - B;

    return interior_angle<Real>::V(BA, BC);
  }

  static def V_dV(Real3 A, Real3 B, Real3 C) -> V_dV_T {
    Real3 BA = A - B;
    Real3 BC = C - B;

    auto angle = interior_angle<Real>::V_dV(BA, BC);
    return {angle.V, angle.dV_dA, -(angle.dV_dA + angle.dV_dB), angle.dV_dB};
  }
};

template <typename Real>
struct cos_interior_angle {
  struct V_dV_T {
    Real V;
    Vec<Real, 3> dV_dA;
    Vec<Real, 3> dV_dB;

    def astuple() -> auto { return make_tuple(V, dV_dA, dV_dB); }
  };

  static def V(Real3 A, Real3 B) -> Real {
    return A.dot(B) / (A.norm() * B.norm());
  }

  static def V_dV(Real3 A, Real3 B) -> V_dV_T {
    auto A_norm = A.norm();
    auto B_norm = B.norm();
    auto AB_norm = A.norm() * B.norm();

    auto cosAB = (A.dot(B) / AB_norm);

    return {
        cosAB,
        -cosAB * A / (A_norm * A_norm) + B / AB_norm,
        -cosAB * B / (B_norm * B_norm) + A / AB_norm};
  }
};

template <typename Real>
struct dihedral_angle {
  // atan2 retains the small signed sine near planar cis/trans geometries,
  // where acos of a float32 cosine can round a nonzero angle to zero/pi.
  // The analytic Blondel/Karplus coordinate derivatives below are unchanged.
  static def from_normals(Real3 A, Real3 B, Real3 G) -> Real {
    Real norm_G = G.norm();
    Real sine = norm_G == 0 ? Real(0) : -G.dot(A.cross(B)) / norm_G;
    // Preserve the historical negative-pi branch for exactly planar trans
    // geometry, including either sign of a zero scalar triple product.
    if (sine == 0) sine = -Real(0);
    Real cosine = A.dot(B);
    // Keep the legacy value-only convention for missing (NaN) coordinates.
    // The coordinate derivatives remain undefined for such geometry.
    if (tmol::portable::math::isnan(sine)
        || tmol::portable::math::isnan(cosine))
      return Real(0);
    return tmol::portable::math::atan2(sine, cosine);
  }

  struct V_dV_T {
    Real V;
    Real3 dV_dI;
    Real3 dV_dJ;
    Real3 dV_dK;
    Real3 dV_dL;

    def astuple() -> auto { return make_tuple(V, dV_dI, dV_dJ, dV_dK, dV_dL); }
  };

  static def V(Real3 I, Real3 J, Real3 K, Real3 L) -> Real {
    // Blondel A, Karplus M. New formulation for derivatives of torsion angles
    // and improper torsion angles in molecular mechanics: Elimination of
    // singularities. J Comput Chem. 1996;17: 1132–1141.
    auto F = I - J;
    auto G = J - K;
    auto H = L - K;

    auto A = F.cross(G);
    auto B = H.cross(G);

    return from_normals(A, B, G);
  }

  static def V_dV(Real3 I, Real3 J, Real3 K, Real3 L) -> V_dV_T {
    // Blondel A, Karplus M. New formulation for derivatives of torsion angles
    // and improper torsion angles in molecular mechanics: Elimination of
    // singularities. J Comput Chem. 1996;17: 1132–1141.
    auto F = I - J;
    auto G = J - K;
    auto H = L - K;

    auto A = F.cross(G);
    auto B = H.cross(G);

    auto V = from_normals(A, B, G);

    if (!detail::all_finite(I) || !detail::all_finite(J)
        || !detail::all_finite(K) || !detail::all_finite(L)) {
      return {
          V,
          -(G.norm() / A.dot(A)) * A,
          G.norm() / A.dot(A) * A + F.dot(G) / (A.dot(A) * G.norm()) * A
              - (H.dot(G) / (B.dot(B) * G.norm())) * B,
          -G.norm() / B.dot(B) * B - F.dot(G) / (A.dot(A) * G.norm()) * A
              + (H.dot(G) / (B.dot(B) * G.norm())) * B,
          G.norm() / B.dot(B) * B};
    }

    Real3 const zero{Real(0), Real(0), Real(0)};
    Real const G_norm = G.norm();
    if (G_norm == Real(0) || !tmol::portable::math::isfinite(G_norm)) {
      return {V, zero, zero, zero, zero};
    }
    // A subnormal squared normal can have a finite quotient but no finite
    // reciprocal. Divide the projection by |G| before the squared normal.
    Real const a2 = A.dot(A);
    Real const b2 = B.dot(B);
    Real const p = a2 > Real(0) ? G_norm / a2 : Real(0);
    Real const q = a2 > Real(0) ? (F.dot(G) / G_norm) / a2 : Real(0);
    Real const t = b2 > Real(0) ? G_norm / b2 : Real(0);
    Real const r = b2 > Real(0) ? (H.dot(G) / G_norm) / b2 : Real(0);
    auto const pA = detail::safe_scale(p, A);
    auto const qA =
        tmol::portable::math::isfinite(p) ? detail::safe_scale(q, A) : zero;
    auto const tB = detail::safe_scale(t, B);
    auto const rB =
        tmol::portable::math::isfinite(t) ? detail::safe_scale(r, B) : zero;
    auto const dJ = pA + qA - rB;
    auto const dK = -tB - qA + rB;

    return {
        V,
        -pA,
        detail::all_finite(dJ) ? dJ : zero,
        detail::all_finite(dK) ? dK : zero,
        tB};
  }

  struct Gradient {
    Real3 dI, dJ, dK, dL;
  };

  // Directional derivative of the Blondel/Karplus gradient above. This avoids
  // finite differences and shares torsion curvature with every native caller.
  static def gradient_jvp(
      Real3 I,
      Real3 J,
      Real3 K,
      Real3 L,
      Real3 dI,
      Real3 dJ,
      Real3 dK,
      Real3 dL) -> Gradient {
    auto F = I - J, G = J - K, H = L - K;
    auto dF = dI - dJ, dG = dJ - dK, dH = dL - dK;
    auto A = F.cross(G), B = H.cross(G);
    auto dA = dF.cross(G) + F.cross(dG), dB = dH.cross(G) + H.cross(dG);
    Real const u = G.norm();
    if (detail::all_finite(I) && detail::all_finite(J) && detail::all_finite(K)
        && detail::all_finite(L) && detail::all_finite(dI)
        && detail::all_finite(dJ) && detail::all_finite(dK)
        && detail::all_finite(dL)) {
      using tmol::portable::math::isfinite;
      if (u == Real(0) || !isfinite(u)) return {};
      Real const du = G.dot(dG) / u;
      // Differentiate each endpoint independently so a collapsed plane
      // contributes zero without erasing curvature from the opposite plane.
      auto const left =
          detail::dihedral_endpoint_jvp(F, dF, A, dA, G, dG, u, du);
      auto const right =
          detail::dihedral_endpoint_jvp(H, dH, B, dB, G, dG, u, du);
      auto const dJ = left.normal + left.projection - right.projection;
      auto const dK = -right.normal - left.projection + right.projection;
      return {
          -left.normal,
          detail::all_finite(dJ) ? dJ : Real3{},
          detail::all_finite(dK) ? dK : Real3{},
          right.normal};
    }

    // Preserve the original propagation of missing coordinates or directions.
    Real a = A.dot(A), b = B.dot(B);
    Real du = G.dot(dG) / u, da = 2 * A.dot(dA), db = 2 * B.dot(dB);
    Real p = u / a, q = F.dot(G) / (a * u), r = H.dot(G) / (b * u), t = u / b;
    Real dp = (du - p * da) / a, dt = (du - t * db) / b;
    Real dq = (dF.dot(G) + F.dot(dG) - q * (da * u + a * du)) / (a * u);
    Real dr = (dH.dot(G) + H.dot(dG) - r * (db * u + b * du)) / (b * u);
    return {
        -dp * A - p * dA,
        (dp + dq) * A + (p + q) * dA - dr * B - r * dB,
        -dq * A - q * dA + (dr - dt) * B + (r - t) * dB,
        dt * B + t * dB};
  }
};

template <typename Real>
struct PlaneWeight {
  Real value;
  Real3 du, dv;
  bool tapering;
};

// The sensitivity of the unit normal to the two vectors grows as
// sqrt(|u|^2 + |v|^2) / |u x v|. Fade the restraint only when its inverse
// falls below 0.05 Angstrom (a few degrees from collinear at bond lengths).
template <typename Real>
def plane_weight(Real3 u, Real3 v) -> PlaneWeight<Real> {
  constexpr Real width = Real(0.05);
  auto const n = u.cross(v);
  Real const area2 = n.squaredNorm();
  if (area2 == 0) return {};
  Real const scale = width * width * (u.squaredNorm() + v.squaredNorm());
  // Leave the missing-coordinate convention to dihedral_angle.
  if (area2 >= scale || tmol::portable::math::isnan(area2))
    return {1, {}, {}, false};

  // Smoothstep in squared distance gives zero slope at both endpoints
  // and suppresses the dihedral's inverse-distance gradient at collapse.
  Real const q = area2 / scale;
  Real const factor = 12 * q * (1 - q) / scale;
  Real const correction = q * width * width;
  return {
      q * q * (3 - 2 * q),
      factor * (v.cross(n) - correction * u),
      factor * (n.cross(u) - correction * v),
      true};
}

template <typename Real>
struct weighted_dihedral {
  struct Value {
    Real angle, weight;
  };
  using Grad = Vec<Real3, 4>;
  struct V_dV_T {
    Value value;
    Grad dangle, dweight;

    def apply(Real energy, Real slope) const -> tuple<Real, Grad> {
      Grad grad;
      for (int i = 0; i < 4; ++i)
        grad[i] = (value.weight * slope) * dangle[i] + energy * dweight[i];
      return {value.weight * energy, grad};
    }
  };

  static def V(Real3 I, Real3 J, Real3 K, Real3 L) -> Value {
    auto const axis = J - K;
    Real const weight =
        plane_weight(I - J, axis).value * plane_weight(L - K, axis).value;
    if (weight == 0) return {};
    return {dihedral_angle<Real>::V(I, J, K, L), weight};
  }

  static def V_dV(Real3 I, Real3 J, Real3 K, Real3 L) -> V_dV_T {
    auto const axis = J - K;
    auto const a = plane_weight(I - J, axis);
    auto const b = plane_weight(L - K, axis);
    Real const weight = a.value * b.value;
    if (weight == 0) return {};
    auto const theta = dihedral_angle<Real>::V_dV(I, J, K, L);
    Grad dw{};
    // The weight may round to one before its derivative reaches zero.
    if (a.tapering || b.tapering) {
      auto const middle = b.value * a.dv + a.value * b.dv;
      dw[0] = b.value * a.du;
      dw[3] = a.value * b.du;
      dw[1] = middle - dw[0];
      dw[2] = -middle - dw[3];
    }
    return {
        {theta.V, weight},
        {theta.dV_dI, theta.dV_dJ, theta.dV_dK, theta.dV_dL},
        dw};
  }
};

#undef Real3
#undef def

}  // namespace common
}  // namespace score
}  // namespace tmol
