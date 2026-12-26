#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <cmath>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/tuple_operators.hh>

#include <tmol/utility/tensor/TensorAccessor.h>

#include "params_types.hh"

namespace tmol {
namespace score {
namespace disulfide {
namespace potentials {

using namespace tmol::score::common;

template <typename Real>
struct DihedralScore {
  Real V;
  Real dV;
};

template <typename Real, int N>
TMOL_DEVICE_FUNC DihedralScore<Real> dihedral_mixture(
    Real angle,
    const Real (&logA)[N],
    const Real (&kappa)[N],
    const Real (&mu)[N]) {
  using std::cos;
  using std::exp;
  using std::log;
  using std::sin;
  Real density = exp(Real(-20));
  Real derivative = 0;
  for (int i = 0; i < N; ++i) {
    Real delta = angle - mu[i];
    Real component = exp(logA[i] + kappa[i] * cos(delta));
    density += component;
    derivative += component * kappa[i] * sin(delta);
  }
  return {-log(density), derivative / density};
}

template <typename Real>
TMOL_DEVICE_FUNC DihedralScore<Real> ss_dihedral(
    Real angle,
    const DisulfideGlobalParams<Real>& p1,
    const DisulfideGlobalParams<Real>& p2) {
  // The mixed distribution is symmetric in both chirality order and angle.
  // Homochiral pairs retain the existing (mirrored for DD) parameter row.
  bool mixed = p1.chirality != p2.chirality;
  Real logA[] = {
      mixed ? p1.dss_mixed_logA1 : p1.dss_logA1,
      mixed ? p1.dss_mixed_logA2 : p1.dss_logA2};
  Real kappa[] = {
      mixed ? p1.dss_mixed_kappa1 : p1.dss_kappa1,
      mixed ? p1.dss_mixed_kappa2 : p1.dss_kappa2};
  Real mu[] = {
      mixed ? p1.dss_mixed_mu1 : p1.dss_mu1,
      mixed ? p1.dss_mixed_mu2 : p1.dss_mu2};
  return dihedral_mixture(angle, logA, kappa, mu);
}

template <typename Real>
TMOL_DEVICE_FUNC DihedralScore<Real> cs_dihedral(
    Real angle, const DisulfideGlobalParams<Real>& p) {
  Real logA[] = {p.dcs_logA1, p.dcs_logA2, p.dcs_logA3};
  Real kappa[] = {p.dcs_kappa1, p.dcs_kappa2, p.dcs_kappa3};
  Real mu[] = {p.dcs_mu1, p.dcs_mu2, p.dcs_mu3};
  return dihedral_mixture(angle, logA, kappa, mu);
}

// The downstream table starts at sulfur and proceeds through CB to CA.
struct DisulfideEndpoint {
  int type, connection, offset;
};

template <tmol::Device D, typename GradReal, typename Real>
TMOL_DEVICE_FUNC void accumulate_disulfide_grad(
    TView<Vec<GradReal, 3>, 2, D> dV_dx, int atom_ind, Vec<Real, 3> const& g) {
  accumulate<D, Vec<GradReal, 3>>::add(
      dV_dx[0][atom_ind],
      Vec<GradReal, 3>{GradReal(g[0]), GradReal(g[1]), GradReal(g[2])});
}

template <
    typename Real,
    tmol::Device D,
    typename Int,
    typename EnergyReal = Real,
    typename GradReal = Real>
TMOL_DEVICE_FUNC void accumulate_disulfide(
    TView<Vec<Real, 3>, 1, D> coords,
    DisulfideEndpoint first,
    DisulfideEndpoint second,
    TView<Int, 3, D> downstream,
    TView<DisulfideGlobalParams<Real>, 1, D> params,
    TView<Vec<GradReal, 3>, 2, D> dV_dx,
    Real dTdV,
    EnergyReal* V,
    bool compute_derivs = true) {
  // Mirrored residues carry negated dihedral means in their own rows.
  auto const& params1 = params[first.type];
  auto const& params2 = params[second.type];
  auto const a = downstream[first.type][first.connection];
  auto const b = downstream[second.type][second.connection];
  int const A_S_ind = first.offset + a[0];
  int const A_CB_ind = first.offset + a[1];
  int const A_CA_ind = first.offset + a[2];
  int const B_S_ind = second.offset + b[0];
  int const B_CB_ind = second.offset + b[1];
  int const B_CA_ind = second.offset + b[2];

  auto A_CA = coords[A_CA_ind];
  auto A_CB = coords[A_CB_ind];
  auto A_S = coords[A_S_ind];

  auto B_S = coords[B_S_ind];
  auto B_CB = coords[B_CB_ind];
  auto B_CA = coords[B_CA_ind];

  auto ssdist = distance<Real>::V_dV(A_S, B_S);
  auto csang_1 = pt_interior_angle<Real>::V_dV(A_CB, A_S, B_S);
  auto csang_2 = pt_interior_angle<Real>::V_dV(B_CB, B_S, A_S);
  auto dihed = dihedral_angle<Real>::V_dV(A_CB, A_S, B_S, B_CB);
  auto disulf_ca_dihedral_angle_1 =
      dihedral_angle<Real>::V_dV(A_CA, A_CB, A_S, B_S);
  auto disulf_ca_dihedral_angle_2 =
      dihedral_angle<Real>::V_dV(B_CA, B_CB, B_S, A_S);

  const Real MEST = exp(-20.0);

  Real score = -params1.shift;

  {  // Calculate Distance
    // Score
    Real z = (ssdist.V - params1.d_location) / params1.d_scale;
    Real score_d =
        z * z / 2 - log(std::erfc(-params1.d_shape * z / sqrt(2.0)) + MEST);
    score += params1.wt_len * score_d;

    // Derivatives
    if (compute_derivs) {
      Real dscore_d =
          z / params1.d_scale
          - (exp(-0.5 * z * z * params1.d_shape * params1.d_shape)
             * sqrt(2.0 / M_PI) * params1.d_shape)
                / (params1.d_scale
                   * (std::erfc(-params1.d_shape * z / sqrt(2.0)) + MEST));
      dscore_d *= params1.wt_len;
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_d * ssdist.dV_dA * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_d * ssdist.dV_dB * dTdV);
    }
  }

  {  // Calculate Angles
    // Score
    Real ang_score(0);
    Real angle1(csang_1.V), angle2(csang_2.V);
    ang_score +=
        params1.wt_ang
        * (-params1.a_logA - params1.a_kappa * cos(angle1 - params1.a_mu));
    ang_score +=
        params1.wt_ang
        * (-params1.a_logA - params1.a_kappa * cos(angle2 - params1.a_mu));
    score += ang_score;

    // Derivatives
    if (compute_derivs) {
      Real dscore_a =
          params1.a_kappa * sin(angle1 - params1.a_mu) * params1.wt_ang;
      Real dscore_b =
          params1.a_kappa * sin(angle2 - params1.a_mu) * params1.wt_ang;
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_CB_ind, dscore_a * csang_1.dV_dA * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_a * csang_1.dV_dB * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_a * csang_1.dV_dC * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_CB_ind, dscore_b * csang_2.dV_dA * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_b * csang_2.dV_dB * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_b * csang_2.dV_dC * dTdV);
    }
  }

  {  // SS dihed
    auto ss = ss_dihedral(dihed.V, params1, params2);
    score += params1.wt_dih_ss * ss.V;
    if (compute_derivs) {
      Real dscore_ss = params1.wt_dih_ss * ss.dV;

      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_CB_ind, dscore_ss * dihed.dV_dI * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_ss * dihed.dV_dJ * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_ss * dihed.dV_dK * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_CB_ind, dscore_ss * dihed.dV_dL * dTdV);
    }
  }

  {  // CB-S dihed
    auto cs1 = cs_dihedral(disulf_ca_dihedral_angle_1.V, params1);
    auto cs2 = cs_dihedral(disulf_ca_dihedral_angle_2.V, params2);
    score += params1.wt_dih_cs * cs1.V + params2.wt_dih_cs * cs2.V;
    if (compute_derivs) {
      Real dscore_cs = params1.wt_dih_cs * cs1.dV;

      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_CA_ind, dscore_cs * disulf_ca_dihedral_angle_1.dV_dI * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_CB_ind, dscore_cs * disulf_ca_dihedral_angle_1.dV_dJ * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_cs * disulf_ca_dihedral_angle_1.dV_dK * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_cs * disulf_ca_dihedral_angle_1.dV_dL * dTdV);

      dscore_cs = params2.wt_dih_cs * cs2.dV;

      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_CA_ind, dscore_cs * disulf_ca_dihedral_angle_2.dV_dI * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_CB_ind, dscore_cs * disulf_ca_dihedral_angle_2.dV_dJ * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, B_S_ind, dscore_cs * disulf_ca_dihedral_angle_2.dV_dK * dTdV);
      accumulate_disulfide_grad<D, GradReal, Real>(
          dV_dx, A_S_ind, dscore_cs * disulf_ca_dihedral_angle_2.dV_dL * dTdV);
    }
  }

  if (V != nullptr) {
    // Atomic even for block-pair scoring: rotamer-pair scoring assigns one
    // output thread per disulfide connection, and a block type could carry
    // more than one of them.
    accumulate<D, EnergyReal>::add(*V, EnergyReal(score) * EnergyReal(dTdV));
  }
}

}  // namespace potentials
}  // namespace disulfide
}  // namespace score
}  // namespace tmol
