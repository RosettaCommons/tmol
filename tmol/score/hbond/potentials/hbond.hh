#pragma once

#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/hbond/potentials/potentials.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

using tmol::portable::Vec;

namespace detail {

using common::PairEvaluationMode;

template <typename Out, typename Ctx>
TMOL_HOST_DEVICE_FUNC Out hbond_score_weight(TMOL_THREAD Ctx const& ctx) {
#if !TMOL_PORTABLE_METAL
  if (ctx.score_weight) return Out(*ctx.score_weight);
#endif
  return Out(1);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool within_hbond_cutoff(
    Vec<Real, 3> hydrogen, Vec<Real, 3> acceptor, Real cutoff) {
  return (hydrogen - acceptor).squaredNorm() < cutoff * cutoff;
}

template <typename Real, typename CoordsView>
TMOL_DEVICE_FUNC tmol::portable::Vec<Real, 3> hbond_load_base_coord(
    CoordsView rot_coords, int source) {
  if (source >= 0) return rot_coords[source];
  Real fill = source == -2 ? Real(0) : tmol::portable::math::quiet_nan<Real>();
  return {fill, fill, fill};
}

// The donor heavy atom D and acceptor bases B and B0 are indexed by
// global atom number. Skip missing D/B before evaluating derivatives.
template <
    class Score,
    PairEvaluationMode Mode,
    Device Dev,
    typename Ctx,
    typename Real>
TMOL_DEVICE_FUNC Real score_hbond(
    TMOL_THREAD Ctx const& ctx,
    int hydrogen,
    int acceptor,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    int donor_type,
    int acceptor_type,
    Real upstream) {
  int const donor = ctx.derived_atom_inds[hydrogen][0];
  int const base = ctx.derived_atom_inds[acceptor][1];
  if (donor < 0 || base < 0) return Real(0);
  int const base0 = ctx.derived_atom_inds[acceptor][2];
  auto const D = ctx.rot_coords[donor];
  auto const B = ctx.rot_coords[base];
  auto const B0 = hbond_load_base_coord<Real>(ctx.rot_coords, base0);
  TMOL_DEVICE_REF(auto const) pair = ctx.pair_params[donor_type][acceptor_type];
  TMOL_DEVICE_REF(auto const)
  poly = ctx.pair_polynomials[donor_type][acceptor_type];
  if constexpr (Mode == PairEvaluationMode::Energy) {
    return Score::V(D, H, A, B, B0, pair, poly, ctx.global_params[0]);
  } else {
    auto const result =
        Score::V_dV(D, H, A, B, B0, pair, poly, ctx.global_params[0]);
    using Grad = typename Ctx::Gradient;
    Real const weight = Mode == PairEvaluationMode::Backward
                            ? upstream
                            : hbond_score_weight<Real>(ctx);
    auto add = [&] TMOL_DEVICE_FUNC(int atom, Vec<Real, 3> grad) {
      if (atom < 0) return;
      for (int j = 0; j < 3; ++j) {
        if (grad[j] == 0) continue;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          common::accumulate<Dev, Real>::add(
              ctx.dV_dcoords[atom][j], weight * grad[j]);
        } else {
          common::accumulate<Dev, Grad>::add(
              ctx.dV_dcoords[0][atom][j], Grad(grad[j]) * Grad(weight));
        }
      }
    };
    add(donor, result.dV_dD);
    add(hydrogen, result.dV_dH);
    add(acceptor, result.dV_dA);
    add(base, result.dV_dB);
    add(base0, result.dV_dB0);
    return Mode == PairEvaluationMode::Backward ? Real(0) : result.V;
  }
}

}  // namespace detail
}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
