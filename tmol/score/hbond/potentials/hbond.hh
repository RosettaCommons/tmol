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

template <
    class Score,
    typename Real,
    typename LoadD,
    typename LoadB,
    typename LoadB0,
    typename Pair,
    typename Poly,
    typename Global>
TMOL_DEVICE_FUNC auto score_hbond_energy_impl(
    int,
    LoadD load_D,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    LoadB load_B,
    LoadB0 load_B0,
    TMOL_DEVICE_REF(Pair const) pair,
    TMOL_DEVICE_REF(Poly const) poly,
    Global global_params)
    -> decltype(Score::V_lazy(
        load_D, H, A, load_B, load_B0, pair, poly, global_params)) {
  return Score::V_lazy(
      load_D, H, A, load_B, load_B0, pair, poly, global_params);
}

template <
    class Score,
    typename Real,
    typename LoadD,
    typename LoadB,
    typename LoadB0,
    typename Pair,
    typename Poly,
    typename Global>
TMOL_DEVICE_FUNC Real score_hbond_energy_impl(
    long,
    LoadD load_D,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    LoadB load_B,
    LoadB0 load_B0,
    TMOL_DEVICE_REF(Pair const) pair,
    TMOL_DEVICE_REF(Poly const) poly,
    Global global_params) {
  return Score::V(
      load_D(), H, A, load_B(), load_B0(), pair, poly, global_params);
}

template <
    class Score,
    typename Real,
    typename LoadD,
    typename LoadB,
    typename LoadB0,
    typename Pair,
    typename Poly,
    typename Global,
    typename Emit>
TMOL_DEVICE_FUNC auto score_hbond_deriv_impl(
    int,
    LoadD load_D,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    LoadB load_B,
    LoadB0 load_B0,
    TMOL_DEVICE_REF(Pair const) pair,
    TMOL_DEVICE_REF(Poly const) poly,
    Global global_params,
    Emit emit)
    -> decltype(Score::V_dV_emit(
        load_D, H, A, load_B, load_B0, pair, poly, global_params, emit)) {
  return Score::V_dV_emit(
      load_D, H, A, load_B, load_B0, pair, poly, global_params, emit);
}

template <
    class Score,
    typename Real,
    typename LoadD,
    typename LoadB,
    typename LoadB0,
    typename Pair,
    typename Poly,
    typename Global,
    typename Emit>
TMOL_DEVICE_FUNC Real score_hbond_deriv_impl(
    long,
    LoadD load_D,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    LoadB load_B,
    LoadB0 load_B0,
    TMOL_DEVICE_REF(Pair const) pair,
    TMOL_DEVICE_REF(Poly const) poly,
    Global global_params,
    Emit emit) {
  auto const result = Score::V_dV(
      load_D(), H, A, load_B(), load_B0(), pair, poly, global_params);
  emit(0, result.dV_dD);
  emit(1, result.dV_dH);
  emit(2, result.dV_dA);
  emit(3, result.dV_dB);
  emit(4, result.dV_dB0);
  return result.V;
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
  auto load_D = [&]() { return ctx.rot_coords[donor]; };
  auto load_B = [&]() { return ctx.rot_coords[base]; };
  auto load_B0 = [&]() {
    return hbond_load_base_coord<Real>(ctx.rot_coords, base0);
  };
  TMOL_DEVICE_REF(auto const) pair = ctx.pair_params[donor_type][acceptor_type];
  TMOL_DEVICE_REF(auto const)
  poly = ctx.pair_polynomials[donor_type][acceptor_type];
  if constexpr (Mode == PairEvaluationMode::Energy) {
    return score_hbond_energy_impl<Score, Real>(
        0, load_D, H, A, load_B, load_B0, pair, poly, ctx.global_params[0]);
  } else {
    using Grad = typename Ctx::Gradient;
    Real const weight = Mode == PairEvaluationMode::Backward
                            ? upstream
                            : hbond_score_weight<Real>(ctx);
    auto emit = [&] TMOL_DEVICE_FUNC(int slot, Vec<Real, 3> grad) {
      int const atom = slot == 0   ? donor
                       : slot == 1 ? hydrogen
                       : slot == 2 ? acceptor
                       : slot == 3 ? base
                                   : base0;
      if (atom < 0) return;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (grad[j] == Real(0)) continue;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          common::accumulate<Dev, Real>::add(
              ctx.dV_dcoords[atom][j], weight * grad[j]);
        } else {
          common::accumulate<Dev, Grad>::add(
              ctx.dV_dcoords[0][atom][j], Grad(grad[j]) * Grad(weight));
        }
      }
    };
    Real const E = score_hbond_deriv_impl<Score, Real>(
        0,
        load_D,
        H,
        A,
        load_B,
        load_B0,
        pair,
        poly,
        ctx.global_params[0],
        emit);
    return Mode == PairEvaluationMode::Backward ? Real(0) : E;
  }
}

}  // namespace detail
}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
