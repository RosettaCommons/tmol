#pragma once

#include <tmol/score/backbone_torsion/potentials/backbone_pair.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::backbone_torsion::potentials {

namespace detail {

template <
    bool Backward,
    bool Derivatives,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename EnergyReal,
    typename GradReal,
    typename Launch>
void launch_backbone_torsion_pose(
    ContextManager& mgr,
    BackboneInputs<Real, Int, D, false> in,
    TView<Int, 2, D> movable,
    bool pairs,
    bool weighted,
    TView<EnergyReal, 4, D> values,
    TView<Vec<GradReal, 3>, 2, D> gradient,
    TView<Real, 1, D> weights) {
  int const poses = in.first_rot.size(0);
  int const blocks = in.first_rot.size(1);
  constexpr bool kDerivs = Backward || Derivatives;
  using Output = Term<Real, GradReal, D>;
  auto score = [=] TMOL_DEVICE_FUNC(int ind) {
    int const pose = ind / blocks;
    int const i = ind % blocks;
    int const type = in.first_type[pose][i];
    int const j =
        (type >= 0) ? in.neighbor(pose, i, in.tables.upper[type]) : -1;
    int const j_type = (j >= 0) ? in.first_type[pose][j] : -1;
    bool const active =
        (type >= 0) && (j_type >= 0) && !in.frozen(movable, pose, i, j, type);
    EnergyReal e0 = EnergyReal(0);
    EnergyReal e1 = EnergyReal(0);
    int const row = (active && pairs) ? min(i, j) : 0;
    int const col = (active && pairs) ? max(i, j) : 0;
    int const channel = weighted ? 0 : 1;

    if (active) {
      Real const w0 = Backward   ? Real(values[0][pose][row][col])
                      : weighted ? weights[0]
                                 : Real(1);
      Real const w1 = Backward   ? Real(values[channel][pose][row][col])
                      : weighted ? weights[1]
                                 : Real(1);
      if (!Backward || w0 != Real(0) || w1 != Real(0)) {
        Block a{i, in.first_rot[pose][i], type};
        Block b{j, in.first_rot[pose][j], j_type};
        Output rama{
            w0, kDerivs ? gradient[0] : TView<Vec<GradReal, 3>, 1, D>{}};
        Output omega{
            w1, kDerivs ? gradient[channel] : TView<Vec<GradReal, 3>, 1, D>{}};
        in.template score<Backward, kDerivs>(pose, a, b, rama, omega, e0, e1);
      }
    }

    if constexpr (!Backward) {
      if (pairs) {
        if (active) {
          if (weighted) {
            EnergyReal const sum = e0 + e1;
            if (sum != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(
                  values[0][pose][row][col], sum);
          } else {
            if (e0 != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(
                  values[0][pose][row][col], e0);
            if (e1 != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(
                  values[1][pose][row][col], e1);
          }
        }
      } else {
#ifdef __CUDA_ARCH__
        static_assert(Launch::sm_ptx::nt % 32 == 0);
        int const total = in.first_rot.size(0) * blocks;
        int const lane = ind & 31;
        int const warp_n = min(32, total - (ind - lane));
        unsigned const warp_mask =
            warp_n == 32 ? 0xffffffffu : ((1u << warp_n) - 1u);
        if (weighted) e0 += e1;
        int const run_rem = min(warp_n - lane, blocks - i);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          EnergyReal const other_e0 = __shfl_down_sync(warp_mask, e0, offset);
          bool const take = offset < run_rem;
          if (take) e0 += other_e0;
          if (!weighted) {
            EnergyReal const other_e1 = __shfl_down_sync(warp_mask, e1, offset);
            if (take) e1 += other_e1;
          }
        }
        if (lane == 0 || i == 0) {
          if (e0 != EnergyReal(0))
            common::accumulate<D, EnergyReal>::add(values[0][pose][0][0], e0);
          if (!weighted && e1 != EnergyReal(0))
            common::accumulate<D, EnergyReal>::add(values[1][pose][0][0], e1);
        }
#else
        if (active) {
          if (weighted) {
            EnergyReal const sum = e0 + e1;
            if (sum != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(
                  values[0][pose][0][0], sum);
          } else {
            if (e0 != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(values[0][pose][0][0], e0);
            if (e1 != EnergyReal(0))
              common::accumulate<D, EnergyReal>::add(values[1][pose][0][0], e1);
          }
        }
#endif
      }
    }
  };
  Ops<D>::template forall_grouped<Launch>(mgr, poses, blocks, score);
}

}  // namespace detail

// Forward accumulates into zeroed energies. Backward reads the upstream
// weights at the same canonical block pair, including the closing bond of
// a cycle. Fused scoring writes one weighted channel instead of two.
template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename EnergyReal,
    typename GradReal>
void backbone_torsion_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> first_type,
    TView<Vec<Int, 2>, 3, D> connections,
    BackboneTables<Real, Int, D> tables,
    TView<Int, 2, D> movable,
    bool block_pairs,
    bool compute_derivs,
    TView<EnergyReal, 4, D> values,
    TView<Vec<GradReal, 3>, 2, D> gradient,
    TView<Real, 1, D> weights = {}) {
  detail::BackboneInputs<Real, Int, D, false> in{
      {}, coords, offsets, first_rot, first_type, connections, tables};
  int const poses = first_rot.size(0);
  int const blocks = first_rot.size(1);
  common::checked_dispatch_product(poses, blocks, "backbone torsion");
  if (!poses || !blocks) return;
  bool const pairs = Backward || block_pairs;
  bool const deriv = Backward || (compute_derivs && !pairs);
  bool const weighted = !pairs && weights.size(0) >= 2;
  LAUNCH_BOX_32_OCC_AS(deriv_launch_t, (sizeof(Real) == 4 ? 20 : 16));
  LAUNCH_BOX_32_OCC_AS(score_launch_t, (sizeof(Real) == 4 ? 24 : 16));
  if constexpr (Backward) {
    detail::launch_backbone_torsion_pose<
        true,
        true,
        Ops,
        D,
        Real,
        Int,
        EnergyReal,
        GradReal,
        deriv_launch_t>(
        mgr, in, movable, pairs, weighted, values, gradient, weights);
  } else if (deriv) {
    detail::launch_backbone_torsion_pose<
        false,
        true,
        Ops,
        D,
        Real,
        Int,
        EnergyReal,
        GradReal,
        deriv_launch_t>(
        mgr, in, movable, pairs, weighted, values, gradient, weights);
  } else {
    detail::launch_backbone_torsion_pose<
        false,
        false,
        Ops,
        D,
        Real,
        Int,
        EnergyReal,
        GradReal,
        score_launch_t>(
        mgr, in, movable, pairs, weighted, values, gradient, weights);
  }
}

}  // namespace tmol::score::backbone_torsion::potentials
