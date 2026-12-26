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
    BackboneInputs<Real, Int, D> in,
    TView<Int, 2, D> movable,
    bool pairs,
    bool weighted,
    TView<EnergyReal, 4, D> values,
    TView<Vec<GradReal, 3>, 2, D> gradient,
    TView<Real, 1, D> weights) {
  int const poses = in.first_rot.size(0);
  int const blocks = in.first_rot.size(1);
  constexpr bool kDerivs = Backward || Derivatives;
  using Output = Term<Real, EnergyReal, GradReal, D>;
  auto score = [=] TMOL_DEVICE_FUNC(int ind) {
    int const pose = ind / blocks;
    int const i = ind % blocks;
    int const type = in.first_type[pose][i];
    if (type < 0) return;
    int const j = in.neighbor(pose, i, in.tables.upper[type]);
    if (j < 0 || in.first_type[pose][j] < 0) return;
    if (in.frozen(movable, pose, i, j, type)) return;

    int const row = pairs ? min(i, j) : 0;
    int const col = pairs ? max(i, j) : 0;
    int const channel = weighted ? 0 : 1;
    auto& v0 = values[0][pose][row][col];
    auto& v1 = values[channel][pose][row][col];
    Real const w0 = Backward ? Real(v0) : weighted ? weights[0] : Real(1);
    Real const w1 = Backward ? Real(v1) : weighted ? weights[1] : Real(1);
    if (Backward && w0 == 0 && w1 == 0) return;

    Block a{i, in.first_rot[pose][i], type};
    Block b{j, in.first_rot[pose][j], in.first_type[pose][j]};
    Output rama{
        Backward ? nullptr : &v0,
        w0,
        kDerivs ? gradient[0] : TView<Vec<GradReal, 3>, 1, D>{}};
    Output omega{
        Backward ? nullptr : &v1,
        w1,
        kDerivs ? gradient[channel] : TView<Vec<GradReal, 3>, 1, D>{}};
    in.template score<kDerivs>(pose, a, b, rama, omega);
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
  detail::BackboneInputs<Real, Int, D> in{
      coords, offsets, first_rot, first_type, connections, tables};
  int const poses = first_rot.size(0);
  int const blocks = first_rot.size(1);
  common::checked_dispatch_product(poses, blocks, "backbone torsion");
  if (!poses || !blocks) return;
  bool const pairs = Backward || block_pairs;
  bool const deriv = Backward || (compute_derivs && !pairs);
  bool const weighted = !pairs && weights.size(0) >= 2;
  LAUNCH_BOX_128_OCC_AS(deriv_launch_t, 5);
  LAUNCH_BOX_128_OCC_AS(score_launch_t, 6);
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
