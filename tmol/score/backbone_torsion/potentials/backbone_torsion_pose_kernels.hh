#pragma once

#include <tmol/score/backbone_torsion/potentials/backbone_pair.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::backbone_torsion::potentials {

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
  using Output = detail::Term<Real, EnergyReal, GradReal, D>;
  detail::BackboneInputs<Real, Int, D> in{
      coords, offsets, first_rot, first_type, connections, tables};
  int const poses = first_rot.size(0);
  int const blocks = first_rot.size(1);
  common::checked_dispatch_product(poses, blocks, "backbone torsion");
  if (!poses || !blocks) return;
  bool const pairs = Backward || block_pairs;
  bool const deriv = Backward || (compute_derivs && !pairs);
  bool const weighted = !pairs && weights.size(0) >= 2;

  auto score = [=] TMOL_DEVICE_FUNC(int ind) {
    int const pose = ind / blocks;
    int const i = ind % blocks;
    int const type = in.first_type[pose][i];
    if (type < 0) return;
    int const j = in.neighbor(pose, i, in.tables.upper[type]);
    if (j < 0 || in.first_type[pose][j] < 0) return;
    if (movable.size(0) && !movable[pose][i] && !movable[pose][j]) {
      // Phi also depends on the previous residue.
      int const prev = in.neighbor(pose, i, in.tables.lower[type]);
      if (prev < 0 || !movable[pose][prev]) return;
    }

    int const row = pairs ? min(i, j) : 0;
    int const col = pairs ? max(i, j) : 0;
    int const channel = weighted ? 0 : 1;
    auto& v0 = values[0][pose][row][col];
    auto& v1 = values[channel][pose][row][col];
    Real const w0 = Backward ? Real(v0) : weighted ? weights[0] : Real(1);
    Real const w1 = Backward ? Real(v1) : weighted ? weights[1] : Real(1);
    if (Backward && w0 == 0 && w1 == 0) return;

    detail::Block a{i, in.first_rot[pose][i], type};
    detail::Block b{j, in.first_rot[pose][j], in.first_type[pose][j]};
    Output rama{Backward ? nullptr : &v0, w0, {}};
    Output omega{Backward ? nullptr : &v1, w1, {}};
    if (deriv) {
      rama.gradient = gradient[0];
      omega.gradient = gradient[channel];
      in.template score<true>(pose, a, b, rama, omega);
    } else {
      in.template score<false>(pose, a, b, rama, omega);
    }
  };
  LAUNCH_BOX_32;
  Ops<D>::template forall_grouped<launch_t>(mgr, poses, blocks, score);
}

}  // namespace tmol::score::backbone_torsion::potentials
