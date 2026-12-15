#pragma once

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/genbonded/potentials/genbonded_pair.hh>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::genbonded::potentials {

// One workgroup per connection plus one for the block itself. Forward
// accumulates energies, backward reads the corresponding pair weights.
template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename EnergyReal,
    typename GradReal>
void genbonded_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> first_type,
    TView<Vec<Int, 2>, 3, D> connections,
    GenBondedTables<Real, Int, D> tables,
    TView<Int, 2, D> movable,
    bool block_pairs,
    bool compute_derivs,
    TView<EnergyReal, 4, D> values,
    TView<Vec<GradReal, 3>, 2, D> gradient,
    TView<Real, 1, D> weights = {}) {
  int const ports = connections.size(2);
  int const groups = common::checked_dispatch_product(
      first_rot.size(1),
      int64_t(ports) + 1,
      "generic bonded per-pose dispatch");
  bool const pairs = Backward || block_pairs;
  bool const deriv = Backward || (compute_derivs && !pairs);

  auto score = [=] TMOL_DEVICE_FUNC(int cta) {
    int const pose = cta / groups;
    int const i = (cta % groups) / (ports + 1);
    int const conn = (cta % groups) % (ports + 1);
    int const type = first_type[pose][i];
    if (type < 0) return;
    int const j = conn == ports ? i : connections[pose][i][conn][0];
    // The lower-indexed block owns the pair. This also skips missing (-1)
    // partners.
    if (j < i || first_type[pose][j] < 0) return;
    if (movable.size(0) && !movable[pose][i]) {
      bool frozen = true;
      for (int c = 0; c < ports; ++c) {
        int const nb = connections[pose][i][c][0];
        if (nb >= 0 && movable[pose][nb]) {
          frozen = false;
          break;
        }
      }
      if (frozen) return;
    }
    auto& value = values[0][pose][pairs ? i : 0][pairs ? j : 0];
    Real const weight =
        Backward ? Real(value)
                 : (!pairs && weights.size(0) ? weights[0] : Real(1));
    if (Backward && weight == 0) return;
    detail::Endpoint a{
        type, conn == ports ? -1 : conn, offsets[first_rot[pose][i]]};
    detail::Endpoint b{};
    if (conn != ports)
      b = {
          first_type[pose][j],
          connections[pose][i][conn][1],
          offsets[first_rot[pose][j]]};
    detail::score_interaction<Backward, Ops>(
        tables, coords, a, b, weight, deriv, value, gradient);
  };
  LAUNCH_BOX_32;
  Ops<D>::template foreach_pose_workgroup<launch_t>(
      mgr, first_rot.size(0), groups, score);
}

}  // namespace tmol::score::genbonded::potentials
